# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional Triton backends for 3D :class:`monai.losses.DiffusionLoss` and :class:`monai.losses.BendingEnergyLoss`.

Computes finite-difference smoothness energies and their exact analytical adjoints
in a single pass without materializing intermediate 3D spatial gradient tensors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from monai.utils import optional_import

if TYPE_CHECKING:
    import triton
    import triton.language as tl

    HAS_TRITON = True
else:
    triton, HAS_TRITON = optional_import("triton")
    tl, _ = optional_import("triton.language")


# Kernels index voxels within one (batch, channel) volume in int32 and put the batch (times
# channel, for the losses) in launch-grid Y. Larger inputs go to the PyTorch path.
_MAX_VOLUME_VOXELS = 2**31 - 2**16  # headroom for the last block's out-of-range lanes
_MAX_GRID_Y = 65535  # CUDA gridDim.y limit


_TRITON_RUNTIME_READY: bool | None = None


# A per-process constant. Without the marker, Dynamo traces into Triton's driver selection on a
# cold process and graph-breaks there; torch.compile(mode="reduce-overhead") (CUDA graphs) then
# replays the fragmented graphs with wrong gradients. The marker is not honoured through an
# ``lru_cache`` wrapper, hence the module-level cache.
@torch.compiler.assume_constant_result  # type: ignore[untyped-decorator]
def _is_triton_runtime_ready() -> bool:
    """Return whether Triton's active runtime driver can initialize on this host.

    Returns:
        ``True`` if Triton is installed and its active driver utilities initialize
        without error (e.g., required toolchain is present), ``False`` otherwise.
    """
    global _TRITON_RUNTIME_READY
    if _TRITON_RUNTIME_READY is None:
        ready = False
        if HAS_TRITON:
            try:
                _ = triton.runtime.driver.active.utils
                ready = True
            except Exception:
                ready = False
        _TRITON_RUNTIME_READY = ready
    return _TRITON_RUNTIME_READY


def _is_batched_functorch_tensor(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is a ``torch.func.vmap`` batched tensor.

    Args:
        tensor: Tensor to inspect.

    Returns:
        ``True`` when ``tensor`` is a functorch batched tensor, ``False`` otherwise.
    """
    fn = getattr(getattr(torch._C, "_functorch", None), "is_batchedtensor", None)
    return bool(fn(tensor)) if fn is not None else False


def _preserve_meta(out: torch.Tensor, src_tensor: torch.Tensor) -> torch.Tensor:
    """Copy ``MetaTensor`` metadata and affine from ``src_tensor`` onto ``out`` when applicable.

    Args:
        out: Newly allocated output tensor.
        src_tensor: Input tensor whose metadata should be preserved.

    Returns:
        ``out`` with metadata and affine copied from ``src_tensor`` if both support it.
    """
    if hasattr(src_tensor, "meta") and hasattr(out, "copy_meta_from"):
        out.copy_meta_from(src_tensor)
    return out


def _finish_reduction(
    apply_fn: Any, pred: torch.Tensor, normalize: bool, reduction: str, out_dtype: torch.dtype
) -> torch.Tensor:
    """Run a fused loss Function and apply the ``mean`` scaling and output dtype outside it.

    The autograd Functions return the raw FP32 sum (or the unreduced map) straight from the
    kernel. Scaling and casting stay ordinary tracked ops: under ``torch.compile``, a Function
    output derived from a kernel-written buffer through further ops is treated as
    non-differentiable and its backward receives a zero gradient.

    Args:
        apply_fn: The ``Function.apply`` to call as ``apply_fn(pred, normalize, reduction)``.
        pred: Input displacement field of shape ``(B, 3, H, W, D)``.
        normalize: Whether spatial-size normalization is enabled.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
        out_dtype: Dtype of the returned loss.

    Returns:
        The loss tensor, preserving ``MetaTensor`` metadata when present.
    """
    if reduction == "none":
        return cast(torch.Tensor, apply_fn(pred, normalize, "none"))
    out = cast(torch.Tensor, apply_fn(pred, normalize, "sum"))
    if reduction == "mean":
        b, c, h, w, d = pred.shape
        out = out / float(b * c * (h - 2) * (w - 2) * (d - 2))
    return _preserve_meta(out.to(out_dtype), pred)


def _pytorch_diffusion_3d_ref(
    pred: torch.Tensor, normalize: bool, reduction: str, factor_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Differentiable PyTorch reference 3D diffusion loss used for higher-order backward.

    Args:
        pred: Input 5D displacement field of shape ``(B, 3, H, W, D)``.
        normalize: Whether to apply spatial-size normalization.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
        factor_dtype: Dtype of the normalization factors. The native loss builds them from
            the default dtype at forward time; pass that dtype so a later default-dtype
            change cannot alter (or overflow) them in the backward pass.

    Returns:
        Diffusion loss tensor matching :class:`monai.losses.DiffusionLoss`.
    """
    from monai.losses.deform import spatial_gradient

    first_order = [spatial_gradient(pred, dim) for dim in range(2, 5)]
    if normalize:
        dtype = torch.get_default_dtype() if factor_dtype is None else factor_dtype
        spatial_dims = torch.tensor(pred.shape, device=pred.device, dtype=dtype)[2:].reshape((1, -1, 1, 1, 1))
    diffusion = torch.tensor(0.0, device=pred.device)
    for dim_1, g in enumerate(first_order, start=2):
        if normalize:
            g = g * (pred.shape[dim_1] / spatial_dims)
        diffusion = diffusion + g**2
    if reduction == "mean":
        return torch.mean(diffusion)
    if reduction == "sum":
        return torch.sum(diffusion)
    return diffusion


def _pytorch_bending_3d_ref(
    pred: torch.Tensor, normalize: bool, reduction: str, factor_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Differentiable PyTorch reference 3D bending energy used for higher-order backward.

    Args:
        pred: Input 5D displacement field of shape ``(B, 3, H, W, D)``.
        normalize: Whether to apply spatial-size normalization.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
        factor_dtype: Dtype of the normalization factors. The native loss builds them from
            the default dtype at forward time; pass that dtype so a later default-dtype
            change cannot alter (or overflow) them in the backward pass.

    Returns:
        Bending energy loss tensor matching :class:`monai.losses.BendingEnergyLoss`.
    """
    from monai.losses.deform import spatial_gradient_squared

    if normalize:
        dtype = torch.get_default_dtype() if factor_dtype is None else factor_dtype
        spatial_dims = torch.tensor(pred.shape, device=pred.device, dtype=dtype)[2:].reshape((1, -1, 1, 1, 1))
    energy = torch.tensor(0.0, device=pred.device)
    for dim_1 in range(2, 5):
        d2 = spatial_gradient_squared(pred, dim_1, dim_1)
        if normalize:
            d2 = d2 * (pred.shape[dim_1] ** 2 / spatial_dims)
        energy = energy + d2**2
        for dim_2 in range(dim_1 + 1, 5):
            d2_mixed = spatial_gradient_squared(pred, dim_1, dim_2)
            if normalize:
                d2_mixed = d2_mixed * (pred.shape[dim_1] * pred.shape[dim_2] / spatial_dims)
            energy = energy + 2 * d2_mixed**2
    if reduction == "mean":
        return torch.mean(energy)
    if reduction == "sum":
        return torch.sum(energy)
    return energy


if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _sum_partials_kernel(part_ptr, out_ptr, count, block: tl.constexpr):  # type: ignore[no-untyped-def]
        """Sum ``count`` FP32 block partials into ``out_ptr[0]`` in a fixed order.

        Runs as a single program, so the result is bitwise reproducible (no atomics).

        Args:
            part_ptr: Pointer to ``count`` FP32 per-block partial sums.
            out_ptr: Pointer to the 0-dim FP32 output.
            count: Number of partials.
            block: Lanes per loop step.
        """
        acc = tl.zeros([block], dtype=tl.float32)
        for start in range(0, count, block):
            offs = start + tl.arange(0, block)
            acc += tl.load(part_ptr + offs, mask=offs < count, other=0.0)
        tl.store(out_ptr, tl.sum(acc, axis=0))

    @triton.jit  # type: ignore[untyped-decorator]
    def _diffusion3d_fwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        out_ptr,  # [B * 3 * num_blocks] fp32 partials (REDUCE) or [B, 3, H-2, W-2, D-2] (NONE)
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        hi: tl.constexpr,
        wi: tl.constexpr,
        di: tl.constexpr,
        ni: tl.constexpr,  # (H-2)*(W-2)*(D-2)
        n: tl.constexpr,  # H*W*D
        wx0,
        wy0,
        wz0,  # squared scale factors (w_{c,d}^2 * 0.25) for channel 0
        wx1,
        wy1,
        wz1,  # for channel 1
        wx2,
        wy2,
        wz2,  # for channel 2
        reduce_sum: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """Fused 3D central finite-difference diffusion energy forward kernel.

        Args:
            pred_ptr: Pointer to contiguous 5D displacement field ``(B, 3, H, W, D)``.
            out_ptr: Pointer to FP32 per-block partial sums ``(B * 3 * num_blocks,)`` when ``reduce_sum`` is
                ``True``, or unreduced buffer ``(B, 3, H - 2, W - 2, D - 2)`` otherwise.
            h: Spatial height ``H`` (> 2).
            w: Spatial width ``W`` (> 2).
            d: Spatial depth ``D`` (> 2).
            hi: Interior height ``H - 2``.
            wi: Interior width ``W - 2``.
            di: Interior depth ``D - 2``.
            ni: Interior voxels ``(H - 2) * (W - 2) * (D - 2)``.
            n: Total voxels ``H * W * D``.
            wx0, wy0, wz0: Scaled squared axis weights ``0.25 * w_{0,d}^2`` for channel 0.
            wx1, wy1, wz1: Scaled squared axis weights ``0.25 * w_{1,d}^2`` for channel 1.
            wx2, wy2, wz2: Scaled squared axis weights ``0.25 * w_{2,d}^2`` for channel 2.
            reduce_sum: Whether to write one partial sum per program (summed afterwards in a fixed order).
            block_size: Number of interior voxels processed per program instance.
        """
        pid_n = tl.program_id(0)
        bc = tl.program_id(1)  # b * 3 + c
        ch = bc % 3

        i_idx = pid_n * block_size + tl.arange(0, block_size)
        mask = i_idx < ni

        zi = i_idx % di
        xyi = i_idx // di
        yi = xyi % wi
        xi = xyi // wi

        x = xi + 1
        y = yi + 1
        z = zi + 1
        wd: tl.constexpr = w * d
        bc64 = bc.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ni64 = tl.full((), ni, tl.int64)
        base = bc64 * n64
        idx = x * wd + y * d + z

        dx = tl.load(pred_ptr + base + idx + wd, mask=mask, other=0.0).to(tl.float32) - tl.load(
            pred_ptr + base + idx - wd, mask=mask, other=0.0
        ).to(tl.float32)
        dy = tl.load(pred_ptr + base + idx + d, mask=mask, other=0.0).to(tl.float32) - tl.load(
            pred_ptr + base + idx - d, mask=mask, other=0.0
        ).to(tl.float32)
        dz = tl.load(pred_ptr + base + idx + 1, mask=mask, other=0.0).to(tl.float32) - tl.load(
            pred_ptr + base + idx - 1, mask=mask, other=0.0
        ).to(tl.float32)

        wx = tl.where(ch == 0, wx0, tl.where(ch == 1, wx1, wx2))
        wy = tl.where(ch == 0, wy0, tl.where(ch == 1, wy1, wy2))
        wz = tl.where(ch == 0, wz0, tl.where(ch == 1, wz1, wz2))

        e = wx * (dx * dx) + wy * (dy * dy) + wz * (dz * dz)

        if reduce_sum:
            blk_sum = tl.sum(tl.where(mask, e, 0.0), axis=0)
            tl.store(out_ptr + bc64 * tl.num_programs(0) + pid_n, blk_sum)
        else:
            tl.store(out_ptr + bc64 * ni64 + i_idx, e, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _diffusion3d_bwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        grad_out_ptr,  # [1] (scalar for mean/sum) or [B, 3, H-2, W-2, D-2] (none)
        grad_in_ptr,  # [B, 3, H, W, D] contiguous
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        hi: tl.constexpr,
        wi: tl.constexpr,
        di: tl.constexpr,
        ni: tl.constexpr,
        n: tl.constexpr,
        wx0,
        wy0,
        wz0,  # 0.5 * w_{c,d}^2
        wx1,
        wy1,
        wz1,
        wx2,
        wy2,
        wz2,
        scalar_grad: tl.constexpr,
        scale_factor,  # 1/(B*3*NI) for mean, 1.0 for sum/none
        block_size: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        bc = tl.program_id(1)
        ch = bc % 3

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n

        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d
        widi: tl.constexpr = wi * di
        bc64 = bc.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ni64 = tl.full((), ni, tl.int64)
        base = bc64 * n64

        u = tl.load(pred_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)

        wx = tl.where(ch == 0, wx0, tl.where(ch == 1, wx1, wx2))
        wy = tl.where(ch == 0, wy0, tl.where(ch == 1, wy1, wy2))
        wz = tl.where(ch == 0, wz0, tl.where(ch == 1, wz1, wz2))

        in_x = (x >= 1) & (x <= h - 2)
        in_y = (y >= 1) & (y <= w - 2)
        in_z = (z >= 1) & (z <= d - 2)

        if scalar_grad:
            go_scalar = tl.load(grad_out_ptr).to(tl.float32) * scale_factor

        acc = tl.zeros([block_size], dtype=tl.float32)

        # X-axis central difference adjoint (requires y, z in interior)
        m_xm = mask & in_y & in_z & (x >= 2)
        m_xp = mask & in_y & in_z & (x <= h - 3)
        u_xm2 = tl.load(pred_ptr + base + idx - 2 * wd, mask=m_xm, other=0.0).to(tl.float32)
        u_xp2 = tl.load(pred_ptr + base + idx + 2 * wd, mask=m_xp, other=0.0).to(tl.float32)
        if scalar_grad:
            g_xm = go_scalar
            g_xp = go_scalar
        else:
            go_base = bc64 * ni64
            g_xm = tl.load(grad_out_ptr + go_base + (x - 2) * widi + (y - 1) * di + (z - 1), mask=m_xm, other=0.0).to(
                tl.float32
            )
            g_xp = tl.load(grad_out_ptr + go_base + x * widi + (y - 1) * di + (z - 1), mask=m_xp, other=0.0).to(
                tl.float32
            )
        acc += wx * (tl.where(m_xm, g_xm * (u - u_xm2), 0.0) + tl.where(m_xp, g_xp * (u - u_xp2), 0.0))

        # Y-axis central difference adjoint (requires x, z in interior)
        m_ym = mask & in_x & in_z & (y >= 2)
        m_yp = mask & in_x & in_z & (y <= w - 3)
        u_ym2 = tl.load(pred_ptr + base + idx - 2 * d, mask=m_ym, other=0.0).to(tl.float32)
        u_yp2 = tl.load(pred_ptr + base + idx + 2 * d, mask=m_yp, other=0.0).to(tl.float32)
        if scalar_grad:
            g_ym = go_scalar
            g_yp = go_scalar
        else:
            go_base = bc64 * ni64
            g_ym = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 2) * di + (z - 1), mask=m_ym, other=0.0).to(
                tl.float32
            )
            g_yp = tl.load(grad_out_ptr + go_base + (x - 1) * widi + y * di + (z - 1), mask=m_yp, other=0.0).to(
                tl.float32
            )
        acc += wy * (tl.where(m_ym, g_ym * (u - u_ym2), 0.0) + tl.where(m_yp, g_yp * (u - u_yp2), 0.0))

        # Z-axis central difference adjoint (requires x, y in interior)
        m_zm = mask & in_x & in_y & (z >= 2)
        m_zp = mask & in_x & in_y & (z <= d - 3)
        u_zm2 = tl.load(pred_ptr + base + idx - 2, mask=m_zm, other=0.0).to(tl.float32)
        u_zp2 = tl.load(pred_ptr + base + idx + 2, mask=m_zp, other=0.0).to(tl.float32)
        if scalar_grad:
            g_zm = go_scalar
            g_zp = go_scalar
        else:
            go_base = bc64 * ni64
            g_zm = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 2), mask=m_zm, other=0.0).to(
                tl.float32
            )
            g_zp = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + z, mask=m_zp, other=0.0).to(
                tl.float32
            )
        acc += wz * (tl.where(m_zm, g_zm * (u - u_zm2), 0.0) + tl.where(m_zp, g_zp * (u - u_zp2), 0.0))

        tl.store(grad_in_ptr + base + idx, acc, mask=mask)


def _norm_weights(h: int, w: int, d: int, normalize: bool) -> tuple[float, ...]:
    """Compute squared per-(channel, axis) normalization weights for 3D ``DiffusionLoss``.

    Args:
        h: Spatial height ``H``.
        w: Spatial width ``W``.
        d: Spatial depth ``D``.
        normalize: If ``True``, scale derivatives by ``(dims[axis] / dims[channel]) ** 2``;
            otherwise return all ones.

    Returns:
        Nine-element tuple of squared weights ordered ``(c=0..2, axis=0..2)``.
    """
    if not normalize:
        return (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    dims = (float(h), float(w), float(d))
    return tuple((dims[axis] / dims[c]) ** 2 for c in range(3) for axis in range(3))


class _TritonDiffusionLoss3DFunction(torch.autograd.Function):
    """Autograd wrapper around the fused 3D Triton ``DiffusionLoss`` kernels."""

    @staticmethod
    def forward(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
        """Compute 3D diffusion energy on ``pred.device`` in a single Triton pass.

        Args:
            pred: 5D CUDA displacement field of shape ``(B, 3, H, W, D)`` with ``H, W, D > 2``.
            normalize: Whether to apply spatial-size normalization.
            reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

        Returns:
            Scalar tensor when ``reduction`` is ``"mean"`` or ``"sum"``, or an unreduced
            tensor of shape ``(B, 3, H - 2, W - 2, D - 2)`` when ``reduction == "none"``.
        """
        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        w2 = _norm_weights(h, w, d, normalize)
        # Forward uses 0.25 * w^2 because central diff divides by 2.
        fw = tuple(0.25 * x for x in w2)
        reduce_flag = reduction in ("mean", "sum")

        block_size = 256
        grid = ((ni + block_size - 1) // block_size, batch_size * 3)
        with torch.cuda.device(pred_c.device):
            if reduce_flag:
                partials = pred_c.new_empty((batch_size * 3 * grid[0],), dtype=torch.float32)
                out_buf = pred_c.new_empty((), dtype=torch.float32)
                _diffusion3d_fwd_kernel[grid](
                    pred_c,
                    partials,
                    h=h,
                    w=w,
                    d=d,
                    hi=hi,
                    wi=wi,
                    di=di,
                    ni=ni,
                    n=n,
                    wx0=fw[0],
                    wy0=fw[1],
                    wz0=fw[2],
                    wx1=fw[3],
                    wy1=fw[4],
                    wz1=fw[5],
                    wx2=fw[6],
                    wy2=fw[7],
                    wz2=fw[8],
                    reduce_sum=True,
                    block_size=block_size,
                    num_warps=4,
                )
                _sum_partials_kernel[(1,)](partials, out_buf, partials.numel(), block=1024, num_warps=4)
                out = out_buf
            else:
                out = pred_c.new_empty((batch_size, 3, hi, wi, di), dtype=pred_c.dtype)
                _diffusion3d_fwd_kernel[grid](
                    pred_c,
                    out,
                    h=h,
                    w=w,
                    d=d,
                    hi=hi,
                    wi=wi,
                    di=di,
                    ni=ni,
                    n=n,
                    wx0=fw[0],
                    wy0=fw[1],
                    wz0=fw[2],
                    wx1=fw[3],
                    wy1=fw[4],
                    wz1=fw[5],
                    wx2=fw[6],
                    wy2=fw[7],
                    wz2=fw[8],
                    reduce_sum=False,
                    block_size=block_size,
                    num_warps=4,
                )
        return _preserve_meta(out, pred_c)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        """Save input tensor and configuration for backward and ``torch.func`` transforms.

        Args:
            ctx: Autograd context object.
            inputs: Tuple ``(pred, normalize, reduction)`` passed to :meth:`forward`.
            output: Loss tensor returned by :meth:`forward`.
        """
        pred, normalize, reduction = inputs
        ctx.save_for_backward(pred)
        ctx.normalize = normalize
        ctx.reduction = reduction
        ctx.factor_dtype = torch.get_default_dtype()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        """Compute gradient with respect to ``pred``.

        Uses the fused Triton adjoint kernel for ordinary first-order backward and falls
        back to a differentiable PyTorch reference VJP when ``create_graph=True``.

        Args:
            ctx: Autograd context populated by :meth:`setup_context`.
            grad_out: Upstream gradient tensor (scalar for ``mean``/``sum``, or
                ``(B, 3, H - 2, W - 2, D - 2)`` for ``none``).

        Returns:
            Tuple ``(grad_pred, None, None)``.
        """
        (pred,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            with torch.enable_grad():
                py_out = _pytorch_diffusion_3d_ref(pred, ctx.normalize, ctx.reduction, ctx.factor_dtype)
                (grad_in,) = torch.autograd.grad(
                    py_out.to(grad_out.dtype), pred, grad_outputs=grad_out, create_graph=True
                )
            return grad_in, None, None

        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        w2 = _norm_weights(h, w, d, ctx.normalize)
        # Backward uses 0.5 * w^2 = 2 * (0.25 * w^2).
        bw = tuple(0.5 * x for x in w2)
        scalar_grad = ctx.reduction in ("mean", "sum")
        scale_factor = (1.0 / float(batch_size * 3 * ni)) if ctx.reduction == "mean" else 1.0
        go_c = grad_out.contiguous().view(1) if scalar_grad else grad_out.contiguous()

        grad_in = torch.empty_like(pred_c)
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size * 3)
        with torch.cuda.device(pred_c.device):
            _diffusion3d_bwd_kernel[grid](
                pred_c,
                go_c,
                grad_in,
                h=h,
                w=w,
                d=d,
                hi=hi,
                wi=wi,
                di=di,
                ni=ni,
                n=n,
                wx0=bw[0],
                wy0=bw[1],
                wz0=bw[2],
                wx1=bw[3],
                wy1=bw[4],
                wz1=bw[5],
                wx2=bw[6],
                wy2=bw[7],
                wz2=bw[8],
                scalar_grad=scalar_grad,
                scale_factor=scale_factor,
                block_size=block_size,
                num_warps=4,
            )
        return grad_in, None, None


def can_use_triton_diffusion_3d(pred: torch.Tensor, reduction: str) -> bool:
    """Return whether ``pred`` is eligible for the fused 3D Triton ``DiffusionLoss`` path.

    Routes FP16 inputs, low-precision CUDA autocast contexts, empty batches, and functorch
    ``vmap`` batched tensors to the PyTorch fallback so precision and overflow semantics
    match exactly. All reductions are deterministic (block partials are summed in a fixed
    order, and the backward uses no atomics), so deterministic mode stays on this path.

    Args:
        pred: Input displacement field tensor expected to have shape ``(B, 3, H, W, D)``.
        reduction: Reduction mode string (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        ``True`` if all runtime, shape, dtype, device, autocast, and determinism preconditions hold.
    """
    return (
        HAS_TRITON
        and pred.ndim == 5
        and 0 < pred.shape[0] * 3 <= _MAX_GRID_Y
        and pred.is_cuda
        and pred.shape[1] == 3
        and pred.dtype in (torch.float32, torch.bfloat16)
        and not (pred.dtype != torch.float32 and torch.is_autocast_enabled("cuda"))
        and reduction in ("mean", "sum", "none")
        and pred.shape[2] > 2
        and pred.shape[3] > 2
        and pred.shape[4] > 2
        and pred.shape[2] * pred.shape[3] * pred.shape[4] <= _MAX_VOLUME_VOXELS
        and not _is_batched_functorch_tensor(pred)
        # Probe the driver last so CPU inputs never initialize CUDA through Triton.
        and _is_triton_runtime_ready()
    )


def triton_diffusion_loss_3d(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
    """Compute 3D :class:`monai.losses.DiffusionLoss` via the fused Triton backend.

    Args:
        pred: 5D CUDA displacement field of shape ``(B, 3, H, W, D)`` with ``H, W, D > 2``.
        normalize: Whether to divide out spatial sizes for scale invariance.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        Scalar loss tensor for ``"mean"``/``"sum"``, or shape ``(B, 3, H - 2, W - 2, D - 2)``
        for ``"none"``, preserving ``MetaTensor`` metadata when present.
    """
    return _finish_reduction(_TritonDiffusionLoss3DFunction.apply, pred, normalize, reduction, pred.dtype)


# ============================================================================
# Fused 3D BendingEnergyLoss (pure [1,-2,1] + compact 4-pt mixed partials)
# ============================================================================

if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _bending3d_fwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        out_ptr,  # [B * 3 * num_blocks] fp32 partials (REDUCE) or [B, 3, H-2, W-2, D-2] (NONE)
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        hi: tl.constexpr,
        wi: tl.constexpr,
        di: tl.constexpr,
        ni: tl.constexpr,
        n: tl.constexpr,
        # Pure weights (s_{c,dd}^2) for channels 0,1,2
        wxx0,
        wyy0,
        wzz0,
        wxx1,
        wyy1,
        wzz1,
        wxx2,
        wyy2,
        wzz2,
        # Mixed raw weights (0.125 * s_{c,d1d2}^2) for channels 0,1,2
        wxy0,
        wxz0,
        wyz0,
        wxy1,
        wxz1,
        wyz1,
        wxy2,
        wxz2,
        wyz2,
        reduce_sum: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """Fused 3D bending energy forward kernel (pure + compact 4-point mixed partials).

        Args:
            pred_ptr: Pointer to contiguous 5D displacement field ``(B, 3, H, W, D)``.
            out_ptr: Pointer to FP32 per-block partial sums ``(B * 3 * num_blocks,)`` when ``reduce_sum`` is
                ``True``, or unreduced buffer ``(B, 3, H - 2, W - 2, D - 2)`` otherwise.
            h: Spatial height ``H`` (> 2).
            w: Spatial width ``W`` (> 2).
            d: Spatial depth ``D`` (> 2).
            hi: Interior height ``H - 2``.
            wi: Interior width ``W - 2``.
            di: Interior depth ``D - 2``.
            ni: Interior voxels ``(H - 2) * (W - 2) * (D - 2)``.
            n: Total voxels ``H * W * D``.
            wxx0, wyy0, wzz0: Squared pure second-derivative weights for channel 0.
            wxx1, wyy1, wzz1: Squared pure second-derivative weights for channel 1.
            wxx2, wyy2, wzz2: Squared pure second-derivative weights for channel 2.
            wxy0, wxz0, wyz0: Scaled squared mixed partial weights ``0.125 * s^2`` for channel 0.
            wxy1, wxz1, wyz1: Scaled squared mixed partial weights ``0.125 * s^2`` for channel 1.
            wxy2, wxz2, wyz2: Scaled squared mixed partial weights ``0.125 * s^2`` for channel 2.
            reduce_sum: Whether to write one partial sum per program (summed afterwards in a fixed order).
            block_size: Number of interior voxels processed per program instance.
        """
        pid_n = tl.program_id(0)
        bc = tl.program_id(1)
        ch = bc % 3

        i_idx = pid_n * block_size + tl.arange(0, block_size)
        mask = i_idx < ni

        zi = i_idx % di
        xyi = i_idx // di
        yi = xyi % wi
        xi = xyi // wi
        x = xi + 1
        y = yi + 1
        z = zi + 1
        wd: tl.constexpr = w * d
        bc64 = bc.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ni64 = tl.full((), ni, tl.int64)
        base = bc64 * n64
        idx = x * wd + y * d + z

        u0 = tl.load(pred_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        uxp = tl.load(pred_ptr + base + idx + wd, mask=mask, other=0.0).to(tl.float32)
        uxm = tl.load(pred_ptr + base + idx - wd, mask=mask, other=0.0).to(tl.float32)
        uyp = tl.load(pred_ptr + base + idx + d, mask=mask, other=0.0).to(tl.float32)
        uym = tl.load(pred_ptr + base + idx - d, mask=mask, other=0.0).to(tl.float32)
        uzp = tl.load(pred_ptr + base + idx + 1, mask=mask, other=0.0).to(tl.float32)
        uzm = tl.load(pred_ptr + base + idx - 1, mask=mask, other=0.0).to(tl.float32)

        dxx = uxp - 2.0 * u0 + uxm
        dyy = uyp - 2.0 * u0 + uym
        dzz = uzp - 2.0 * u0 + uzm

        # 4-pt mixed partials (unscaled by 1/4; factored into wxy/wxz/wyz = 2 / 16 = 0.125)
        uxpyp = tl.load(pred_ptr + base + idx + wd + d, mask=mask, other=0.0).to(tl.float32)
        uxpym = tl.load(pred_ptr + base + idx + wd - d, mask=mask, other=0.0).to(tl.float32)
        uxmyp = tl.load(pred_ptr + base + idx - wd + d, mask=mask, other=0.0).to(tl.float32)
        uxmym = tl.load(pred_ptr + base + idx - wd - d, mask=mask, other=0.0).to(tl.float32)
        dxy = uxpyp - uxpym - uxmyp + uxmym

        uxpzp = tl.load(pred_ptr + base + idx + wd + 1, mask=mask, other=0.0).to(tl.float32)
        uxpzm = tl.load(pred_ptr + base + idx + wd - 1, mask=mask, other=0.0).to(tl.float32)
        uxmzp = tl.load(pred_ptr + base + idx - wd + 1, mask=mask, other=0.0).to(tl.float32)
        uxmzm = tl.load(pred_ptr + base + idx - wd - 1, mask=mask, other=0.0).to(tl.float32)
        dxz = uxpzp - uxpzm - uxmzp + uxmzm

        uypzp = tl.load(pred_ptr + base + idx + d + 1, mask=mask, other=0.0).to(tl.float32)
        uypzm = tl.load(pred_ptr + base + idx + d - 1, mask=mask, other=0.0).to(tl.float32)
        uymzp = tl.load(pred_ptr + base + idx - d + 1, mask=mask, other=0.0).to(tl.float32)
        uymzm = tl.load(pred_ptr + base + idx - d - 1, mask=mask, other=0.0).to(tl.float32)
        dyz = uypzp - uypzm - uymzp + uymzm

        wxx = tl.where(ch == 0, wxx0, tl.where(ch == 1, wxx1, wxx2))
        wyy = tl.where(ch == 0, wyy0, tl.where(ch == 1, wyy1, wyy2))
        wzz = tl.where(ch == 0, wzz0, tl.where(ch == 1, wzz1, wzz2))
        wxy = tl.where(ch == 0, wxy0, tl.where(ch == 1, wxy1, wxy2))
        wxz = tl.where(ch == 0, wxz0, tl.where(ch == 1, wxz1, wxz2))
        wyz = tl.where(ch == 0, wyz0, tl.where(ch == 1, wyz1, wyz2))

        e = wxx * dxx * dxx + wyy * dyy * dyy + wzz * dzz * dzz + wxy * dxy * dxy + wxz * dxz * dxz + wyz * dyz * dyz

        if reduce_sum:
            tl.store(out_ptr + bc64 * tl.num_programs(0) + pid_n, tl.sum(tl.where(mask, e, 0.0), axis=0))
        else:
            tl.store(out_ptr + bc64 * ni64 + i_idx, e, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _bending3d_bwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        grad_out_ptr,  # [1] (scalar) or [B, 3, H-2, W-2, D-2]
        grad_in_ptr,  # [B, 3, H, W, D] contiguous
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        hi: tl.constexpr,
        wi: tl.constexpr,
        di: tl.constexpr,
        ni: tl.constexpr,
        n: tl.constexpr,
        # Backward coefficients: 2*s_{c,dd}^2 for pure, 0.25*s_{c,d1d2}^2 for mixed raw
        wxx0,
        wyy0,
        wzz0,
        wxx1,
        wyy1,
        wzz1,
        wxx2,
        wyy2,
        wzz2,
        wxy0,
        wxz0,
        wyz0,
        wxy1,
        wxz1,
        wyz1,
        wxy2,
        wxz2,
        wyz2,
        scalar_grad: tl.constexpr,
        scale_factor,
        block_size: tl.constexpr,
    ):
        """Fused 3D bending energy analytical adjoint backward kernel.

        Args:
            pred_ptr: Pointer to contiguous 5D displacement field ``(B, 3, H, W, D)``.
            grad_out_ptr: Pointer to scalar upstream gradient ``(1,)`` when ``scalar_grad``
                is ``True``, or unreduced tensor ``(B, 3, H - 2, W - 2, D - 2)`` otherwise.
            grad_in_ptr: Pointer to output gradient buffer ``(B, 3, H, W, D)``.
            h: Spatial height ``H`` (> 2).
            w: Spatial width ``W`` (> 2).
            d: Spatial depth ``D`` (> 2).
            hi: Interior height ``H - 2``.
            wi: Interior width ``W - 2``.
            di: Interior depth ``D - 2``.
            ni: Interior voxels ``(H - 2) * (W - 2) * (D - 2)``.
            n: Total voxels ``H * W * D``.
            wxx0, wyy0, wzz0: Scaled pure adjoint weights ``2 * s^2`` for channel 0.
            wxx1, wyy1, wzz1: Scaled pure adjoint weights ``2 * s^2`` for channel 1.
            wxx2, wyy2, wzz2: Scaled pure adjoint weights ``2 * s^2`` for channel 2.
            wxy0, wxz0, wyz0: Scaled mixed adjoint weights ``0.25 * s^2`` for channel 0.
            wxy1, wxz1, wyz1: Scaled mixed adjoint weights ``0.25 * s^2`` for channel 1.
            wxy2, wxz2, wyz2: Scaled mixed adjoint weights ``0.25 * s^2`` for channel 2.
            scalar_grad: Whether ``grad_out_ptr`` holds a single reduced scalar.
            scale_factor: Reduction scaling factor (``1 / (3 * B * ni)`` for mean, ``1.0`` for sum).
            block_size: Number of full-volume voxels processed per program instance.
        """
        pid_n = tl.program_id(0)
        bc = tl.program_id(1)
        ch = bc % 3

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n
        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d
        widi: tl.constexpr = wi * di
        bc64 = bc.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ni64 = tl.full((), ni, tl.int64)
        base = bc64 * n64
        go_base = bc64 * ni64

        u0 = tl.load(pred_ptr + base + idx, mask=mask, other=0.0).to(tl.float32)
        in_x = (x >= 1) & (x <= h - 2)
        in_y = (y >= 1) & (y <= w - 2)
        in_z = (z >= 1) & (z <= d - 2)

        wxx = tl.where(ch == 0, wxx0, tl.where(ch == 1, wxx1, wxx2))
        wyy = tl.where(ch == 0, wyy0, tl.where(ch == 1, wyy1, wyy2))
        wzz = tl.where(ch == 0, wzz0, tl.where(ch == 1, wzz1, wzz2))
        wxy = tl.where(ch == 0, wxy0, tl.where(ch == 1, wxy1, wxy2))
        wxz = tl.where(ch == 0, wxz0, tl.where(ch == 1, wxz1, wxz2))
        wyz = tl.where(ch == 0, wyz0, tl.where(ch == 1, wyz1, wyz2))

        if scalar_grad:
            gs = tl.load(grad_out_ptr).to(tl.float32) * scale_factor

        acc = tl.zeros([block_size], dtype=tl.float32)

        # --- Pure XX adjoint (requires y, z interior) ---
        myz = mask & in_y & in_z
        m_xm = myz & (x >= 2)
        m_x0 = myz & in_x
        m_xp = myz & (x <= h - 3)
        ux_m2 = tl.load(pred_ptr + base + idx - 2 * wd, mask=m_xm, other=0.0).to(tl.float32)
        ux_m1 = tl.load(pred_ptr + base + idx - wd, mask=myz & (x >= 1), other=0.0).to(tl.float32)
        ux_p1 = tl.load(pred_ptr + base + idx + wd, mask=myz & (x <= h - 2), other=0.0).to(tl.float32)
        ux_p2 = tl.load(pred_ptr + base + idx + 2 * wd, mask=m_xp, other=0.0).to(tl.float32)
        dxx_m = u0 - 2.0 * ux_m1 + ux_m2
        dxx_0 = ux_p1 - 2.0 * u0 + ux_m1
        dxx_p = ux_p2 - 2.0 * ux_p1 + u0
        if scalar_grad:
            g_m = gs
            g_0 = gs
            g_p = gs
        else:
            g_m = tl.load(grad_out_ptr + go_base + (x - 2) * widi + (y - 1) * di + (z - 1), mask=m_xm, other=0.0).to(
                tl.float32
            )
            g_0 = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 1), mask=m_x0, other=0.0).to(
                tl.float32
            )
            g_p = tl.load(grad_out_ptr + go_base + x * widi + (y - 1) * di + (z - 1), mask=m_xp, other=0.0).to(
                tl.float32
            )
        acc += wxx * (
            tl.where(m_xm, g_m * dxx_m, 0.0) - 2.0 * tl.where(m_x0, g_0 * dxx_0, 0.0) + tl.where(m_xp, g_p * dxx_p, 0.0)
        )

        # --- Pure YY adjoint (requires x, z interior) ---
        mxz = mask & in_x & in_z
        m_ym = mxz & (y >= 2)
        m_y0 = mxz & in_y
        m_yp = mxz & (y <= w - 3)
        uy_m2 = tl.load(pred_ptr + base + idx - 2 * d, mask=m_ym, other=0.0).to(tl.float32)
        uy_m1 = tl.load(pred_ptr + base + idx - d, mask=mxz & (y >= 1), other=0.0).to(tl.float32)
        uy_p1 = tl.load(pred_ptr + base + idx + d, mask=mxz & (y <= w - 2), other=0.0).to(tl.float32)
        uy_p2 = tl.load(pred_ptr + base + idx + 2 * d, mask=m_yp, other=0.0).to(tl.float32)
        dyy_m = u0 - 2.0 * uy_m1 + uy_m2
        dyy_0 = uy_p1 - 2.0 * u0 + uy_m1
        dyy_p = uy_p2 - 2.0 * uy_p1 + u0
        if scalar_grad:
            g_m = gs
            g_0 = gs
            g_p = gs
        else:
            g_m = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 2) * di + (z - 1), mask=m_ym, other=0.0).to(
                tl.float32
            )
            g_0 = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 1), mask=m_y0, other=0.0).to(
                tl.float32
            )
            g_p = tl.load(grad_out_ptr + go_base + (x - 1) * widi + y * di + (z - 1), mask=m_yp, other=0.0).to(
                tl.float32
            )
        acc += wyy * (
            tl.where(m_ym, g_m * dyy_m, 0.0) - 2.0 * tl.where(m_y0, g_0 * dyy_0, 0.0) + tl.where(m_yp, g_p * dyy_p, 0.0)
        )

        # --- Pure ZZ adjoint (requires x, y interior) ---
        mxy = mask & in_x & in_y
        m_zm = mxy & (z >= 2)
        m_z0 = mxy & in_z
        m_zp = mxy & (z <= d - 3)
        uz_m2 = tl.load(pred_ptr + base + idx - 2, mask=m_zm, other=0.0).to(tl.float32)
        uz_m1 = tl.load(pred_ptr + base + idx - 1, mask=mxy & (z >= 1), other=0.0).to(tl.float32)
        uz_p1 = tl.load(pred_ptr + base + idx + 1, mask=mxy & (z <= d - 2), other=0.0).to(tl.float32)
        uz_p2 = tl.load(pred_ptr + base + idx + 2, mask=m_zp, other=0.0).to(tl.float32)
        dzz_m = u0 - 2.0 * uz_m1 + uz_m2
        dzz_0 = uz_p1 - 2.0 * u0 + uz_m1
        dzz_p = uz_p2 - 2.0 * uz_p1 + u0
        if scalar_grad:
            g_m = gs
            g_0 = gs
            g_p = gs
        else:
            g_m = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 2), mask=m_zm, other=0.0).to(
                tl.float32
            )
            g_0 = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 1), mask=m_z0, other=0.0).to(
                tl.float32
            )
            g_p = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + z, mask=m_zp, other=0.0).to(
                tl.float32
            )
        acc += wzz * (
            tl.where(m_zm, g_m * dzz_m, 0.0) - 2.0 * tl.where(m_z0, g_0 * dzz_0, 0.0) + tl.where(m_zp, g_p * dzz_p, 0.0)
        )

        # --- Mixed XY adjoint (requires z interior) ---
        mz = mask & in_z
        m_mm = mz & (x >= 2) & (y >= 2)
        m_mp = mz & (x >= 2) & (y <= w - 3)
        m_pm = mz & (x <= h - 3) & (y >= 2)
        m_pp = mz & (x <= h - 3) & (y <= w - 3)
        uxm2_0 = tl.load(pred_ptr + base + idx - 2 * wd, mask=mz & (x >= 2), other=0.0).to(tl.float32)
        uxp2_0 = tl.load(pred_ptr + base + idx + 2 * wd, mask=mz & (x <= h - 3), other=0.0).to(tl.float32)
        u0_ym2 = tl.load(pred_ptr + base + idx - 2 * d, mask=mz & (y >= 2), other=0.0).to(tl.float32)
        u0_yp2 = tl.load(pred_ptr + base + idx + 2 * d, mask=mz & (y <= w - 3), other=0.0).to(tl.float32)
        dxy_mm = (
            u0 - u0_ym2 - uxm2_0 + tl.load(pred_ptr + base + idx - 2 * wd - 2 * d, mask=m_mm, other=0.0).to(tl.float32)
        )
        dxy_mp = (
            u0_yp2 - u0 - tl.load(pred_ptr + base + idx - 2 * wd + 2 * d, mask=m_mp, other=0.0).to(tl.float32) + uxm2_0
        )
        dxy_pm = (
            uxp2_0 - tl.load(pred_ptr + base + idx + 2 * wd - 2 * d, mask=m_pm, other=0.0).to(tl.float32) - u0 + u0_ym2
        )
        dxy_pp = (
            tl.load(pred_ptr + base + idx + 2 * wd + 2 * d, mask=m_pp, other=0.0).to(tl.float32) - uxp2_0 - u0_yp2 + u0
        )
        if scalar_grad:
            g_mm = gs
            g_mp = gs
            g_pm = gs
            g_pp = gs
        else:
            g_mm = tl.load(grad_out_ptr + go_base + (x - 2) * widi + (y - 2) * di + (z - 1), mask=m_mm, other=0.0).to(
                tl.float32
            )
            g_mp = tl.load(grad_out_ptr + go_base + (x - 2) * widi + y * di + (z - 1), mask=m_mp, other=0.0).to(
                tl.float32
            )
            g_pm = tl.load(grad_out_ptr + go_base + x * widi + (y - 2) * di + (z - 1), mask=m_pm, other=0.0).to(
                tl.float32
            )
            g_pp = tl.load(grad_out_ptr + go_base + x * widi + y * di + (z - 1), mask=m_pp, other=0.0).to(tl.float32)
        acc += wxy * (
            tl.where(m_mm, g_mm * dxy_mm, 0.0)
            - tl.where(m_mp, g_mp * dxy_mp, 0.0)
            - tl.where(m_pm, g_pm * dxy_pm, 0.0)
            + tl.where(m_pp, g_pp * dxy_pp, 0.0)
        )

        # --- Mixed XZ adjoint (requires y interior) ---
        my = mask & in_y
        m_mm = my & (x >= 2) & (z >= 2)
        m_mp = my & (x >= 2) & (z <= d - 3)
        m_pm = my & (x <= h - 3) & (z >= 2)
        m_pp = my & (x <= h - 3) & (z <= d - 3)
        uxm2_0 = tl.load(pred_ptr + base + idx - 2 * wd, mask=my & (x >= 2), other=0.0).to(tl.float32)
        uxp2_0 = tl.load(pred_ptr + base + idx + 2 * wd, mask=my & (x <= h - 3), other=0.0).to(tl.float32)
        u0_zm2 = tl.load(pred_ptr + base + idx - 2, mask=my & (z >= 2), other=0.0).to(tl.float32)
        u0_zp2 = tl.load(pred_ptr + base + idx + 2, mask=my & (z <= d - 3), other=0.0).to(tl.float32)
        dxz_mm = u0 - u0_zm2 - uxm2_0 + tl.load(pred_ptr + base + idx - 2 * wd - 2, mask=m_mm, other=0.0).to(tl.float32)
        dxz_mp = u0_zp2 - u0 - tl.load(pred_ptr + base + idx - 2 * wd + 2, mask=m_mp, other=0.0).to(tl.float32) + uxm2_0
        dxz_pm = uxp2_0 - tl.load(pred_ptr + base + idx + 2 * wd - 2, mask=m_pm, other=0.0).to(tl.float32) - u0 + u0_zm2
        dxz_pp = tl.load(pred_ptr + base + idx + 2 * wd + 2, mask=m_pp, other=0.0).to(tl.float32) - uxp2_0 - u0_zp2 + u0
        if scalar_grad:
            g_mm = gs
            g_mp = gs
            g_pm = gs
            g_pp = gs
        else:
            g_mm = tl.load(grad_out_ptr + go_base + (x - 2) * widi + (y - 1) * di + (z - 2), mask=m_mm, other=0.0).to(
                tl.float32
            )
            g_mp = tl.load(grad_out_ptr + go_base + (x - 2) * widi + (y - 1) * di + z, mask=m_mp, other=0.0).to(
                tl.float32
            )
            g_pm = tl.load(grad_out_ptr + go_base + x * widi + (y - 1) * di + (z - 2), mask=m_pm, other=0.0).to(
                tl.float32
            )
            g_pp = tl.load(grad_out_ptr + go_base + x * widi + (y - 1) * di + z, mask=m_pp, other=0.0).to(tl.float32)
        acc += wxz * (
            tl.where(m_mm, g_mm * dxz_mm, 0.0)
            - tl.where(m_mp, g_mp * dxz_mp, 0.0)
            - tl.where(m_pm, g_pm * dxz_pm, 0.0)
            + tl.where(m_pp, g_pp * dxz_pp, 0.0)
        )

        # --- Mixed YZ adjoint (requires x interior) ---
        mx = mask & in_x
        m_mm = mx & (y >= 2) & (z >= 2)
        m_mp = mx & (y >= 2) & (z <= d - 3)
        m_pm = mx & (y <= w - 3) & (z >= 2)
        m_pp = mx & (y <= w - 3) & (z <= d - 3)
        uym2_0 = tl.load(pred_ptr + base + idx - 2 * d, mask=mx & (y >= 2), other=0.0).to(tl.float32)
        uyp2_0 = tl.load(pred_ptr + base + idx + 2 * d, mask=mx & (y <= w - 3), other=0.0).to(tl.float32)
        u0_zm2 = tl.load(pred_ptr + base + idx - 2, mask=mx & (z >= 2), other=0.0).to(tl.float32)
        u0_zp2 = tl.load(pred_ptr + base + idx + 2, mask=mx & (z <= d - 3), other=0.0).to(tl.float32)
        dyz_mm = u0 - u0_zm2 - uym2_0 + tl.load(pred_ptr + base + idx - 2 * d - 2, mask=m_mm, other=0.0).to(tl.float32)
        dyz_mp = u0_zp2 - u0 - tl.load(pred_ptr + base + idx - 2 * d + 2, mask=m_mp, other=0.0).to(tl.float32) + uym2_0
        dyz_pm = uyp2_0 - tl.load(pred_ptr + base + idx + 2 * d - 2, mask=m_pm, other=0.0).to(tl.float32) - u0 + u0_zm2
        dyz_pp = tl.load(pred_ptr + base + idx + 2 * d + 2, mask=m_pp, other=0.0).to(tl.float32) - uyp2_0 - u0_zp2 + u0
        if scalar_grad:
            g_mm = gs
            g_mp = gs
            g_pm = gs
            g_pp = gs
        else:
            g_mm = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 2) * di + (z - 2), mask=m_mm, other=0.0).to(
                tl.float32
            )
            g_mp = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 2) * di + z, mask=m_mp, other=0.0).to(
                tl.float32
            )
            g_pm = tl.load(grad_out_ptr + go_base + (x - 1) * widi + y * di + (z - 2), mask=m_pm, other=0.0).to(
                tl.float32
            )
            g_pp = tl.load(grad_out_ptr + go_base + (x - 1) * widi + y * di + z, mask=m_pp, other=0.0).to(tl.float32)
        acc += wyz * (
            tl.where(m_mm, g_mm * dyz_mm, 0.0)
            - tl.where(m_mp, g_mp * dyz_mp, 0.0)
            - tl.where(m_pm, g_pm * dyz_pm, 0.0)
            + tl.where(m_pp, g_pp * dyz_pp, 0.0)
        )

        tl.store(grad_in_ptr + base + idx, acc, mask=mask)


def _bending_weights(h: int, w: int, d: int, normalize: bool) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute squared pure and mixed normalization weights for 3D ``BendingEnergyLoss``.

    Args:
        h: Spatial height ``H``.
        w: Spatial width ``W``.
        d: Spatial depth ``D``.
        normalize: If ``True``, compute squared scale factors ``(dims[i]^2 / dims[c])^2``
            for pure partials and ``(dims[i] * dims[j] / dims[c])^2`` for mixed partials;
            otherwise return all ones.

    Returns:
        Tuple ``(pure, mixed)`` of two 9-element tuples ordered by channel ``c=0..2``.
    """
    if not normalize:
        ones = (1.0,) * 9
        return ones, ones
    dims = (float(h), float(w), float(d))
    pure = tuple((dims[axis] * dims[axis] / dims[c]) ** 2 for c in range(3) for axis in range(3))
    mixed = tuple((dims[i] * dims[j] / dims[c]) ** 2 for c in range(3) for i, j in ((0, 1), (0, 2), (1, 2)))
    return pure, mixed


class _TritonBendingEnergy3DFunction(torch.autograd.Function):
    """Autograd wrapper around the fused 3D Triton ``BendingEnergyLoss`` kernels."""

    @staticmethod
    def forward(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
        """Compute 3D bending energy on ``pred.device`` in a single Triton pass.

        Args:
            pred: 5D CUDA displacement field of shape ``(B, 3, H, W, D)`` with ``H, W, D > 2``.
            normalize: Whether to apply spatial-size normalization (promotes output to FP32).
            reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

        Returns:
            Scalar tensor when ``reduction`` is ``"mean"`` or ``"sum"``, or an unreduced
            tensor of shape ``(B, 3, H - 2, W - 2, D - 2)`` when ``reduction == "none"``.
        """
        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        pure, mixed = _bending_weights(h, w, d, normalize)
        # Forward mixed uses 2 / 16 = 0.125 * s^2.
        mf = tuple(0.125 * x for x in mixed)
        reduce_flag = reduction in ("mean", "sum")
        out_dtype = torch.float32 if normalize else pred_c.dtype

        block_size = 256
        grid = ((ni + block_size - 1) // block_size, batch_size * 3)
        with torch.cuda.device(pred_c.device):
            if reduce_flag:
                partials = pred_c.new_empty((batch_size * 3 * grid[0],), dtype=torch.float32)
                out_buf = pred_c.new_empty((), dtype=torch.float32)
                _bending3d_fwd_kernel[grid](
                    pred_c,
                    partials,
                    h=h,
                    w=w,
                    d=d,
                    hi=hi,
                    wi=wi,
                    di=di,
                    ni=ni,
                    n=n,
                    wxx0=pure[0],
                    wyy0=pure[1],
                    wzz0=pure[2],
                    wxx1=pure[3],
                    wyy1=pure[4],
                    wzz1=pure[5],
                    wxx2=pure[6],
                    wyy2=pure[7],
                    wzz2=pure[8],
                    wxy0=mf[0],
                    wxz0=mf[1],
                    wyz0=mf[2],
                    wxy1=mf[3],
                    wxz1=mf[4],
                    wyz1=mf[5],
                    wxy2=mf[6],
                    wxz2=mf[7],
                    wyz2=mf[8],
                    reduce_sum=True,
                    block_size=block_size,
                    num_warps=4,
                )
                _sum_partials_kernel[(1,)](partials, out_buf, partials.numel(), block=1024, num_warps=4)
                out = out_buf
            else:
                out = pred_c.new_empty((batch_size, 3, hi, wi, di), dtype=out_dtype)
                _bending3d_fwd_kernel[grid](
                    pred_c,
                    out,
                    h=h,
                    w=w,
                    d=d,
                    hi=hi,
                    wi=wi,
                    di=di,
                    ni=ni,
                    n=n,
                    wxx0=pure[0],
                    wyy0=pure[1],
                    wzz0=pure[2],
                    wxx1=pure[3],
                    wyy1=pure[4],
                    wzz1=pure[5],
                    wxx2=pure[6],
                    wyy2=pure[7],
                    wzz2=pure[8],
                    wxy0=mf[0],
                    wxz0=mf[1],
                    wyz0=mf[2],
                    wxy1=mf[3],
                    wxz1=mf[4],
                    wyz1=mf[5],
                    wxy2=mf[6],
                    wxz2=mf[7],
                    wyz2=mf[8],
                    reduce_sum=False,
                    block_size=block_size,
                    num_warps=4,
                )
        return _preserve_meta(out, pred_c)

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        """Save input tensor and configuration for backward and ``torch.func`` transforms.

        Args:
            ctx: Autograd context object.
            inputs: Tuple ``(pred, normalize, reduction)`` passed to :meth:`forward`.
            output: Loss tensor returned by :meth:`forward`.
        """
        pred, normalize, reduction = inputs
        ctx.save_for_backward(pred)
        ctx.normalize = normalize
        ctx.reduction = reduction
        ctx.factor_dtype = torch.get_default_dtype()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        """Compute gradient with respect to ``pred``.

        Uses the fused Triton adjoint kernel for ordinary first-order backward and falls
        back to a differentiable PyTorch reference VJP when ``create_graph=True``.

        Args:
            ctx: Autograd context populated by :meth:`setup_context`.
            grad_out: Upstream gradient tensor (scalar for ``mean``/``sum``, or
                ``(B, 3, H - 2, W - 2, D - 2)`` for ``none``).

        Returns:
            Tuple ``(grad_pred, None, None)``.
        """
        (pred,) = ctx.saved_tensors
        if torch.is_grad_enabled():
            with torch.enable_grad():
                py_out = _pytorch_bending_3d_ref(pred, ctx.normalize, ctx.reduction, ctx.factor_dtype)
                (grad_in,) = torch.autograd.grad(
                    py_out.to(grad_out.dtype), pred, grad_outputs=grad_out, create_graph=True
                )
            return grad_in, None, None

        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        pure, mixed = _bending_weights(h, w, d, ctx.normalize)
        pb = tuple(2.0 * x for x in pure)
        mb = tuple(0.25 * x for x in mixed)
        scalar_grad = ctx.reduction in ("mean", "sum")
        scale_factor = (1.0 / float(batch_size * 3 * ni)) if ctx.reduction == "mean" else 1.0
        go_c = grad_out.contiguous().view(1) if scalar_grad else grad_out.contiguous()

        grad_in = torch.empty_like(pred_c)
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size * 3)
        with torch.cuda.device(pred_c.device):
            _bending3d_bwd_kernel[grid](
                pred_c,
                go_c,
                grad_in,
                h=h,
                w=w,
                d=d,
                hi=hi,
                wi=wi,
                di=di,
                ni=ni,
                n=n,
                wxx0=pb[0],
                wyy0=pb[1],
                wzz0=pb[2],
                wxx1=pb[3],
                wyy1=pb[4],
                wzz1=pb[5],
                wxx2=pb[6],
                wyy2=pb[7],
                wzz2=pb[8],
                wxy0=mb[0],
                wxz0=mb[1],
                wyz0=mb[2],
                wxy1=mb[3],
                wxz1=mb[4],
                wyz1=mb[5],
                wxy2=mb[6],
                wxz2=mb[7],
                wyz2=mb[8],
                scalar_grad=scalar_grad,
                scale_factor=scale_factor,
                block_size=block_size,
                num_warps=4,
            )
        return grad_in, None, None


def can_use_triton_bending_3d(pred: torch.Tensor, reduction: str, normalize: bool = False) -> bool:
    """Return whether ``pred`` is eligible for the fused 3D Triton ``BendingEnergyLoss`` path.

    In addition to the shared preconditions in :func:`can_use_triton_diffusion_3d`,
    routes normalized inputs to the PyTorch fallback when ``torch.get_default_dtype()``
    is not ``torch.float32`` so dtype promotion (e.g., to FP64) matches the fallback.

    Args:
        pred: Input displacement field tensor expected to have shape ``(B, 3, H, W, D)``.
        reduction: Reduction mode string (``"mean"``, ``"sum"``, or ``"none"``).
        normalize: Whether spatial-size normalization is enabled.

    Returns:
        ``True`` if all runtime, shape, dtype, device, autocast, default-dtype, and
        determinism preconditions hold.
    """
    if normalize and torch.get_default_dtype() != torch.float32:
        return False
    return can_use_triton_diffusion_3d(pred, reduction)


def triton_bending_energy_3d(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
    """Compute 3D :class:`monai.losses.BendingEnergyLoss` via the fused Triton backend.

    Args:
        pred: 5D CUDA displacement field of shape ``(B, 3, H, W, D)`` with ``H, W, D > 2``.
        normalize: Whether to divide out spatial sizes for scale invariance.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        Scalar loss tensor for ``"mean"``/``"sum"``, or shape ``(B, 3, H - 2, W - 2, D - 2)``
        for ``"none"``, preserving ``MetaTensor`` metadata when present.
    """
    out_dtype = torch.float32 if normalize else pred.dtype
    return _finish_reduction(_TritonBendingEnergy3DFunction.apply, pred, normalize, reduction, out_dtype)
