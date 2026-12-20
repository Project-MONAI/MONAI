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

"""Optional Triton backend for 3D trilinear :class:`monai.networks.blocks.Warp`.

Eliminates the cached ``ref_grid`` buffer and intermediate normalized/permuted/flipped
coordinate grids required by PyTorch's ``F.grid_sample`` path, computing voxel coordinates
directly in registers and skipping ``atomicAdd`` image-gradient accumulation whenever
``image.requires_grad`` is ``False``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
from torch.nn import functional as F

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
# Border clamps use float32(dim - 1), which is exact only up to 2**24.
_MAX_AXIS_VOXELS = 2**24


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


def _pytorch_warp_3d_ref(image: torch.Tensor, ddf: torch.Tensor, border_pad: bool) -> torch.Tensor:
    """Differentiable PyTorch reference 3D trilinear warp used for higher-order backward.

    Args:
        image: Moving 5D volume with shape ``(B, C, H, W, D)``.
        ddf: Dense displacement field in voxel coordinates with shape ``(B, 3, H, W, D)``.
        border_pad: If ``True``, use ``"border"`` padding; otherwise use ``"zeros"`` padding.

    Returns:
        Warped 5D volume with shape ``(B, C, H, W, D)``.
    """
    _, _, h, w, d = image.shape
    gx = torch.arange(h, device=ddf.device, dtype=ddf.dtype).view(1, h, 1, 1) + ddf[:, 0]
    gy = torch.arange(w, device=ddf.device, dtype=ddf.dtype).view(1, 1, w, 1) + ddf[:, 1]
    gz = torch.arange(d, device=ddf.device, dtype=ddf.dtype).view(1, 1, 1, d) + ddf[:, 2]
    # F.grid_sample expects normalized coordinates in [-1, 1] ordered (D, W, H).
    grid = torch.stack(
        [gz * (2.0 / float(d - 1)) - 1.0, gy * (2.0 / float(w - 1)) - 1.0, gx * (2.0 / float(h - 1)) - 1.0], dim=-1
    )
    padding_mode = "border" if border_pad else "zeros"
    return F.grid_sample(image, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True)


if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _triton_warp3d_fwd_kernel(
        img_ptr,
        ddf_ptr,
        out_ptr,
        channels: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        n: tl.constexpr,
        border_pad: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """Fused 3D trilinear warp forward kernel in voxel coordinates.

        Args:
            img_ptr: Pointer to contiguous input image of shape ``(B, C, H, W, D)``.
            ddf_ptr: Pointer to contiguous displacement field in voxel units of shape ``(B, 3, H, W, D)``.
            out_ptr: Pointer to contiguous output tensor of shape ``(B, C, H, W, D)``.
            channels: Number of image channels ``C``.
            h: Spatial height ``H`` (> 1).
            w: Spatial width ``W`` (> 1).
            d: Spatial depth ``D`` (> 1).
            n: Voxels per spatial volume ``H * W * D``.
            border_pad: If ``True``, clamp coordinates to ``[0, dim - 1]``; otherwise zero-pad.
            block_size: Number of spatial voxels processed per program instance.
        """
        pid_n = tl.program_id(0)
        b = tl.program_id(1)

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n

        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d

        b64 = b.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ddf_base = b64 * (3 * n64)
        ux = tl.load(ddf_ptr + ddf_base + 0 * n64 + idx, mask=mask, other=0.0).to(tl.float32)
        uy = tl.load(ddf_ptr + ddf_base + 1 * n64 + idx, mask=mask, other=0.0).to(tl.float32)
        uz = tl.load(ddf_ptr + ddf_base + 2 * n64 + idx, mask=mask, other=0.0).to(tl.float32)

        ix = x.to(tl.float32) + ux
        iy = y.to(tl.float32) + uy
        iz = z.to(tl.float32) + uz

        if border_pad:
            ix = tl.minimum(tl.maximum(ix, 0.0), float(h - 1))
            iy = tl.minimum(tl.maximum(iy, 0.0), float(w - 1))
            iz = tl.minimum(tl.maximum(iz, 0.0), float(d - 1))
        else:
            # Like PyTorch's safe_downgrade_to_int_range: nonfinite or int-overflowing
            # coordinates become an out-of-range sentinel so every corner is masked out.
            ix = tl.where(tl.abs(ix) < 1.0e9, ix, -100.0)
            iy = tl.where(tl.abs(iy) < 1.0e9, iy, -100.0)
            iz = tl.where(tl.abs(iz) < 1.0e9, iz, -100.0)

        x0 = tl.floor(ix).to(tl.int32)
        y0 = tl.floor(iy).to(tl.int32)
        z0 = tl.floor(iz).to(tl.int32)
        fx = ix - x0.to(tl.float32)
        fy = iy - y0.to(tl.float32)
        fz = iz - z0.to(tl.float32)
        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz

        if border_pad:
            x1 = tl.minimum(x0 + 1, h - 1)
            y1 = tl.minimum(y0 + 1, w - 1)
            z1 = tl.minimum(z0 + 1, d - 1)
            m000 = mask
            m001 = mask
            m010 = mask
            m011 = mask
            m100 = mask
            m101 = mask
            m110 = mask
            m111 = mask
        else:
            x1 = x0 + 1
            y1 = y0 + 1
            z1 = z0 + 1
            vx0 = (x0 >= 0) & (x0 < h)
            vx1 = (x1 >= 0) & (x1 < h)
            vy0 = (y0 >= 0) & (y0 < w)
            vy1 = (y1 >= 0) & (y1 < w)
            vz0 = (z0 >= 0) & (z0 < d)
            vz1 = (z1 >= 0) & (z1 < d)
            m000 = mask & vx0 & vy0 & vz0
            m001 = mask & vx0 & vy0 & vz1
            m010 = mask & vx0 & vy1 & vz0
            m011 = mask & vx0 & vy1 & vz1
            m100 = mask & vx1 & vy0 & vz0
            m101 = mask & vx1 & vy0 & vz1
            m110 = mask & vx1 & vy1 & vz0
            m111 = mask & vx1 & vy1 & vz1

        o000 = x0 * wd + y0 * d + z0
        o001 = x0 * wd + y0 * d + z1
        o010 = x0 * wd + y1 * d + z0
        o011 = x0 * wd + y1 * d + z1
        o100 = x1 * wd + y0 * d + z0
        o101 = x1 * wd + y0 * d + z1
        o110 = x1 * wd + y1 * d + z0
        o111 = x1 * wd + y1 * d + z1

        w000 = omx * omy * omz
        w001 = omx * omy * fz
        w010 = omx * fy * omz
        w011 = omx * fy * fz
        w100 = fx * omy * omz
        w101 = fx * omy * fz
        w110 = fx * fy * omz
        w111 = fx * fy * fz

        img_b_base = b64 * (channels * n64)
        for c in range(channels):
            c_base = img_b_base + c * n64
            v000 = tl.load(img_ptr + c_base + o000, mask=m000, other=0.0).to(tl.float32)
            v001 = tl.load(img_ptr + c_base + o001, mask=m001, other=0.0).to(tl.float32)
            v010 = tl.load(img_ptr + c_base + o010, mask=m010, other=0.0).to(tl.float32)
            v011 = tl.load(img_ptr + c_base + o011, mask=m011, other=0.0).to(tl.float32)
            v100 = tl.load(img_ptr + c_base + o100, mask=m100, other=0.0).to(tl.float32)
            v101 = tl.load(img_ptr + c_base + o101, mask=m101, other=0.0).to(tl.float32)
            v110 = tl.load(img_ptr + c_base + o110, mask=m110, other=0.0).to(tl.float32)
            v111 = tl.load(img_ptr + c_base + o111, mask=m111, other=0.0).to(tl.float32)
            val = (
                w000 * v000
                + w001 * v001
                + w010 * v010
                + w011 * v011
                + w100 * v100
                + w101 * v101
                + w110 * v110
                + w111 * v111
            )
            tl.store(out_ptr + c_base + idx, val, mask=mask)

    @triton.jit  # type: ignore[untyped-decorator]
    def _triton_warp3d_bwd_kernel(
        grad_out_ptr,
        img_ptr,
        ddf_ptr,
        grad_img_ptr,
        grad_ddf_ptr,
        channels: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        n: tl.constexpr,
        border_pad: tl.constexpr,
        need_img_grad: tl.constexpr,
        need_ddf_grad: tl.constexpr,
        block_size: tl.constexpr,
    ):
        """Fused 3D trilinear warp backward kernel for image and DDF gradients.

        Args:
            grad_out_ptr: Pointer to contiguous upstream gradient of shape ``(B, C, H, W, D)``.
            img_ptr: Pointer to contiguous input image of shape ``(B, C, H, W, D)``.
            ddf_ptr: Pointer to contiguous displacement field in voxel units of shape ``(B, 3, H, W, D)``.
            grad_img_ptr: Pointer to zero-initialized FP32 image-gradient buffer of shape ``(B, C, H, W, D)``
                (written only when ``need_img_grad`` is ``True``).
            grad_ddf_ptr: Pointer to DDF-gradient buffer of shape ``(B, 3, H, W, D)``
                (written only when ``need_ddf_grad`` is ``True``).
            channels: Number of image channels ``C``.
            h: Spatial height ``H`` (> 1).
            w: Spatial width ``W`` (> 1).
            d: Spatial depth ``D`` (> 1).
            n: Voxels per spatial volume ``H * W * D``.
            border_pad: If ``True``, clamp coordinates to ``[0, dim - 1]`` and zero DDF gradients
                on/beyond borders (matching PyTorch's ``clip_coordinates_set_grad``); otherwise zero-pad.
            need_img_grad: Whether to accumulate image gradients via ``tl.atomic_add``.
            need_ddf_grad: Whether to compute and store displacement-field gradients.
            block_size: Number of spatial voxels processed per program instance.
        """
        pid_n = tl.program_id(0)
        b = tl.program_id(1)

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n

        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d

        b64 = b.to(tl.int64)
        n64 = tl.full((), n, tl.int64)
        ddf_base = b64 * (3 * n64)
        ux = tl.load(ddf_ptr + ddf_base + 0 * n64 + idx, mask=mask, other=0.0).to(tl.float32)
        uy = tl.load(ddf_ptr + ddf_base + 1 * n64 + idx, mask=mask, other=0.0).to(tl.float32)
        uz = tl.load(ddf_ptr + ddf_base + 2 * n64 + idx, mask=mask, other=0.0).to(tl.float32)

        ix_raw = x.to(tl.float32) + ux
        iy_raw = y.to(tl.float32) + uy
        iz_raw = z.to(tl.float32) + uz

        if border_pad:
            ix = tl.minimum(tl.maximum(ix_raw, 0.0), float(h - 1))
            iy = tl.minimum(tl.maximum(iy_raw, 0.0), float(w - 1))
            iz = tl.minimum(tl.maximum(iz_raw, 0.0), float(d - 1))
            # Match PyTorch clip_coordinates_set_grad: strict interior excludes both border faces.
            in_x = (ix_raw > 0.0) & (ix_raw < float(h - 1))
            in_y = (iy_raw > 0.0) & (iy_raw < float(w - 1))
            in_z = (iz_raw > 0.0) & (iz_raw < float(d - 1))
        else:
            # Same sentinel as the forward kernel for nonfinite / int-overflowing coordinates.
            ix = tl.where(tl.abs(ix_raw) < 1.0e9, ix_raw, -100.0)
            iy = tl.where(tl.abs(iy_raw) < 1.0e9, iy_raw, -100.0)
            iz = tl.where(tl.abs(iz_raw) < 1.0e9, iz_raw, -100.0)
            in_x = mask
            in_y = mask
            in_z = mask

        x0 = tl.floor(ix).to(tl.int32)
        y0 = tl.floor(iy).to(tl.int32)
        z0 = tl.floor(iz).to(tl.int32)
        fx = ix - x0.to(tl.float32)
        fy = iy - y0.to(tl.float32)
        fz = iz - z0.to(tl.float32)
        omx = 1.0 - fx
        omy = 1.0 - fy
        omz = 1.0 - fz

        if border_pad:
            x1 = tl.minimum(x0 + 1, h - 1)
            y1 = tl.minimum(y0 + 1, w - 1)
            z1 = tl.minimum(z0 + 1, d - 1)
            m000 = mask
            m001 = mask
            m010 = mask
            m011 = mask
            m100 = mask
            m101 = mask
            m110 = mask
            m111 = mask
        else:
            x1 = x0 + 1
            y1 = y0 + 1
            z1 = z0 + 1
            vx0 = (x0 >= 0) & (x0 < h)
            vx1 = (x1 >= 0) & (x1 < h)
            vy0 = (y0 >= 0) & (y0 < w)
            vy1 = (y1 >= 0) & (y1 < w)
            vz0 = (z0 >= 0) & (z0 < d)
            vz1 = (z1 >= 0) & (z1 < d)
            m000 = mask & vx0 & vy0 & vz0
            m001 = mask & vx0 & vy0 & vz1
            m010 = mask & vx0 & vy1 & vz0
            m011 = mask & vx0 & vy1 & vz1
            m100 = mask & vx1 & vy0 & vz0
            m101 = mask & vx1 & vy0 & vz1
            m110 = mask & vx1 & vy1 & vz0
            m111 = mask & vx1 & vy1 & vz1

        o000 = x0 * wd + y0 * d + z0
        o001 = x0 * wd + y0 * d + z1
        o010 = x0 * wd + y1 * d + z0
        o011 = x0 * wd + y1 * d + z1
        o100 = x1 * wd + y0 * d + z0
        o101 = x1 * wd + y0 * d + z1
        o110 = x1 * wd + y1 * d + z0
        o111 = x1 * wd + y1 * d + z1

        w000 = omx * omy * omz
        w001 = omx * omy * fz
        w010 = omx * fy * omz
        w011 = omx * fy * fz
        w100 = fx * omy * omz
        w101 = fx * omy * fz
        w110 = fx * fy * omz
        w111 = fx * fy * fz

        gx = tl.zeros((block_size,), dtype=tl.float32)
        gy = tl.zeros((block_size,), dtype=tl.float32)
        gz = tl.zeros((block_size,), dtype=tl.float32)

        img_b_base = b64 * (channels * n64)
        for c in range(channels):
            c_base = img_b_base + c * n64
            go = tl.load(grad_out_ptr + c_base + idx, mask=mask, other=0.0).to(tl.float32)

            if need_img_grad:
                tl.atomic_add(grad_img_ptr + c_base + o000, go * w000, mask=m000)
                tl.atomic_add(grad_img_ptr + c_base + o001, go * w001, mask=m001)
                tl.atomic_add(grad_img_ptr + c_base + o010, go * w010, mask=m010)
                tl.atomic_add(grad_img_ptr + c_base + o011, go * w011, mask=m011)
                tl.atomic_add(grad_img_ptr + c_base + o100, go * w100, mask=m100)
                tl.atomic_add(grad_img_ptr + c_base + o101, go * w101, mask=m101)
                tl.atomic_add(grad_img_ptr + c_base + o110, go * w110, mask=m110)
                tl.atomic_add(grad_img_ptr + c_base + o111, go * w111, mask=m111)

            if need_ddf_grad:
                v000 = tl.load(img_ptr + c_base + o000, mask=m000, other=0.0).to(tl.float32)
                v001 = tl.load(img_ptr + c_base + o001, mask=m001, other=0.0).to(tl.float32)
                v010 = tl.load(img_ptr + c_base + o010, mask=m010, other=0.0).to(tl.float32)
                v011 = tl.load(img_ptr + c_base + o011, mask=m011, other=0.0).to(tl.float32)
                v100 = tl.load(img_ptr + c_base + o100, mask=m100, other=0.0).to(tl.float32)
                v101 = tl.load(img_ptr + c_base + o101, mask=m101, other=0.0).to(tl.float32)
                v110 = tl.load(img_ptr + c_base + o110, mask=m110, other=0.0).to(tl.float32)
                v111 = tl.load(img_ptr + c_base + o111, mask=m111, other=0.0).to(tl.float32)
                gx += go * (
                    omy * omz * (v100 - v000)
                    + omy * fz * (v101 - v001)
                    + fy * omz * (v110 - v010)
                    + fy * fz * (v111 - v011)
                )
                gy += go * (
                    omx * omz * (v010 - v000)
                    + omx * fz * (v011 - v001)
                    + fx * omz * (v110 - v100)
                    + fx * fz * (v111 - v101)
                )
                gz += go * (
                    omx * omy * (v001 - v000)
                    + omx * fy * (v011 - v010)
                    + fx * omy * (v101 - v100)
                    + fx * fy * (v111 - v110)
                )

        if need_ddf_grad:
            gx = tl.where(in_x, gx, 0.0)
            gy = tl.where(in_y, gy, 0.0)
            gz = tl.where(in_z, gz, 0.0)
            tl.store(grad_ddf_ptr + ddf_base + 0 * n64 + idx, gx, mask=mask)
            tl.store(grad_ddf_ptr + ddf_base + 1 * n64 + idx, gy, mask=mask)
            tl.store(grad_ddf_ptr + ddf_base + 2 * n64 + idx, gz, mask=mask)


class _TritonWarp3DFunction(torch.autograd.Function):
    """Autograd wrapper around the fused 3D trilinear Triton warp kernels.

    Sampling coordinates are formed exactly as ``voxel + ddf`` in float32. At an exact
    integer coordinate (e.g. a zero DDF) the trilinear weight has a kink, and the DDF
    gradient uses the one-sided derivative from the cell ``[k, k + 1]``. Native
    ``grid_sample`` and the ``create_graph`` reference round-trip through normalized
    coordinates and may land just below ``k``, taking the derivative from ``[k - 1, k]``
    instead. Both are valid subgradients. Forward values agree to within float rounding: the
    native round-trip can move a coordinate by about 1 ulp (e.g. 0.99999994 instead of 1.0).
    """

    @staticmethod
    def forward(image: torch.Tensor, ddf: torch.Tensor, padding_mode: str) -> torch.Tensor:
        """Execute the 3D trilinear warp forward pass on ``image.device``.

        Args:
            image: Moving 5D CUDA tensor of shape ``(B, C, H, W, D)``.
            ddf: Dense displacement field in voxel units of shape ``(B, 3, H, W, D)``.
            padding_mode: Boundary padding mode, either ``"zeros"`` or ``"border"``.

        Returns:
            Warped 5D tensor with the same shape, dtype, and device as ``image``.
        """
        img_c = image.contiguous()
        ddf_c = ddf.contiguous()
        batch_size, channels, h, w, d = img_c.shape
        n = h * w * d
        out = torch.empty_like(img_c)
        border_pad = padding_mode == "border"
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size)
        with torch.cuda.device(img_c.device):
            _triton_warp3d_fwd_kernel[grid](
                img_c,
                ddf_c,
                out,
                channels=channels,
                h=h,
                w=w,
                d=d,
                n=n,
                border_pad=border_pad,
                block_size=block_size,
                num_warps=4,
            )
        return out

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        """Save inputs and padding mode for backward and ``torch.func`` transforms.

        Args:
            ctx: Autograd context object.
            inputs: Tuple ``(image, ddf, padding_mode)`` passed to :meth:`forward`.
            output: Warped output tensor returned by :meth:`forward`.
        """
        image, ddf, padding_mode = inputs
        ctx.save_for_backward(image, ddf)
        ctx.border_pad = padding_mode == "border"

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        """Compute gradients with respect to ``image`` and ``ddf``.

        Uses the fused Triton backward kernel for ordinary first-order backward and falls
        back to a differentiable PyTorch reference VJP when ``create_graph=True``, or when the
        image needs a gradient while deterministic algorithms are enabled at backward time
        (the Triton image gradient uses atomics; the reference applies PyTorch's own
        nondeterminism policy: an error, or a warning with ``warn_only=True``).

        Args:
            ctx: Autograd context populated by :meth:`setup_context`.
            grad_out: Upstream gradient tensor of shape ``(B, C, H, W, D)``.

        Returns:
            Tuple ``(grad_image, grad_ddf, None)`` where unneeded gradients are ``None``.
        """
        image, ddf = ctx.saved_tensors
        need_img, need_ddf = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_img or need_ddf):
            return None, None, None
        create_graph = torch.is_grad_enabled()
        # Deterministic mode may have been enabled after forward: the fused image gradient
        # accumulates with atomics, so defer to native grid_sample's backward and its policy.
        deterministic_img = need_img and torch.are_deterministic_algorithms_enabled()
        if create_graph or deterministic_img:
            with torch.enable_grad():
                # Differentiate through distinct aliases: DVF2DDF passes the same tensor as both
                # ``image`` and ``ddf``, and grad w.r.t. that one tensor would return the total
                # derivative in both slots, which the outer graph would then count twice.
                image_a = image.view_as(image)
                ddf_a = ddf.view_as(ddf)
                py_out = _pytorch_warp_3d_ref(image_a, ddf_a, ctx.border_pad)
                req_inputs = [t for t, need in ((image_a, need_img), (ddf_a, need_ddf)) if need]
                grads = torch.autograd.grad(py_out, req_inputs, grad_outputs=grad_out, create_graph=create_graph)
            it = iter(grads)
            return (next(it) if need_img else None), (next(it) if need_ddf else None), None

        img_c = image.contiguous()
        ddf_c = ddf.contiguous()
        go_c = grad_out.contiguous()
        batch_size, channels, h, w, d = img_c.shape
        n = h * w * d
        grad_img_fp32 = (
            torch.zeros((batch_size, channels, h, w, d), device=img_c.device, dtype=torch.float32)
            if need_img
            else img_c
        )
        grad_ddf = torch.empty_like(ddf_c) if need_ddf else ddf_c
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size)
        with torch.cuda.device(img_c.device):
            _triton_warp3d_bwd_kernel[grid](
                go_c,
                img_c,
                ddf_c,
                grad_img_fp32,
                grad_ddf,
                channels=channels,
                h=h,
                w=w,
                d=d,
                n=n,
                border_pad=ctx.border_pad,
                need_img_grad=need_img,
                need_ddf_grad=need_ddf,
                block_size=block_size,
                num_warps=4,
            )
        grad_img = grad_img_fp32.to(img_c.dtype) if need_img else None
        return grad_img, (grad_ddf if need_ddf else None), None


def can_use_triton_warp_3d(image: torch.Tensor, ddf: torch.Tensor, mode: str, padding_mode: str, jitter: bool) -> bool:
    """Return whether ``(image, ddf)`` is eligible for the fused 3D Triton warp path.

    Args:
        image: Input image tensor expected to have shape ``(B, C, H, W, D)``.
        ddf: Displacement field tensor in voxel coordinates of shape ``(B, 3, H, W, D)``.
        mode: Native PyTorch interpolation mode string (only ``"bilinear"`` is supported).
        padding_mode: Native PyTorch padding mode string (``"zeros"`` or ``"border"``).
        jitter: Whether random sub-voxel jitter is enabled (not supported on Triton path).

    Returns:
        ``True`` if all runtime, shape, dtype, device, and option preconditions hold.
    """
    return (
        HAS_TRITON
        and not jitter
        and image.ndim == 5
        and 0 < image.shape[0] <= _MAX_GRID_Y
        and image.shape[1] > 0
        and image.is_cuda
        and ddf.is_cuda
        and image.device == ddf.device
        and mode == "bilinear"
        and padding_mode in ("zeros", "border")
        and image.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and ddf.dtype == image.dtype
        and image.shape[2] > 1
        and image.shape[3] > 1
        and image.shape[4] > 1
        and image.shape[2] * image.shape[3] * image.shape[4] <= _MAX_VOLUME_VOXELS
        and max(image.shape[2:]) <= _MAX_AXIS_VOXELS
        # The image-gradient path accumulates with float atomics; leave deterministic mode
        # to native grid_sample, which applies PyTorch's own nondeterminism policy.
        and not (image.requires_grad and torch.are_deterministic_algorithms_enabled())
        and not _is_batched_functorch_tensor(image)
        and not _is_batched_functorch_tensor(ddf)
        # Probe the driver last so CPU inputs never initialize CUDA through Triton.
        and _is_triton_runtime_ready()
    )


def triton_warp_3d(image: torch.Tensor, ddf: torch.Tensor, padding_mode: str) -> torch.Tensor:
    """Apply the fused 3D trilinear Triton warp to ``image`` using voxel-unit ``ddf``.

    Args:
        image: Moving 5D CUDA volume with shape ``(B, C, H, W, D)``.
        ddf: Dense displacement field in voxel units with shape ``(B, 3, H, W, D)``.
        padding_mode: Boundary padding mode, either ``"zeros"`` or ``"border"``.

    Returns:
        Warped 5D volume with the same shape, dtype, device, and ``MetaTensor`` type as ``image``.
    """
    if image is ddf:
        # DVF2DDF passes one tensor as both inputs; torch.compile keeps only one slot's gradient
        # for a Function input given twice, so hand the image slot a distinct view.
        image = image.view_as(image)
    return cast(torch.Tensor, _TritonWarp3DFunction.apply(image, ddf, padding_mode))
