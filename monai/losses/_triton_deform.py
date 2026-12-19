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

if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _diffusion3d_fwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        out_ptr,  # [1] fp32 (REDUCE) or [B, 3, H-2, W-2, D-2] (NONE)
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
        base = bc * n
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
            tl.atomic_add(out_ptr, blk_sum)
        else:
            tl.store(out_ptr + bc * ni + i_idx, e, mask=mask)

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
        base = bc * n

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
            go_base = bc * ni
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
            go_base = bc * ni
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
            go_base = bc * ni
            g_zm = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + (z - 2), mask=m_zm, other=0.0).to(
                tl.float32
            )
            g_zp = tl.load(grad_out_ptr + go_base + (x - 1) * widi + (y - 1) * di + z, mask=m_zp, other=0.0).to(
                tl.float32
            )
        acc += wz * (tl.where(m_zm, g_zm * (u - u_zm2), 0.0) + tl.where(m_zp, g_zp * (u - u_zp2), 0.0))

        tl.store(grad_in_ptr + base + idx, acc, mask=mask)


def _norm_weights(h: int, w: int, d: int, normalize: bool) -> tuple[float, ...]:
    if not normalize:
        return (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    dims = (float(h), float(w), float(d))
    # For channel c and spatial deriv dim d: factor = dims[d] / dims[c], squared = (dims[d] / dims[c])^2
    return tuple((dims[d] / dims[c]) ** 2 for c in range(3) for d in range(3))


class _TritonDiffusionLoss3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        w2 = _norm_weights(h, w, d, normalize)
        # Forward uses 0.25 * w^2 because central diff divides by 2
        fw = tuple(0.25 * x for x in w2)
        reduce_flag = reduction in ("mean", "sum")

        block_size = 256
        grid = ((ni + block_size - 1) // block_size, batch_size * 3)
        if reduce_flag:
            out_buf = pred_c.new_zeros((1,), dtype=torch.float32)
            _diffusion3d_fwd_kernel[grid](
                pred_c,
                out_buf,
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
            out = (out_buf.squeeze(0) / float(batch_size * 3 * ni)) if reduction == "mean" else out_buf.squeeze(0)
            out = out.to(pred_c.dtype)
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

        ctx.save_for_backward(pred_c)
        ctx.normalize = normalize
        ctx.reduction = reduction
        ctx.w2 = w2
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        (pred_c,) = ctx.saved_tensors
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        # Backward uses 0.5 * w^2 = 2 * (0.25 * w^2)
        bw = tuple(0.5 * x for x in ctx.w2)
        scalar_grad = ctx.reduction in ("mean", "sum")
        scale_factor = (1.0 / float(batch_size * 3 * ni)) if ctx.reduction == "mean" else 1.0
        go_c = grad_out.contiguous().view(1) if scalar_grad else grad_out.contiguous()

        grad_in = torch.empty_like(pred_c)
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size * 3)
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
    return (
        HAS_TRITON
        and pred.ndim == 5
        and pred.is_cuda
        and pred.shape[1] == 3
        and pred.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and reduction in ("mean", "sum", "none")
        and pred.shape[2] > 2
        and pred.shape[3] > 2
        and pred.shape[4] > 2
    )


def triton_diffusion_loss_3d(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
    return cast(torch.Tensor, _TritonDiffusionLoss3DFunction.apply(pred, normalize, reduction))


# ============================================================================
# Fused 3D BendingEnergyLoss (pure [1,-2,1] + compact 4-pt mixed partials)
# ============================================================================

if HAS_TRITON:

    @triton.jit  # type: ignore[untyped-decorator]
    def _bending3d_fwd_kernel(  # type: ignore[no-untyped-def]
        pred_ptr,  # [B, 3, H, W, D] contiguous
        out_ptr,  # [1] fp32 (REDUCE) or [B, 3, H-2, W-2, D-2] (NONE)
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
        base = bc * n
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
            tl.atomic_add(out_ptr, tl.sum(tl.where(mask, e, 0.0), axis=0))
        else:
            tl.store(out_ptr + bc * ni + i_idx, e, mask=mask)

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
        base = bc * n
        go_base = bc * ni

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
    if not normalize:
        return (1.0,) * 9, (1.0,) * 9
    dims = (float(h), float(w), float(d))
    pure = tuple(((dims[d] ** 2) / dims[c]) ** 2 for c in range(3) for d in range(3))
    mixed = tuple(((dims[d1] * dims[d2]) / dims[c]) ** 2 for c in range(3) for d1, d2 in ((0, 1), (0, 2), (1, 2)))
    return pure, mixed


class _TritonBendingEnergy3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
        pred_c = pred.contiguous()
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        pure, mixed = _bending_weights(h, w, d, normalize)
        # Forward mixed uses 2 / 16 = 0.125 * s^2
        mf = tuple(0.125 * x for x in mixed)
        reduce_flag = reduction in ("mean", "sum")

        block_size = 256
        grid = ((ni + block_size - 1) // block_size, batch_size * 3)
        if reduce_flag:
            out_buf = pred_c.new_zeros((1,), dtype=torch.float32)
            _bending3d_fwd_kernel[grid](
                pred_c,
                out_buf,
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
            out = (out_buf.squeeze(0) / float(batch_size * 3 * ni)) if reduction == "mean" else out_buf.squeeze(0)
            out_dtype = torch.float32 if normalize else pred_c.dtype
            out = out.to(out_dtype)
        else:
            out_dtype = torch.float32 if normalize else pred_c.dtype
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

        ctx.save_for_backward(pred_c)
        ctx.reduction = reduction
        ctx.pure = pure
        ctx.mixed = mixed
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        (pred_c,) = ctx.saved_tensors
        batch_size, _, h, w, d = pred_c.shape
        hi, wi, di = h - 2, w - 2, d - 2
        ni = hi * wi * di
        n = h * w * d
        pb = tuple(2.0 * x for x in ctx.pure)
        mb = tuple(0.25 * x for x in ctx.mixed)
        scalar_grad = ctx.reduction in ("mean", "sum")
        scale_factor = (1.0 / float(batch_size * 3 * ni)) if ctx.reduction == "mean" else 1.0
        go_c = grad_out.contiguous().view(1) if scalar_grad else grad_out.contiguous()

        grad_in = torch.empty_like(pred_c)
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size * 3)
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


def can_use_triton_bending_3d(pred: torch.Tensor, reduction: str) -> bool:
    return can_use_triton_diffusion_3d(pred, reduction)


def triton_bending_energy_3d(pred: torch.Tensor, normalize: bool, reduction: str) -> torch.Tensor:
    return cast(torch.Tensor, _TritonBendingEnergy3DFunction.apply(pred, normalize, reduction))
