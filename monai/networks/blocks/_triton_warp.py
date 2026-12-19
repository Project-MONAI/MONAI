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
    def _triton_warp3d_fwd_kernel(
        img_ptr,  # [B, C, H, W, D] contiguous
        ddf_ptr,  # [B, 3, H, W, D] contiguous
        out_ptr,  # [B, C, H, W, D] contiguous
        channels: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        d: tl.constexpr,
        n: tl.constexpr,
        border_pad: tl.constexpr,  # True -> border, False -> zeros
        block_size: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        b = tl.program_id(1)

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n

        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d

        ddf_base = b * (3 * n)
        ux = tl.load(ddf_ptr + ddf_base + 0 * n + idx, mask=mask, other=0.0).to(tl.float32)
        uy = tl.load(ddf_ptr + ddf_base + 1 * n + idx, mask=mask, other=0.0).to(tl.float32)
        uz = tl.load(ddf_ptr + ddf_base + 2 * n + idx, mask=mask, other=0.0).to(tl.float32)

        ix = x.to(tl.float32) + ux
        iy = y.to(tl.float32) + uy
        iz = z.to(tl.float32) + uz

        if border_pad:
            ix = tl.minimum(tl.maximum(ix, 0.0), float(h - 1))
            iy = tl.minimum(tl.maximum(iy, 0.0), float(w - 1))
            iz = tl.minimum(tl.maximum(iz, 0.0), float(d - 1))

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

        img_b_base = b * (channels * n)
        for c in range(channels):
            c_base = img_b_base + c * n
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
        grad_out_ptr,  # [B, C, H, W, D] contiguous
        img_ptr,  # [B, C, H, W, D] contiguous
        ddf_ptr,  # [B, 3, H, W, D] contiguous
        grad_img_ptr,  # [B, C, H, W, D] fp32 (only written when NEED_IMG_GRAD)
        grad_ddf_ptr,  # [B, 3, H, W, D] (only written when NEED_DDF_GRAD)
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
        pid_n = tl.program_id(0)
        b = tl.program_id(1)

        idx = pid_n * block_size + tl.arange(0, block_size)
        mask = idx < n

        z = idx % d
        xy = idx // d
        y = xy % w
        x = xy // w
        wd: tl.constexpr = w * d

        ddf_base = b * (3 * n)
        ux = tl.load(ddf_ptr + ddf_base + 0 * n + idx, mask=mask, other=0.0).to(tl.float32)
        uy = tl.load(ddf_ptr + ddf_base + 1 * n + idx, mask=mask, other=0.0).to(tl.float32)
        uz = tl.load(ddf_ptr + ddf_base + 2 * n + idx, mask=mask, other=0.0).to(tl.float32)

        ix_raw = x.to(tl.float32) + ux
        iy_raw = y.to(tl.float32) + uy
        iz_raw = z.to(tl.float32) + uz

        if border_pad:
            ix = tl.minimum(tl.maximum(ix_raw, 0.0), float(h - 1))
            iy = tl.minimum(tl.maximum(iy_raw, 0.0), float(w - 1))
            iz = tl.minimum(tl.maximum(iz_raw, 0.0), float(d - 1))
            in_x = (ix_raw >= 0.0) & (ix_raw <= float(h - 1))
            in_y = (iy_raw >= 0.0) & (iy_raw <= float(w - 1))
            in_z = (iz_raw >= 0.0) & (iz_raw <= float(d - 1))
        else:
            ix = ix_raw
            iy = iy_raw
            iz = iz_raw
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

        gx = tl.zeros([block_size], dtype=tl.float32)
        gy = tl.zeros([block_size], dtype=tl.float32)
        gz = tl.zeros([block_size], dtype=tl.float32)

        img_b_base = b * (channels * n)
        for c in range(channels):
            c_base = img_b_base + c * n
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
            tl.store(grad_ddf_ptr + ddf_base + 0 * n + idx, gx, mask=mask)
            tl.store(grad_ddf_ptr + ddf_base + 1 * n + idx, gy, mask=mask)
            tl.store(grad_ddf_ptr + ddf_base + 2 * n + idx, gz, mask=mask)


class _TritonWarp3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image: torch.Tensor, ddf: torch.Tensor, padding_mode: str) -> torch.Tensor:
        img_c = image.contiguous()
        ddf_c = ddf.contiguous()
        batch_size, channels, h, w, d = img_c.shape
        n = h * w * d
        out = torch.empty_like(img_c)
        border_pad = padding_mode == "border"
        block_size = 256
        grid = ((n + block_size - 1) // block_size, batch_size)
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
        ctx.save_for_backward(img_c, ddf_c)
        ctx.border_pad = border_pad
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        img_c, ddf_c = ctx.saved_tensors
        need_img, need_ddf = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not (need_img or need_ddf):
            return None, None, None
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
    return (
        HAS_TRITON
        and not jitter
        and image.ndim == 5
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
    )


def triton_warp_3d(image: torch.Tensor, ddf: torch.Tensor, padding_mode: str) -> torch.Tensor:
    return cast(torch.Tensor, _TritonWarp3DFunction.apply(image, ddf, padding_mode))
