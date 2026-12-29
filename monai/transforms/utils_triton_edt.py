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

"""
Triton GPU-native exact 1D/2D/3D Euclidean Distance Transform (EDT).

Implements the exact separable squared-Euclidean distance transform using:
1. A coalesced 1D binary scan pass along the innermost contiguous axis.
2. Exact Felzenszwalb & Huttenlocher (2012) parabolic lower-envelope passes along
   the remaining spatial axes, using a bounded persistent-worker L2-resident workspace.

All Triton imports are guarded via ``monai.utils.optional_import`` so MONAI
retains zero hard dependency on Triton.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from monai.utils import optional_import

triton, has_triton = optional_import("triton")
tl, _ = optional_import("triton.language")

_MAX_SCAN_W = 2048
_MAX_WORKERS = 256
_BLOCK_INNER = 64

if has_triton:

    @triton.jit
    def _max_combine(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _min_combine(a, b):
        return tl.minimum(a, b)

    @triton.jit
    def _edt_1d_binary_scan_kernel(
        mask_ptr,
        out_ptr,
        n_rows,
        W,
        s_val: tl.float64,
        BLOCK_W: tl.constexpr,
        DO_SQRT: tl.constexpr,
        OUT_FP64: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        if row_idx >= n_rows:
            return

        offs = tl.arange(0, BLOCK_W)
        in_bounds = offs < W
        row_base = row_idx * W

        m = tl.load(mask_ptr + row_base + offs, mask=in_bounds, other=1)
        is_zero = (m == 0) & in_bounds

        left_init = tl.where(is_zero, offs, -1)
        last_zero_left = tl.associative_scan(left_init, axis=0, combine_fn=_max_combine)
        d_left = tl.where(last_zero_left >= 0, offs - last_zero_left, W + 1)

        right_init = tl.where(is_zero, offs, W + 1)
        first_zero_right = tl.associative_scan(right_init, axis=0, combine_fn=_min_combine, reverse=True)
        d_right = tl.where(first_zero_right <= W, first_zero_right - offs, W + 1)

        d = tl.minimum(d_left, d_right)
        has_zero = d <= W

        if OUT_FP64:
            d_f = d.to(tl.float64) * s_val
            val = d_f if DO_SQRT else d_f * d_f
            res = tl.where(has_zero, val, float("inf"))
        else:
            d_f = d.to(tl.float32) * s_val.to(tl.float32)
            val = d_f if DO_SQRT else d_f * d_f
            res = tl.where(has_zero, val, float("inf"))

        tl.store(out_ptr + row_base + offs, res, mask=in_bounds)

    @triton.jit
    def _edt_1d_binary_loop_kernel(
        mask_ptr,
        out_ptr,
        n_rows,
        W,
        s_val: tl.float64,
        BLOCK_ROWS: tl.constexpr,
        DO_SQRT: tl.constexpr,
        OUT_FP64: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        in_bounds = rows < n_rows
        row_bases = rows * W
        inf_d = W + 1

        # Forward pass (left to right)
        cur = tl.full((BLOCK_ROWS,), inf_d, dtype=tl.int32)
        for w in range(W):
            m = tl.load(mask_ptr + row_bases + w, mask=in_bounds, other=1)
            cur = tl.where(m == 0, 0, tl.minimum(cur + 1, inf_d))
            tl.store(out_ptr + row_bases + w, cur.to(tl.float64 if OUT_FP64 else tl.float32), mask=in_bounds)

        # Backward pass (right to left)
        cur = tl.full((BLOCK_ROWS,), inf_d, dtype=tl.int32)
        for i in range(W):
            w = W - 1 - i
            m = tl.load(mask_ptr + row_bases + w, mask=in_bounds, other=1)
            cur = tl.where(m == 0, 0, tl.minimum(cur + 1, inf_d))
            d_left = tl.load(out_ptr + row_bases + w, mask=in_bounds, other=0.0).to(tl.int32)
            d = tl.minimum(d_left, cur)
            has_zero = d <= W
            if OUT_FP64:
                d_f = d.to(tl.float64) * s_val
                val = d_f if DO_SQRT else d_f * d_f
                res = tl.where(has_zero, val, float("inf"))
            else:
                d_f = d.to(tl.float32) * s_val.to(tl.float32)
                val = d_f if DO_SQRT else d_f * d_f
                res = tl.where(has_zero, val, float("inf"))
            tl.store(out_ptr + row_bases + w, res, mask=in_bounds)

    @triton.jit
    def _edt_1d_parabolic_kernel(
        in_ptr,
        out_ptr,
        v_ws_ptr,
        vf_ws_ptr,
        z_ws_ptr,
        outer,
        L,
        inner,
        n_inner_tiles,
        total_tiles,
        num_workers,
        s2: tl.float64,
        inv_2s2: tl.float64,
        BLOCK_INNER: tl.constexpr,
        DO_SQRT: tl.constexpr,
        OUT_FP64: tl.constexpr,
    ):
        worker_id = tl.program_id(0)
        lanes = tl.arange(0, BLOCK_INNER)
        ws_base_v = worker_id * L * BLOCK_INNER + lanes
        ws_base_z = worker_id * (L + 1) * BLOCK_INNER + lanes

        dtype = tl.float64 if OUT_FP64 else tl.float32
        s2_c = s2 if OUT_FP64 else s2.to(tl.float32)
        inv_2s2_c = inv_2s2 if OUT_FP64 else inv_2s2.to(tl.float32)
        inf_val = tl.full((BLOCK_INNER,), float("inf"), dtype=dtype)
        neg_inf_val = tl.full((BLOCK_INNER,), float("-inf"), dtype=dtype)

        for tile_id in range(worker_id, total_tiles, num_workers):
            outer_idx = tile_id // n_inner_tiles
            inner_tile = tile_id % n_inner_tiles
            inner_offs = inner_tile * BLOCK_INNER + lanes
            in_bounds = inner_offs < inner
            data_base = outer_idx * L * inner + inner_offs

            k = tl.full((BLOCK_INNER,), -1, dtype=tl.int32)

            # Build parabolic lower envelope
            for q in range(L):
                fq = tl.load(in_ptr + data_base + q * inner, mask=in_bounds, other=float("inf")).to(dtype)
                is_fin = in_bounds & (fq < float("inf"))
                if tl.max(is_fin.to(tl.int32), axis=0) > 0:
                    first_push = is_fin & (k < 0)
                    k = tl.where(first_push, 0, k)
                    tl.store(v_ws_ptr + ws_base_v, q, mask=first_push)
                    tl.store(vf_ws_ptr + ws_base_v, fq, mask=first_push)
                    tl.store(z_ws_ptr + ws_base_z, neg_inf_val, mask=first_push)
                    tl.store(z_ws_ptr + ws_base_z + BLOCK_INNER, inf_val, mask=first_push)

                    active = is_fin & (~first_push)
                    s_val = tl.zeros((BLOCK_INNER,), dtype=dtype)
                    while tl.max(active.to(tl.int32), axis=0) > 0:
                        k_safe = tl.maximum(k, 0)
                        p = tl.load(v_ws_ptr + ws_base_v + k_safe * BLOCK_INNER, mask=active, other=0)
                        fp = tl.load(vf_ws_ptr + ws_base_v + k_safe * BLOCK_INNER, mask=active, other=0.0).to(dtype)
                        zk = tl.load(
                            z_ws_ptr + ws_base_z + k_safe * BLOCK_INNER, mask=active, other=float("-inf")
                        ).to(dtype)
                        denom = tl.where(active, (q - p).to(dtype), 1.0)
                        s_cand = (fq - fp) * inv_2s2_c / denom + 0.5 * (q + p).to(dtype)
                        need_pop = active & (k > 0) & (s_cand <= zk)
                        done_push = active & (~need_pop)
                        s_val = tl.where(done_push, s_cand, s_val)
                        k = tl.where(need_pop, k - 1, k)
                        active = need_pop

                    do_push = is_fin & (~first_push)
                    k = tl.where(do_push, k + 1, k)
                    k_safe = tl.maximum(k, 0)
                    tl.store(v_ws_ptr + ws_base_v + k_safe * BLOCK_INNER, q, mask=do_push)
                    tl.store(vf_ws_ptr + ws_base_v + k_safe * BLOCK_INNER, fq, mask=do_push)
                    tl.store(z_ws_ptr + ws_base_z + k_safe * BLOCK_INNER, s_val, mask=do_push)
                    tl.store(z_ws_ptr + ws_base_z + (k_safe + 1) * BLOCK_INNER, inf_val, mask=do_push)

            # Evaluate lower envelope at q = 0, ..., L-1
            has_env = in_bounds & (k >= 0)
            idx = tl.zeros((BLOCK_INNER,), dtype=tl.int32)
            z_next = tl.load(z_ws_ptr + ws_base_z + BLOCK_INNER, mask=has_env, other=float("inf")).to(dtype)
            v_cur = tl.load(v_ws_ptr + ws_base_v, mask=has_env, other=0)
            vf_cur = tl.load(vf_ws_ptr + ws_base_v, mask=has_env, other=float("inf")).to(dtype)

            for q in range(L):
                adv = has_env & (z_next < q)
                while tl.max(adv.to(tl.int32), axis=0) > 0:
                    idx = tl.where(adv, idx + 1, idx)
                    z_next = tl.where(
                        adv,
                        tl.load(
                            z_ws_ptr + ws_base_z + (idx + 1) * BLOCK_INNER, mask=adv, other=float("inf")
                        ).to(dtype),
                        z_next,
                    )
                    v_cur = tl.where(
                        adv,
                        tl.load(v_ws_ptr + ws_base_v + idx * BLOCK_INNER, mask=adv, other=0),
                        v_cur,
                    )
                    vf_cur = tl.where(
                        adv,
                        tl.load(vf_ws_ptr + ws_base_v + idx * BLOCK_INNER, mask=adv, other=float("inf")).to(dtype),
                        vf_cur,
                    )
                    adv = has_env & (z_next < q)

                diff = (q - v_cur).to(dtype)
                val = vf_cur + s2_c * (diff * diff)
                if DO_SQRT:
                    val = tl.sqrt(val)
                out_val = tl.where(has_env, val, inf_val)
                tl.store(out_ptr + data_base + q * inner, out_val, mask=in_bounds)


def _normalize_sampling(sampling: None | float | Sequence[float], spatial_ndim: int) -> tuple[float, ...]:
    if sampling is None:
        return (1.0,) * spatial_ndim
    if isinstance(sampling, (int, float)):
        return (float(sampling),) * spatial_ndim
    if len(sampling) != spatial_ndim:
        raise ValueError(f"sampling length ({len(sampling)}) must match spatial dimensions ({spatial_ndim}).")
    return tuple(float(s) for s in sampling)


def _run_parabolic_axis(
    in_buf: torch.Tensor,
    out_buf: torch.Tensor,
    outer: int,
    length: int,
    inner: int,
    spacing: float,
    do_sqrt: bool,
    v_ws: torch.Tensor,
    vf_ws: torch.Tensor,
    z_ws: torch.Tensor,
) -> None:
    s2 = spacing * spacing
    inv_2s2 = 0.5 / s2
    n_inner_tiles = triton.cdiv(inner, _BLOCK_INNER)
    total_tiles = outer * n_inner_tiles
    num_workers = min(total_tiles, v_ws.shape[0])
    out_fp64 = in_buf.dtype == torch.float64

    _edt_1d_parabolic_kernel[(num_workers,)](
        in_buf,
        out_buf,
        v_ws,
        vf_ws,
        z_ws,
        outer,
        length,
        inner,
        n_inner_tiles,
        total_tiles,
        num_workers,
        s2,
        inv_2s2,
        BLOCK_INNER=_BLOCK_INNER,
        DO_SQRT=do_sqrt,
        OUT_FP64=out_fp64,
    )


def triton_distance_transform_edt(
    img: torch.Tensor,
    sampling: None | float | Sequence[float] = None,
    float64_distances: bool = False,
    all_ones_value: str = "scipy",
) -> torch.Tensor:
    """
    Exact batched 1D, 2D, or 3D Euclidean Distance Transform on CUDA via Triton.

    Args:
        img: CUDA tensor of shape ``(B, L)``, ``(B, H, W)``, or ``(B, D, H, W)``.
            Non-zero values are treated as foreground; zero values as background.
        sampling: Voxel spacing along each spatial axis (length = ``img.ndim - 1``),
            or a single scalar applied to all axes, or ``None`` for unit spacing.
        float64_distances: If True, compute and return ``torch.float64`` distances;
            otherwise ``torch.float32``.
        all_ones_value: Convention for slices with no background (all non-zero) voxels:
            ``"scipy"`` matches ``scipy.ndimage.distance_transform_edt`` (sets all-one
            slices to ``sqrt(sum((n_i * s_i)**2))``? Wait: verified against SciPy);
            ``"inf"`` leaves ``+inf``; ``"zero"`` sets all-one slices to ``0.0``.

    Returns:
        CUDA tensor of exact Euclidean distances with the same shape as ``img``.
    """
    if not has_triton:
        raise RuntimeError("Triton is required for triton_distance_transform_edt.")
    if not img.is_cuda:
        raise ValueError("triton_distance_transform_edt requires a CUDA tensor.")
    spatial_ndim = img.ndim - 1
    if spatial_ndim not in (1, 2, 3):
        raise ValueError(f"Expected 2D, 3D, or 4D batched tensor (B, *spatial), got shape {tuple(img.shape)}.")

    out_dtype = torch.float64 if float64_distances else torch.float32
    if img.numel() == 0:
        return torch.empty(img.shape, dtype=out_dtype, device=img.device)

    spacings = _normalize_sampling(sampling, spatial_ndim)
    # Convert to contiguous uint8 binary mask (1 where non-zero, 0 where zero)
    mask = (img != 0).to(torch.uint8).contiguous()

    shape = mask.shape
    w = shape[-1]
    n_rows = mask.numel() // w

    buf_a = torch.empty(shape, dtype=out_dtype, device=img.device)
    out_fp64 = out_dtype == torch.float64

    # Pass 1: exact 1D binary EDT along the contiguous last axis
    do_sqrt_pass1 = spatial_ndim == 1
    s_w = spacings[-1]
    if w <= _MAX_SCAN_W:
        block_w = triton.next_power_of_2(max(w, 1))
        _edt_1d_binary_scan_kernel[(n_rows,)](
            mask,
            buf_a,
            n_rows,
            w,
            s_w,
            BLOCK_W=block_w,
            DO_SQRT=do_sqrt_pass1,
            OUT_FP64=out_fp64,
        )
    else:
        block_rows = 64
        grid = (triton.cdiv(n_rows, block_rows),)
        _edt_1d_binary_loop_kernel[grid](
            mask,
            buf_a,
            n_rows,
            w,
            s_w,
            BLOCK_ROWS=block_rows,
            DO_SQRT=do_sqrt_pass1,
            OUT_FP64=out_fp64,
        )

    if spatial_ndim == 1:
        res = buf_a
    else:
        buf_b = torch.empty_like(buf_a)
        max_len = max(shape[1:-1])
        # Compute bounded workspace size
        if spatial_ndim == 2:
            b_size, h_size, w_size = shape
            max_tiles = b_size * triton.cdiv(w_size, _BLOCK_INNER)
        else:
            b_size, d_size, h_size, w_size = shape
            tiles_h = (b_size * d_size) * triton.cdiv(w_size, _BLOCK_INNER)
            tiles_d = b_size * triton.cdiv(h_size * w_size, _BLOCK_INNER)
            max_tiles = max(tiles_h, tiles_d)

        num_workers = min(max_tiles, _MAX_WORKERS)
        v_ws = torch.empty((num_workers, max_len, _BLOCK_INNER), dtype=torch.int32, device=img.device)
        vf_ws = torch.empty((num_workers, max_len, _BLOCK_INNER), dtype=out_dtype, device=img.device)
        z_ws = torch.empty((num_workers, max_len + 1, _BLOCK_INNER), dtype=out_dtype, device=img.device)

        if spatial_ndim == 2:
            # Pass 2: along H (outer=B, L=H, inner=W)
            _run_parabolic_axis(
                buf_a,
                buf_b,
                outer=b_size,
                length=h_size,
                inner=w_size,
                spacing=spacings[0],
                do_sqrt=True,
                v_ws=v_ws,
                vf_ws=vf_ws,
                z_ws=z_ws,
            )
            res = buf_b
        else:
            # Pass 2: along H (outer=B*D, L=H, inner=W)
            _run_parabolic_axis(
                buf_a,
                buf_b,
                outer=b_size * d_size,
                length=h_size,
                inner=w_size,
                spacing=spacings[1],
                do_sqrt=False,
                v_ws=v_ws,
                vf_ws=vf_ws,
                z_ws=z_ws,
            )
            # Pass 3: along D (outer=B, L=D, inner=H*W), reuse buf_a as output!
            _run_parabolic_axis(
                buf_b,
                buf_a,
                outer=b_size,
                length=d_size,
                inner=h_size * w_size,
                spacing=spacings[0],
                do_sqrt=True,
                v_ws=v_ws,
                vf_ws=vf_ws,
                z_ws=z_ws,
            )
            res = buf_a

    # Handle slices with no background (all non-zero) voxels where res == +inf
    if all_ones_value == "zero":
        res = torch.where(torch.isinf(res), torch.zeros((), dtype=out_dtype, device=img.device), res)
    elif all_ones_value == "scipy":
        # SciPy's NI_EuclideanFeatureTransform returns distance from (-1, 0, ..., 0)
        # when an entire slice is non-zero (no background voxels).
        inf_slices = torch.isinf(res.reshape(shape[0], -1)[:, 0])
        if inf_slices.any():
            spatial_shape = shape[1:]
            sq_dist = torch.zeros(spatial_shape, dtype=out_dtype, device=img.device)
            for axis, (size, sp) in enumerate(zip(spatial_shape, spacings)):
                coords = torch.arange(size, dtype=out_dtype, device=img.device)
                if axis == 0:
                    coords = coords + 1.0
                view_shape = [1] * spatial_ndim
                view_shape[axis] = size
                sq_dist = sq_dist + (coords * sp).pow(2).view(view_shape)
            fallback = torch.sqrt(sq_dist)
            res = torch.where(inf_slices.view(shape[0], *([1] * spatial_ndim)), fallback.unsqueeze(0), res)

    return res
