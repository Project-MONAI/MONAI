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
Fused Triton GPU forward and backward kernels for GeneralizedWassersteinDiceLoss.

Eliminates all intermediate ``(B, C, N)`` allocations (softmax probabilities,
expanded distance-matrix gathers, one-hot target volumes, and per-voxel alpha
maps) by fusing softmax, Wasserstein distance, and per-class reductions into a
single streaming HBM pass in forward and a single streaming recompute pass in
backward.

All Triton imports are guarded via ``monai.utils.optional_import`` so MONAI
retains zero hard dependency on Triton.
"""

from __future__ import annotations

import torch

from monai.utils import LossReduction, optional_import

triton, has_triton = optional_import("triton")
tl, _ = optional_import("triton.language")

_MAX_CHUNKS = 256
_MAX_2D_CLASSES = 16

if has_triton:

    @triton.jit
    def _exp_val(x, USE_FP64: tl.constexpr):
        if USE_FP64:
            return tl.extra.cuda.libdevice.exp(x)
        return tl.exp(x)

    @triton.jit
    def _wdice_fwd_2d_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        out_a_ptr,
        out_b_ptr,
        C: tl.constexpr,
        N,
        num_chunks,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_GDL: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused forward pass for C <= 16: 2D (BLOCK_C, BLOCK_N) register-tiled softmax + Wasserstein distance."""
        b = tl.program_id(0)
        chunk_id = tl.program_id(1)
        ACC_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32

        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        num_tiles = tl.cdiv(N, BLOCK_N)
        b_in_base = b * C * N
        b_tgt_base = b * N

        if IS_GDL:
            v_acc = tl.zeros((BLOCK_C,), dtype=ACC_DTYPE)
            s_acc = tl.zeros((BLOCK_C,), dtype=ACC_DTYPE)
        else:
            tp_acc = tl.zeros((), dtype=ACC_DTYPE)
            err_acc = tl.zeros((), dtype=ACC_DTYPE)

        for tile_idx in range(chunk_id, num_tiles, num_chunks):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N
            cn_mask = c_mask[:, None] & n_mask[None, :]

            y = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0).to(tl.int32)
            x = tl.load(
                input_ptr + b_in_base + c_offs[:, None] * N + n_offs[None, :],
                mask=cn_mask,
                other=-float("inf"),
            ).to(ACC_DTYPE)

            m_val = tl.max(x, axis=0)
            m_val = tl.where(n_mask, m_val, 0.0)
            exp_x = _exp_val(x - m_val[None, :], USE_FP64)
            sum_exp = tl.sum(exp_x, axis=0)
            sum_exp = tl.where(n_mask, sum_exp, 1.0)

            m_yc = tl.load(
                dist_ptr + y[None, :] * C + c_offs[:, None],
                mask=cn_mask,
                other=0.0,
            ).to(ACC_DTYPE)
            d = tl.sum(m_yc * exp_x, axis=0) / sum_exp

            if IS_GDL:
                eq = (y[None, :] == c_offs[:, None]) & cn_mask
                v_acc += tl.sum(eq.to(ACC_DTYPE), axis=1)
                s_acc += tl.sum(tl.where(eq, d[None, :], 0.0), axis=1)
            else:
                is_fg = (y != 0) & n_mask
                tp_acc += tl.sum(tl.where(is_fg, 1.0 - d, 0.0), axis=0)
                err_acc += tl.sum(tl.where(n_mask, d, 0.0), axis=0)

        if IS_GDL:
            out_base = (b * num_chunks + chunk_id) * C
            tl.store(out_a_ptr + out_base + c_offs, v_acc, mask=c_mask)
            tl.store(out_b_ptr + out_base + c_offs, s_acc, mask=c_mask)
        else:
            out_idx = b * num_chunks + chunk_id
            tl.store(out_a_ptr + out_idx, tp_acc)
            tl.store(out_b_ptr + out_idx, err_acc)

    @triton.jit
    def _wdice_bwd_2d_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        gamma_ptr,
        grad_ptr,
        C: tl.constexpr,
        N,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused backward pass for C <= 16: single-load recompute of softmax & Wasserstein distance."""
        b = tl.program_id(0)
        tile_idx = tl.program_id(1)
        ACC_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32

        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        cn_mask = c_mask[:, None] & n_mask[None, :]

        b_in_base = b * C * N
        b_tgt_base = b * N

        y = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0).to(tl.int32)
        g = tl.load(gamma_ptr + b * C + y, mask=n_mask, other=0.0).to(ACC_DTYPE)

        x = tl.load(
            input_ptr + b_in_base + c_offs[:, None] * N + n_offs[None, :],
            mask=cn_mask,
            other=-float("inf"),
        ).to(ACC_DTYPE)

        m_val = tl.max(x, axis=0)
        m_val = tl.where(n_mask, m_val, 0.0)
        exp_x = _exp_val(x - m_val[None, :], USE_FP64)
        sum_exp = tl.sum(exp_x, axis=0)
        sum_exp = tl.where(n_mask, sum_exp, 1.0)
        p = exp_x / sum_exp[None, :]

        m_yc = tl.load(
            dist_ptr + y[None, :] * C + c_offs[:, None],
            mask=cn_mask,
            other=0.0,
        ).to(ACC_DTYPE)
        d = tl.sum(m_yc * p, axis=0)

        grad = g[None, :] * p * (m_yc - d[None, :])
        tl.store(
            grad_ptr + b_in_base + c_offs[:, None] * N + n_offs[None, :],
            grad.to(grad_ptr.dtype.element_ty),
            mask=cn_mask,
        )

    @triton.jit
    def _wdice_fwd_stream_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        out_a_ptr,
        out_b_ptr,
        C,
        N,
        num_chunks,
        BLOCK_N: tl.constexpr,
        IS_GDL: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused streaming forward pass for arbitrary C > 16 with O(1) register pressure."""
        b = tl.program_id(0)
        chunk_id = tl.program_id(1)
        ACC_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32

        num_tiles = tl.cdiv(N, BLOCK_N)
        b_in_base = b * C * N
        b_tgt_base = b * N
        out_base = (b * num_chunks + chunk_id) * C

        if not IS_GDL:
            tp_acc = tl.zeros((), dtype=ACC_DTYPE)
            err_acc = tl.zeros((), dtype=ACC_DTYPE)

        for tile_idx in range(chunk_id, num_tiles, num_chunks):
            n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = n_offs < N

            y = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0).to(tl.int32)

            # Online softmax + Wasserstein distance in a single pass over channels
            m_val = tl.load(input_ptr + b_in_base + n_offs, mask=n_mask, other=0.0).to(ACC_DTYPE)
            l_val = tl.full((BLOCK_N,), 1.0, dtype=ACC_DTYPE)
            w_val = tl.load(dist_ptr + y * C, mask=n_mask, other=0.0).to(ACC_DTYPE)

            for c in range(1, C):
                x_c = tl.load(input_ptr + b_in_base + c * N + n_offs, mask=n_mask, other=0.0).to(ACC_DTYPE)
                m_new = tl.maximum(m_val, x_c)
                scale = _exp_val(m_val - m_new, USE_FP64)
                p_unnorm = _exp_val(x_c - m_new, USE_FP64)
                l_val = l_val * scale + p_unnorm
                m_yc = tl.load(dist_ptr + y * C + c, mask=n_mask, other=0.0).to(ACC_DTYPE)
                w_val = w_val * scale + m_yc * p_unnorm
                m_val = m_new

            d = w_val / l_val

            if IS_GDL:
                for c0 in range(0, C, 32):
                    c_offs = c0 + tl.arange(0, 32)
                    c_mask = c_offs < C
                    eq = (y[None, :] == c_offs[:, None]) & (c_mask[:, None] & n_mask[None, :])
                    v_tile = tl.sum(eq.to(ACC_DTYPE), axis=1)
                    s_tile = tl.sum(tl.where(eq, d[None, :], 0.0), axis=1)
                    v_prev = tl.load(out_a_ptr + out_base + c_offs, mask=c_mask, other=0.0)
                    s_prev = tl.load(out_b_ptr + out_base + c_offs, mask=c_mask, other=0.0)
                    tl.store(out_a_ptr + out_base + c_offs, v_prev + v_tile, mask=c_mask)
                    tl.store(out_b_ptr + out_base + c_offs, s_prev + s_tile, mask=c_mask)
            else:
                is_fg = (y != 0) & n_mask
                tp_acc += tl.sum(tl.where(is_fg, 1.0 - d, 0.0), axis=0)
                err_acc += tl.sum(tl.where(n_mask, d, 0.0), axis=0)

        if not IS_GDL:
            out_idx = b * num_chunks + chunk_id
            tl.store(out_a_ptr + out_idx, tp_acc)
            tl.store(out_b_ptr + out_idx, err_acc)

    @triton.jit
    def _wdice_bwd_stream_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        gamma_ptr,
        grad_ptr,
        C,
        N,
        BLOCK_N: tl.constexpr,
        USE_FP64: tl.constexpr,
    ):
        """Fused streaming backward pass for arbitrary C > 16 with O(1) register pressure."""
        b = tl.program_id(0)
        tile_idx = tl.program_id(1)
        ACC_DTYPE: tl.constexpr = tl.float64 if USE_FP64 else tl.float32

        n_offs = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        b_in_base = b * C * N
        b_tgt_base = b * N

        y = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0).to(tl.int32)
        g = tl.load(gamma_ptr + b * C + y, mask=n_mask, other=0.0).to(ACC_DTYPE)

        # Pass 1: online softmax + Wasserstein distance
        m_val = tl.load(input_ptr + b_in_base + n_offs, mask=n_mask, other=0.0).to(ACC_DTYPE)
        l_val = tl.full((BLOCK_N,), 1.0, dtype=ACC_DTYPE)
        w_val = tl.load(dist_ptr + y * C, mask=n_mask, other=0.0).to(ACC_DTYPE)

        for c in range(1, C):
            x_c = tl.load(input_ptr + b_in_base + c * N + n_offs, mask=n_mask, other=0.0).to(ACC_DTYPE)
            m_new = tl.maximum(m_val, x_c)
            scale = _exp_val(m_val - m_new, USE_FP64)
            p_unnorm = _exp_val(x_c - m_new, USE_FP64)
            l_val = l_val * scale + p_unnorm
            m_yc = tl.load(dist_ptr + y * C + c, mask=n_mask, other=0.0).to(ACC_DTYPE)
            w_val = w_val * scale + m_yc * p_unnorm
            m_val = m_new

        d = w_val / l_val
        inv_l = 1.0 / l_val

        # Pass 2: compute and store grad_input
        for c in range(C):
            x_c = tl.load(input_ptr + b_in_base + c * N + n_offs, mask=n_mask, other=0.0).to(ACC_DTYPE)
            p_c = _exp_val(x_c - m_val, USE_FP64) * inv_l
            m_yc = tl.load(dist_ptr + y * C + c, mask=n_mask, other=0.0).to(ACC_DTYPE)
            grad_c = g * p_c * (m_yc - d)
            tl.store(
                grad_ptr + b_in_base + c * N + n_offs,
                grad_c.to(grad_ptr.dtype.element_ty),
                mask=n_mask,
            )


class _TritonWassersteinDiceLossFn(torch.autograd.Function):
    """Autograd Function wrapping the fused Triton forward and backward kernels."""

    @staticmethod
    def forward(
        ctx,
        flat_input: torch.Tensor,
        flat_target: torch.Tensor,
        dist_matrix: torch.Tensor,
        is_gdl: bool,
        reduction: str,
        smooth_nr: float,
        smooth_dr: float,
        use_fp64: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        B, C, N = flat_input.shape
        device = flat_input.device
        acc_dtype = torch.float64 if use_fp64 else torch.float32

        if C <= _MAX_2D_CLASSES:
            block_c = max(2, triton.next_power_of_2(C))
            block_n = 256 if (block_c >= 16 or use_fp64) else 512
            num_tiles = triton.cdiv(N, block_n)
            num_chunks = min(num_tiles, _MAX_CHUNKS)

            if is_gdl:
                out_a = torch.empty((B, num_chunks, C), device=device, dtype=acc_dtype)
                out_b = torch.empty((B, num_chunks, C), device=device, dtype=acc_dtype)
            else:
                out_a = torch.empty((B, num_chunks), device=device, dtype=acc_dtype)
                out_b = torch.empty((B, num_chunks), device=device, dtype=acc_dtype)

            _wdice_fwd_2d_kernel[(B, num_chunks)](
                flat_input,
                flat_target,
                dist_matrix,
                out_a,
                out_b,
                C=C,
                N=N,
                num_chunks=num_chunks,
                BLOCK_C=block_c,
                BLOCK_N=block_n,
                IS_GDL=is_gdl,
                USE_FP64=use_fp64,
            )
        else:
            block_n = 256 if use_fp64 else 512
            num_tiles = triton.cdiv(N, block_n)
            num_chunks = min(num_tiles, _MAX_CHUNKS)

            if is_gdl:
                out_a = torch.zeros((B, num_chunks, C), device=device, dtype=acc_dtype)
                out_b = torch.zeros((B, num_chunks, C), device=device, dtype=acc_dtype)
            else:
                out_a = torch.empty((B, num_chunks), device=device, dtype=acc_dtype)
                out_b = torch.empty((B, num_chunks), device=device, dtype=acc_dtype)

            _wdice_fwd_stream_kernel[(B, num_chunks)](
                flat_input,
                flat_target,
                dist_matrix,
                out_a,
                out_b,
                C=C,
                N=N,
                num_chunks=num_chunks,
                BLOCK_N=block_n,
                IS_GDL=is_gdl,
                USE_FP64=use_fp64,
            )

        if is_gdl:
            volumes = out_a.sum(dim=1)  # (B, C)
            sum_d = out_b.sum(dim=1)  # (B, C)
            # Match stock _compute_alpha_generalized_true_positives which computes alpha in float32
            alpha = (1.0 / (volumes.float() + 1.0)).to(acc_dtype)
            true_pos = (alpha * (volumes - sum_d)).sum(dim=1)  # (B,)
            denom = (alpha * (2.0 * volumes - sum_d)).sum(dim=1)  # (B,)
        else:
            true_pos = out_a.sum(dim=1)  # (B,)
            all_error = out_b.sum(dim=1)  # (B,)
            denom = 2.0 * true_pos + all_error
            alpha = torch.ones((B, C), device=device, dtype=acc_dtype)
            alpha[:, 0] = 0.0

        numer = 2.0 * true_pos + smooth_nr
        q = denom + smooth_dr
        wass_dice_loss = 1.0 - (numer / q)

        ctx.save_for_backward(flat_input, flat_target, dist_matrix, alpha, numer, q)
        ctx.is_gdl = is_gdl
        ctx.reduction = reduction
        ctx.use_fp64 = use_fp64

        if reduction == LossReduction.MEAN.value:
            return torch.mean(wass_dice_loss).to(out_dtype)
        if reduction == LossReduction.SUM.value:
            return torch.sum(wass_dice_loss).to(out_dtype)
        if reduction == LossReduction.NONE.value:
            return wass_dice_loss.to(out_dtype)
        raise ValueError(f'Unsupported reduction: {reduction}, available options are ["mean", "sum", "none"].')

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        flat_input, flat_target, dist_matrix, alpha, numer, q = ctx.saved_tensors
        B, C, N = flat_input.shape
        acc_dtype = torch.float64 if ctx.use_fp64 else torch.float32

        g_out = grad_output.to(acc_dtype)
        if ctx.reduction == LossReduction.MEAN.value:
            g_b = (g_out / B).expand(B)
        elif ctx.reduction == LossReduction.SUM.value:
            g_b = g_out.expand(B)
        else:
            g_b = g_out

        inv_q = 1.0 / q
        n_over_q2 = numer * (inv_q * inv_q)
        if ctx.is_gdl:
            gamma = (g_b * (2.0 * inv_q - n_over_q2)).unsqueeze(1) * alpha
        else:
            gamma = g_b.unsqueeze(1) * (2.0 * alpha * inv_q.unsqueeze(1) + n_over_q2.unsqueeze(1) * (1.0 - 2.0 * alpha))
        gamma = gamma.contiguous()

        grad_input = torch.empty_like(flat_input)

        if C <= _MAX_2D_CLASSES:
            block_c = max(2, triton.next_power_of_2(C))
            block_n = 256 if (block_c >= 16 or ctx.use_fp64) else 512
            num_tiles = triton.cdiv(N, block_n)
            _wdice_bwd_2d_kernel[(B, num_tiles)](
                flat_input,
                flat_target,
                dist_matrix,
                gamma,
                grad_input,
                C=C,
                N=N,
                BLOCK_C=block_c,
                BLOCK_N=block_n,
                USE_FP64=ctx.use_fp64,
            )
        else:
            block_n = 256 if ctx.use_fp64 else 512
            num_tiles = triton.cdiv(N, block_n)
            _wdice_bwd_stream_kernel[(B, num_tiles)](
                flat_input,
                flat_target,
                dist_matrix,
                gamma,
                grad_input,
                C=C,
                N=N,
                BLOCK_N=block_n,
                USE_FP64=ctx.use_fp64,
            )

        return grad_input, None, None, None, None, None, None, None, None


def triton_generalized_wasserstein_dice_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    dist_matrix: torch.Tensor,
    weighting_mode: str = "default",
    reduction: str = "mean",
    smooth_nr: float = 1e-5,
    smooth_dr: float = 1e-5,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute GeneralizedWassersteinDiceLoss using fused Triton CUDA kernels."""
    use_fp64 = input.dtype == torch.float64
    acc_dtype = torch.float64 if use_fp64 else torch.float32
    if out_dtype is None:
        out_dtype = torch.promote_types(torch.promote_types(input.dtype, dist_matrix.dtype), torch.float32)

    flat_input = input.reshape(input.size(0), input.size(1), -1).contiguous()
    flat_target = target.reshape(target.size(0), -1).contiguous()
    if dist_matrix.device != flat_input.device or dist_matrix.dtype != acc_dtype or not dist_matrix.is_contiguous():
        dist_m = dist_matrix.to(device=flat_input.device, dtype=acc_dtype, non_blocking=True).contiguous()
    else:
        dist_m = dist_matrix

    return _TritonWassersteinDiceLossFn.apply(
        flat_input,
        flat_target,
        dist_m,
        weighting_mode == "GDL",
        reduction,
        float(smooth_nr),
        float(smooth_dr),
        use_fp64,
        out_dtype,
    )
