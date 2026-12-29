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
import torch.nn.functional as F

from monai.utils import LossReduction, optional_import

triton, has_triton = optional_import("triton")
tl, _ = optional_import("triton.language")

_MAX_CHUNKS = 256
_MAX_2D_CLASSES = 16

if has_triton:

    @triton.jit
    def _exp_val(x, use_fp64: tl.constexpr):
        """Compute elementwise exponential in float64 or float32.

        Args:
            x: Input tensor or scalar.
            use_fp64: If True, dispatch to double-precision ``libdevice.exp``; otherwise ``tl.exp``.

        Returns:
            Elementwise exponential of ``x``.
        """
        if use_fp64:
            return tl.extra.cuda.libdevice.exp(x)
        return tl.exp(x)

    @triton.jit
    def _wdice_fwd_2d_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        out_a_ptr,
        out_b_ptr,
        err_ptr,
        num_classes: tl.constexpr,
        num_voxels,
        num_chunks,
        block_c: tl.constexpr,
        block_n: tl.constexpr,
        is_gdl: tl.constexpr,
        use_fp64: tl.constexpr,
    ):
        """Fused forward pass for ``num_classes <= 16`` with 2D register-tiled softmax and Wasserstein distance.

        Args:
            input_ptr: Pointer to contiguous ``(B, C, N)`` logit tensor.
            target_ptr: Pointer to contiguous ``(B, N)`` integer target tensor.
            dist_ptr: Pointer to contiguous ``(C, C)`` class distance matrix.
            out_a_ptr: Output buffer for per-chunk class volumes (GDL) or true positives (default).
            out_b_ptr: Output buffer for per-chunk class distance sums (GDL) or all-error sums (default).
            err_ptr: Pointer to a single ``int32`` error flag set to 1 if any target label is out of bounds.
            num_classes: Number of classes ``C`` (compile-time constant).
            num_voxels: Flattened spatial size ``N``.
            num_chunks: Number of persistent chunks per batch element.
            block_c: Power-of-two tile size along the class dimension.
            block_n: Tile size along the spatial dimension.
            is_gdl: Whether GDL class-volume weighting is active.
            use_fp64: Whether to accumulate in ``float64``.
        """
        b = tl.program_id(0)
        chunk_id = tl.program_id(1)
        acc_dtype: tl.constexpr = tl.float64 if use_fp64 else tl.float32

        c_offs = tl.arange(0, block_c)
        c_mask = c_offs < num_classes
        c_offs_i64 = c_offs.to(tl.int64)
        c_i64 = tl.cast(num_classes, tl.int64)
        n_i64 = tl.cast(num_voxels, tl.int64)
        num_tiles = tl.cdiv(num_voxels, block_n)
        b_in_base = b.to(tl.int64) * c_i64 * n_i64
        b_tgt_base = b.to(tl.int64) * n_i64

        if is_gdl:
            v_acc = tl.zeros((block_c,), dtype=acc_dtype)
            s_acc = tl.zeros((block_c,), dtype=acc_dtype)
        else:
            tp_acc = tl.zeros((), dtype=acc_dtype)
            err_acc = tl.zeros((), dtype=acc_dtype)

        for tile_idx in range(chunk_id, num_tiles, num_chunks):
            n_offs = tile_idx.to(tl.int64) * block_n + tl.arange(0, block_n).to(tl.int64)
            n_mask = n_offs < n_i64
            cn_mask = c_mask[:, None] & n_mask[None, :]

            y_raw = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0)
            y_i64 = y_raw.to(tl.int64)
            y_valid = (y_i64 >= 0) & (y_i64 < c_i64)
            if tl.max((n_mask & (~y_valid)).to(tl.int32), axis=0) > 0:
                tl.store(err_ptr, 1)
            y = tl.where(y_valid, y_i64, 0).to(tl.int32)

            x = tl.load(
                input_ptr + b_in_base + c_offs_i64[:, None] * n_i64 + n_offs[None, :],
                mask=cn_mask,
                other=-float("inf"),
            ).to(acc_dtype)

            m_val = tl.max(x, axis=0)
            m_val = tl.where(n_mask, m_val, 0.0)
            exp_x = _exp_val(x - m_val[None, :], use_fp64)
            sum_exp = tl.sum(exp_x, axis=0)
            sum_exp = tl.where(n_mask, sum_exp, 1.0)

            m_yc = tl.load(
                dist_ptr + y[None, :] * num_classes + c_offs[:, None],
                mask=cn_mask,
                other=0.0,
            ).to(acc_dtype)
            d = tl.sum(m_yc * exp_x, axis=0) / sum_exp

            if is_gdl:
                eq = (y[None, :] == c_offs[:, None]) & cn_mask
                v_acc += tl.sum(eq.to(acc_dtype), axis=1)
                s_acc += tl.sum(tl.where(eq, d[None, :], 0.0), axis=1)
            else:
                is_fg = (y != 0) & n_mask
                tp_acc += tl.sum(tl.where(is_fg, 1.0 - d, 0.0), axis=0)
                err_acc += tl.sum(tl.where(n_mask, d, 0.0), axis=0)

        if is_gdl:
            out_base = (b.to(tl.int64) * num_chunks + chunk_id) * c_i64
            tl.store(out_a_ptr + out_base + c_offs_i64, v_acc, mask=c_mask)
            tl.store(out_b_ptr + out_base + c_offs_i64, s_acc, mask=c_mask)
        else:
            out_idx = b.to(tl.int64) * num_chunks + chunk_id
            tl.store(out_a_ptr + out_idx, tp_acc)
            tl.store(out_b_ptr + out_idx, err_acc)

    @triton.jit
    def _wdice_bwd_2d_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        gamma_ptr,
        grad_ptr,
        num_classes: tl.constexpr,
        num_voxels,
        block_c: tl.constexpr,
        block_n: tl.constexpr,
        use_fp64: tl.constexpr,
    ):
        """Fused backward pass for ``num_classes <= 16`` recomputing softmax and Wasserstein distance in registers.

        Args:
            input_ptr: Pointer to contiguous ``(B, C, N)`` logit tensor.
            target_ptr: Pointer to contiguous ``(B, N)`` integer target tensor.
            dist_ptr: Pointer to contiguous ``(C, C)`` class distance matrix.
            gamma_ptr: Pointer to contiguous ``(B, C)`` per-class upstream gradient weights.
            grad_ptr: Output pointer for ``(B, C, N)`` input gradients.
            num_classes: Number of classes ``C`` (compile-time constant).
            num_voxels: Flattened spatial size ``N``.
            block_c: Power-of-two tile size along the class dimension.
            block_n: Tile size along the spatial dimension.
            use_fp64: Whether to accumulate in ``float64``.
        """
        b = tl.program_id(0)
        tile_idx = tl.program_id(1)
        acc_dtype: tl.constexpr = tl.float64 if use_fp64 else tl.float32

        c_offs = tl.arange(0, block_c)
        c_mask = c_offs < num_classes
        c_offs_i64 = c_offs.to(tl.int64)
        c_i64 = tl.cast(num_classes, tl.int64)
        n_i64 = tl.cast(num_voxels, tl.int64)
        n_offs = tile_idx.to(tl.int64) * block_n + tl.arange(0, block_n).to(tl.int64)
        n_mask = n_offs < n_i64
        cn_mask = c_mask[:, None] & n_mask[None, :]

        b_in_base = b.to(tl.int64) * c_i64 * n_i64
        b_tgt_base = b.to(tl.int64) * n_i64

        y_raw = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0)
        y_i64 = y_raw.to(tl.int64)
        y_valid = (y_i64 >= 0) & (y_i64 < c_i64)
        y = tl.where(y_valid, y_i64, 0).to(tl.int32)
        g = tl.load(gamma_ptr + b * num_classes + y, mask=n_mask, other=0.0).to(acc_dtype)

        x = tl.load(
            input_ptr + b_in_base + c_offs_i64[:, None] * n_i64 + n_offs[None, :],
            mask=cn_mask,
            other=-float("inf"),
        ).to(acc_dtype)

        m_val = tl.max(x, axis=0)
        m_val = tl.where(n_mask, m_val, 0.0)
        exp_x = _exp_val(x - m_val[None, :], use_fp64)
        sum_exp = tl.sum(exp_x, axis=0)
        sum_exp = tl.where(n_mask, sum_exp, 1.0)
        p = exp_x / sum_exp[None, :]

        m_yc = tl.load(
            dist_ptr + y[None, :] * num_classes + c_offs[:, None],
            mask=cn_mask,
            other=0.0,
        ).to(acc_dtype)
        d = tl.sum(m_yc * p, axis=0)

        grad = g[None, :] * p * (m_yc - d[None, :])
        tl.store(
            grad_ptr + b_in_base + c_offs_i64[:, None] * n_i64 + n_offs[None, :],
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
        err_ptr,
        num_classes,
        num_voxels,
        num_chunks,
        block_n: tl.constexpr,
        is_gdl: tl.constexpr,
        use_fp64: tl.constexpr,
    ):
        """Fused streaming forward pass for arbitrary ``num_classes > 16`` with O(1) register pressure.

        Args:
            input_ptr: Pointer to contiguous ``(B, C, N)`` logit tensor.
            target_ptr: Pointer to contiguous ``(B, N)`` integer target tensor.
            dist_ptr: Pointer to contiguous ``(C, C)`` class distance matrix.
            out_a_ptr: Zero-initialized (GDL) or uninitialized (default) per-chunk output buffer.
            out_b_ptr: Zero-initialized (GDL) or uninitialized (default) per-chunk output buffer.
            err_ptr: Pointer to a single ``int32`` error flag set to 1 if any target label is out of bounds.
            num_classes: Number of classes ``C``.
            num_voxels: Flattened spatial size ``N``.
            num_chunks: Number of persistent chunks per batch element.
            block_n: Tile size along the spatial dimension.
            is_gdl: Whether GDL class-volume weighting is active.
            use_fp64: Whether to accumulate in ``float64``.
        """
        b = tl.program_id(0)
        chunk_id = tl.program_id(1)
        acc_dtype: tl.constexpr = tl.float64 if use_fp64 else tl.float32

        c_i64 = tl.cast(num_classes, tl.int64)
        n_i64 = tl.cast(num_voxels, tl.int64)
        num_tiles = tl.cdiv(num_voxels, block_n)
        b_in_base = b.to(tl.int64) * c_i64 * n_i64
        b_tgt_base = b.to(tl.int64) * n_i64
        out_base = (b.to(tl.int64) * num_chunks + chunk_id) * c_i64
        neg_inf = float("-inf")

        if not is_gdl:
            tp_acc = tl.zeros((), dtype=acc_dtype)
            err_acc = tl.zeros((), dtype=acc_dtype)

        for tile_idx in range(chunk_id, num_tiles, num_chunks):
            n_offs = tile_idx.to(tl.int64) * block_n + tl.arange(0, block_n).to(tl.int64)
            n_mask = n_offs < n_i64

            y_raw = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0)
            y_i64 = y_raw.to(tl.int64)
            y_valid = (y_i64 >= 0) & (y_i64 < c_i64)
            if tl.max((n_mask & (~y_valid)).to(tl.int32), axis=0) > 0:
                tl.store(err_ptr, 1)
            y = tl.where(y_valid, y_i64, 0).to(tl.int32)

            # Online softmax + Wasserstein distance in a single pass over channels,
            # guarding -inf prefixes so (-inf) - (-inf) never produces NaN.
            m_val = tl.full((block_n,), neg_inf, dtype=acc_dtype)
            l_val = tl.zeros((block_n,), dtype=acc_dtype)
            w_val = tl.zeros((block_n,), dtype=acc_dtype)

            for c in range(num_classes):
                x_c = tl.load(input_ptr + b_in_base + c * n_i64 + n_offs, mask=n_mask, other=neg_inf).to(acc_dtype)
                m_new = tl.maximum(m_val, x_c)
                is_neg_inf = m_new == neg_inf
                m_diff = tl.where(is_neg_inf, neg_inf, m_val - m_new)
                x_diff = tl.where(is_neg_inf, neg_inf, x_c - m_new)
                scale = _exp_val(m_diff, use_fp64)
                p_unnorm = _exp_val(x_diff, use_fp64)
                l_val = l_val * scale + p_unnorm
                m_yc = tl.load(dist_ptr + y * num_classes + c, mask=n_mask, other=0.0).to(acc_dtype)
                w_val = w_val * scale + m_yc * p_unnorm
                m_val = m_new

            d = w_val / l_val

            if is_gdl:
                for c0 in range(0, num_classes, 32):
                    c_offs = c0 + tl.arange(0, 32)
                    c_mask = c_offs < num_classes
                    eq = (y[None, :] == c_offs[:, None]) & (c_mask[:, None] & n_mask[None, :])
                    v_tile = tl.sum(eq.to(acc_dtype), axis=1)
                    s_tile = tl.sum(tl.where(eq, d[None, :], 0.0), axis=1)
                    v_prev = tl.load(out_a_ptr + out_base + c_offs, mask=c_mask, other=0.0)
                    s_prev = tl.load(out_b_ptr + out_base + c_offs, mask=c_mask, other=0.0)
                    tl.store(out_a_ptr + out_base + c_offs, v_prev + v_tile, mask=c_mask)
                    tl.store(out_b_ptr + out_base + c_offs, s_prev + s_tile, mask=c_mask)
            else:
                is_fg = (y != 0) & n_mask
                tp_acc += tl.sum(tl.where(is_fg, 1.0 - d, 0.0), axis=0)
                err_acc += tl.sum(tl.where(n_mask, d, 0.0), axis=0)

        if not is_gdl:
            out_idx = b.to(tl.int64) * num_chunks + chunk_id
            tl.store(out_a_ptr + out_idx, tp_acc)
            tl.store(out_b_ptr + out_idx, err_acc)

    @triton.jit
    def _wdice_bwd_stream_kernel(
        input_ptr,
        target_ptr,
        dist_ptr,
        gamma_ptr,
        grad_ptr,
        num_classes,
        num_voxels,
        block_n: tl.constexpr,
        use_fp64: tl.constexpr,
    ):
        """Fused streaming backward pass for arbitrary ``num_classes > 16`` with O(1) register pressure.

        Args:
            input_ptr: Pointer to contiguous ``(B, C, N)`` logit tensor.
            target_ptr: Pointer to contiguous ``(B, N)`` integer target tensor.
            dist_ptr: Pointer to contiguous ``(C, C)`` class distance matrix.
            gamma_ptr: Pointer to contiguous ``(B, C)`` per-class upstream gradient weights.
            grad_ptr: Output pointer for ``(B, C, N)`` input gradients.
            num_classes: Number of classes ``C``.
            num_voxels: Flattened spatial size ``N``.
            block_n: Tile size along the spatial dimension.
            use_fp64: Whether to accumulate in ``float64``.
        """
        b = tl.program_id(0)
        tile_idx = tl.program_id(1)
        acc_dtype: tl.constexpr = tl.float64 if use_fp64 else tl.float32

        c_i64 = tl.cast(num_classes, tl.int64)
        n_i64 = tl.cast(num_voxels, tl.int64)
        n_offs = tile_idx.to(tl.int64) * block_n + tl.arange(0, block_n).to(tl.int64)
        n_mask = n_offs < n_i64
        b_in_base = b.to(tl.int64) * c_i64 * n_i64
        b_tgt_base = b.to(tl.int64) * n_i64
        neg_inf = float("-inf")

        y_raw = tl.load(target_ptr + b_tgt_base + n_offs, mask=n_mask, other=0)
        y_i64 = y_raw.to(tl.int64)
        y_valid = (y_i64 >= 0) & (y_i64 < c_i64)
        y = tl.where(y_valid, y_i64, 0).to(tl.int32)
        g = tl.load(gamma_ptr + b * num_classes + y, mask=n_mask, other=0.0).to(acc_dtype)

        # Pass 1: online softmax + Wasserstein distance, guarding -inf prefixes
        m_val = tl.full((block_n,), neg_inf, dtype=acc_dtype)
        l_val = tl.zeros((block_n,), dtype=acc_dtype)
        w_val = tl.zeros((block_n,), dtype=acc_dtype)

        for c in range(num_classes):
            x_c = tl.load(input_ptr + b_in_base + c * n_i64 + n_offs, mask=n_mask, other=neg_inf).to(acc_dtype)
            m_new = tl.maximum(m_val, x_c)
            is_neg_inf = m_new == neg_inf
            m_diff = tl.where(is_neg_inf, neg_inf, m_val - m_new)
            x_diff = tl.where(is_neg_inf, neg_inf, x_c - m_new)
            scale = _exp_val(m_diff, use_fp64)
            p_unnorm = _exp_val(x_diff, use_fp64)
            l_val = l_val * scale + p_unnorm
            m_yc = tl.load(dist_ptr + y * num_classes + c, mask=n_mask, other=0.0).to(acc_dtype)
            w_val = w_val * scale + m_yc * p_unnorm
            m_val = m_new

        d = w_val / l_val
        inv_l = 1.0 / l_val

        # Pass 2: compute and store grad_input
        for c in range(num_classes):
            x_c = tl.load(input_ptr + b_in_base + c * n_i64 + n_offs, mask=n_mask, other=neg_inf).to(acc_dtype)
            p_c = _exp_val(x_c - m_val, use_fp64) * inv_l
            m_yc = tl.load(dist_ptr + y * num_classes + c, mask=n_mask, other=0.0).to(acc_dtype)
            grad_c = g * p_c * (m_yc - d)
            tl.store(
                grad_ptr + b_in_base + c * n_i64 + n_offs,
                grad_c.to(grad_ptr.dtype.element_ty),
                mask=n_mask,
            )


def _pytorch_reference_forward(
    flat_input: torch.Tensor,
    flat_target: torch.Tensor,
    dist_matrix: torch.Tensor,
    is_gdl: bool,
    reduction: str,
    smooth_nr: float,
    smooth_dr: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Differentiable PyTorch reference forward used for higher-order gradient computation.

    Args:
        flat_input: Contiguous ``(B, C, N)`` logit tensor.
        flat_target: Contiguous ``(B, N)`` integer target tensor.
        dist_matrix: Contiguous ``(C, C)`` class distance matrix on the same device.
        is_gdl: Whether GDL class-volume weighting is active.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
        smooth_nr: Numerator smoothing constant.
        smooth_dr: Denominator smoothing constant.
        out_dtype: Expected output dtype.

    Returns:
        Reduced or per-batch Wasserstein Dice loss tensor retaining full autograd graph.

    Raises:
        ValueError: When ``reduction`` is not one of ``"mean"``, ``"sum"``, or ``"none"``.
    """
    batch_size, num_classes, num_voxels = flat_input.shape
    tgt = flat_target.long()
    probs = F.softmax(flat_input, dim=1)

    # Gather per-voxel distance rows: (B, C, N)
    m_ext = dist_matrix.unsqueeze(0).unsqueeze(3).expand(batch_size, num_classes, num_classes, num_voxels)
    tgt_ext = tgt.unsqueeze(1).expand(batch_size, num_classes, num_voxels).unsqueeze(1)
    m_gathered = torch.gather(m_ext, dim=1, index=tgt_ext).squeeze(1)
    wass_dist_map = torch.sum(m_gathered * probs, dim=1)  # (B, N)

    if is_gdl:
        one_hot_t = F.one_hot(tgt, num_classes=num_classes).permute(0, 2, 1).float()
        volumes = one_hot_t.sum(dim=2)  # (B, C)
        alpha = 1.0 / (volumes + 1.0)
        alpha_ext = torch.gather(alpha.unsqueeze(2).expand(batch_size, num_classes, num_voxels), 1, tgt.unsqueeze(1))
        alpha_ext = alpha_ext.squeeze(1)
        true_pos = torch.sum(alpha_ext * (1.0 - wass_dist_map), dim=1)
        denom = torch.sum(alpha_ext * (2.0 - wass_dist_map), dim=1)
    else:
        alpha = torch.ones((batch_size, num_classes), device=flat_input.device, dtype=torch.float32)
        alpha[:, 0] = 0.0
        alpha_ext = torch.gather(alpha.unsqueeze(2).expand(batch_size, num_classes, num_voxels), 1, tgt.unsqueeze(1))
        alpha_ext = alpha_ext.squeeze(1)
        true_pos = torch.sum(alpha_ext * (1.0 - wass_dist_map), dim=1)
        all_error = torch.sum(wass_dist_map, dim=1)
        denom = 2.0 * true_pos + all_error

    wass_dice = (2.0 * true_pos + smooth_nr) / (denom + smooth_dr)
    wass_dice_loss = 1.0 - wass_dice

    if reduction == LossReduction.MEAN.value:
        return torch.mean(wass_dice_loss).to(out_dtype)
    if reduction == LossReduction.SUM.value:
        return torch.sum(wass_dice_loss).to(out_dtype)
    if reduction == LossReduction.NONE.value:
        return wass_dice_loss.to(out_dtype)
    raise ValueError(f'Unsupported reduction: {reduction}, available options are ["mean", "sum", "none"].')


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
        """Execute fused Triton forward pass and save tensors for backward.

        Args:
            ctx: Autograd context object.
            flat_input: Contiguous CUDA tensor of shape ``(B, C, N)``.
            flat_target: Contiguous CUDA integer tensor of shape ``(B, N)``.
            dist_matrix: Contiguous CUDA tensor of shape ``(C, C)`` in accumulation dtype.
            is_gdl: Whether GDL class-volume weighting is active.
            reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
            smooth_nr: Numerator smoothing constant.
            smooth_dr: Denominator smoothing constant.
            use_fp64: Whether to accumulate in ``float64``.
            out_dtype: Output tensor dtype.

        Returns:
            Scalar loss tensor for ``"mean"``/``"sum"`` or ``(B,)`` tensor for ``"none"``.

        Raises:
            IndexError: When any target label is outside ``[0, C - 1]``.
            ValueError: When ``reduction`` is not one of ``"mean"``, ``"sum"``, or ``"none"``.
        """
        batch_size, num_classes, num_voxels = flat_input.shape
        device = flat_input.device
        acc_dtype = torch.float64 if use_fp64 else torch.float32

        with torch.cuda.device(device):
            err_flag = torch.zeros((), device=device, dtype=torch.int32)

            if num_classes <= _MAX_2D_CLASSES:
                block_c = max(2, triton.next_power_of_2(num_classes))
                block_n = 256 if (block_c >= 16 or use_fp64) else 512
                num_tiles = triton.cdiv(num_voxels, block_n)
                num_chunks = min(num_tiles, _MAX_CHUNKS)

                if is_gdl:
                    out_a = torch.empty((batch_size, num_chunks, num_classes), device=device, dtype=acc_dtype)
                    out_b = torch.empty((batch_size, num_chunks, num_classes), device=device, dtype=acc_dtype)
                else:
                    out_a = torch.empty((batch_size, num_chunks), device=device, dtype=acc_dtype)
                    out_b = torch.empty((batch_size, num_chunks), device=device, dtype=acc_dtype)

                _wdice_fwd_2d_kernel[(batch_size, num_chunks)](
                    flat_input,
                    flat_target,
                    dist_matrix,
                    out_a,
                    out_b,
                    err_flag,
                    num_classes=num_classes,
                    num_voxels=num_voxels,
                    num_chunks=num_chunks,
                    block_c=block_c,
                    block_n=block_n,
                    is_gdl=is_gdl,
                    use_fp64=use_fp64,
                )
            else:
                block_n = 256 if use_fp64 else 512
                num_tiles = triton.cdiv(num_voxels, block_n)
                num_chunks = min(num_tiles, _MAX_CHUNKS)

                if is_gdl:
                    out_a = torch.zeros((batch_size, num_chunks, num_classes), device=device, dtype=acc_dtype)
                    out_b = torch.zeros((batch_size, num_chunks, num_classes), device=device, dtype=acc_dtype)
                else:
                    out_a = torch.empty((batch_size, num_chunks), device=device, dtype=acc_dtype)
                    out_b = torch.empty((batch_size, num_chunks), device=device, dtype=acc_dtype)

                _wdice_fwd_stream_kernel[(batch_size, num_chunks)](
                    flat_input,
                    flat_target,
                    dist_matrix,
                    out_a,
                    out_b,
                    err_flag,
                    num_classes=num_classes,
                    num_voxels=num_voxels,
                    num_chunks=num_chunks,
                    block_n=block_n,
                    is_gdl=is_gdl,
                    use_fp64=use_fp64,
                )

            if not torch.cuda.is_current_stream_capturing() and err_flag.item() != 0:
                raise IndexError(f"Target labels out of bounds for {num_classes} classes.")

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
                alpha = torch.ones((batch_size, num_classes), device=device, dtype=acc_dtype)
                alpha[:, 0] = 0.0

            numer = 2.0 * true_pos + smooth_nr
            q = denom + smooth_dr
            wass_dice_loss = 1.0 - (numer / q)

        ctx.save_for_backward(flat_input, flat_target, dist_matrix, alpha, numer, q)
        ctx.is_gdl = is_gdl
        ctx.reduction = reduction
        ctx.smooth_nr = smooth_nr
        ctx.smooth_dr = smooth_dr
        ctx.use_fp64 = use_fp64
        ctx.out_dtype = out_dtype

        if reduction == LossReduction.MEAN.value:
            return torch.mean(wass_dice_loss).to(out_dtype)
        if reduction == LossReduction.SUM.value:
            return torch.sum(wass_dice_loss).to(out_dtype)
        if reduction == LossReduction.NONE.value:
            return wass_dice_loss.to(out_dtype)
        raise ValueError(f'Unsupported reduction: {reduction}, available options are ["mean", "sum", "none"].')

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute input gradients via fused Triton backward kernels or differentiable PyTorch fallback.

        When ``torch.is_grad_enabled()`` is True (e.g., ``create_graph=True`` for higher-order
        derivatives), falls back to differentiable PyTorch operations so the returned gradient
        retains its autograd graph.

        Args:
            ctx: Autograd context with saved forward tensors and configuration.
            grad_output: Upstream gradient tensor matching the forward output shape.

        Returns:
            Tuple of gradients matching the ``forward`` arguments (only ``flat_input`` has a gradient).
        """
        flat_input, flat_target, dist_matrix, alpha, numer, q = ctx.saved_tensors

        if torch.is_grad_enabled():
            with torch.enable_grad():
                loss = _pytorch_reference_forward(
                    flat_input,
                    flat_target,
                    dist_matrix,
                    ctx.is_gdl,
                    ctx.reduction,
                    ctx.smooth_nr,
                    ctx.smooth_dr,
                    ctx.out_dtype,
                )
                (grad_input,) = torch.autograd.grad(loss, flat_input, grad_outputs=grad_output, create_graph=True)
            return grad_input, None, None, None, None, None, None, None, None

        batch_size, num_classes, num_voxels = flat_input.shape
        acc_dtype = torch.float64 if ctx.use_fp64 else torch.float32

        with torch.cuda.device(flat_input.device):
            g_out = grad_output.to(acc_dtype)
            if ctx.reduction == LossReduction.MEAN.value:
                g_b = (g_out / batch_size).expand(batch_size)
            elif ctx.reduction == LossReduction.SUM.value:
                g_b = g_out.expand(batch_size)
            else:
                g_b = g_out

            inv_q = 1.0 / q
            n_over_q2 = numer * (inv_q * inv_q)
            if ctx.is_gdl:
                gamma = (g_b * (2.0 * inv_q - n_over_q2)).unsqueeze(1) * alpha
            else:
                gamma = g_b.unsqueeze(1) * (
                    2.0 * alpha * inv_q.unsqueeze(1) + n_over_q2.unsqueeze(1) * (1.0 - 2.0 * alpha)
                )
            gamma = gamma.contiguous()

            grad_input = torch.empty_like(flat_input)

            if num_classes <= _MAX_2D_CLASSES:
                block_c = max(2, triton.next_power_of_2(num_classes))
                block_n = 256 if (block_c >= 16 or ctx.use_fp64) else 512
                num_tiles = triton.cdiv(num_voxels, block_n)
                _wdice_bwd_2d_kernel[(batch_size, num_tiles)](
                    flat_input,
                    flat_target,
                    dist_matrix,
                    gamma,
                    grad_input,
                    num_classes=num_classes,
                    num_voxels=num_voxels,
                    block_c=block_c,
                    block_n=block_n,
                    use_fp64=ctx.use_fp64,
                )
            else:
                block_n = 256 if ctx.use_fp64 else 512
                num_tiles = triton.cdiv(num_voxels, block_n)
                _wdice_bwd_stream_kernel[(batch_size, num_tiles)](
                    flat_input,
                    flat_target,
                    dist_matrix,
                    gamma,
                    grad_input,
                    num_classes=num_classes,
                    num_voxels=num_voxels,
                    block_n=block_n,
                    use_fp64=ctx.use_fp64,
                )

        return grad_input, None, None, None, None, None, None, None, None


def _triton_generalized_wasserstein_dice_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    dist_matrix: torch.Tensor,
    weighting_mode: str = "default",
    reduction: str = "mean",
    smooth_nr: float = 1e-5,
    smooth_dr: float = 1e-5,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute GeneralizedWassersteinDiceLoss using fused Triton CUDA kernels.

    Args:
        input: CUDA logit tensor of shape ``(B, C, *spatial)`` with floating-point dtype
            (``float16``, ``bfloat16``, ``float32``, or ``float64``).
        target: CUDA integer label tensor of shape ``(B, *spatial)`` or ``(B, 1, *spatial)``
            with values in ``[0, C - 1]`` and dtype in
            ``(uint8, int8, int16, int32, int64)``.
        dist_matrix: Square ``(C, C)`` class distance matrix with ``requires_grad=False``.
            If ``dist_matrix.dtype == torch.float64`` or ``input.dtype == torch.float64``,
            accumulation is performed in ``float64`` to preserve promoted precision.
        weighting_mode: Class weighting mode, either ``"default"`` or ``"GDL"``.
        reduction: Loss reduction mode: ``"mean"``, ``"sum"``, or ``"none"``.
        smooth_nr: Small constant added to the numerator to avoid zero.
        smooth_dr: Small constant added to the denominator to avoid division by zero.
        out_dtype: Optional output dtype; defaults to the promoted dtype of ``input``,
            ``dist_matrix``, and ``torch.float32``.

    Returns:
        Reduced loss scalar (for ``"mean"`` or ``"sum"``) or per-batch loss tensor of
        shape ``(B,)`` (for ``"none"``) on ``input.device`` with dtype ``out_dtype``.
        Supports both first-order gradients (via fused Triton backward kernels) and
        higher-order gradients when ``create_graph=True`` (via differentiable PyTorch fallback).

    Raises:
        IndexError: When any target label is outside ``[0, C - 1]``.
        ValueError: When ``reduction`` is not one of ``"mean"``, ``"sum"``, or ``"none"``.
    """
    use_fp64 = input.dtype == torch.float64 or dist_matrix.dtype == torch.float64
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
