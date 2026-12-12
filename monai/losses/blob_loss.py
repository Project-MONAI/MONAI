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

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import torch
from torch.nn.modules.loss import _Loss

from monai.networks import one_hot
from monai.utils import LossReduction, optional_import

scipy_ndimage, has_scipy_ndimage = optional_import("scipy.ndimage")

__all__ = ["BlobLoss"]


def _loss_has_activation(loss_fn: Callable) -> bool:
    """Return True if a MONAI-style loss callable applies its own input activation.

    Args:
        loss_fn: loss callable or ``nn.Module`` to inspect for ``sigmoid``, ``softmax``, or
            ``other_act`` attributes.

    Returns:
        ``True`` if ``loss_fn`` has any built-in input activation enabled, ``False`` otherwise.
    """
    return bool(
        getattr(loss_fn, "sigmoid", False)
        or getattr(loss_fn, "softmax", False)
        or getattr(loss_fn, "other_act", None) is not None
    )


class BlobLoss(_Loss):
    """
    Compute the Blob Loss for instance-imbalance-aware semantic segmentation.

    Standard region-overlap losses such as soft Dice evaluate all foreground voxels together, so
    large instances dominate the gradient while small lesions or objects can be missed with minimal
    penalty. Blob Loss addresses this by decomposing each foreground target channel into its
    connected components ("blobs") and combining a global loss term with an average per-blob loss:

    .. math::
        \\mathcal{L} = \\alpha \\mathcal{L}_{\\text{main}} + \\beta \\mathcal{L}_{\\text{blob}},
        \\qquad
        \\mathcal{L}_{\\text{blob}} = \\frac{1}{K} \\sum_{k=1}^{K}
        \\mathcal{L}_{\\text{base}}(p \\odot m_k, y_k)

    where :math:`y_k` is the binary mask of the :math:`k`-th connected component and :math:`m_k`
    masks out all other foreground components (:math:`m_k = 0` on components :math:`j \\neq k` and
    :math:`1` elsewhere) so predictions on other instances are not penalized as false positives
    when evaluating component :math:`k`. If a sample/channel has no foreground components, the blob
    term falls back to :math:`\\mathcal{L}_{\\text{main}}`.

    Activations (`sigmoid`, `softmax`, or `other_act`) are applied before masking so zeroing out
    other foreground components happens in probability space rather than logit space (avoiding
    ``sigmoid(0) = 0.5`` false-positive leakage on masked blobs).

    The data `input` (BNHW[D] where N is number of classes) is compared with ground truth `target`
    (BNHW[D] or B1HW[D]). Note that axis N of `input` is expected to be logits or probabilities for
    each class; if passing logits as input, set `sigmoid=True`, `softmax=True`, or specify
    `other_act`.

    The original paper:
        Kofler, F. et al. (2023) blob loss: instance imbalance aware loss functions for semantic
        segmentation. IPMI 2023. https://arxiv.org/abs/2205.08209

    Example:
        >>> import torch
        >>> from monai.losses import BlobLoss
        >>> B, C, H, W = 2, 1, 16, 16
        >>> input = torch.randn(B, C, H, W)
        >>> target = torch.zeros(B, C, H, W)
        >>> target[:, :, 2:6, 2:6] = 1.0
        >>> target[:, :, 11:13, 11:13] = 1.0
        >>> loss_fn = BlobLoss(sigmoid=True)
        >>> loss = loss_fn(input, target)
    """

    def __init__(
        self,
        include_background: bool = True,
        to_onehot_y: bool = False,
        sigmoid: bool = False,
        softmax: bool = False,
        other_act: Callable | None = None,
        squared_pred: bool = False,
        jaccard: bool = False,
        reduction: LossReduction | str = LossReduction.MEAN,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        alpha: float = 0.5,
        beta: float = 0.5,
        connectivity: int | None = None,
        main_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        blob_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        """
        Args:
            include_background: if False, channel index 0 (background category) is excluded from
                the calculation. Defaults to True.
            to_onehot_y: whether to convert ``target`` into the one-hot format using the number of
                classes inferred from ``input`` (``input.shape[1]``). Defaults to False.
            sigmoid: if True, apply a sigmoid function to the prediction. Defaults to False.
            softmax: if True, apply a softmax function to the prediction. Defaults to False.
            other_act: callable function to execute other activation layers, e.g. ``torch.tanh``.
                Defaults to ``None``.
            squared_pred: use squared predictions in the denominator of the default soft Dice/Jaccard
                formulation. Ignored when custom ``main_loss`` / ``blob_loss`` callables are supplied.
                Defaults to False.
            jaccard: compute soft Jaccard (IoU) loss instead of soft Dice loss in the default
                formulation. Defaults to False.
            reduction: {``"none"``, ``"mean"``, ``"sum"``}
                Specifies the reduction to apply to the output. Defaults to ``"mean"``.

                - ``"none"``: no reduction will be applied; returns shape ``(B, C')``.
                - ``"mean"``: the sum of the output will be divided by the number of elements.
                - ``"sum"``: the output will be summed.

            smooth_nr: small non-negative constant added to the numerator of the default soft Dice
                loss to avoid zero. Defaults to ``1e-5``.
            smooth_dr: small non-negative constant added to the denominator of the default soft Dice
                loss to avoid NaN. Defaults to ``1e-5``.
            alpha: weight for the global segmentation loss term ``L_main``. Must be non-negative and
                ``alpha + beta > 0``. Defaults to ``0.5``.
            beta: weight for the per-blob instance loss term ``L_blob``. Must be non-negative and
                ``alpha + beta > 0``. Defaults to ``0.5``.
            connectivity: maximum number of orthogonal hops to consider two foreground pixels/voxels
                connected when labeling blobs, from ``1`` to ``spatial_dims``. Defaults to ``None``,
                which uses full connectivity (8-connectivity in 2D, 26-connectivity in 3D).
            main_loss: optional callable ``(pred, target) -> Tensor`` used for the global term
                ``L_main``. It receives single-channel probability tensors of shape ``(1, 1, H, W[D])``
                after activation, one-hot conversion, and background slicing. If ``None``, soft Dice
                (or Jaccard) loss is used. Defaults to ``None``.
            blob_loss: optional callable ``(pred, target) -> Tensor`` used for each isolated blob.
                It receives masked single-channel probability tensors of shape ``(1, 1, H, W[D])``
                where all other foreground blobs are zeroed out, and must expect probabilities rather
                than logits. If ``None``, a vectorized soft Dice (or Jaccard) formulation is used.
                Defaults to ``None``.

        Raises:
            TypeError: When ``other_act``, ``main_loss``, or ``blob_loss`` is not callable, or when
                ``connectivity`` is not an integer.
            ValueError: When incompatible activation flags, negative smoothing/weights, zero total
                weight, non-positive ``connectivity``, or logit-expecting custom ``blob_loss`` are
                provided.
        """
        super().__init__(reduction=LossReduction(reduction).value)
        if other_act is not None and not callable(other_act):
            raise TypeError(f"other_act must be None or callable but is {type(other_act).__name__}.")
        if int(sigmoid) + int(softmax) + int(other_act is not None) > 1:
            raise ValueError("Incompatible values: more than 1 of [sigmoid=True, softmax=True, other_act is not None].")
        if smooth_nr < 0 or smooth_dr < 0:
            raise ValueError(f"smooth_nr and smooth_dr must be non-negative, got {smooth_nr} and {smooth_dr}.")
        if alpha < 0 or beta < 0 or (alpha + beta) <= 0:
            raise ValueError(f"alpha and beta must be non-negative with alpha + beta > 0, got {alpha} and {beta}.")
        if connectivity is not None:
            if isinstance(connectivity, bool) or not isinstance(connectivity, int):
                raise TypeError(f"connectivity must be None or int, got {type(connectivity).__name__}.")
            if connectivity < 1:
                raise ValueError(f"connectivity must be >= 1, got {connectivity}.")
        if main_loss is not None and not callable(main_loss):
            raise TypeError(f"main_loss must be None or callable but is {type(main_loss).__name__}.")
        if blob_loss is not None and not callable(blob_loss):
            raise TypeError(f"blob_loss must be None or callable but is {type(blob_loss).__name__}.")
        if blob_loss is not None and _loss_has_activation(blob_loss):
            raise ValueError(
                "`blob_loss` must operate on probabilities (sigmoid=False, softmax=False, other_act=None). "
                "Set activation flags on `BlobLoss` instead so masked-out blobs do not leak non-zero probabilities."
            )
        if main_loss is not None and (sigmoid or softmax or other_act is not None) and _loss_has_activation(main_loss):
            raise ValueError(
                "Activation is enabled on both `BlobLoss` and `main_loss`. " "Pass activation flags to `BlobLoss` only."
            )

        self.include_background = include_background
        self.to_onehot_y = to_onehot_y
        self.sigmoid = sigmoid
        self.softmax = softmax
        self.other_act = other_act
        self.squared_pred = squared_pred
        self.jaccard = jaccard
        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.connectivity = connectivity
        self.main_loss = main_loss
        self.blob_loss = blob_loss

    def _dice_loss_from_stats(self, tp: torch.Tensor, pred_o: torch.Tensor, ground_o: torch.Tensor) -> torch.Tensor:
        """Compute soft Dice or Jaccard loss from intersection and marginal sums.

        Args:
            tp: intersection sums of shape ``(B, C)`` or ``(K,)`` in ``calc_dtype``.
            pred_o: predicted marginal sums (or squared sums when ``self.squared_pred=True``)
                matching ``tp.shape`` and ``tp.dtype``.
            ground_o: target marginal sums matching ``tp.shape`` and ``tp.dtype``.

        Returns:
            Soft Dice or Jaccard loss tensor of the same shape and dtype as ``tp``.
        """
        numerator = 2.0 * tp + self.smooth_nr
        if self.jaccard:
            denominator = 2.0 * (pred_o + ground_o - tp) + self.smooth_dr
        else:
            denominator = pred_o + ground_o + self.smooth_dr
        loss: torch.Tensor = 1.0 - numerator / denominator
        return loss

    @staticmethod
    def _reduce_custom_loss(loss_val: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Reduce a custom loss callable's output to a scalar tensor.

        For voxel-wise outputs matching ``valid_mask.shape``, computes the masked mean in at least
        ``float32`` (preserving ``float64``) so low-precision ``float16``/``bfloat16`` voxel sums
        do not overflow on large volumes, then casts back to ``loss_val.dtype``.

        Args:
            loss_val: output tensor returned by ``main_loss`` or ``blob_loss`` (scalar, voxel-wise
                tensor of shape ``(1, 1, *spatial)``, or arbitrary tensor).
            valid_mask: optional binary float mask of shape ``(1, 1, *spatial)`` with ``1`` on
                valid voxels and ``0`` on masked-out foreground blobs.

        Returns:
            Scalar tensor reduced from ``loss_val`` in ``loss_val.dtype``.
        """
        if loss_val.numel() == 1:
            return loss_val.reshape(())
        if valid_mask is not None and loss_val.shape == valid_mask.shape:
            acc_dtype = torch.float32 if loss_val.dtype in (torch.float16, torch.bfloat16) else loss_val.dtype
            mask_acc = valid_mask.to(dtype=acc_dtype)
            denom = mask_acc.sum().clamp_min(1.0)
            return ((loss_val.to(dtype=acc_dtype) * mask_acc).sum() / denom).to(dtype=loss_val.dtype)
        return loss_val.mean()

    def _compute_main_loss(self, probs: torch.Tensor, target: torch.Tensor, calc_dtype: torch.dtype) -> torch.Tensor:
        """Compute the global per-(batch, channel) loss tensor of shape ``(B, C)``.

        Args:
            probs: post-activation prediction tensor of shape ``(B, C, *spatial)``.
            target: binary/one-hot target tensor of shape ``(B, C, *spatial)``.
            calc_dtype: accumulation dtype (``float32`` for ``float16``/``bfloat16`` inputs,
                otherwise matching ``probs.dtype``).

        Returns:
            Global loss tensor of shape ``(B, C)`` in ``calc_dtype``.
        """
        if self.main_loss is None:
            p_calc = probs.to(calc_dtype)
            y_calc = target.to(calc_dtype)
            spatial_axes = list(range(2, probs.dim()))
            tp = torch.sum(p_calc * y_calc, dim=spatial_axes)
            if self.squared_pred:
                pred_o = torch.sum(p_calc * p_calc, dim=spatial_axes)
                ground_o = torch.sum(y_calc * y_calc, dim=spatial_axes)
            else:
                pred_o = torch.sum(p_calc, dim=spatial_axes)
                ground_o = torch.sum(y_calc, dim=spatial_axes)
            return self._dice_loss_from_stats(tp, pred_o, ground_o)

        batch_size, num_channels = probs.shape[0], probs.shape[1]
        vals: list[torch.Tensor] = []
        for b in range(batch_size):
            for c in range(num_channels):
                loss_bc = self.main_loss(probs[b : b + 1, c : c + 1], target[b : b + 1, c : c + 1])
                vals.append(self._reduce_custom_loss(loss_bc).to(calc_dtype))
        return torch.stack(vals).reshape(batch_size, num_channels)

    def _compute_blob_loss_single(
        self, prob_bc: torch.Tensor, cc_np: np.ndarray, num_blobs: int, calc_dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute the mean per-blob loss for a single ``(batch, channel)`` probability map.

        Uses a single-pass ``scatter_add`` reduction in ``calc_dtype`` for default soft Dice/Jaccard,
        or evaluates ``self.blob_loss`` per component with other foreground blobs masked out.

        Args:
            prob_bc: post-activation probability map of shape ``(*spatial)``.
            cc_np: integer connected-component label array of shape ``(*spatial)`` with background
                ``0`` and blobs ``1..num_blobs``.
            num_blobs: number of connected foreground components (``>= 1``).
            calc_dtype: accumulation dtype (at least ``float32`` for half-precision inputs).

        Returns:
            Scalar tensor containing the mean loss across all ``num_blobs`` components in
            ``calc_dtype``.
        """
        device = prob_bc.device
        cc_tensor = torch.as_tensor(cc_np, dtype=torch.long, device=device)

        if self.blob_loss is None:
            # Vectorized single-pass soft Dice across all blobs: background (label 0) is shared by
            # every blob while foreground labels 1..K are disjoint, so scatter_add matches the exact
            # per-blob masked evaluation without allocating K copies of the volume.
            p_flat = prob_bc.reshape(-1).to(calc_dtype)
            cc_flat = cc_tensor.reshape(-1)
            zeros = torch.zeros(num_blobs + 1, dtype=calc_dtype, device=device)
            tp_all = zeros.scatter_add(0, cc_flat, p_flat)
            tp = tp_all[1:]
            if self.squared_pred:
                pred_all = zeros.scatter_add(0, cc_flat, p_flat * p_flat)
            else:
                pred_all = tp_all
            pred_o = pred_all[0] + pred_all[1:]
            counts = np.bincount(cc_np.ravel(), minlength=num_blobs + 1)[1:]
            ground_o = torch.as_tensor(counts, dtype=calc_dtype, device=device)
            return self._dice_loss_from_stats(tp, pred_o, ground_o).mean()

        p_4d = prob_bc.unsqueeze(0).unsqueeze(0)
        cc_4d = cc_tensor.unsqueeze(0).unsqueeze(0)
        fg_mask = cc_4d > 0
        per_blob_losses: list[torch.Tensor] = []
        for blob_id in range(1, num_blobs + 1):
            blob_mask = cc_4d == blob_id
            valid_mask = (~(fg_mask & ~blob_mask)).to(dtype=prob_bc.dtype)
            y_k = blob_mask.to(dtype=prob_bc.dtype)
            p_k = p_4d * valid_mask
            loss_k = self.blob_loss(p_k, y_k)
            per_blob_losses.append(self._reduce_custom_loss(loss_k, valid_mask=valid_mask).to(calc_dtype))
        return torch.stack(per_blob_losses).mean()

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input: predictions of shape ``BNHW`` (2D) or ``BNHWD`` (3D), where ``N`` is the number
                of classes.
            target: ground truth of shape ``BNHW[D]``, ``B1HW[D]``, or ``BHW[D]`` (when
                ``to_onehot_y=True``).

        Returns:
            Scalar loss tensor when ``self.reduction`` is ``"mean"`` or ``"sum"``, or a per-sample
            and per-channel loss tensor of shape ``(B, C')`` when ``self.reduction`` is ``"none"``
            (where ``C'`` reflects ``include_background``), in ``input.dtype``.

        Raises:
            ValueError: If ``input`` is not 4D or 5D, ``connectivity`` exceeds ``spatial_dims``,
                or ``self.reduction`` is not one of ``["mean", "sum", "none"]``.
            AssertionError: When ``input`` and ``target`` (after optional one-hot encoding and
                background slicing) have different shapes.
            RuntimeError: If ``beta > 0`` and ``scipy.ndimage`` is not installed.
        """
        if input.dim() not in (4, 5):
            raise ValueError(f"Only 2D (BNHW) and 3D (BNHWD) inputs are supported, got {input.dim()}D tensor.")

        spatial_dims = input.dim() - 2
        if self.connectivity is not None and self.connectivity > spatial_dims:
            raise ValueError(
                f"connectivity must be between 1 and {spatial_dims} for {spatial_dims}D inputs, got {self.connectivity}."
            )

        n_pred_ch = input.shape[1]

        if self.sigmoid:
            input = torch.sigmoid(input)

        if self.softmax:
            if n_pred_ch == 1:
                warnings.warn("single channel prediction, `softmax=True` ignored.", stacklevel=2)
            else:
                input = torch.softmax(input, dim=1)

        if self.other_act is not None:
            input = self.other_act(input)

        if self.to_onehot_y:
            if target.dim() == input.dim() - 1:
                target = target.unsqueeze(dim=1)
            if n_pred_ch == 1:
                warnings.warn("single channel prediction, `to_onehot_y=True` ignored.", stacklevel=2)
            else:
                target = one_hot(target, num_classes=n_pred_ch)

        if not self.include_background:
            if n_pred_ch == 1:
                warnings.warn("single channel prediction, `include_background=False` ignored.", stacklevel=2)
            else:
                input = input[:, 1:]
                target = target[:, 1:]

        if target.shape != input.shape:
            raise AssertionError(f"ground truth has different shape ({target.shape}) from input ({input.shape})")

        target = target.to(device=input.device, dtype=input.dtype)
        calc_dtype = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype

        main_loss_map = self._compute_main_loss(input, target, calc_dtype)

        if self.beta == 0.0:
            loss = (self.alpha * main_loss_map).to(input.dtype)
        else:
            if not has_scipy_ndimage:
                raise RuntimeError("scipy.ndimage is required for BlobLoss.")

            conn = spatial_dims if self.connectivity is None else self.connectivity
            structure = scipy_ndimage.generate_binary_structure(rank=spatial_dims, connectivity=conn)

            batch_size, num_channels = input.shape[0], input.shape[1]
            blob_vals: list[torch.Tensor] = []
            for b in range(batch_size):
                for c in range(num_channels):
                    target_np = (target[b, c].detach() > 0.5).cpu().numpy()
                    if not target_np.any():
                        blob_vals.append(main_loss_map[b, c])
                        continue
                    cc_np, num_blobs = scipy_ndimage.label(target_np, structure=structure)
                    if num_blobs == 0:
                        blob_vals.append(main_loss_map[b, c])
                    else:
                        blob_vals.append(self._compute_blob_loss_single(input[b, c], cc_np, int(num_blobs), calc_dtype))

            blob_loss_map = torch.stack(blob_vals).reshape(batch_size, num_channels)
            loss = (self.alpha * main_loss_map + self.beta * blob_loss_map).to(input.dtype)

        if self.reduction == LossReduction.MEAN.value:
            return loss.mean()
        if self.reduction == LossReduction.SUM.value:
            return loss.sum()
        if self.reduction == LossReduction.NONE.value:
            return loss
        raise ValueError(f'Unsupported reduction: {self.reduction}, available options are ["mean", "sum", "none"].')
