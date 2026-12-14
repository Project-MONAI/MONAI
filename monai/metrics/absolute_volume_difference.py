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

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from monai.config import TensorOrList
from monai.metrics.utils import do_metric_reduction, ignore_background, prepare_spacing
from monai.utils import MetricReduction

from .metric import CumulativeIterationMetric

__all__ = ["AbsoluteVolumeDifferenceMetric", "compute_absolute_volume_difference"]


class AbsoluteVolumeDifferenceMetric(CumulativeIterationMetric):
    """
    Compute the Absolute Volume Difference (AVD) between predicted and ground-truth
    segmentation masks.

    AVD measures the absolute difference in the number of foreground voxels between
    prediction and ground truth, per class.  It is particularly useful for small-object
    segmentation (e.g. retinal fluid in OCT volumes) where Dice score is known to be
    overly sensitive to volume size and does not directly reflect volume discrepancies.

    .. note::
        For 2D inputs this computes the difference in foreground **areas** rather than
        volumes.  By default (``spacing=None``), the returned values are raw voxel/pixel
        counts.  When ``spacing`` is provided via ``metric(y_pred, y, spacing=...)``,
        each sample's difference is scaled by its voxel volume (or pixel area in 2D) to
        express results in physical units.  Pass the effective spacing of the evaluated
        tensors (e.g. after resampling with ``Spacingd``, not the original header
        ``pixdim``); for spacings in mm, dividing 3D AVD in mm^3 by 1000 yields mL.

    Reference:
        Bogunovic et al. (2019). RETOUCH: The Retinal OCT Fluid Detection and
        Segmentation Benchmark and Challenge.
        IEEE Transactions on Medical Imaging, 38(8), 1858-1874.
        https://ieeexplore.ieee.org/document/8653407

    The inputs ``y_pred`` and ``y`` are expected to be binarized one-hot tensors with
    shape BCHW[D].  If they contain continuous values (e.g. sigmoid outputs), binarize
    them first with a suitable threshold transform.

    The typical execution steps of this metric class follow
    :py:class:`monai.metrics.metric.Cumulative`.

    Example:

    .. code-block:: python

        import torch
        from monai.metrics import AbsoluteVolumeDifferenceMetric

        batch_size, n_classes = 4, 3
        y_pred = torch.randint(0, 2, (batch_size, n_classes, 64, 64, 32)).float()
        y      = torch.randint(0, 2, (batch_size, n_classes, 64, 64, 32)).float()

        metric = AbsoluteVolumeDifferenceMetric(include_background=False)
        metric(y_pred, y)                 # accumulate
        result = metric.aggregate()       # shape: (n_classes - 1,) after mean reduction
        metric.reset()

    Args:
        include_background: whether to include AVD computation on the first channel
            (index 0), which is by convention assumed to be background.  Defaults to
            ``True``.  Set to ``False`` when the background class dominates and you only
            care about foreground classes (e.g. fluid sub-types in OCT).
        reduction: defines how to aggregate per-batch-per-class results.  Available
            modes are enumerated in :py:class:`monai.utils.enums.MetricReduction`.
            Defaults to ``"mean"``.
        get_not_nans: if ``True``, :meth:`aggregate` returns ``(metric, not_nans)``
            where ``not_nans`` counts the number of valid (non-NaN) values.
            Defaults to ``False``.
        ignore_empty: if ``True``, cases where the ground-truth channel is entirely
            empty (zero voxels) are excluded from aggregation by setting their value
            to ``NaN``.  If ``False``, the raw absolute difference (equal to the
            predicted volume for that class) is returned.  Defaults to ``True``.
    """

    def __init__(
        self,
        include_background: bool = True,
        reduction: MetricReduction | str = MetricReduction.MEAN,
        get_not_nans: bool = False,
        ignore_empty: bool = True,
    ) -> None:
        super().__init__()
        self.include_background = include_background
        self.reduction = reduction
        self.get_not_nans = get_not_nans
        self.ignore_empty = ignore_empty

    def _compute_list(
        self, y_pred: TensorOrList, y: TensorOrList | None = None, **kwargs: Any
    ) -> torch.Tensor | list[torch.Tensor | Sequence[torch.Tensor]]:
        """
        Execute AVD computation for a list/tuple of channel-first tensors, splitting
        per-sample ``spacing`` rows across samples when provided.

        Args:
            y_pred: list/tuple of channel-first prediction tensors (or batch-first tensor
                when ``y`` is a list/tuple).
            y: list/tuple of channel-first ground-truth tensors (or batch-first tensor).
            kwargs: additional keyword arguments such as ``spacing``.

        Returns:
            Batch-first tensor of per-sample, per-class AVD values.

        Raises:
            ValueError: when ``y_pred`` and ``y`` lengths differ, when per-sample ``spacing``
                outer length does not match the number of samples, or when ``spacing`` is invalid.
        """
        spacing = kwargs.get("spacing")
        if spacing is None or y is None or len(y_pred) == 0:
            return super()._compute_list(y_pred=y_pred, y=y, **kwargs)

        normalized = _normalize_spacing(spacing)
        if isinstance(normalized, list) and isinstance(normalized[0], list):
            if len(y_pred) != len(y):
                raise ValueError(f"y_pred and y should have the same length, got {len(y_pred)} and {len(y)}.")
            if len(normalized) != len(y_pred):
                raise ValueError(
                    "if `spacing` is a sequence of sequences, "
                    f"the outer sequence should have same length as batch size ({len(y_pred)}), got {spacing}."
                )
            ret = [
                self._compute_tensor(p.detach().unsqueeze(0), y_.detach().unsqueeze(0), **{**kwargs, "spacing": sp})
                for p, y_, sp in zip(y_pred, y, normalized)
            ]
            return torch.cat(ret, dim=0)

        return super()._compute_list(y_pred=y_pred, y=y, **{**kwargs, "spacing": normalized})

    def _compute_tensor(  # type: ignore[override]
        self, y_pred: torch.Tensor, y: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        """
        Args:
            y_pred: binarized prediction tensor, shape BCHW[D].
            y: binarized ground-truth tensor, shape BCHW[D].
            kwargs: additional parameters, e.g. ``spacing`` passed to
                :py:func:`compute_absolute_volume_difference`.

        Raises:
            ValueError: when ``y_pred`` has fewer than three dimensions.
        """
        if y_pred.ndimension() < 3:
            raise ValueError(
                f"y_pred should have at least 3 dimensions (batch, channel, spatial), got {y_pred.ndimension()}."
            )
        return compute_absolute_volume_difference(
            y_pred=y_pred,
            y=y,
            include_background=self.include_background,
            ignore_empty=self.ignore_empty,
            spacing=kwargs.get("spacing"),
        )

    def aggregate(
        self, reduction: MetricReduction | str | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Execute reduction logic for the accumulated AVD values.

        Args:
            reduction: optional override for the reduction mode set at construction.
        """
        data = self.get_buffer()
        if not isinstance(data, torch.Tensor):
            raise ValueError("the data to aggregate must be a PyTorch Tensor.")

        f, not_nans = do_metric_reduction(data, reduction or self.reduction)
        return (f, not_nans) if self.get_not_nans else f


def _normalize_spacing(spacing: Any) -> float | list[float] | list[list[float]]:
    """
    Normalize scalar, sequence, or NumPy spacing values into plain Python floats/lists.

    Args:
        spacing: pixel/voxel spacing as a numeric scalar, 1D sequence/array of spatial spacings,
            or 2D sequence/array of per-sample spatial spacings.

    Returns:
        Normalized Python ``float``, ``list[float]``, or ``list[list[float]]``.

    Raises:
        ValueError: when ``spacing`` is empty, boolean, string/bytes, higher than 2D, mixes
            incompatible element types, or has an unsupported type.
    """
    if isinstance(spacing, (bool, np.bool_)):
        raise ValueError(f"spacing must be positive numeric values, got {spacing}.")
    if isinstance(spacing, (str, bytes)):
        raise ValueError(
            f"`spacing` should either be a number, a sequence of numbers or a sequence of sequences, got {spacing}."
        )
    if isinstance(spacing, np.ndarray):
        if spacing.dtype == np.bool_:
            raise ValueError(f"spacing must be positive numeric values, got {spacing}.")
        if spacing.ndim == 0:
            return _normalize_spacing(spacing.item())
        if spacing.size == 0:
            raise ValueError("spacing must not be empty.")
        if spacing.ndim > 2:
            raise ValueError(f"spacing array must be 0D, 1D, or 2D, got {spacing.ndim}D.")
        return _normalize_spacing(spacing.tolist())
    if isinstance(spacing, (int, float, np.number)):
        return float(spacing)
    if isinstance(spacing, Sequence):
        if len(spacing) == 0:
            raise ValueError("spacing must not be empty.")
        items = [_normalize_spacing(x) for x in spacing]
        if all(isinstance(x, float) for x in items):
            return items  # type: ignore[return-value]
        if all(isinstance(x, list) and all(isinstance(v, float) for v in x) for x in items):
            return items  # type: ignore[return-value]
        raise ValueError(f"if `spacing` is a sequence, its elements should be of same type, got {spacing}.")
    raise ValueError(
        f"`spacing` should either be a number, a sequence of numbers or a sequence of sequences, got {spacing}."
    )


def _compute_voxel_volumes(
    spacing: int | float | np.ndarray | Sequence[int | float | np.ndarray | Sequence[int | float]],
    batch_size: int,
    img_dim: int,
) -> list[float]:
    """
    Resolve per-sample voxel volume (or 2D pixel area) scaling factors from ``spacing``.

    Args:
        spacing: pixel/voxel spacing as a positive scalar (isotropic for all samples), a 1D
            sequence/array of length ``img_dim`` shared across the batch, or a 2D sequence/array
            of shape ``(batch_size, img_dim)`` with one spacing sequence per sample.
        batch_size: number of samples along the batch dimension (``B``).
        img_dim: number of spatial dimensions per sample (``y_pred.ndim - 2``).

    Returns:
        List of length ``batch_size`` containing positive finite physical voxel volumes (or
        pixel areas in 2D), ordered to match the batch axis ``0 .. batch_size - 1``.

    Raises:
        ValueError: when ``spacing`` is empty, boolean, non-positive, non-finite, has
            unsupported element types, or does not match ``batch_size`` / ``img_dim``.
    """
    normalized = _normalize_spacing(spacing)
    spacing_list = prepare_spacing(spacing=normalized, batch_size=batch_size, img_dim=img_dim)
    voxel_volumes: list[float] = []
    for item in spacing_list:
        if item is None:
            voxel_volumes.append(1.0)
        elif isinstance(item, (int, float, np.number)):
            val = float(item)
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"spacing must contain positive finite values, got {item}.")
            voxel_volumes.append(val**img_dim)
        else:
            arr = np.asarray(item, dtype=np.float64)
            if np.any(~np.isfinite(arr)) or np.any(arr <= 0):
                raise ValueError(f"spacing must contain positive finite values, got {item}.")
            voxel_volumes.append(float(np.prod(arr)))
    return voxel_volumes


def compute_absolute_volume_difference(
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = True,
    ignore_empty: bool = True,
    spacing: int | float | np.ndarray | Sequence[int | float | np.ndarray | Sequence[int | float]] | None = None,
) -> torch.Tensor:
    """
    Compute the Absolute Volume Difference (AVD) for a batch of segmentation predictions.

    AVD is defined per class as::

        AVD_c = | sum_{spatial}(y_pred_c) - sum_{spatial}(y_c) | * voxel_volume

    where ``voxel_volume`` is ``1`` when ``spacing=None`` (raw voxel/pixel counts) or the
    product of the spatial voxel/pixel spacings when ``spacing`` is specified.

    Args:
        y_pred: binarized prediction tensor with shape BCHW[D].
        y: binarized ground-truth tensor with shape BCHW[D].
        include_background: whether to include the first channel (background).
            Defaults to ``True``.
        ignore_empty: if ``True``, entries where the ground-truth channel contains no
            foreground voxels are set to ``NaN`` so they are excluded during reduction.
            Defaults to ``True``.
        spacing: optional pixel/voxel spacing matching :py:func:`monai.metrics.utils.prepare_spacing`.
            May be a single positive number (isotropic for all samples), a sequence of length
            equal to the spatial dimensions, or a per-batch sequence of length ``batch_size``.
            Pass the effective spacing of the evaluated tensors (e.g. after resampling with
            ``Spacingd``, not the original header ``pixdim``). For spacings in mm, dividing 3D AVD
            in mm^3 by 1000 yields mL. Defaults to ``None`` (raw voxel/pixel counts).

    Returns:
        AVD per batch item and per class, shape ``[batch_size, num_classes]``.

    Raises:
        ValueError: when ``y_pred`` and ``y`` have different shapes or ``spacing`` is invalid.
    """
    if y_pred.ndim < 3:
        raise ValueError(f"y_pred should have at least 3 dimensions (batch, channel, spatial), got {y_pred.ndim}.")

    if not include_background:
        y_pred, y = ignore_background(y_pred=y_pred, y=y)

    if y_pred.shape != y.shape:
        raise ValueError(f"y_pred and y should have the same shape, got {y_pred.shape} and {y.shape}.")

    # sum over all spatial dimensions; keep batch (dim 0) and channel (dim 1)
    reduce_axis = list(range(2, y_pred.ndim))
    vol_pred = torch.sum(y_pred, dim=reduce_axis)  # [B, C]
    vol_true = torch.sum(y, dim=reduce_axis)  # [B, C]

    avd = torch.abs(vol_pred - vol_true)  # [B, C]

    if spacing is not None:
        voxel_volumes = _compute_voxel_volumes(spacing=spacing, batch_size=y_pred.shape[0], img_dim=y_pred.ndim - 2)
        dtype = avd.dtype if avd.is_floating_point() else torch.float32
        compute_dtype = torch.promote_types(dtype, torch.float32)
        scale = torch.as_tensor(voxel_volumes, dtype=compute_dtype, device=avd.device).unsqueeze(1)
        avd = (avd.to(compute_dtype) * scale).to(dtype)

    if ignore_empty:
        # mark cases with no ground-truth foreground as NaN
        nan_dtype = avd.dtype if avd.is_floating_point() else torch.float32
        nan_val = torch.tensor(float("nan"), dtype=nan_dtype, device=avd.device)
        avd = torch.where(vol_true > 0, avd.to(nan_dtype), nan_val)

    return avd
