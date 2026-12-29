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
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from monai.config.type_definitions import DtypeLike, NdarrayOrTensor
from monai.data.meta_tensor import MetaTensor
from monai.transforms.croppad.array import SpatialPad
from monai.transforms.utils import rescale_array
from monai.transforms.utils_pytorch_numpy_unification import repeat
from monai.utils.module import optional_import
from monai.utils.type_conversion import convert_data_type, convert_to_dst_type

if TYPE_CHECKING:
    from matplotlib import pyplot as plt
else:
    plt, _ = optional_import("matplotlib", name="pyplot")

__all__ = ["matshow3d", "blend_images"]


def _extract_metatensor_pixdim(volume: Any) -> np.ndarray | None:
    """Extract a consistent 1D `pixdim` vector from a `MetaTensor` or sequence of `MetaTensor`s.

    Spacing is computed as the L2 norm of each spatial column across all spatial world-coordinate
    rows of the affine (preserving full column lengths for 2D oblique slices embedded in 3D) and
    without zero suppression so degenerate zero-spacing axes are detected rather than replaced by `1.0`.

    Args:
        volume: input volume passed to `matshow3d`, expected to be a `MetaTensor` (single or batched)
            or a non-empty sequence of `MetaTensor`s with matching spatial spacing.

    Returns:
        A 1D `np.float64` spacing array when all inputs are `MetaTensor`s with valid affines and
        matching `pixdim`, or `None` (after emitting a `UserWarning`) if `volume` is not a `MetaTensor`
        (or sequence of `MetaTensor`s), is empty, has an invalid affine, or contains differing
        `pixdim` values across items.
    """
    items: list[MetaTensor]
    if isinstance(volume, MetaTensor):
        items = [volume]
    elif isinstance(volume, (list, tuple)) and volume and all(isinstance(v, MetaTensor) for v in volume):
        items = list(volume)
    else:
        warnings.warn("aspect='pixdim' requires MetaTensor input(s); falling back to equal aspect ratio.")
        return None

    pixdims: list[np.ndarray] = []
    for v in items:
        raw_affine = v.affine
        if raw_affine is None:
            warnings.warn("MetaTensor affine is missing; falling back to equal aspect ratio.")
            return None
        if isinstance(raw_affine, torch.Tensor):
            if raw_affine.is_complex() or raw_affine.dtype == torch.bool:
                warnings.warn("MetaTensor affine must be real numeric; falling back to equal aspect ratio.")
                return None
            try:
                raw_affine_f64 = raw_affine.detach().to(device="cpu", dtype=torch.float64).numpy()
            except (TypeError, ValueError, RuntimeError, OverflowError):
                warnings.warn("MetaTensor affine is not numeric; falling back to equal aspect ratio.")
                return None
        else:
            try:
                raw_affine_np = np.asarray(convert_data_type(raw_affine, output_type=np.ndarray, wrap_sequence=True)[0])
            except (TypeError, ValueError, OverflowError):
                warnings.warn("MetaTensor affine is not numeric; falling back to equal aspect ratio.")
                return None
            if not (np.issubdtype(raw_affine_np.dtype, np.floating) or np.issubdtype(raw_affine_np.dtype, np.integer)):
                warnings.warn("MetaTensor affine must be real numeric; falling back to equal aspect ratio.")
                return None
            try:
                raw_affine_f64 = raw_affine_np.astype(np.float64, copy=False)
            except (TypeError, ValueError, OverflowError):
                warnings.warn("MetaTensor affine is not numeric; falling back to equal aspect ratio.")
                return None

        affines = list(raw_affine_f64) if (v.is_batch and raw_affine_f64.ndim == 3) else [raw_affine_f64]
        for affine_np in affines:
            if affine_np.ndim != 2 or affine_np.shape[0] != affine_np.shape[1]:
                warnings.warn("MetaTensor affine must be a 2D square matrix; falling back to equal aspect ratio.")
                return None
            affine_rank = affine_np.shape[-1] - 1
            if v.spatial_ndim < 1 or affine_rank < v.spatial_ndim:
                warnings.warn(
                    "MetaTensor affine rank is incompatible with spatial_ndim; falling back to equal aspect ratio."
                )
                return None
            pixdims.append(np.linalg.norm(affine_np[:affine_rank, : v.spatial_ndim], axis=0))

    if not pixdims:
        warnings.warn("Could not extract pixdim from empty MetaTensor input; falling back to equal aspect ratio.")
        return None

    first = pixdims[0]
    if any(p.shape != first.shape or not np.allclose(p, first, rtol=1e-5, atol=0.0) for p in pixdims[1:]):
        warnings.warn("MetaTensor inputs have differing pixdim values; falling back to equal aspect ratio.")
        return None
    return first


def _compute_aspect_from_pixdim(pixdim: np.ndarray, ndim: int, frame_dim: int, channel_dim: int | None) -> float | None:
    """Compute matplotlib `aspect` (`y_spacing / x_spacing`) for the displayed 2D slice plane.

    Maps `pixdim` to the trailing `len(pixdim)` axes of the pre-`moveaxis` volume (matching
    `matshow3d`'s `HWD`/`CHWD`/`BCHWD` layout convention) and tracks the axis permutation
    performed by `np.moveaxis`.

    Args:
        pixdim: 1D array of spatial voxel spacings for the trailing spatial axes of the volume.
        ndim: number of dimensions of the array immediately before reshaping into 2D frames.
        frame_dim: axis index selected as the frame dimension in `matshow3d`.
        channel_dim: optional channel axis index passed to `matshow3d` (`None`, `0`, or `1`).

    Returns:
        Positive finite `float(spacing_y / spacing_x)` for the displayed slice plane, or `None` when
        `frame_dim`/destination indices are out of bounds or (after emitting a `UserWarning`) when
        `pixdim` dimensions do not match `ndim`, `channel_dim` overlaps a spatial axis, a displayed
        axis is non-spatial, spacing values are non-positive or non-finite, or the resulting aspect
        ratio overflows or underflows.
    """
    if pixdim.ndim != 1 or pixdim.size == 0 or len(pixdim) > ndim:
        warnings.warn("MetaTensor pixdim does not match volume dimensions; falling back to equal aspect ratio.")
        return None

    spatial_start = ndim - len(pixdim)
    if channel_dim is not None and channel_dim >= spatial_start:
        warnings.warn(
            "Cannot compute aspect='pixdim' when channel_dim overlaps a spatial axis; "
            "falling back to equal aspect ratio."
        )
        return None

    axis_spacings: list[float | None] = [None] * spatial_start + [float(s) for s in pixdim]

    dest = -4 if channel_dim is not None else -3
    src = frame_dim if frame_dim >= 0 else ndim + frame_dim
    dst = dest if dest >= 0 else ndim + dest
    if not (0 <= src < ndim and 0 <= dst < ndim):
        return None

    axis_spacings.insert(dst, axis_spacings.pop(src))
    spacing_y, spacing_x = axis_spacings[-2], axis_spacings[-1]
    if spacing_y is None or spacing_x is None:
        warnings.warn(
            "Cannot compute aspect='pixdim' when a displayed axis is non-spatial; falling back to equal aspect ratio."
        )
        return None
    if not (np.isfinite(spacing_y) and np.isfinite(spacing_x) and spacing_y > 0 and spacing_x > 0):
        warnings.warn(
            f"Non-positive or non-finite MetaTensor pixdim ({spacing_y}, {spacing_x}); "
            "falling back to equal aspect ratio."
        )
        return None
    aspect = float(spacing_y / spacing_x)
    if not (np.isfinite(aspect) and aspect > 0):
        warnings.warn(
            f"Computed aspect ratio ({aspect}) from MetaTensor pixdim ({spacing_y}, {spacing_x}) "
            "is not positive and finite; falling back to equal aspect ratio."
        )
        return None
    return aspect


def matshow3d(
    volume: NdarrayOrTensor,
    fig: Any = None,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 10),
    frames_per_row: int | None = None,
    frame_dim: int = -3,
    channel_dim: int | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    every_n: int = 1,
    interpolation: str = "none",
    show: bool = False,
    fill_value: Any = np.nan,
    margin: int = 1,
    dtype: DtypeLike = np.float32,
    aspect: str | float | None = "equal",
    **kwargs: Any,
) -> tuple[Any, np.ndarray]:
    """
    Create a 3D volume figure as a grid of images.

    Args:
        volume: 3D volume to display. data shape can be `BCHWD`, `CHWD` or `HWD`.
            Higher dimensional arrays will be reshaped into (-1, H, W, [C]), `C` depends on `channel_dim` arg.
            A list of channel-first (C, H[, W, D]) arrays can also be passed in,
            in which case they will be displayed as a padded and stacked volume.
        fig: matplotlib figure or Axes to use. If None, a new figure will be created.
        title: title of the figure.
        figsize: size of the figure.
        frames_per_row: number of frames to display in each row. If None, sqrt(firstdim) will be used.
        frame_dim: for higher dimensional arrays, which dimension from (`-1`, `-2`, `-3`) is moved to
            the `-3` dimension. dim and reshape to (-1, H, W) shape to construct frames, default to `-3`.
        channel_dim: if not None, explicitly specify the channel dimension to be transposed to the
            last dimensionas shape (-1, H, W, C). this can be used to plot RGB color image.
            if None, the channel dimension will be flattened with `frame_dim` and `batch_dim` as shape (-1, H, W).
            note that it can only support 3D input image. default is None.
        vmin: `vmin` for the matplotlib `imshow`.
        vmax: `vmax` for the matplotlib `imshow`.
        every_n: factor to subsample the frames so that only every n-th frame is displayed.
        interpolation: interpolation to use for the matplotlib `matshow`.
        show: if True, show the figure.
        fill_value: value to use for the empty part of the grid.
        margin: margin to use for the grid.
        dtype: data type of the output stacked frames.
        aspect: aspect ratio for matplotlib `matshow`/`imshow` (e.g., `"equal"`, `"auto"`, a positive float,
            `None`, or `"pixdim"`). Defaults to `"equal"` (matching matplotlib `matshow`). When `"pixdim"` and
            `volume` is a `MetaTensor` (or sequence of `MetaTensor`s with matching spacing), the aspect ratio is
            computed as `y_spacing / x_spacing` for the displayed slice plane from the affine column norms,
            assuming `matshow3d`'s trailing spatial-axis layout (`HWD`, `CHWD`, `BCHWD`, `HW`, `CHW`, or a
            sequence of channel-first `MetaTensor`s). Emits a `UserWarning` and falls back to `"equal"` when
            spacing cannot be determined or a displayed axis is non-spatial. Passing `None` forwards `None` to
            matplotlib so it resolves via `rcParams["image.aspect"]`.
        kwargs: additional keyword arguments to matplotlib `matshow` and `imshow`.

    See Also:
        - https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html
        - https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.matshow.html

    Example:

        >>> import numpy as np
        >>> import matplotlib.pyplot as plt
        >>> from monai.visualize import matshow3d
        # create a figure of a 3D volume
        >>> volume = np.random.rand(10, 10, 10)
        >>> fig = plt.figure()
        >>> matshow3d(volume, fig=fig, title="3D Volume")
        >>> plt.show()
        # create a figure of a list of channel-first 3D volumes
        >>> volumes = [np.random.rand(1, 10, 10, 10), np.random.rand(1, 10, 10, 10)]
        >>> fig = plt.figure()
        >>> matshow3d(volumes, fig=fig, title="List of Volumes")
        >>> plt.show()

    """
    vol = convert_data_type(data=volume, output_type=np.ndarray)[0]
    if channel_dim is not None:
        if channel_dim not in [0, 1] or vol.shape[channel_dim] not in [1, 3, 4]:
            raise ValueError("channel_dim must be: None, 0 or 1, and channels of image must be 1, 3 or 4.")

    if isinstance(vol, (list, tuple)):
        # a sequence of channel-first volumes
        if not isinstance(vol[0], np.ndarray):
            raise ValueError("volume must be a list of arrays.")
        pad_size = np.max(np.asarray([v.shape for v in vol]), axis=0)
        pad = SpatialPad(pad_size[1:])  # assuming channel-first for item in vol
        vol = np.concatenate([pad(v) for v in vol], axis=0)
    else:  # ndarray
        while len(vol.shape) < 3:
            vol = np.expand_dims(vol, 0)  # type: ignore  # so that we display 2d as well

    if channel_dim is not None:  # move the expected dim to construct frames with `B` dim
        vol = np.moveaxis(vol, frame_dim, -4)  # type: ignore
        vol_ndim = vol.ndim
        vol = vol.reshape((-1, vol.shape[-3], vol.shape[-2], vol.shape[-1]))  # type: ignore[assignment]
    else:
        vol = np.moveaxis(vol, frame_dim, -3)  # type: ignore
        vol_ndim = vol.ndim
        vol = vol.reshape((-1, vol.shape[-2], vol.shape[-1]))  # type: ignore[assignment]

    resolved_aspect: str | float | None = aspect
    if aspect == "pixdim":
        pixdim = _extract_metatensor_pixdim(volume)
        computed_aspect = (
            _compute_aspect_from_pixdim(pixdim, vol_ndim, frame_dim, channel_dim) if pixdim is not None else None
        )
        resolved_aspect = computed_aspect if computed_aspect is not None else "equal"
    vmin = np.nanmin(vol) if vmin is None else vmin
    vmax = np.nanmax(vol) if vmax is None else vmax

    # subsample every_n-th frame of the 3D volume
    vol = vol[:: max(every_n, 1)]  # type: ignore[assignment]
    if not frames_per_row:
        frames_per_row = int(np.ceil(np.sqrt(len(vol))))
    # create the grid of frames
    cols = max(min(len(vol), frames_per_row), 1)
    rows = int(np.ceil(len(vol) / cols))
    width = [[0, cols * rows - len(vol)]]
    if channel_dim is not None:
        width += [[0, 0]]  # add pad width for the channel dim
    width += [[margin, margin]] * 2
    vol = np.pad(vol.astype(dtype, copy=False), width, mode="constant", constant_values=fill_value)  # type: ignore
    im = np.block([[vol[i * cols + j] for j in range(cols)] for i in range(rows)])
    if channel_dim is not None:
        # move channel dim to the end
        im = np.moveaxis(im, 0, -1)

    # figure related configurations
    if isinstance(fig, plt.Axes):
        ax = fig
    else:
        if fig is None:
            fig = plt.figure(tight_layout=True)
        if not fig.axes:
            fig.add_subplot(111)
        ax = fig.axes[0]
    ax.matshow(im, vmin=vmin, vmax=vmax, interpolation=interpolation, aspect=resolved_aspect, **kwargs)
    ax.axis("off")

    if title is not None:
        ax.set_title(title)
    if figsize is not None and hasattr(fig, "set_size_inches"):
        fig.set_size_inches(figsize)
    if show:
        plt.show()
    return fig, im


def blend_images(
    image: NdarrayOrTensor,
    label: NdarrayOrTensor,
    alpha: float | NdarrayOrTensor = 0.5,
    cmap: str = "hsv",
    rescale_arrays: bool = True,
    transparent_background: bool = True,
) -> NdarrayOrTensor:
    """
    Blend an image and a label. Both should have the shape CHW[D].
    The image may have C==1 or 3 channels (greyscale or RGB).
    The label is expected to have C==1.

    Args:
        image: the input image to blend with label data.
        label: the input label to blend with image data.
        alpha: this specifies the weighting given to the label, where 0 is completely
            transparent and 1 is completely opaque. This can be given as either a
            single value or an array/tensor that is the same size as the input image.
        cmap: specify colormap in the matplotlib, default to `hsv`, for more details, please refer to:
            https://matplotlib.org/2.0.2/users/colormaps.html.
        rescale_arrays: whether to rescale the array to [0, 1] first, default to `True`.
        transparent_background: if true, any zeros in the label field will not be colored.

    .. image:: ../../docs/images/blend_images.png

    """

    if label.shape[0] != 1:
        raise ValueError("Label should have 1 channel.")
    if image.shape[0] not in (1, 3):
        raise ValueError("Image should have 1 or 3 channels.")
    if image.shape[1:] != label.shape[1:]:
        raise ValueError("image and label should have matching spatial sizes.")
    if isinstance(alpha, (np.ndarray, torch.Tensor)):
        if image.shape[1:] != alpha.shape[1:]:  # pytype: disable=attribute-error,invalid-directive
            raise ValueError("if alpha is image, size should match input image and label.")

    # rescale arrays to [0, 1] if desired
    if rescale_arrays:
        image = rescale_array(image)
        label = rescale_array(label)
    # convert image to rgb (if necessary) and then rgba
    if image.shape[0] == 1:
        image = repeat(image, 3, axis=0)

    def get_label_rgb(cmap: str, label: NdarrayOrTensor) -> NdarrayOrTensor:
        _cmap = plt.colormaps.get_cmap(cmap)
        label_np, *_ = convert_data_type(label, np.ndarray)
        label_rgb_np = _cmap(label_np[0])
        label_rgb_np = np.moveaxis(label_rgb_np, -1, 0)[:3]  # pyrefly: ignore [bad-specialization]
        label_rgb, *_ = convert_to_dst_type(label_rgb_np, label)
        return label_rgb

    label_rgb = get_label_rgb(cmap, label)
    if isinstance(alpha, (torch.Tensor, np.ndarray)):
        w_label = alpha
    elif isinstance(label, torch.Tensor):
        w_label = torch.full_like(label, alpha)
    else:
        w_label = np.full_like(label, alpha)
    if transparent_background:
        # where label == 0 (background), set label alpha to 0
        w_label[label == 0] = 0  # pytype: disable=unsupported-operands

    w_image = 1 - w_label
    return w_image * image + w_label * label_rgb
