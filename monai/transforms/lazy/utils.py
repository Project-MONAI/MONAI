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
from enum import Enum

import numpy as np
import torch

import monai
from monai.config import NdarrayOrTensor
from monai.data.utils import AFFINE_TOL
from monai.transforms.utils_pytorch_numpy_unification import allclose
from monai.utils import (
    GridSampleMode,
    GridSamplePadMode,
    InterpolateMode,
    LazyAttr,
    ModeMappingMatch,
    NdimageMode,
    SplineMode,
    TraceKeys,
    TransformBackends,
    convert_to_numpy,
    convert_to_tensor,
    look_up_option,
)

__all__ = ["resample", "combine_transforms", "resolve_lazy_modes"]


class Affine:
    """A class to represent an affine transform matrix."""

    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data

    @staticmethod
    def is_affine_shaped(data):
        """Check if the data is an affine matrix."""
        if isinstance(data, Affine):
            return True
        if isinstance(data, DisplacementField):
            return False
        if not hasattr(data, "shape") or len(data.shape) < 2:
            return False
        return data.shape[-1] in (3, 4) and data.shape[-1] == data.shape[-2]


class DisplacementField:
    """A class to represent a dense displacement field."""

    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data

    @staticmethod
    def is_ddf_shaped(data):
        """Check if the data is a DDF."""
        if isinstance(data, DisplacementField):
            return True
        if isinstance(data, Affine):
            return False
        if not hasattr(data, "shape") or len(data.shape) < 3:
            return False
        return not Affine.is_affine_shaped(data)


def combine_transforms(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Given transforms A and B to be applied to x, return the combined transform (AB), so that A(B(x)) becomes AB(x)"""
    if Affine.is_affine_shaped(left) and Affine.is_affine_shaped(right):  # linear transforms
        left = convert_to_tensor(left.data if isinstance(left, Affine) else left, wrap_sequence=True)
        right = convert_to_tensor(right.data if isinstance(right, Affine) else right, wrap_sequence=True)
        return torch.matmul(left, right)
    if DisplacementField.is_ddf_shaped(left) and DisplacementField.is_ddf_shaped(
        right
    ):  # adds DDFs, do we need metadata if metatensor input?
        left = convert_to_tensor(left.data if isinstance(left, DisplacementField) else left, wrap_sequence=True)
        right = convert_to_tensor(right.data if isinstance(right, DisplacementField) else right, wrap_sequence=True)
        return left + right
    raise NotImplementedError


def affine_from_pending(pending_item):
    """Extract the affine matrix from a pending transform item."""
    if isinstance(pending_item, (torch.Tensor, np.ndarray)):
        return pending_item
    if isinstance(pending_item, dict):
        return pending_item[LazyAttr.AFFINE]
    return pending_item


def resolve_lazy_modes(
    mode: str | int | None, padding_mode: str | None, *, spatial_ndim: int = 3, is_interpolate: bool = False
) -> tuple[str | int | None, str | None, ModeMappingMatch, ModeMappingMatch]:
    """
    Resolve modes for lazy grid/spline resampling and report the fidelity of each mapping.

    Uses :py:func:`monai.transforms.utils.resolves_modes` for backend mappings without changing its return
    contract. ``EXACT`` describes the mode mapping, not equality between fused and sequential resampling.
    ``None`` denotes an unspecified mode and is an exact, unconstrained mapping. An unsupported mode also
    resolves to ``None``, but is distinguished by its ``UNSUPPORTED`` match level; callers must not use a default.

    Args:
        mode: interpolation mode or spline order.
        padding_mode: boundary extension mode.
        spatial_ndim: spatial rank, used to reject grid-sample bicubic interpolation in 3D.
        is_interpolate: whether the source operation uses ``torch.nn.functional.interpolate`` (resize/zoom).
            Its nearest modes differ from grid sampling in coordinate conventions or tie breaking.

    Returns:
        A fixed four-tuple: mapped interpolation mode, mapped padding mode, interpolation match, padding match.
    """
    from monai.transforms.utils import resolves_modes

    mode = mode.value if isinstance(mode, Enum) else mode
    padding_mode = padding_mode.value if isinstance(padding_mode, Enum) else padding_mode
    exact, inexact, unsupported = ModeMappingMatch.EXACT, ModeMappingMatch.INEXACT, ModeMappingMatch.UNSUPPORTED
    interp_match, padding_match = exact, exact
    spline = look_up_option(str(mode), SplineMode, default=None)
    if isinstance(mode, bool) or (
        mode is not None and spline is None and (not isinstance(mode, str) or mode not in set(InterpolateMode))
    ):
        interp_match = unsupported
    elif mode == InterpolateMode.AREA or (mode == InterpolateMode.BICUBIC and spatial_ndim != 2):
        interp_match = unsupported
    elif mode == InterpolateMode.NEAREST_EXACT or (is_interpolate and mode == InterpolateMode.NEAREST):
        interp_match = inexact

    backend = TransformBackends.NUMPY if spline is not None else TransformBackends.TORCH
    source_padding = padding_mode
    if padding_mode in ("edge", "replicate"):
        padding_mode = NdimageMode.NEAREST
    valid_padding = {*GridSamplePadMode, *NdimageMode}
    if padding_mode is not None and (not isinstance(padding_mode, str) or padding_mode not in valid_padding):
        padding_match = unsupported
    elif backend == TransformBackends.TORCH:
        if padding_mode == NdimageMode.MIRROR:
            padding_match = unsupported
        elif padding_mode in (
            NdimageMode.CONSTANT,
            NdimageMode.REFLECT,
            NdimageMode.GRID_MIRROR,
            NdimageMode.WRAP,
            NdimageMode.GRID_WRAP,
        ):
            padding_match = inexact
    elif padding_mode in (GridSamplePadMode.ZEROS, GridSamplePadMode.REFLECTION):
        padding_match = inexact

    mode_to_resolve = mode
    if spline is not None:
        mode_to_resolve = int(spline)
    elif mode is None or interp_match == unsupported:
        mode_to_resolve = "nearest"
    _, mapped_mode, mapped_padding, _ = resolves_modes(
        mode_to_resolve,
        padding_mode if padding_match != unsupported and padding_mode is not None else "zeros",
        backend=backend,
    )
    if backend == TransformBackends.TORCH:
        if mapped_mode == InterpolateMode.NEAREST_EXACT:
            mapped_mode = GridSampleMode.NEAREST
        elif str(mapped_mode).endswith("linear"):
            mapped_mode = GridSampleMode.BILINEAR
    return (
        None if mode is None or interp_match == unsupported else mapped_mode,
        None if source_padding is None or padding_match == unsupported else mapped_padding,
        interp_match,
        padding_match,
    )


def extra_info_from_pending(pending_item):
    """
    Get the ``extra_info`` recorded by the spatial transform that created a pending transform item.

    Random dictionary transforms (e.g. :py:class:`monai.transforms.RandAffined`) replace the pending item pushed
    by the array transform they wrap with their own record, storing the wrapped record as their ``extra_info``
    (see ``TraceableTransform.push_transform`` with ``replace=True``). In that case the ``extra_info`` of the
    wrapped record, which holds e.g. the ``mode`` requested by the user, is returned.

    Args:
        pending_item: a pending operation, typically a dict pushed by a lazy transform.

    Returns:
        The ``extra_info`` dict of the innermost transform record, or an empty dict if there is none.
    """
    extra_info = pending_item.get(TraceKeys.EXTRA_INFO) if isinstance(pending_item, dict) else None
    while (
        isinstance(extra_info, dict)
        and TraceKeys.CLASS_NAME in extra_info
        and isinstance(extra_info.get(TraceKeys.EXTRA_INFO), dict)
    ):
        extra_info = extra_info[TraceKeys.EXTRA_INFO]
    return extra_info if isinstance(extra_info, dict) else {}


def kwargs_from_pending(pending_item, overrides: dict | None = None):
    """Extract kwargs from a pending transform item.

    When ``pending_item`` is a dict, ``align_corners`` is also extracted from its ``extra_info`` entry
    (if present and boolean) so the lazy pipeline preserves the original transform's alignment.
    Likewise, if the interpolation/padding modes are not set explicitly on the pending item, the ``mode``
    and ``padding_mode`` recorded in ``extra_info`` by the spatial transform (e.g. ``Spacing(mode="nearest")``)
    are used, so that lazy resampling honours the mode requested by the user.
    ``extra_info`` is read with :py:func:`extra_info_from_pending`, so the values recorded by an array transform
    wrapped by a random dictionary transform (e.g. ``RandAffined(mode="nearest")``) are also used.

    Args:
        pending_item: a pending operation, typically a dict pushed by a lazy transform (see
            :py:meth:`monai.data.MetaTensor.push_pending_operation`). Non-dict items (e.g. a bare affine
            matrix) carry no kwargs.
        overrides: optional resampling overrides, applied before mapping and checking modes.

    Returns:
        A dict of resampling kwargs keyed by :py:class:`monai.utils.LazyAttr` values. For a dict
        ``pending_item`` it always contains ``LazyAttr.INTERP_MODE`` and ``LazyAttr.PADDING_MODE`` (``None`` if
        unset), plus ``LazyAttr.SHAPE``, ``LazyAttr.DTYPE`` and ``LazyAttr.ALIGN_CORNERS`` when
        available. An empty dict is returned for non-dict items.

    Raises:
        NotImplementedError: a recorded resampling mode cannot be represented by the lazy resampler.
    """
    if not isinstance(pending_item, dict):
        return {}
    overrides = overrides or {}
    extra_info = extra_info_from_pending(pending_item)
    interp_mode = pending_item.get(LazyAttr.INTERP_MODE, None)
    if interp_mode is None:
        interp_mode = None if "padded" in extra_info else extra_info.get("mode")
    padding_mode = pending_item.get(LazyAttr.PADDING_MODE, None)
    if padding_mode is None:
        padding_mode = extra_info.get("padding_mode")
    is_interpolate = ("new_dim" in extra_info or "do_padcrop" in extra_info) and (
        pending_item.get(LazyAttr.INTERP_MODE) is None and "mode" not in overrides
    )
    interp_mode, padding_mode = overrides.get("mode", interp_mode), overrides.get("padding_mode", padding_mode)
    mapped_mode, mapped_padding, interp_match, padding_match = resolve_lazy_modes(
        interp_mode,
        padding_mode,
        spatial_ndim=len(pending_item.get(LazyAttr.SHAPE, (0, 0, 0))),
        is_interpolate=is_interpolate,
    )
    for name, source, mapped, match in (
        ("mode", interp_mode, mapped_mode, interp_match),
        ("padding_mode", padding_mode, mapped_padding, padding_match),
    ):
        if match == ModeMappingMatch.UNSUPPORTED:
            raise NotImplementedError(
                f"Lazy resampling does not support {name}={source!r}. "
                "Run this operation eagerly (Compose handles unsupported resize/zoom modes automatically)."
            )
        if match == ModeMappingMatch.INEXACT:
            warnings.warn(
                f"Lazy resampling maps {name}={source!r} to {mapped!r} inexactly; results may differ from eager execution.",
                stacklevel=2,
            )
    interp_mode, padding_mode = mapped_mode, mapped_padding
    ret = {LazyAttr.INTERP_MODE: interp_mode, LazyAttr.PADDING_MODE: padding_mode}
    if LazyAttr.SHAPE in pending_item:
        ret[LazyAttr.SHAPE] = pending_item[LazyAttr.SHAPE]
    if LazyAttr.DTYPE in pending_item:
        ret[LazyAttr.DTYPE] = pending_item[LazyAttr.DTYPE]
    # Extract align_corners from extra_info if available
    if "align_corners" in extra_info:
        align_corners_val = extra_info["align_corners"]
        if isinstance(align_corners_val, bool):
            ret[LazyAttr.ALIGN_CORNERS] = align_corners_val
    return ret


def is_compatible_apply_kwargs(kwargs_1, kwargs_2):
    """Check if two sets of kwargs are compatible (to be combined in `apply`)."""
    return all(
        kwargs_1.get(k) is None or kwargs_2.get(k) is None or kwargs_1[k] == kwargs_2[k]
        for k in (LazyAttr.INTERP_MODE, LazyAttr.PADDING_MODE, LazyAttr.ALIGN_CORNERS, LazyAttr.DTYPE)
    )


def requires_interp(matrix, atol=AFFINE_TOL):
    """
    Check whether the transformation matrix suggests voxel-wise interpolation.

    Returns None if the affine matrix suggests interpolation.
    Otherwise, the matrix suggests that the resampling could be achieved by simple array operations
    such as flip/permute/pad_nd/slice; in this case this function returns axes information about simple axes
    operations.

    Args:
        matrix: the affine matrix to check.
        atol: absolute tolerance for checking if the matrix is close to an integer.
    """
    matrix = convert_to_numpy(matrix, wrap_sequence=True)
    s = matrix[:, -1]
    if not np.allclose(s, np.round(s), atol=atol):
        return None

    ndim = len(matrix) - 1
    ox, oy = [], [0]
    for x, r in enumerate(matrix[:ndim, :ndim]):
        for y, c in enumerate(r):
            if np.isclose(c, -1, atol=atol) or np.isclose(c, 1, atol=atol):
                y_channel = y + 1  # the returned axis index starting with channel dim
                if x in ox or y_channel in oy:
                    return None
                ox.append(x)
                oy.append(y_channel)
            elif not np.isclose(c, 0.0, atol=atol):
                return None
    return oy


__override_lazy_keywords = {*list(LazyAttr), "atol"}


def resample(data: torch.Tensor, matrix: NdarrayOrTensor, kwargs: dict | None = None):
    """
    Resample `data` using the affine transformation defined by ``matrix``.

    Args:
        data: input data to be resampled.
        matrix: affine transformation matrix.
        kwargs: currently supports (see also: ``monai.utils.enums.LazyAttr``)

            - "lazy_shape" for output spatial shape
            - "lazy_padding_mode"
            - "lazy_interpolation_mode" (this option might be ignored when ``mode="auto"``.)
            - "lazy_align_corners"
            - "lazy_dtype" (dtype for resampling computation; this might be ignored when ``mode="auto"``.)
            - "atol" for tolerance for matrix floating point comparison.
            - "lazy_resample_mode" for resampling backend, default to `"auto"`. Setting to other values will use the
              `monai.transforms.SpatialResample` for resampling.

    See Also:
        :py:class:`monai.transforms.SpatialResample`
    """
    if not Affine.is_affine_shaped(matrix):
        raise NotImplementedError(f"Calling the dense grid resample API directly not implemented, {matrix.shape}.")
    if isinstance(data, monai.data.MetaTensor) and data.pending_operations:
        warnings.warn("data.pending_operations is not empty, the resampling output may be incorrect.")
    kwargs = kwargs or {}
    for k in kwargs:
        look_up_option(k, __override_lazy_keywords)
    atol = kwargs.get("atol", AFFINE_TOL)
    mode = kwargs.get(LazyAttr.RESAMPLE_MODE, "auto")

    init_kwargs = {
        "dtype": kwargs.get(LazyAttr.DTYPE, data.dtype),
        "align_corners": kwargs.get(LazyAttr.ALIGN_CORNERS, False),
    }
    ndim = len(matrix) - 1
    img = convert_to_tensor(data=data, track_meta=monai.data.get_track_meta())
    init_affine = monai.data.to_affine_nd(ndim, img.affine)
    spatial_size = kwargs.get(LazyAttr.SHAPE, None)
    out_spatial_size = img.peek_pending_shape() if spatial_size is None else spatial_size
    out_spatial_size = convert_to_numpy(out_spatial_size, wrap_sequence=True)
    call_kwargs = {
        "spatial_size": out_spatial_size,
        "dst_affine": init_affine @ monai.utils.convert_to_dst_type(matrix, init_affine)[0],
        "mode": kwargs.get(LazyAttr.INTERP_MODE),
        "padding_mode": kwargs.get(LazyAttr.PADDING_MODE),
    }

    axes = requires_interp(matrix, atol=atol)
    if axes is not None and mode == "auto" and not init_kwargs["align_corners"]:
        matrix_np = np.round(convert_to_numpy(matrix, wrap_sequence=True))
        full_transpose = np.argsort(axes).tolist()
        if not np.allclose(full_transpose, np.arange(len(full_transpose))):
            img = img.permute(full_transpose[: len(img.shape)])
        in_shape = img.shape[1 : ndim + 1]  # requires that ``img`` has empty pending operations
        matrix_np[:ndim] = matrix_np[[x - 1 for x in full_transpose[1:]]]
        flip = [idx + 1 for idx, val in enumerate(matrix_np[:ndim]) if val[idx] == -1]
        if flip:
            img = torch.flip(img, dims=flip)  # todo: if on cpu, using the np.flip is faster?
            for f in flip:
                ind_f = f - 1
                matrix_np[ind_f, ind_f] = 1
                matrix_np[ind_f, -1] = in_shape[ind_f] - 1 - matrix_np[ind_f, -1]
        if not np.all(out_spatial_size > 0):
            raise ValueError(f"Resampling out_spatial_size should be positive, got {out_spatial_size}.")
        if (
            allclose(matrix_np, np.eye(len(matrix_np)), atol=atol)
            and len(in_shape) == len(out_spatial_size)
            and allclose(convert_to_numpy(in_shape, wrap_sequence=True), out_spatial_size)
        ):
            img.affine = call_kwargs["dst_affine"]
            img = img.to(torch.float32)  # consistent with monai.transforms.spatial.functional.spatial_resample
            return img
        # pyrefly: ignore [bad-argument-type, implicit-import]
        img = monai.transforms.crop_or_pad_nd(img, matrix_np, out_spatial_size, mode=call_kwargs["padding_mode"])
        img = img.to(torch.float32)  # consistent with monai.transforms.spatial.functional.spatial_resample
        img.affine = call_kwargs["dst_affine"]
        return img

    # pyrefly: ignore [bad-argument-type, implicit-import]
    resampler = monai.transforms.SpatialResample(**init_kwargs)
    resampler.lazy = False  # resampler is a lazytransform
    with resampler.trace_transform(False):  # don't track this transform in `img`
        return resampler(img=img, **call_kwargs)
