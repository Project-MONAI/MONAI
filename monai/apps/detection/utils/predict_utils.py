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

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from monai.data.meta_tensor import MetaTensor
from monai.data.utils import compute_importance_map, dense_patch_slices
from monai.inferers import SlidingWindowInferer
from monai.utils import (
    PytorchPadMode,
    convert_data_type,
    convert_to_dst_type,
    ensure_tuple,
    ensure_tuple_rep,
    fall_back_tuple,
    look_up_option,
    optional_import,
)

tqdm, _ = optional_import("tqdm", name="tqdm")


def ensure_dict_value_to_list_(head_outputs: dict[str, list[Tensor]], keys: list[str] | None = None) -> None:
    """
    An in-place function. We expect ``head_outputs`` to be Dict[str, List[Tensor]].
    Yet if it is Dict[str, Tensor], this func converts it to Dict[str, List[Tensor]].
    It will be modified in-place.

    Args:
        head_outputs: a Dict[str, List[Tensor]] or Dict[str, Tensor], will be modifier in-place
        keys: the keys in head_output that need to have value type List[Tensor]. If not provided, will use head_outputs.keys().
    """
    if keys is None:
        keys = list(head_outputs.keys())

    for k in keys:
        value_k = head_outputs[k]  # Tensor or List[Tensor]
        # convert value_k to List[Tensor]
        if isinstance(value_k, Tensor):
            head_outputs[k] = [value_k]
        elif isinstance(value_k[0], Tensor):
            head_outputs[k] = list(value_k)
        else:
            raise ValueError("The output of network should be Dict[str, List[Tensor]] or Dict[str, Tensor].")


def check_dict_values_same_length(head_outputs: dict[str, list[Tensor]], keys: list[str] | None = None) -> None:
    """
    We expect the values in ``head_outputs``: Dict[str, List[Tensor]] to have the same length.
    Will raise ValueError if not.

    Args:
        head_outputs: a Dict[str, List[Tensor]] or Dict[str, Tensor]
        keys: the keys in head_output that need to have values (List) with same length.
            If not provided, will use head_outputs.keys().
    """
    if keys is None:
        keys = list(head_outputs.keys())

    num_output_levels_list: list[int] = [len(head_outputs[k]) for k in keys]
    num_output_levels = torch.unique(torch.tensor(num_output_levels_list))
    if len(num_output_levels) != 1:
        raise ValueError(f"The values in the input dict should have the same length, Got {num_output_levels_list}.")


def _network_sequence_output(images: Tensor, network: nn.Module, keys: list[str] | None = None) -> list[Tensor]:
    """
    Decompose the output of network (a dict) into a list.

    Args:
        images: input of the network
        keys: the keys in the network output whose values will be output in this func.
            If not provided, will use all keys.

    Return:
        network output values concat to a single List[Tensor]
    """
    head_outputs = network(images)

    # if head_outputs is already a sequence of tensors, directly output it
    if isinstance(head_outputs, (tuple, list)):
        return list(head_outputs)

    # if head_outputs is a dict
    ensure_dict_value_to_list_(head_outputs, keys)
    if keys is None:
        keys = list(head_outputs.keys())
    check_dict_values_same_length(head_outputs, keys)
    head_outputs_sequence = []
    for k in keys:
        head_outputs_sequence += list(head_outputs[k])
    return head_outputs_sequence


def predict_with_inferer(
    images: Tensor, network: nn.Module, keys: list[str], inferer: SlidingWindowInferer | None = None
) -> dict[str, list[Tensor]]:
    """
    Predict network dict output with an inferer. Compared with directly output network(images),
    it enables a sliding window inferer that can be used to handle large inputs.

    Args:
        images: input of the network, Tensor sized (B, C, H, W) or  (B, C, H, W, D)
        network: a network that takes an image Tensor sized (B, C, H, W) or (B, C, H, W, D) as input
            and outputs a dictionary Dict[str, List[Tensor]] or Dict[str, Tensor].
        keys: the keys in the output dict, should be network output keys or a subset of them.
        inferer: a SlidingWindowInferer to handle large inputs.

    Return:
        The predicted head_output from network, a Dict[str, List[Tensor]]

    Example:
        .. code-block:: python

            # define a naive network
            import torch
            import monai
            class NaiveNet(torch.nn.Module):
                def __init__(self, ):
                    super().__init__()

                def forward(self, images: torch.Tensor):
                    return {"cls": torch.randn(images.shape), "box_reg": [torch.randn(images.shape)]}

            # create a predictor
            network = NaiveNet()
            inferer = monai.inferers.SlidingWindowInferer(
                roi_size = (128, 128, 128),
                overlap = 0.25,
                cache_roi_weight_map = True,
            )
            network_output_keys=["cls", "box_reg"]
            images = torch.randn((2, 3, 512, 512, 512))  # a large input
            head_outputs = predict_with_inferer(images, network, network_output_keys, inferer)

    """
    if inferer is None:
        raise ValueError("Please set inferer as a monai.inferers.inferer.SlidingWindowInferer(*)")
    if type(inferer) is SlidingWindowInferer and not inferer.buffer_steps and not inferer.with_coord:
        head_outputs_sequence = _stride_aligned_sliding_window_inference(images, network, keys, inferer)
    else:
        head_outputs_sequence = inferer(images, _network_sequence_output, network, keys=keys)
    num_output_levels: int = len(head_outputs_sequence) // len(keys)
    head_outputs = {}
    for i, k in enumerate(keys):
        head_outputs[k] = list(head_outputs_sequence[num_output_levels * i : num_output_levels * (i + 1)])
    return head_outputs


def _stride_aligned_sliding_window_inference(
    images: Tensor, network: nn.Module, keys: list[str], inferer: SlidingWindowInferer
) -> list[Tensor]:
    """
    Run sliding-window inference while keeping downsampled feature maps aligned
    to the input coordinate grid.

    Unlike generic ``sliding_window_inference`` (which pads symmetrically and
    truncates ``start * out_size / roi_size``), this helper:

    1. Right-pads inputs smaller than ``roi_size`` so output cell 0 stays
       anchored at input coordinate 0 without half-cell shifts or extra cells.
    2. Aligns the scan interval (and any trailing right-padding when
       ``image_size > roi_size``) to the per-axis LCM of all output strides so
       every window pastes at an exact integer feature-map offset.

    Falls back to ``inferer(...)`` if any output has non-integer stride or a
    stride larger than ``roi_size``.
    """
    compute_dtype = images.dtype
    batch_size, _, *image_size_ = images.shape
    num_spatial_dims = len(image_size_)
    device = inferer.device or images.device
    sw_device = inferer.sw_device or images.device
    if inferer.device is None and inferer.cpu_thresh is not None and images.shape[2:].numel() > inferer.cpu_thresh:
        device = "cpu"

    overlap = ensure_tuple_rep(inferer.overlap, num_spatial_dims)
    for o in overlap:
        if o < 0 or o >= 1:
            raise ValueError(f"overlap must be >= 0 and < 1, got {overlap}.")

    temp_meta = None
    if isinstance(images, MetaTensor):
        temp_meta = MetaTensor([]).copy_meta_from(images, copy_attr=False)
    inputs = convert_data_type(images, torch.Tensor, wrap_sequence=True)[0]
    roi_size = fall_back_tuple(inferer.roi_size, image_size_)
    pad_mode = look_up_option(inferer.padding_mode, PytorchPadMode)

    # Right-pad axes smaller than roi_size so cell 0 stays anchored at index 0.
    pad_size: list[int] = []
    for d in range(num_spatial_dims - 1, -1, -1):
        pad_size.extend([0, max(roi_size[d] - image_size_[d], 0)])
    if any(pad_size):
        # PyTorch reflect padding requires pad < dim; circular requires pad <= dim.
        if (
            pad_mode == PytorchPadMode.REFLECT
            and any(pad_size[2 * (num_spatial_dims - 1 - d) + 1] >= image_size_[d] for d in range(num_spatial_dims))
        ) or (
            pad_mode == PytorchPadMode.CIRCULAR
            and any(pad_size[2 * (num_spatial_dims - 1 - d) + 1] > image_size_[d] for d in range(num_spatial_dims))
        ):
            return list(inferer(images, _network_sequence_output, network, keys=keys))
        inputs = F.pad(inputs, pad=pad_size, mode=pad_mode, value=inferer.cval)
    padded_size = tuple(inputs.shape[2:])

    # Compute initial slices matching SlidingWindowInferer so the first forward
    # keeps full sw_batch_size grouping (important for batch-dependent layers).
    initial_interval = tuple(
        int(roi_size[d]) if roi_size[d] == padded_size[d] else max(1, int(roi_size[d] * (1 - overlap[d])))
        for d in range(num_spatial_dims)
    )
    initial_slices = dense_patch_slices(padded_size, roi_size, initial_interval, return_slice=True)
    initial_jobs = [(b, w) for b in range(batch_size) for w in range(len(initial_slices))]
    sw_batch_size = inferer.sw_batch_size
    first_jobs = initial_jobs[:sw_batch_size]
    first_win_slices = [(slice(b, b + 1), slice(None), *initial_slices[w]) for b, w in first_jobs]
    first_win = (
        torch.cat([inputs[ws] for ws in first_win_slices]).to(sw_device)
        if len(first_win_slices) > 1
        else inputs[first_win_slices[0]].to(sw_device)
    )
    first_out = _network_sequence_output(first_win, network, keys=keys)

    strides: list[tuple[int, ...]] = []
    for out_t in first_out:
        out_shape = out_t.shape[2:]
        if len(out_shape) != num_spatial_dims or any(o <= 0 or r % o != 0 for r, o in zip(roi_size, out_shape)):
            return list(inferer(images, _network_sequence_output, network, keys=keys))
        strides.append(tuple(r // o for r, o in zip(roi_size, out_shape)))

    lcm_stride = tuple(math.lcm(*(s[d] for s in strides)) for d in range(num_spatial_dims))
    if any(lcm_stride[d] > roi_size[d] or image_size_[d] < lcm_stride[d] for d in range(num_spatial_dims)):
        return list(inferer(images, _network_sequence_output, network, keys=keys))

    # Right-pad axes longer than roi_size so (padded_size - roi_size) is also
    # a multiple of lcm_stride, keeping the final window stride-aligned.
    extra_pad: list[int] = []
    for d in range(num_spatial_dims - 1, -1, -1):
        if padded_size[d] > roi_size[d]:
            rem = (padded_size[d] - roi_size[d]) % lcm_stride[d]
            extra_pad.extend([0, (lcm_stride[d] - rem) % lcm_stride[d]])
        else:
            extra_pad.extend([0, 0])
    if any(extra_pad):
        if (
            pad_mode == PytorchPadMode.REFLECT
            and any(extra_pad[2 * (num_spatial_dims - 1 - d) + 1] >= padded_size[d] for d in range(num_spatial_dims))
        ) or (
            pad_mode == PytorchPadMode.CIRCULAR
            and any(extra_pad[2 * (num_spatial_dims - 1 - d) + 1] > padded_size[d] for d in range(num_spatial_dims))
        ):
            return list(inferer(images, _network_sequence_output, network, keys=keys))
        inputs = F.pad(inputs, pad=extra_pad, mode=pad_mode, value=inferer.cval)
        padded_size = tuple(inputs.shape[2:])

    scan_interval = tuple(
        (
            int(roi_size[d])
            if roi_size[d] == padded_size[d]
            else max(lcm_stride[d], (int(roi_size[d] * (1 - overlap[d])) // lcm_stride[d]) * lcm_stride[d])
        )
        for d in range(num_spatial_dims)
    )
    slices = dense_patch_slices(padded_size, roi_size, scan_interval, return_slice=True)
    num_win = len(slices)
    all_jobs = [(b, w) for b in range(batch_size) for w in range(num_win)]

    if inferer.roi_weight_map is not None and tuple(inferer.roi_weight_map.shape) == tuple(roi_size):
        importance_map = inferer.roi_weight_map
    else:
        importance_map = compute_importance_map(
            ensure_tuple(roi_size),
            mode=inferer.mode,
            sigma_scale=inferer.sigma_scale,
            device=sw_device,
            dtype=compute_dtype,
        )
    if importance_map.ndim == num_spatial_dims:
        importance_map = importance_map[None, None]
    importance_map = importance_map.to(dtype=compute_dtype, device=sw_device)

    reuse_first_batch = (
        not any(extra_pad)
        and len(first_jobs) == min(sw_batch_size, len(all_jobs))
        and all(
            b == ab and initial_slices[w] == slices[aw]
            for (b, w), (ab, aw) in zip(first_jobs, all_jobs[: len(first_jobs)])
        )
    )

    output_list: list[Tensor] = []
    count_map_list: list[Tensor] = []
    weights_list: list[Tensor] = []
    for ss, out_t in enumerate(first_out):
        seg_chns, seg_shape = out_t.shape[1], out_t.shape[2:]
        s_ss = strides[ss]
        out_spatial = [padded_size[d] // s_ss[d] for d in range(num_spatial_dims)]
        w_t = (
            importance_map
            if tuple(seg_shape) == tuple(roi_size)
            else F.interpolate(importance_map, seg_shape, mode="nearest")
        )
        w_t = w_t.to(dtype=compute_dtype, device=sw_device)
        weights_list.append(w_t)
        output_list.append(torch.zeros([batch_size, seg_chns, *out_spatial], dtype=compute_dtype, device=device))
        count_map = torch.zeros([1, 1, *out_spatial], dtype=compute_dtype, device=device)
        w_t_dev = w_t.to(device)
        for sl in slices:
            sl_scaled = tuple(slice(sl[d].start // s_ss[d], sl[d].stop // s_ss[d]) for d in range(num_spatial_dims))
            count_map[(slice(None), slice(None), *sl_scaled)] += w_t_dev
        count_map_list.append(count_map)

        if reuse_first_batch:
            weighted = (out_t * w_t).to(device)
            for idx, (b, w) in enumerate(all_jobs[: len(first_jobs)]):
                sl = slices[w]
                sl_scaled = tuple(slice(sl[d].start // s_ss[d], sl[d].stop // s_ss[d]) for d in range(num_spatial_dims))
                output_list[ss][(slice(b, b + 1), slice(None), *sl_scaled)] += weighted[idx : idx + 1]

    remaining_jobs = all_jobs[len(first_jobs) :] if reuse_first_batch else all_jobs
    ranges = range(0, len(remaining_jobs), sw_batch_size)
    for start_idx in tqdm(ranges) if inferer.progress else ranges:
        batch_jobs = remaining_jobs[start_idx : start_idx + sw_batch_size]
        win_slices = [(slice(b, b + 1), slice(None), *slices[w]) for b, w in batch_jobs]
        if len(win_slices) > 1:
            win_data = torch.cat([inputs[ws] for ws in win_slices]).to(sw_device)
        else:
            win_data = inputs[win_slices[0]].to(sw_device)
        batch_out = _network_sequence_output(win_data, network, keys=keys)
        for ss, out_t in enumerate(batch_out):
            s_ss = strides[ss]
            weighted = (out_t * weights_list[ss]).to(device)
            for idx, (b, w) in enumerate(batch_jobs):
                sl = slices[w]
                sl_scaled = tuple(slice(sl[d].start // s_ss[d], sl[d].stop // s_ss[d]) for d in range(num_spatial_dims))
                output_list[ss][(slice(b, b + 1), slice(None), *sl_scaled)] += weighted[idx : idx + 1]

    for ss in range(len(output_list)):
        s_ss = strides[ss]
        output_list[ss] /= count_map_list[ss]
        # Floor division keeps output grid consistent with anchor stride inference.
        final_slicing = tuple(slice(0, image_size_[d] // s_ss[d]) for d in range(num_spatial_dims))
        output_list[ss] = output_list[ss][(slice(None), slice(None), *final_slicing)]

    dst = temp_meta if temp_meta is not None else images
    return list(convert_to_dst_type(output_list, dst, device=device)[0])
