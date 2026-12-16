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

from collections.abc import Hashable, Mapping
from copy import deepcopy
from typing import Any

import torch

from monai.data.meta_tensor import MetaTensor
from monai.losses import LocalNormalizedCrossCorrelationLoss
from monai.networks.layers import AffineTransform
from monai.transforms.transform import MapTransform, Transform

__all__ = ["AffineRegistration", "AffineRegistrationd", "AffineRegistrationD", "AffineRegistrationDict"]


class AffineRegistration(Transform):
    """Optimize a pull affine transform to register one moving image to one fixed image.

    Inputs are one channel-first image pair with the same ``(C, *spatial)`` shape;
    2D and 3D spatial dimensions are supported. The returned matrix maps output
    voxel coordinates to source voxel coordinates, following
    ``AffineTransform(normalized=False, reverse_indexing=True)`` and SciPy's
    ``affine_transform`` convention, in array index order. By default, rotation
    is about the coordinate origin. The same convention is used for
    ``initial_affine`` and the estimated matrix. The inputs are assumed to share
    a voxel grid; MetaTensor physical affines are not used for alignment. When
    given MetaTensors, the registered image uses the fixed image's affine
    metadata because it is sampled onto the fixed image's grid.

    This transform performs optimization on every call and returns
    ``(registered, affine)``, with both outputs detached from the input graph.
    Half-precision inputs are optimized in single precision. The registered
    image is cast back to the input dtype, while the affine matrix retains the
    optimization dtype (single precision for half-precision inputs).
    Optimization also runs when called inside ``no_grad`` or
    ``inference_mode`` contexts.
    Its dictionary counterpart is
    :class:`AffineRegistrationd`.

    Args:
        num_iter: Number of Adam optimization steps.
        learning_rate: Adam learning rate.
        kernel_size: Odd spatial window size for the LNCC objective. Defaults to 9.
        initial_affine: Optional ``(D, D+1)`` or homogeneous ``(D+1, D+1)``
            pull matrix. Defaults to identity.
        mode: Interpolation mode passed to :py:class:`AffineTransform`. Only
            ``"bilinear"`` is supported because nearest-neighbor sampling has no
            gradient with respect to the affine matrix.
        padding_mode: Padding mode passed to :py:class:`AffineTransform`.

    Note:
        API details (class names, tuple ordering, and dictionary output key names)
        are proposed for this initial implementation and await maintainer review.
    """

    def __init__(
        self,
        num_iter: int = 100,
        learning_rate: float = 1e-2,
        kernel_size: int = 9,
        initial_affine: torch.Tensor | None = None,
        mode: str = "bilinear",
        padding_mode: str = "border",
    ) -> None:
        if num_iter < 1:
            raise ValueError(f"num_iter must be positive, got {num_iter}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd number, got {kernel_size}")
        if mode != "bilinear":
            raise ValueError(f'only mode="bilinear" is differentiable with respect to the affine matrix, got {mode}')
        self.num_iter = num_iter
        self.learning_rate = learning_rate
        self.kernel_size = kernel_size
        self.initial_affine = initial_affine
        self.mode = mode
        self.padding_mode = padding_mode

    @torch.inference_mode(False)
    @torch.enable_grad()
    def __call__(self, fixed: torch.Tensor, moving: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Register a moving image to a fixed image by optimizing a pull affine.

        Args:
            fixed: Channel-first fixed image with shape ``(C, *spatial)``.
            moving: Channel-first moving image with the same shape, device, and dtype as ``fixed``.

        Returns:
            A tuple of the registered moving image and estimated pull affine matrix.

        Raises:
            TypeError: If either input is not a floating point tensor.
            ValueError: If image shapes, devices, dtypes, or the initial affine are invalid.
            RuntimeError: If the registration loss becomes non-finite.
        """
        if not isinstance(fixed, torch.Tensor) or not isinstance(moving, torch.Tensor):
            raise TypeError("fixed and moving must be torch.Tensor instances")
        if fixed.ndim not in (3, 4) or moving.ndim != fixed.ndim:
            raise ValueError("fixed and moving must be channel-first 2D or 3D images")
        if fixed.shape != moving.shape:
            raise ValueError(f"fixed and moving must have the same shape, got {fixed.shape} and {moving.shape}")
        if not torch.is_floating_point(fixed) or not torch.is_floating_point(moving):
            raise TypeError("fixed and moving must have floating point dtypes")
        if fixed.device != moving.device or fixed.dtype != moving.dtype:
            raise ValueError("fixed and moving must have the same device and dtype")

        fixed_input, moving_input = fixed, moving
        fixed = fixed.as_tensor() if isinstance(fixed, MetaTensor) else fixed
        moving = moving.as_tensor() if isinstance(moving, MetaTensor) else moving
        output_dtype = moving.dtype
        compute_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
        if torch.is_inference(fixed):
            fixed = fixed.clone()
        if torch.is_inference(moving):
            moving = moving.clone()
        fixed = fixed.detach().to(dtype=compute_dtype)
        moving = moving.detach().to(dtype=compute_dtype)

        ndim = fixed.ndim - 1
        if ndim not in (2, 3):
            raise ValueError(f"unsupported spatial dimensions: {ndim}")
        if self.initial_affine is None:
            initial = torch.eye(ndim + 1, dtype=moving.dtype, device=moving.device)
        else:
            initial = torch.as_tensor(self.initial_affine, dtype=moving.dtype, device=moving.device)
            if initial.shape == (ndim, ndim + 1):
                bottom = moving.new_tensor([[0] * ndim + [1]])
                initial = torch.cat((initial, bottom), dim=0)
            if initial.shape != (ndim + 1, ndim + 1):
                raise ValueError(f"initial_affine must have shape {(ndim, ndim + 1)} or {(ndim + 1, ndim + 1)}")
            expected = moving.new_tensor([0] * ndim + [1])
            if not torch.allclose(initial[-1], expected):
                raise ValueError("initial_affine must have homogeneous bottom row [0, ..., 0, 1]")

        params = torch.nn.Parameter(initial[:ndim].clone())
        optimizer = torch.optim.Adam([params], lr=self.learning_rate)
        loss_fn = LocalNormalizedCrossCorrelationLoss(spatial_dims=ndim, kernel_size=self.kernel_size)
        warp = AffineTransform(normalized=False, reverse_indexing=True, mode=self.mode, padding_mode=self.padding_mode)
        fixed_batched = fixed.unsqueeze(0)
        moving_batched = moving.unsqueeze(0)
        bottom = moving.new_tensor([[0] * ndim + [1]])
        best_loss = float("inf")
        best_params = params.detach().clone()
        for step in range(self.num_iter + 1):
            optimizer.zero_grad()
            affine = torch.cat((params, bottom), dim=0)
            with torch.autocast(device_type=moving.device.type, enabled=False):
                registered = warp(moving_batched, affine)
                loss = loss_fn(registered, fixed_batched)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}; check the inputs for NaN or Inf values")
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_params = params.detach().clone()
            if step == self.num_iter:
                break
            loss.backward()
            optimizer.step()

        affine = torch.cat((best_params, bottom), dim=0)
        with torch.no_grad(), torch.autocast(device_type=moving.device.type, enabled=False):
            registered = warp(moving_batched, affine).squeeze(0).to(dtype=output_dtype)
        if isinstance(fixed_input, MetaTensor):
            meta_source = moving_input if isinstance(moving_input, MetaTensor) else fixed_input
            registered = MetaTensor(registered, meta=deepcopy(meta_source.meta))
            registered.meta["space"] = deepcopy(fixed_input.meta["space"])
            registered.affine = fixed_input.affine.clone()
        return registered, affine


class AffineRegistrationd(MapTransform):
    """Dictionary transform wrapper for :class:`AffineRegistration`.

    Writes the registered moving image and its pull affine matrix to configured
    output keys, making registration usable in :py:class:`Compose` pipelines.
    See :class:`AffineRegistration` for coordinate and input conventions.

    Args:
        fixed_key: Key for the fixed image in the input mapping.
        moving_key: Key for the moving image in the input mapping.
        registered_key: Output key for the registered image. Defaults to ``"registered"``.
        affine_key: Output key for the estimated pull affine matrix. Defaults to ``"affine"``.
        num_iter: Number of Adam optimization steps.
        learning_rate: Adam learning rate.
        kernel_size: Odd spatial window size for the LNCC objective. Defaults to 9.
        initial_affine: Optional initial pull affine matrix. Defaults to identity.
        mode: Interpolation mode passed to :py:class:`AffineTransform`.
        padding_mode: Padding mode passed to :py:class:`AffineTransform`.
    """

    def __init__(
        self,
        fixed_key: Hashable,
        moving_key: Hashable,
        registered_key: Hashable = "registered",
        affine_key: Hashable = "affine",
        num_iter: int = 100,
        learning_rate: float = 1e-2,
        kernel_size: int = 9,
        initial_affine: torch.Tensor | None = None,
        mode: str = "bilinear",
        padding_mode: str = "border",
    ) -> None:
        super().__init__([fixed_key, moving_key])
        self.fixed_key = fixed_key
        self.moving_key = moving_key
        self.registered_key = registered_key
        self.affine_key = affine_key
        self.registration = AffineRegistration(
            num_iter=num_iter,
            learning_rate=learning_rate,
            kernel_size=kernel_size,
            initial_affine=initial_affine,
            mode=mode,
            padding_mode=padding_mode,
        )

    def __call__(self, data: Mapping[Hashable, Any]) -> dict[Hashable, Any]:
        """Register the moving image in a mapping and store both outputs.

        Args:
            data: Mapping containing the configured fixed and moving image keys.

        Returns:
            A copy of ``data`` with the registered image and affine matrix under
            the configured output keys.

        Raises:
            KeyError: If either configured input key is missing.
            TypeError: If either input image is not a floating point tensor.
            ValueError: If input shapes, devices, dtypes, or the initial affine are invalid.
            RuntimeError: If the registration loss becomes non-finite.
        """
        result = dict(data)
        registered, affine = self.registration(result[self.fixed_key], result[self.moving_key])
        result[self.registered_key] = registered
        result[self.affine_key] = affine
        return result


AffineRegistrationD = AffineRegistrationDict = AffineRegistrationd
