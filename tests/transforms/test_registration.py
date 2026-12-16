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

import itertools
import math
import unittest

import torch

from monai.data import MetaTensor
from monai.losses import LocalNormalizedCrossCorrelationLoss
from monai.networks.layers import AffineTransform
from monai.transforms import AffineRegistration, AffineRegistrationd, Compose
from monai.utils import SpaceKeys


def _asymmetric_image(shape):
    """Create an image with randomly placed blobs across its field of view.

    Args:
        shape: Spatial shape of the image.

    Returns:
        A channel-first image tensor with one channel.
    """
    generator = torch.Generator().manual_seed(0)
    coords = torch.meshgrid(*(torch.linspace(0, 1, size) for size in shape), indexing="ij")
    image = torch.zeros(shape)
    for index in range(30):
        center = torch.rand(len(shape), generator=generator) * 0.9 + 0.05
        distance = sum((axis - position) ** 2 for axis, position in zip(coords, center))
        image += (0.5 + index % 3) * torch.exp(-0.5 * distance / 0.07**2)
    return image.unsqueeze(0)


def _known_affine(shape):
    """Create a small affine with rotation, anisotropic scale, and translation.

    Args:
        shape: Spatial shape that determines the center of rotation.

    Returns:
        A homogeneous pull affine matrix in voxel coordinates.
    """
    d = len(shape)
    linear = torch.eye(d)
    c, s = math.cos(0.06), math.sin(0.06)
    linear[:2, :2] = torch.tensor([[c, -s], [s, c]])
    linear = linear @ torch.diag(torch.tensor([1.04, 0.97, 1.02][:d]))
    center = (torch.tensor(shape, dtype=torch.float32) - 1) / 2
    matrix = torch.eye(d + 1)
    matrix[:d, :d] = linear
    matrix[:d, d] = center - linear @ center + torch.tensor([0.9, -0.7, 0.6][:d])
    return matrix


def _max_corner_error(a, b, shape):
    """Measure the largest displacement disagreement at image corners.

    Args:
        a: First homogeneous affine matrix.
        b: Second homogeneous affine matrix.
        shape: Spatial shape defining the image corners.

    Returns:
        Maximum Euclidean corner displacement in voxels.
    """
    corners = torch.tensor([[*p, 1.0] for p in itertools.product(*((0.0, n - 1.0) for n in shape))])
    return torch.linalg.norm((corners @ (a - b).T)[:, :-1], dim=1).max().item()


class TestAffineRegistration(unittest.TestCase):
    def test_recovers_known_pull_affine(self):
        for shape in ((61, 67), (25, 27, 31)):
            with self.subTest(shape=shape):
                d = len(shape)
                fixed = _asymmetric_image(shape)
                expected = _known_affine(shape)
                warp = AffineTransform(normalized=False, reverse_indexing=True, padding_mode="border")
                # moving(x) = fixed(inv(expected) @ x), so the pull matrix from fixed to moving is `expected`
                moving = warp(fixed[None], torch.linalg.inv(expected)[None])[0]

                registered, estimated = AffineRegistration(num_iter=300, learning_rate=0.01, kernel_size=5)(
                    fixed, moving
                )

                loss_fn = LocalNormalizedCrossCorrelationLoss(spatial_dims=d, kernel_size=5)
                self.assertLess(loss_fn(registered[None], fixed[None]), loss_fn(moving[None], fixed[None]))
                before = _max_corner_error(torch.eye(d + 1), expected, shape)
                after = _max_corner_error(estimated, expected, shape)
                self.assertLess(after, 0.25 * before)
                self.assertLess((registered - fixed).square().mean(), 0.2 * (moving - fixed).square().mean())

    def test_initial_affine_is_used(self):
        fixed = _asymmetric_image((15, 17))
        initial = torch.eye(3)
        initial[:2, 2] = torch.tensor([1.25, -0.75])
        _, estimated = AffineRegistration(num_iter=1, learning_rate=1e-6, kernel_size=3, initial_affine=initial)(
            fixed, fixed
        )
        torch.testing.assert_close(estimated, initial, atol=1e-3, rtol=0)

    def test_works_inside_no_grad(self):
        fixed = _asymmetric_image((15, 17))
        with torch.no_grad():
            registered, _ = AffineRegistration(num_iter=2, kernel_size=3)(fixed, fixed)
            self.assertFalse(torch.is_grad_enabled())
        self.assertFalse(registered.requires_grad)

    def test_works_inside_inference_mode(self):
        image = _asymmetric_image((15, 17))
        with torch.inference_mode():
            fixed = image.clone()
            self.assertTrue(torch.is_inference(fixed))
            registered, affine = AffineRegistration(num_iter=2, kernel_size=3)(fixed, fixed)
            self.assertTrue(torch.is_inference_mode_enabled())
        self.assertFalse(registered.requires_grad)
        self.assertFalse(affine.requires_grad)
        self.assertFalse(torch.is_inference(registered))

    def test_half_precision_inputs_use_float32_optimization(self):
        fixed = _asymmetric_image((27, 29))
        expected = torch.eye(3)
        expected[0, 2], expected[1, 2] = 0.65, -0.45
        warp = AffineTransform(normalized=False, reverse_indexing=True, padding_mode="border")
        moving = warp(fixed[None], torch.linalg.inv(expected)[None])[0]
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                registered, affine = AffineRegistration(num_iter=120, learning_rate=0.02, kernel_size=5)(
                    fixed.to(dtype=dtype), moving.to(dtype=dtype)
                )
                self.assertEqual(registered.dtype, dtype)
                self.assertEqual(affine.dtype, torch.float32)
                self.assertTrue(torch.isfinite(registered).all())
                self.assertTrue(torch.isfinite(affine).all())
                before = _max_corner_error(torch.eye(3), expected, (27, 29))
                self.assertLess(_max_corner_error(affine, expected, (27, 29)), 0.25 * before)
                torch.testing.assert_close(affine[:2, 2], expected[:2, 2], atol=0.1, rtol=0)

    def test_inputs_requiring_grad(self):
        fixed = _asymmetric_image((15, 17))
        weight = torch.ones(1, requires_grad=True)
        registered, affine = AffineRegistration(num_iter=3, kernel_size=3)(fixed, fixed * weight)
        self.assertIsNone(weight.grad)
        self.assertFalse(registered.requires_grad)
        self.assertFalse(affine.requires_grad)

    def test_aligned_images_stay_aligned(self):
        fixed = _asymmetric_image((15, 17))
        _, affine = AffineRegistration(num_iter=3, kernel_size=3)(fixed, fixed.clone())
        torch.testing.assert_close(affine, torch.eye(3))

    def test_metatensor_output(self):
        image = _asymmetric_image((15, 17))
        fixed_affine = torch.diag(torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64))
        fixed = MetaTensor(image, affine=fixed_affine, meta={"space": SpaceKeys.RAS})
        moving = MetaTensor(image.clone(), meta={"filename_or_obj": "moving.nii", "space": SpaceKeys.LPS})
        registered, affine = AffineRegistration(num_iter=1, kernel_size=3)(fixed, moving)
        self.assertIsInstance(registered, MetaTensor)
        torch.testing.assert_close(registered.affine, fixed_affine)
        self.assertEqual(registered.meta["space"], SpaceKeys.RAS)
        self.assertEqual(registered.meta["filename_or_obj"], "moving.nii")
        self.assertNotIsInstance(affine, MetaTensor)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required to test CUDA autocast")
    def test_cuda_autocast_keeps_flat_window_loss_finite(self):
        fixed = torch.zeros((1, 15, 17), device="cuda")
        moving = torch.zeros_like(fixed)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            registered, affine = AffineRegistration(num_iter=2, kernel_size=3)(fixed, moving)
        self.assertTrue(torch.isfinite(registered).all())
        self.assertTrue(torch.isfinite(affine).all())

    def test_rejects_nearest_mode(self):
        with self.assertRaises(ValueError):
            AffineRegistration(mode="nearest")

    def test_rejects_non_finite_input(self):
        fixed = _asymmetric_image((15, 17))
        moving = fixed.clone()
        moving[0, 5, 5] = float("nan")
        with self.assertRaises(RuntimeError):
            AffineRegistration(num_iter=2, kernel_size=3)(fixed, moving)

    def test_dictionary_transform_in_compose(self):
        fixed = _asymmetric_image((15, 17))
        transform = Compose(
            [
                AffineRegistrationd(
                    "image", "moving", registered_key="aligned", affine_key="matrix", num_iter=2, kernel_size=3
                )
            ]
        )
        result = transform({"image": fixed, "moving": fixed})
        self.assertEqual(result["aligned"].shape, fixed.shape)
        self.assertEqual(result["matrix"].shape, (3, 3))

    def test_rejects_even_kernel_size(self):
        with self.assertRaises(ValueError):
            AffineRegistration(kernel_size=4)


if __name__ == "__main__":
    unittest.main()
