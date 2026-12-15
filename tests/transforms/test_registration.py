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

import unittest

import torch

from monai.losses import LocalNormalizedCrossCorrelationLoss
from monai.networks.layers import AffineTransform
from monai.transforms import AffineRegistration, AffineRegistrationd, Compose


def _asymmetric_image(shape):
    coords = torch.meshgrid(*(torch.arange(size, dtype=torch.float32) for size in shape), indexing="ij")
    image = torch.zeros(shape)
    centers = [
        tuple(size * fraction for size, fraction in zip(shape, fractions[-len(shape) :]))
        for fractions in ((0.28, 0.36, 0.42), (0.69, 0.61, 0.31), (0.43, 0.76, 0.72))
    ]
    widths = (0.11, 0.16, 0.08)
    for index, (center, width) in enumerate(zip(centers, widths)):
        exponent = sum(((axis - position) / (width * size)) ** 2 for axis, position, size in zip(coords, center, shape))
        image += (1.0 + index * 0.7) * torch.exp(-0.5 * exponent)
    return image.unsqueeze(0)


class TestAffineRegistration(unittest.TestCase):
    def test_registration_recovers_small_pull_translation(self):
        for shape in ((27, 29), (17, 19, 21)):
            with self.subTest(shape=shape):
                self._check_registration(shape)

    def _check_registration(self, shape):
        spatial_dims = len(shape)
        fixed = _asymmetric_image(shape)
        known = torch.eye(spatial_dims + 1)
        known[0, -1] = 0.45
        known[1, -1] = -0.35
        if spatial_dims == 3:
            known[2, -1] = 0.3
        expected = torch.linalg.inv(known)

        warp = AffineTransform(normalized=False, reverse_indexing=True, mode="bilinear", padding_mode="border")
        moving = warp(fixed.unsqueeze(0), known[:-1].unsqueeze(0)).squeeze(0)
        loss_fn = LocalNormalizedCrossCorrelationLoss(spatial_dims=spatial_dims, kernel_size=5)
        initial_loss = loss_fn(fixed.unsqueeze(0), moving.unsqueeze(0))

        registered, estimated = AffineRegistration(num_iter=120, learning_rate=0.025, kernel_size=5)(fixed, moving)

        final_loss = loss_fn(fixed.unsqueeze(0), registered.unsqueeze(0))
        self.assertLess(final_loss.item(), initial_loss.item())
        self.assertTrue(torch.allclose(estimated[:-1, :-1], torch.eye(spatial_dims), atol=0.18, rtol=0))
        self.assertTrue(torch.allclose(estimated[:-1, -1], expected[:-1, -1], atol=0.45, rtol=0))
        self.assertLess(torch.mean((registered - fixed) ** 2).item(), torch.mean((moving - fixed) ** 2).item())

    def test_dictionary_transform_works_in_compose_and_accepts_initial_affine(self):
        fixed = _asymmetric_image((15, 17))
        initial = torch.eye(3)
        transform = Compose(
            [
                AffineRegistrationd(
                    "image",
                    "moving",
                    registered_key="aligned",
                    affine_key="matrix",
                    num_iter=2,
                    kernel_size=3,
                    initial_affine=initial,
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
