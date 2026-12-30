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
from unittest.case import skipUnless

import numpy as np
import torch
from parameterized import parameterized

from monai.data.synthetic import create_test_image_2d, create_test_image_3d
from monai.transforms.utils_pytorch_numpy_unification import moveaxis
from monai.utils.module import optional_import
from monai.visualize.utils import blend_images
from tests.test_utils import TEST_NDARRAYS, assert_allclose

plt, has_matplotlib = optional_import("matplotlib.pyplot")


def get_alpha(img):
    return 0.5 * np.arange(img.size).reshape(img.shape) / img.size


TESTS = []
for p in TEST_NDARRAYS:
    image, label = create_test_image_2d(100, 101, channel_dim=0)
    TESTS.append((p(image), p(label), 0.5))
    TESTS.append((p(image), p(label), p(get_alpha(image))))

    image, label = create_test_image_3d(100, 101, 102, channel_dim=0)
    TESTS.append((p(image), p(label), 0.5))
    TESTS.append((p(image), p(label), p(get_alpha(image))))


@skipUnless(has_matplotlib, "Matplotlib required")
class TestBlendImages(unittest.TestCase):
    @parameterized.expand(TESTS)
    def test_blend(self, image, label, alpha):
        blended = blend_images(image, label, alpha)
        self.assertEqual(type(image), type(blended))
        if isinstance(blended, torch.Tensor):
            self.assertEqual(blended.device, image.device)
            blended = blended.cpu().numpy()
        self.assertEqual((3,) + image[0].shape, blended.shape)

        blended = moveaxis(blended, 0, -1)  # move RGB component to end
        if blended.ndim > 3:
            blended = blended[blended.shape[0] // 2]
        plt.imshow(blended)

    @parameterized.expand([(p,) for p in TEST_NDARRAYS])
    def test_alpha_not_modified(self, p):
        image, label = p(np.full((1, 4, 4), 0.5, dtype=np.float32)), p(np.eye(4, dtype=np.float32)[None])
        alpha = p(np.full((1, 4, 4), 0.5, dtype=np.float32))
        blend_images(image, label, alpha)
        assert_allclose(alpha, np.full((1, 4, 4), 0.5), type_test=False)

    @parameterized.expand([(p, dtype) for p in TEST_NDARRAYS for dtype in (np.uint8, np.int64, bool)])
    def test_non_float_label(self, p, dtype):
        """Without rescaling, the label dtype must not truncate the colors or the label weight."""
        image = np.full((3, 4, 4), 0.2, dtype=np.float32)
        label = np.eye(4, dtype=dtype)[None]
        blended = blend_images(p(image), p(label), alpha=0.5, rescale_arrays=False)

        color = np.asarray(plt.colormaps.get_cmap("hsv")(1)[:3])[:, None, None]
        expected = np.where(label == 0, image, 0.5 * image + 0.5 * color)
        assert_allclose(blended, expected, type_test=False, atol=1e-5)

    @parameterized.expand([(p, transparent) for p in TEST_NDARRAYS for transparent in (True, False)])
    def test_rgb_alpha(self, p, transparent):
        """An alpha of the same size as an RGB image gives the same result as a single channel alpha."""
        image = p(np.linspace(0, 1, 48, dtype=np.float32).reshape(3, 4, 4))
        label = p(np.eye(4, dtype=np.float32)[None])
        alpha = np.linspace(0, 1, 16, dtype=np.float32).reshape(1, 4, 4)
        expected = blend_images(image, label, p(alpha), transparent_background=transparent)
        blended = blend_images(image, label, p(np.repeat(alpha, 3, axis=0)), transparent_background=transparent)
        assert_allclose(blended, expected)


if __name__ == "__main__":
    unittest.main()
