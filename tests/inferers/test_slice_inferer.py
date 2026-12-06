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
import unittest
from unittest.mock import patch

import torch
from parameterized import parameterized

from monai.inferers import SliceInferer
from monai.networks.nets import UNet

TEST_CASES = ["0", "1", "2"]


class TestSliceInferer(unittest.TestCase):

    @parameterized.expand(itertools.product(range(3), ("constant", "gaussian"), (False, True)))
    def test_cached_roi_weight_map(self, spatial_dim, mode, scale_output):
        options = {"spatial_dim": spatial_dim, "roi_size": (4, 5), "sw_batch_size": 2, "overlap": 0.5, "mode": mode}
        cached = SliceInferer(**options, cache_roi_weight_map=True)
        uncached = SliceInferer(**options)

        def predict(slices):
            centered = slices - slices.mean(dim=(-2, -1), keepdim=True)
            return centered.repeat_interleave(2, dim=-1) if scale_output else centered

        volume = torch.arange(7 * 8 * 9, dtype=torch.float32).reshape(1, 1, 7, 8, 9)
        for inputs in (volume, volume[:, :, :6, :7, :8]):
            expected = uncached(inputs, predict)
            with patch("monai.inferers.utils.compute_importance_map", side_effect=AssertionError("ROI cache not used")):
                actual = cached(inputs, predict)
            torch.testing.assert_close(actual, expected)

    def test_cache_request_with_dynamic_roi(self):
        with self.assertWarnsRegex(UserWarning, "cache is not created"):
            inferer = SliceInferer(spatial_dim=2, roi_size=(-1, 5), cache_roi_weight_map=True)

        volume = torch.arange(4 * 5 * 6, dtype=torch.float32).reshape(1, 1, 4, 5, 6)
        torch.testing.assert_close(inferer(volume, torch.clone), volume)

    def test_broadcastable_roi_weight_map(self):
        inferer = SliceInferer(spatial_dim=0, roi_size=(4, 5))
        weight_map = torch.arange(1, 5, dtype=torch.float32).reshape(1, 4, 1)
        inferer.roi_weight_map = weight_map

        volume = torch.arange(4 * 5 * 6, dtype=torch.float32).reshape(1, 1, 4, 5, 6)
        torch.testing.assert_close(inferer(volume, torch.clone), volume)
        self.assertIs(inferer.roi_weight_map, weight_map)

    @parameterized.expand(TEST_CASES)
    def test_shape(self, spatial_dim):
        spatial_dim = int(spatial_dim)

        model = UNet(
            spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8, 16), strides=(2, 2), num_res_units=2
        )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        # Initialize a dummy 3D tensor volume with shape (N,C,D,H,W)
        input_volume = torch.ones(1, 1, 64, 256, 256, device=device)

        # Remove spatial dim to slide across from the roi_size
        roi_size = list(input_volume.shape[2:])
        roi_size.pop(spatial_dim)

        # Initialize and run inferer
        inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim, sw_batch_size=1, cval=-1)
        result = inferer(input_volume, model)

        self.assertTupleEqual(result.shape, input_volume.shape)

        # test that the inferer can be run multiple times
        result = inferer(input_volume, model)


class TestSliceInfererCond(unittest.TestCase):

    @parameterized.expand(TEST_CASES)
    def test_shape(self, spatial_dim):
        spatial_dim = int(spatial_dim)

        model = UNet(
            spatial_dims=2, in_channels=1, out_channels=1, channels=(4, 8, 16), strides=(2, 2), num_res_units=2
        )

        # overwrite the forward method to test the inferer with a model that takes a condition
        model.forward = lambda x, condition: x + condition if condition is not None else x

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()

        # Initialize a dummy 3D tensor volume with shape (N,C,D,H,W)
        input_volume = torch.ones(1, 1, 64, 256, 256, device=device)
        condition_volume = torch.ones(1, 1, 64, 256, 256, device=device)
        # Remove spatial dim to slide across from the roi_size
        roi_size = list(input_volume.shape[2:])
        roi_size.pop(spatial_dim)

        # Initialize and run inferer
        inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim, sw_batch_size=1, cval=-1)
        result = inferer(input_volume, model, condition=condition_volume)

        self.assertTupleEqual(result.shape, input_volume.shape)
        self.assertEqual(result.sum(), (input_volume + condition_volume).sum())
        # test that the inferer can be run multiple times
        result = inferer(input_volume, model, condition=condition_volume)


if __name__ == "__main__":
    unittest.main()
