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
from parameterized import parameterized

from monai.inferers import SliceInferer
from monai.networks.nets import UNet

TEST_CASES = ["0", "1", "2"]


class TestSliceInferer(unittest.TestCase):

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


class _OffsetNet(torch.nn.Module):
    """A 2D network that requires an extra keyword argument, and optionally takes a condition."""

    def forward(self, x, condition=None, *, offset):
        if x.ndim != 4:
            raise ValueError(f"expected a 2D slice batch, got shape {x.shape}")
        return x + offset if condition is None else x + condition + offset


class TestSliceInfererKwargs(unittest.TestCase):

    @parameterized.expand(TEST_CASES)
    def test_network_kwargs(self, spatial_dim):
        spatial_dim = int(spatial_dim)
        input_volume = torch.ones(1, 1, 8, 9, 10)
        roi_size = list(input_volume.shape[2:])
        roi_size.pop(spatial_dim)

        inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim, sw_batch_size=2)
        result = inferer(input_volume, _OffsetNet(), offset=2.0)

        self.assertTupleEqual(result.shape, input_volume.shape)
        torch.testing.assert_close(result, input_volume + 2.0)

    @parameterized.expand(TEST_CASES)
    def test_network_kwargs_with_condition(self, spatial_dim):
        spatial_dim = int(spatial_dim)
        input_volume = torch.ones(1, 1, 8, 9, 10)
        condition_volume = torch.arange(input_volume.numel(), dtype=torch.float32).reshape(input_volume.shape)
        roi_size = list(input_volume.shape[2:])
        roi_size.pop(spatial_dim)

        inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim, sw_batch_size=2)
        result = inferer(input_volume, _OffsetNet(), condition=condition_volume, offset=2.0)

        torch.testing.assert_close(result, input_volume + condition_volume + 2.0)

    @parameterized.expand(TEST_CASES)
    def test_with_coord_and_condition_raises(self, spatial_dim):
        spatial_dim = int(spatial_dim)
        input_volume = torch.ones(1, 1, 8, 9, 10)
        roi_size = list(input_volume.shape[2:])
        roi_size.pop(spatial_dim)

        inferer = SliceInferer(roi_size=roi_size, spatial_dim=spatial_dim, with_coord=True)
        with self.assertRaisesRegex(ValueError, "with_coord"):
            inferer(input_volume, _OffsetNet(), condition=torch.ones_like(input_volume), offset=2.0)


if __name__ == "__main__":
    unittest.main()
