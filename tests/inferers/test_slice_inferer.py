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


class TestSliceInfererArgsKwargs(unittest.TestCase):
    """Extra ``*args``/``**kwargs`` passed to the inferer must reach the network (#9347)."""

    def test_kwargs_forwarded(self):
        class Net(torch.nn.Module):
            def forward(self, x, offset=0):
                return x + offset

        inputs = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, network=Net(), offset=1)
        self.assertEqual(out.unique().tolist(), [2.0])

    def test_args_forwarded(self):
        class Net(torch.nn.Module):
            def forward(self, x, offset=0):
                return x + offset

        inputs = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, Net(), 1)
        self.assertEqual(out.unique().tolist(), [2.0])

    def test_kwargs_forwarded_with_condition(self):
        class Net(torch.nn.Module):
            def forward(self, x, condition=None, offset=0):
                return x + condition + offset

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, network=Net(), condition=condition, offset=1)
        self.assertEqual(out.unique().tolist(), [3.0])

    def test_x_kwarg_forwarded(self):
        class Net(torch.nn.Module):
            def forward(self, data, x=0):
                return data + x

        inputs = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, network=Net(), x=1)
        self.assertEqual(out.unique().tolist(), [2.0])

    def test_args_before_condition_not_shifted(self):
        class Net(torch.nn.Module):
            def forward(self, x, scale=1, condition=None):
                return x * scale + condition * 100

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, Net(), 2, condition=condition)
        self.assertEqual(out.unique().tolist(), [102.0])

    def test_condition_param_named_differently(self):
        class Net(torch.nn.Module):
            def forward(self, x, cond=None, scale=1):
                return x + cond + scale

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, Net(), 10, condition=condition)
        self.assertEqual(out.unique().tolist(), [12.0])

    def test_condition_after_default_without_args(self):
        class Net(torch.nn.Module):
            def forward(self, x, scale=100, condition=None):
                return x + condition + scale

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, network=Net(), condition=condition)
        self.assertEqual(out.unique().tolist(), [102.0])

    def test_keyword_only_condition_with_args(self):
        class Net(torch.nn.Module):
            def forward(self, x, scale=1, *, condition=None):
                return x * scale + condition

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, Net(), 2, condition=condition)
        self.assertEqual(out.unique().tolist(), [3.0])

    def test_variadic_condition_param(self):
        def net(x, *condition):
            return x + condition[0]

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, net, condition=condition)
        self.assertEqual(out.unique().tolist(), [2.0])

    def test_positional_only_condition_after_default(self):
        class Net(torch.nn.Module):
            def forward(self, x, scale=100, condition=None, /):
                return x + condition + scale

        inputs = torch.ones(1, 1, 9, 9, 9)
        condition = torch.ones(1, 1, 9, 9, 9)
        out = SliceInferer(roi_size=(2, 2))(inputs, network=Net(), condition=condition)
        self.assertEqual(out.unique().tolist(), [102.0])


if __name__ == "__main__":
    unittest.main()
