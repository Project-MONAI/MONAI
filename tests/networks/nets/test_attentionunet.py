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
import torch.nn as nn
from parameterized import parameterized

import monai.networks.nets.attentionunet as att
from monai.networks import eval_mode
from monai.networks.layers.factories import Conv
from tests.test_utils import skip_if_no_cuda, skip_if_quick


def get_net_parameters(net: nn.Module) -> int:
    """Returns the total number of parameters in a Module."""
    return sum(param.numel() for param in net.parameters())


class TestAttentionUnet(unittest.TestCase):
    def test_attention_block(self):
        for dims in [2, 3]:
            block = att.AttentionBlock(dims, f_int=2, f_g=6, f_l=6)
            shape = (4, 6) + (30,) * dims
            x = torch.rand(*shape, dtype=torch.float32)
            output = block(x, x)
            self.assertEqual(output.shape, x.shape)

            block = att.AttentionBlock(dims, f_int=2, f_g=3, f_l=6)
            xshape = (4, 6) + (30,) * dims
            x = torch.rand(*xshape, dtype=torch.float32)
            gshape = (4, 3) + (30,) * dims
            g = torch.rand(*gshape, dtype=torch.float32)
            output = block(g, x)
            self.assertEqual(output.shape, x.shape)

    @skip_if_quick
    def test_attentionunet(self):
        for dims in [2, 3]:
            shape = (3, 1) + (92,) * dims
            input = torch.rand(*shape)
            model = att.AttentionUnet(
                spatial_dims=dims, in_channels=1, out_channels=2, channels=(3, 4, 5), up_kernel_size=5, strides=(1, 2)
            )
            output = model(input)
            self.assertEqual(output.shape[2:], input.shape[2:])
            self.assertEqual(output.shape[0], input.shape[0])
            self.assertEqual(output.shape[1], 2)

    def test_attentionunet_kernel_size(self):
        args_dict = {
            "spatial_dims": 2,
            "in_channels": 1,
            "out_channels": 2,
            "channels": (3, 4, 5),
            "up_kernel_size": 5,
            "strides": (1, 2),
        }
        model_a = att.AttentionUnet(**args_dict, kernel_size=5)
        model_b = att.AttentionUnet(**args_dict, kernel_size=7)
        self.assertEqual(get_net_parameters(model_a), 3534)
        self.assertEqual(get_net_parameters(model_b), 5574)

    @parameterized.expand([(2,), (3,)])
    def test_default_upsample_mode_unchanged(self, dims):
        """The default must stay a transposed convolution with the same weight names, so old checkpoints still load."""
        args = (dims, 1, 2, (3, 4, 5), (2, 2))
        default, deconv = att.AttentionUnet(*args), att.AttentionUnet(*args, upsample_mode="deconv")
        for name in ("model.1.upconv.up.conv", "model.1.submodule.1.upconv.up.conv"):
            self.assertIsInstance(default.get_submodule(name), Conv[Conv.CONVTRANS, dims])
        deconv.load_state_dict(default.state_dict(), strict=True)
        x = torch.rand(2, 1, *[16] * dims)
        with eval_mode(default, deconv):
            torch.testing.assert_close(default(x), deconv(x))

    @parameterized.expand([(d, s) for d in (2, 3) for s in ((2, 2), (1, 2))])
    def test_nearest_upsample_mode(self, dims, strides):
        args = (dims, 1, 2, (3, 4, 5), strides)
        net = att.AttentionUnet(*args, upsample_mode="nearest")
        self.assertFalse(any(isinstance(m, Conv[Conv.CONVTRANS, dims]) for m in net.modules()))
        self.assertEqual(get_net_parameters(net), get_net_parameters(att.AttentionUnet(*args)))
        output = net(torch.rand(2, 1, *[16] * dims))
        self.assertEqual(output.shape, (2, 2, *[16] * dims))
        output.sum().backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters()))

    @parameterized.expand([(d, m) for d in (2, 3) for m in ("nearest", "deconv")])
    def test_upsample_mode_constant_input(self, dims, upsample_mode):
        """Away from the border, a constant input stays constant with "nearest" but not with "deconv"."""
        torch.manual_seed(0)
        block = att.UpConv(dims, 4, 8, upsample_mode=upsample_mode)
        with eval_mode(block):
            output = block(torch.ones(1, 4, *[8] * dims))
        interior = output[(..., *[slice(2, -2)] * dims)].flatten(2)
        spread = (interior.amax(-1) - interior.amin(-1)).max().item()
        self.assertEqual(spread < 1e-5, upsample_mode == "nearest", msg=f"spread {spread}")

    def test_invalid_upsample_mode(self):
        with self.assertRaises(ValueError):
            att.AttentionUnet(2, 1, 2, (3, 4), (2,), upsample_mode="invalid")

    @skip_if_no_cuda
    def test_attentionunet_gpu(self):
        for dims in [2, 3]:
            shape = (3, 1) + (92,) * dims
            input = torch.rand(*shape).to("cuda:0")
            model = att.AttentionUnet(
                spatial_dims=dims, in_channels=1, out_channels=2, channels=(3, 4, 5), strides=(2, 2)
            ).to("cuda:0")
            with torch.no_grad():
                output = model(input)
                self.assertEqual(output.shape[2:], input.shape[2:])
                self.assertEqual(output.shape[0], input.shape[0])
                self.assertEqual(output.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
