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

from monai.networks.blocks import Convolution, ResidualUnit
from tests.test_utils import TorchImageTestCase2D, TorchImageTestCase3D


class TestConvolution2D(TorchImageTestCase2D):
    def test_conv1(self):
        conv = Convolution(2, self.input_channels, self.output_channels)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_conv1_no_acti(self):
        conv = Convolution(2, self.input_channels, self.output_channels, act=None)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_conv_only1(self):
        conv = Convolution(2, self.input_channels, self.output_channels, conv_only=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_stride1(self):
        for strides in [2, [2, 2], (2, 2)]:
            conv = Convolution(2, self.input_channels, self.output_channels, strides=strides)
            out = conv(self.imt)
            expected_shape = (1, self.output_channels, self.im_shape[0] // 2, self.im_shape[1] // 2)
            self.assertEqual(out.shape, expected_shape)

    def test_dilation1(self):
        conv = Convolution(2, self.input_channels, self.output_channels, dilation=3)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_dropout1(self):
        conv = Convolution(2, self.input_channels, self.output_channels, dropout=0.15)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_transpose1(self):
        conv = Convolution(2, self.input_channels, self.output_channels, is_transposed=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_transpose2(self):
        conv = Convolution(2, self.input_channels, self.output_channels, strides=2, is_transposed=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0] * 2, self.im_shape[1] * 2)
        self.assertEqual(out.shape, expected_shape)


class TestConvolution3D(TorchImageTestCase3D):
    def test_conv1(self):
        conv = Convolution(3, self.input_channels, self.output_channels, dropout=0.1, adn_ordering="DAN")
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_conv1_no_acti(self):
        conv = Convolution(3, self.input_channels, self.output_channels, act=None, adn_ordering="AND")
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_conv_only1(self):
        conv = Convolution(3, self.input_channels, self.output_channels, conv_only=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_stride1(self):
        for strides in [2, (2, 2, 2), [2, 2, 2]]:
            conv = Convolution(3, self.input_channels, self.output_channels, strides=strides)
            out = conv(self.imt)
            expected_shape = (
                1,
                self.output_channels,
                self.im_shape[0] // 2,
                self.im_shape[1] // 2,
                self.im_shape[2] // 2,
            )
            self.assertEqual(out.shape, expected_shape)

    def test_dilation1(self):
        conv = Convolution(3, self.input_channels, self.output_channels, dilation=3)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_dropout1(self):
        conv = Convolution(3, self.input_channels, self.output_channels, dropout=0.15)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_transpose1(self):
        conv = Convolution(3, self.input_channels, self.output_channels, is_transposed=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1], self.im_shape[2])
        self.assertEqual(out.shape, expected_shape)

    def test_transpose2(self):
        conv = Convolution(3, self.input_channels, self.output_channels, strides=2, is_transposed=True)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0] * 2, self.im_shape[1] * 2, self.im_shape[2] * 2)
        self.assertEqual(out.shape, expected_shape)


class TestResidualUnit2D(TorchImageTestCase2D):
    def test_conv_only1(self):
        conv = ResidualUnit(2, 1, self.output_channels)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_stride1(self):
        for strides in [2, [2, 2], (2, 2)]:
            conv = ResidualUnit(2, 1, self.output_channels, strides=strides)
            out = conv(self.imt)
            expected_shape = (1, self.output_channels, self.im_shape[0] // 2, self.im_shape[1] // 2)
            self.assertEqual(out.shape, expected_shape)

    def test_dilation1(self):
        conv = ResidualUnit(2, 1, self.output_channels, dilation=3)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)
        # 1x1 channel-adaptation residual should not inherit dilation
        self.assertEqual(conv.residual.kernel_size, (1, 1))
        self.assertEqual(conv.residual.padding, (0, 0))
        self.assertEqual(conv.residual.dilation, (1, 1))

    def test_dropout1(self):
        conv = ResidualUnit(2, 1, self.output_channels, dropout=0.15)
        out = conv(self.imt)
        expected_shape = (1, self.output_channels, self.im_shape[0], self.im_shape[1])
        self.assertEqual(out.shape, expected_shape)

    def test_stride_and_dilation(self):
        """Test ResidualUnit with combined strides and dilation across 1D/2D/3D cases.

        Verifies that the residual projection inherits the configured dilation, the
        output spatial shape matches expectations, the forward output equals
        ``conv(x) + residual(x)``, and input gradients are finite.
        """
        cases = [
            # (spatial_dims, in_ch, out_ch, strides, kernel_size, dilation, subunits, input_spatial, expected_spatial)
            (1, 1, 4, 2, 3, 2, 2, (32,), (16,)),
            (2, 1, 4, 2, 3, 2, 2, (32, 32), (16, 16)),
            (2, 4, 4, 2, 3, 2, 1, (31, 33), (16, 17)),
            (2, 1, 4, 3, 5, 3, 2, (32, 29), (11, 10)),
            (2, 1, 4, (2, 1), (3, 5), (2, 3), 2, (32, 25), (16, 25)),
            (3, 1, 4, 2, 3, 2, 2, (16, 15, 14), (8, 8, 7)),
        ]
        for spatial_dims, in_ch, out_ch, strides, kernel_size, dilation, subunits, in_spatial, exp_spatial in cases:
            with self.subTest(
                spatial_dims=spatial_dims,
                in_ch=in_ch,
                out_ch=out_ch,
                strides=strides,
                kernel_size=kernel_size,
                dilation=dilation,
                subunits=subunits,
                in_spatial=in_spatial,
            ):
                torch.manual_seed(0)
                unit = ResidualUnit(
                    spatial_dims=spatial_dims,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    strides=strides,
                    kernel_size=kernel_size,
                    subunits=subunits,
                    dilation=dilation,
                )
                x = torch.rand(1, in_ch, *in_spatial, requires_grad=True)
                out = unit(x)
                self.assertEqual(out.shape, (1, out_ch, *exp_spatial))
                expected_dilation = (dilation,) * spatial_dims if isinstance(dilation, int) else tuple(dilation)
                self.assertEqual(unit.residual.dilation, expected_dilation)
                expected_out = unit.conv(x) + unit.residual(x)
                torch.testing.assert_close(out, expected_out)
                out.sum().backward()
                self.assertIsNotNone(x.grad)
                self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
