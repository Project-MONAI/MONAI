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

from monai.apps.generation.maisi.networks.autoencoderkl_maisi import (
    AutoencoderKlMaisi,
    MaisiConvolution,
    MaisiDownsample,
)
from monai.networks import eval_mode
from monai.utils import optional_import

tqdm, has_tqdm = optional_import("tqdm", name="tqdm")
_, has_einops = optional_import("einops")

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CASES_NO_ATTENTION = [
    [
        {
            "spatial_dims": 3,
            "in_channels": 1,
            "out_channels": 1,
            "num_channels": (4, 4, 4),
            "latent_channels": 4,
            "attention_levels": (False, False, False),
            "num_res_blocks": (1, 1, 1),
            "norm_num_groups": 4,
            "with_encoder_nonlocal_attn": False,
            "with_decoder_nonlocal_attn": False,
            "num_splits": 2,
            "print_info": False,
        },
        (1, 1, 32, 32, 32),
        (1, 1, 32, 32, 32),
        (1, 4, 8, 8, 8),
    ]
]

CASES_ATTENTION = [
    [
        {
            "spatial_dims": 3,
            "in_channels": 1,
            "out_channels": 1,
            "num_channels": (4, 4, 4),
            "latent_channels": 4,
            "attention_levels": (False, False, True),
            "num_res_blocks": (1, 1, 1),
            "norm_num_groups": 4,
            "with_encoder_nonlocal_attn": True,
            "with_decoder_nonlocal_attn": True,
            "num_splits": 2,
            "print_info": False,
        },
        (1, 1, 32, 32, 32),
        (1, 1, 32, 32, 32),
        (1, 4, 8, 8, 8),
    ]
]

if has_einops:
    CASES = CASES_NO_ATTENTION + CASES_ATTENTION
else:
    CASES = CASES_NO_ATTENTION

# default `num_splits` with inputs which are too small, or do not divide evenly, at some or all levels
CASES_DEFAULT_NUM_SPLITS = [
    [(32, 16, 16), 0, False],
    [(32, 16, 16), 0, True],
    [(64, 8, 8), 0, False],
    [(8, 64, 8), 1, True],
    [(100, 8, 8), 0, False],
]

# layer type, split dimension
CASES_SPLIT_LAYERS = [
    [layer, dim_split] for layer in ("conv", "conv_transposed", "downsample") for dim_split in (0, 1, 2)
]


class TestAutoencoderKlMaisi(unittest.TestCase):
    @parameterized.expand(CASES)
    def test_shape(self, input_param, input_shape, expected_shape, expected_latent_shape):
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.forward(torch.randn(input_shape).to(device))
            self.assertEqual(result[0].shape, expected_shape)
            self.assertEqual(result[1].shape, expected_latent_shape)
            self.assertEqual(result[2].shape, expected_latent_shape)

    @parameterized.expand(CASES)
    def test_shape_with_convtranspose_and_checkpointing(
        self, input_param, input_shape, expected_shape, expected_latent_shape
    ):
        input_param = input_param.copy()
        input_param.update({"use_checkpointing": True, "use_convtranspose": True})
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.forward(torch.randn(input_shape).to(device))
            self.assertEqual(result[0].shape, expected_shape)
            self.assertEqual(result[1].shape, expected_latent_shape)
            self.assertEqual(result[2].shape, expected_latent_shape)

    @parameterized.expand(CASES_DEFAULT_NUM_SPLITS)
    def test_default_num_splits(self, spatial_size, dim_split, use_convtranspose):
        input_param = {k: v for k, v in CASES_NO_ATTENTION[0][0].items() if k != "num_splits"}
        input_param.update({"dim_split": dim_split, "use_convtranspose": use_convtranspose})
        torch.manual_seed(0)
        net = AutoencoderKlMaisi(**input_param).to(device)
        net_no_split = AutoencoderKlMaisi(**input_param, num_splits=1).to(device)
        net_no_split.load_state_dict(net.state_dict())
        x = torch.rand(1, 1, *spatial_size).to(device)
        with eval_mode(net, net_no_split):
            result = net.reconstruct(x)
            self.assertEqual(result.shape, x.shape)
            torch.testing.assert_close(result, net_no_split.reconstruct(x), rtol=1e-3, atol=1e-4)

    @parameterized.expand(CASES_SPLIT_LAYERS)
    def test_split_matches_no_split(self, layer, dim_split):
        kwargs = {"spatial_dims": 3, "in_channels": 1, "dim_split": dim_split, "print_info": False}
        torch.manual_seed(0)
        if layer == "downsample":
            net = MaisiDownsample(num_splits=1, **kwargs).to(device)
            conv = net.conv
        else:
            transposed = layer == "conv_transposed"
            net = conv = MaisiConvolution(
                out_channels=1,
                num_splits=1,
                strides=2 if transposed else 1,
                padding=1,
                conv_only=True,
                is_transposed=transposed,
                **kwargs,
            ).to(device)
        with eval_mode(net):
            for size in (2, 7, 16, 31, 32, 50, 64, 65):
                shape = [1, 1, 4, 4, 4]
                shape[dim_split + 2] = size
                x = torch.rand(shape).to(device)
                conv.num_splits = 1
                expected = net(x)
                for num_splits in (2, 4, 16):
                    with self.subTest(size=size, num_splits=num_splits):
                        conv.num_splits = num_splits
                        torch.testing.assert_close(net(x), expected, rtol=1e-4, atol=1e-5)

    @parameterized.expand(
        [
            [{"kernel_size": 5}, 64],
            [{"kernel_size": 9}, 64],
            [{"kernel_size": 3, "dilation": 4}, 64],
            [{"kernel_size": 5, "padding": 0}, 24],
            [{"kernel_size": 9, "strides": 3, "padding": 4}, 48],
            [{"kernel_size": 3, "strides": 4}, 64],
            [{"kernel_size": 3, "strides": (2, 1, 1)}, 64],
            [{"kernel_size": 3, "strides": 3, "is_transposed": True}, 64],
            [{"kernel_size": 4, "strides": 2, "is_transposed": True, "padding": 0}, 64],
            [{"kernel_size": 1, "is_transposed": True, "padding": 2}, 24],
            [{"kernel_size": 3}, 67],
            [{"kernel_size": 3, "conv_only": False}, 64],
            [{"kernel_size": 3, "spatial_dims": 1}, 64],
            [{"kernel_size": 3, "spatial_dims": 2}, 64],
        ]
    )
    def test_split_matches_no_split_conv_params(self, conv_param, size):
        torch.manual_seed(0)
        conv_param = {"spatial_dims": 3, "conv_only": True, **conv_param}
        conv = MaisiConvolution(
            in_channels=1, out_channels=1, num_splits=1, dim_split=0, print_info=False, **conv_param
        ).to(device)
        x = torch.rand(1, 1, size, *[16] * (conv_param["spatial_dims"] - 1)).to(device)
        with eval_mode(conv):
            expected = conv(x)
            for num_splits in (2, 5, 16):
                with self.subTest(num_splits=num_splits):
                    conv.num_splits = num_splits
                    torch.testing.assert_close(conv(x), expected, rtol=1e-4, atol=1e-5)

    def test_tuple_strides_without_splitting(self):
        conv = MaisiConvolution(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            num_splits=1,
            dim_split=0,
            print_info=False,
            strides=(1, 1, 1),
            conv_only=True,
        ).to(device)
        with eval_mode(conv):
            self.assertEqual(conv(torch.rand(1, 1, 8, 4, 4).to(device)).shape, (1, 1, 8, 4, 4))

    def test_num_splits_kept_when_valid(self):
        conv = MaisiConvolution(
            spatial_dims=3, in_channels=1, out_channels=1, num_splits=16, dim_split=0, print_info=False, padding=1
        )
        for size, expected in ((64, 16), (48, 16), (32, 10), (100, 16), (67, 16), (63, 15), (9, 2), (4, 1)):
            self.assertEqual(conv._get_valid_num_splits(size, padding=3), expected)

        # an odd split size is valid for a transposed convolution
        conv = MaisiConvolution(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            num_splits=8,
            dim_split=0,
            print_info=False,
            strides=2,
            padding=1,
            is_transposed=True,
        )
        self.assertEqual(conv._get_valid_num_splits(40, padding=4), 8)

    def test_model_channels_not_multiple_of_norm_num_group(self):
        with self.assertRaises(ValueError):
            AutoencoderKlMaisi(
                spatial_dims=3,
                in_channels=1,
                out_channels=1,
                num_channels=(24, 24, 24),
                attention_levels=(False, False, False),
                latent_channels=8,
                num_res_blocks=(1, 1, 1),
                norm_num_groups=16,
                num_splits=2,
                print_info=False,
            )

    def test_model_num_channels_not_same_size_of_attention_levels(self):
        with self.assertRaises(ValueError):
            AutoencoderKlMaisi(
                spatial_dims=3,
                in_channels=1,
                out_channels=1,
                num_channels=(24, 24, 24),
                attention_levels=(False, False),
                latent_channels=8,
                num_res_blocks=(1, 1, 1),
                norm_num_groups=16,
                num_splits=2,
                print_info=False,
            )

    def test_model_num_channels_not_same_size_of_num_res_blocks(self):
        with self.assertRaises(ValueError):
            AutoencoderKlMaisi(
                spatial_dims=3,
                in_channels=1,
                out_channels=1,
                num_channels=(24, 24),
                attention_levels=(False, False, False),
                latent_channels=8,
                num_res_blocks=(8, 8, 8),
                norm_num_groups=16,
                num_splits=2,
                print_info=False,
            )

    def test_shape_reconstruction(self):
        input_param, input_shape, expected_shape, _ = CASES[0]
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.reconstruct(torch.randn(input_shape).to(device))
            self.assertEqual(result.shape, expected_shape)

    def test_shape_reconstruction_with_convtranspose_and_checkpointing(self):
        input_param, input_shape, expected_shape, _ = CASES[0]
        input_param = input_param.copy()
        input_param.update({"use_checkpointing": True, "use_convtranspose": True})
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.reconstruct(torch.randn(input_shape).to(device))
            self.assertEqual(result.shape, expected_shape)

    def test_shape_encode(self):
        input_param, input_shape, _, expected_latent_shape = CASES[0]
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.encode(torch.randn(input_shape).to(device))
            self.assertEqual(result[0].shape, expected_latent_shape)
            self.assertEqual(result[1].shape, expected_latent_shape)

    def test_shape_encode_with_convtranspose_and_checkpointing(self):
        input_param, input_shape, _, expected_latent_shape = CASES[0]
        input_param = input_param.copy()
        input_param.update({"use_checkpointing": True, "use_convtranspose": True})
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.encode(torch.randn(input_shape).to(device))
            self.assertEqual(result[0].shape, expected_latent_shape)
            self.assertEqual(result[1].shape, expected_latent_shape)

    def test_shape_sampling(self):
        input_param, _, _, expected_latent_shape = CASES[0]
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.sampling(
                torch.randn(expected_latent_shape).to(device), torch.randn(expected_latent_shape).to(device)
            )
            self.assertEqual(result.shape, expected_latent_shape)

    def test_shape_sampling_convtranspose_and_checkpointing(self):
        input_param, _, _, expected_latent_shape = CASES[0]
        input_param = input_param.copy()
        input_param.update({"use_checkpointing": True, "use_convtranspose": True})
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.sampling(
                torch.randn(expected_latent_shape).to(device), torch.randn(expected_latent_shape).to(device)
            )
            self.assertEqual(result.shape, expected_latent_shape)

    def test_shape_decode(self):
        input_param, expected_input_shape, _, latent_shape = CASES[0]
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.decode(torch.randn(latent_shape).to(device))
            self.assertEqual(result.shape, expected_input_shape)

    def test_shape_decode_convtranspose_and_checkpointing(self):
        input_param, expected_input_shape, _, latent_shape = CASES[0]
        input_param = input_param.copy()
        input_param.update({"use_checkpointing": True, "use_convtranspose": True})
        net = AutoencoderKlMaisi(**input_param).to(device)
        with eval_mode(net):
            result = net.decode(torch.randn(latent_shape).to(device))
            self.assertEqual(result.shape, expected_input_shape)


if __name__ == "__main__":
    unittest.main()
