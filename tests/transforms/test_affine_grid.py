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

import numpy as np
import torch
from parameterized import parameterized

from monai.data import MetaTensor, set_track_meta
from monai.transforms import AffineGrid
from tests.test_utils import TEST_NDARRAYS_ALL, assert_allclose, is_tf32_env

TESTS = []
for p in TEST_NDARRAYS_ALL:
    for device in [None, "cpu", "cuda"] if torch.cuda.is_available() else [None, "cpu"]:
        TESTS.append(
            [
                {"device": device},
                {"spatial_size": (2, 2)},
                np.array([[[-0.5, -0.5], [0.5, 0.5]], [[-0.5, 0.5], [-0.5, 0.5]], [[1.0, 1.0], [1.0, 1.0]]]),
            ]
        )

        TESTS.append([{"device": device}, {"grid": p(np.ones((3, 3, 3)))}, p(np.ones((3, 3, 3)))])
        TESTS.append([{"device": device}, {"grid": p(torch.ones((3, 3, 3)))}, p(np.ones((3, 3, 3)))])
        TESTS.append(
            [
                {"rotate_params": (1.0, 1.0), "scale_params": (-20, 10), "device": device},
                {"grid": p(torch.ones((3, 3, 3)))},
                p(
                    torch.tensor(
                        [
                            [
                                [-19.2208, -19.2208, -19.2208],
                                [-19.2208, -19.2208, -19.2208],
                                [-19.2208, -19.2208, -19.2208],
                            ],
                            [
                                [-11.4264, -11.4264, -11.4264],
                                [-11.4264, -11.4264, -11.4264],
                                [-11.4264, -11.4264, -11.4264],
                            ],
                            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                        ]
                    )
                ),
            ]
        )
        TESTS.append(
            [
                {
                    "affine": p(
                        torch.tensor(
                            [[-10.8060, -8.4147, 0.0000], [-16.8294, 5.4030, 0.0000], [0.0000, 0.0000, 1.0000]]
                        )
                    )
                },
                {"grid": p(torch.ones((3, 3, 3)))},
                p(
                    torch.tensor(
                        [
                            [
                                [-19.2208, -19.2208, -19.2208],
                                [-19.2208, -19.2208, -19.2208],
                                [-19.2208, -19.2208, -19.2208],
                            ],
                            [
                                [-11.4264, -11.4264, -11.4264],
                                [-11.4264, -11.4264, -11.4264],
                                [-11.4264, -11.4264, -11.4264],
                            ],
                            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                        ]
                    )
                ),
            ]
        )
        TESTS.append(
            [
                {"rotate_params": (1.0, 1.0, 1.0), "scale_params": (-20, 10), "device": device},
                {"grid": p(torch.ones((4, 3, 3, 3)))},
                p(
                    torch.tensor(
                        [
                            [
                                [[-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435]],
                                [[-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435]],
                                [[-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435], [-9.5435, -9.5435, -9.5435]],
                            ],
                            [
                                [
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                ],
                                [
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                ],
                                [
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                    [-20.2381, -20.2381, -20.2381],
                                ],
                            ],
                            [
                                [[-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844]],
                                [[-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844]],
                                [[-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844], [-0.5844, -0.5844, -0.5844]],
                            ],
                            [
                                [[1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000]],
                                [[1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000]],
                                [[1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000], [1.0000, 1.0000, 1.0000]],
                            ],
                        ]
                    )
                ),
            ]
        )

_rtol = 5e-2 if is_tf32_env() else 1e-4


class TestAffineGrid(unittest.TestCase):
    @parameterized.expand(TESTS)
    def test_affine_grid(self, input_param, input_data, expected_val):
        g = AffineGrid(**input_param)
        set_track_meta(False)
        result, _ = g(**input_data)
        self.assertNotIsInstance(result, MetaTensor)
        self.assertIsInstance(result, torch.Tensor)
        set_track_meta(True)
        if "device" in input_data:
            self.assertEqual(result.device, input_data[device])
        assert_allclose(result, expected_val, type_test=False, rtol=_rtol)

    @parameterized.expand(
        [
            ((8, 9), False, np.float32),
            ((8, 9), True, np.float32),
            ((8, 9), False, None),
            ((5, 6, 7), False, np.float32),
            ((5, 6, 7), True, np.float64),
        ]
    )
    def test_get_affine_matches_call(self, spatial_size, align_corners, dtype):
        g = AffineGrid(
            rotate_params=(0.2, -0.1, 0.15)[: len(spatial_size)],
            translate_params=(1.2, -0.7, 0.4)[: len(spatial_size)],
            scale_params=(1.05, 0.95, 1.02)[: len(spatial_size)],
            dtype=dtype,
            align_corners=align_corners,
        )
        _, affine = g(spatial_size=spatial_size)
        affine_no_grid = g._get_affine(spatial_size)
        assert_allclose(affine_no_grid, affine)
        self.assertEqual(affine_no_grid.device, affine.device)
        self.assertEqual(affine_no_grid.dtype, affine.dtype)

        _, affine_lazy = g(spatial_size=spatial_size, lazy=True)
        assert_allclose(g._get_affine(spatial_size, lazy=True), affine_lazy)

    def test_get_affine_requires_spatial_size(self):
        with self.assertRaises(ValueError):
            AffineGrid()._get_affine(None)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_get_affine_device_matches_call(self):
        affine = torch.eye(3, device="cuda")
        for device in (None, "cpu", "cuda"):
            g = AffineGrid(affine=affine, device=device, dtype=np.float32)
            _, expected = g(spatial_size=(4, 4))
            actual = g._get_affine((4, 4))
            self.assertEqual(actual.device, expected.device)
            assert_allclose(actual, expected)

            _, expected_lazy = g(spatial_size=(4, 4), lazy=True)
            actual_lazy = g._get_affine((4, 4), lazy=True)
            if isinstance(expected_lazy, torch.Tensor):
                self.assertEqual(actual_lazy.device, expected_lazy.device)
            assert_allclose(actual_lazy, expected_lazy)


if __name__ == "__main__":
    unittest.main()
