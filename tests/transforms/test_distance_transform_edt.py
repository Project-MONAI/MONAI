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

from monai.transforms import DistanceTransformEDT, DistanceTransformEDTd
from monai.transforms.utils import distance_transform_edt
from monai.transforms.utils_triton_edt import has_triton
from tests.test_utils import assert_allclose, has_cupy, optional_import, skip_if_no_cuda

momorphology, has_cucim = optional_import("cucim.core.operations.morphology")
ndimage, has_ndimage = optional_import("scipy.ndimage")
cp, _ = optional_import("cupy")

TEST_CASES = [
    [
        np.array(
            ([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 1, 0, 0]],), dtype=np.float32
        ),
        np.array(
            [
                [
                    [0.0, 1.0, 1.4142, 2.2361, 3.0],
                    [0.0, 0.0, 1.0, 2.0, 2.0],
                    [0.0, 1.0, 1.4142, 1.4142, 1.0],
                    [0.0, 1.0, 1.4142, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ]
            ]
        ),
    ],
    [  # Example 4D input to test channel-wise CuPy
        np.array(
            [[[[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 1, 0, 0]]]], dtype=np.float32
        ),
        np.array(
            [
                [
                    [
                        [0.0, 1.0, 1.4142, 2.2361, 3.0],
                        [0.0, 0.0, 1.0, 2.0, 2.0],
                        [0.0, 1.0, 1.4142, 1.4142, 1.0],
                        [0.0, 1.0, 1.4142, 1.0, 0.0],
                        [0.0, 1.0, 1.0, 0.0, 0.0],
                    ]
                ]
            ]
        ),
    ],
    [
        np.array(
            [
                [
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
                [
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
                [
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                [
                    [0.0, 1.0, 1.4142135, 2.236068, 3.0],
                    [0.0, 0.0, 1.0, 2.0, 2.0],
                    [0.0, 1.0, 1.4142135, 1.4142135, 1.0],
                    [0.0, 1.0, 1.4142135, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
                [
                    [0.0, 1.0, 1.4142135, 2.236068, 3.0],
                    [0.0, 0.0, 1.0, 2.0, 2.0],
                    [0.0, 1.0, 1.4142135, 1.4142135, 1.0],
                    [0.0, 1.0, 1.4142135, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
                [
                    [0.0, 1.0, 1.4142135, 2.236068, 3.0],
                    [0.0, 0.0, 1.0, 2.0, 2.0],
                    [0.0, 1.0, 1.4142135, 1.4142135, 1.0],
                    [0.0, 1.0, 1.4142135, 1.0, 0.0],
                    [0.0, 1.0, 1.0, 0.0, 0.0],
                ],
            ],
            dtype=np.float32,
        ),
    ],
]

SAMPLING_TEST_CASES = [
    [
        2,
        np.array(
            ([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 1, 0, 0]],), dtype=np.float32
        ),
        np.array(
            [
                [
                    [0.0, 2.0, 2.828427, 4.472136, 6.0],
                    [0.0, 0.0, 2.0, 4.0, 4.0],
                    [0.0, 2.0, 2.828427, 2.828427, 2.0],
                    [0.0, 2.0, 2.828427, 2.0, 0.0],
                    [0.0, 2.0, 2.0, 0.0, 0.0],
                ]
            ]
        ),
    ]
]

RAISES_TEST_CASES = (
    [  # Example 4D input. Should raise under CuPy
        np.array(
            [[[[[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 1, 1, 0, 0]]]]],
            dtype=np.float32,
        )
    ],
)


class TestDistanceTransformEDT(unittest.TestCase):
    @parameterized.expand(TEST_CASES)
    def test_scipy_transform(self, input, expected_output):
        transform = DistanceTransformEDT()
        output = transform(input)
        assert_allclose(output, expected_output, atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(TEST_CASES)
    def test_scipy_transformd(self, input, expected_output):
        transform = DistanceTransformEDTd(keys=("to_transform",))
        data = {"to_transform": input}
        data_ = transform(data)
        output = data_["to_transform"]
        assert_allclose(output, expected_output, atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(SAMPLING_TEST_CASES)
    def test_scipy_sampling(self, sampling, input, expected_output):
        transform = DistanceTransformEDT(sampling=sampling)
        output = transform(input)
        assert_allclose(output, expected_output, atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(TEST_CASES)
    @skip_if_no_cuda
    @unittest.skipUnless(has_cupy(), "CuPy is required.")
    @unittest.skipUnless(momorphology, "cuCIM transforms are required.")
    def test_cucim_transform(self, input, expected_output):
        input_ = torch.tensor(input, device="cuda")
        transform = DistanceTransformEDT()
        output = transform(input_)
        assert_allclose(cp.asnumpy(output), cp.asnumpy(expected_output), atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(SAMPLING_TEST_CASES)
    @skip_if_no_cuda
    @unittest.skipUnless(has_cupy(), "CuPy is required.")
    @unittest.skipUnless(momorphology, "cuCIM transforms are required.")
    def test_cucim_sampling(self, sampling, input, expected_output):
        input_ = torch.tensor(input, device="cuda")
        transform = DistanceTransformEDT(sampling=sampling)
        output = transform(input_)
        assert_allclose(cp.asnumpy(output), cp.asnumpy(expected_output), atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(RAISES_TEST_CASES)
    @skip_if_no_cuda
    @unittest.skipUnless(has_cupy(), "CuPy is required.")
    @unittest.skipUnless(momorphology, "cuCIM transforms are required.")
    def test_cucim_raises(self, raises):
        """Currently images of shape a certain shape are supported. This test checks for the according error message"""
        input_ = torch.tensor(raises, device="cuda")
        transform = DistanceTransformEDT()
        with self.assertRaises(RuntimeError):
            transform(input_)

    @parameterized.expand(TEST_CASES)
    @skip_if_no_cuda
    @unittest.skipUnless(has_triton, "Triton is required.")
    def test_triton_transform(self, input, expected_output):
        input_ = torch.tensor(input, device="cuda")
        transform = DistanceTransformEDT()
        output = transform(input_)
        self.assertEqual(output.device.type, "cuda")
        assert_allclose(output.cpu().numpy(), expected_output, atol=1e-4, rtol=1e-4, type_test=False)

    @parameterized.expand(SAMPLING_TEST_CASES)
    @skip_if_no_cuda
    @unittest.skipUnless(has_triton, "Triton is required.")
    def test_triton_sampling(self, sampling, input, expected_output):
        input_ = torch.tensor(input, device="cuda")
        transform = DistanceTransformEDT(sampling=sampling)
        output = transform(input_)
        self.assertEqual(output.device.type, "cuda")
        assert_allclose(output.cpu().numpy(), expected_output, atol=1e-4, rtol=1e-4, type_test=False)

    @skip_if_no_cuda
    @unittest.skipUnless(has_triton, "Triton is required.")
    @unittest.skipUnless(has_ndimage, "SciPy is required.")
    def test_triton_3d_anisotropic_and_edge_cases(self):
        rng = np.random.default_rng(42)
        arr = (rng.random((2, 19, 23, 17)) > 0.2).astype(np.float32)
        arr[:, 0, 0, 0] = 0.0
        sampling = [1.5, 0.7, 0.7]

        ref = np.stack([ndimage.distance_transform_edt(arr[c], sampling=sampling) for c in range(2)], axis=0)
        t_in = torch.from_numpy(arr).cuda()
        out_fp32 = distance_transform_edt(t_in, sampling=sampling, float64_distances=False)
        out_fp64 = distance_transform_edt(t_in, sampling=sampling, float64_distances=True)
        assert_allclose(out_fp32.cpu().numpy(), ref, atol=1e-5, rtol=1e-5, type_test=False)
        assert_allclose(out_fp64.cpu().numpy(), ref, atol=1e-12, rtol=1e-12, type_test=False)

        # All-zero and all-one edge cases must match SciPy
        for fill_val in (0.0, 1.0):
            edge = np.full((1, 11, 13, 7), fill_val, dtype=np.float32)
            ref_edge = ndimage.distance_transform_edt(edge[0], sampling=sampling)[None]
            out_edge = distance_transform_edt(torch.from_numpy(edge).cuda(), sampling=sampling, float64_distances=True)
            assert_allclose(out_edge.cpu().numpy(), ref_edge, atol=1e-12, rtol=1e-12, type_test=False)

        # Non-contiguous tensor
        t_nc = t_in.transpose(1, 3)
        ref_nc = np.stack(
            [ndimage.distance_transform_edt(arr.transpose(0, 3, 2, 1)[c], sampling=sampling) for c in range(2)], axis=0
        )
        out_nc = distance_transform_edt(t_nc, sampling=sampling)
        assert_allclose(out_nc.cpu().numpy(), ref_nc, atol=1e-5, rtol=1e-5, type_test=False)

    @skip_if_no_cuda
    @unittest.skipUnless(has_triton, "Triton is required.")
    @unittest.skipUnless(has_ndimage, "SciPy is required.")
    def test_triton_numpy_scalar_and_zero_sampling(self):
        rng = np.random.default_rng(7)
        arr = (rng.random((1, 9, 11)) > 0.3).astype(np.float32)
        t_in = torch.from_numpy(arr).cuda()

        # NumPy floating-point and integer scalar sampling
        for sp in (np.float32(0.7), np.float64(1.25), np.int64(2), np.int32(3)):
            ref = ndimage.distance_transform_edt(arr[0], sampling=sp)[None]
            out = distance_transform_edt(t_in, sampling=sp, float64_distances=True)
            assert_allclose(out.cpu().numpy(), ref, atol=1e-12, rtol=1e-12, type_test=False)

        # Zero-spacing inputs (all-zero, all-one, and mixed masks) must match SciPy
        for mask_2d in (
            np.zeros((1, 8, 10), dtype=np.float32),
            np.ones((1, 8, 10), dtype=np.float32),
            arr,
        ):
            t_mask = torch.from_numpy(mask_2d).cuda()
            for sp in ([0.0, 1.0], [1.0, 0.0], [0.0, 0.0]):
                ref = ndimage.distance_transform_edt(mask_2d[0], sampling=sp)[None]
                out = distance_transform_edt(t_mask, sampling=sp, float64_distances=True)
                assert_allclose(out.cpu().numpy(), ref, atol=1e-12, rtol=1e-12, type_test=False)


if __name__ == "__main__":
    unittest.main()
