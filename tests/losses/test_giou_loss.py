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

from monai.losses import BoxGIoULoss

TEST_CASES = [
    [  # shape: (1, 4), (1, 4)
        {"input": torch.tensor([[1.0, 1.0, 2.0, 2.0]]), "target": torch.tensor([[1.0, 1.0, 2.0, 2.0]])},
        0.0,
    ],
    [  # shape: (1, 6), (1, 6)
        {
            "input": torch.tensor([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]]),
            "target": torch.tensor([[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]]),
        },
        0.0,
    ],
    [  # integer boxes should not truncate loss to 0
        {
            "input": torch.tensor([[0, 0, 10, 10]], dtype=torch.int64),
            "target": torch.tensor([[1, 1, 11, 11]], dtype=torch.int64),
        },
        0.33585665,
    ],
    [  # int32 boxes should not truncate loss to 0
        {
            "input": torch.tensor([[0, 0, 10, 10]], dtype=torch.int32),
            "target": torch.tensor([[1, 1, 11, 11]], dtype=torch.int32),
        },
        0.33585665,
    ],
    [  # uint8 boxes should not truncate loss to 0
        {
            "input": torch.tensor([[0, 0, 10, 10]], dtype=torch.uint8),
            "target": torch.tensor([[1, 1, 11, 11]], dtype=torch.uint8),
        },
        0.33585665,
    ],
    [  # disjoint integer boxes should preserve fractional loss > 1
        {
            "input": torch.tensor([[0, 0, 2, 2]], dtype=torch.int64),
            "target": torch.tensor([[4, 4, 6, 6]], dtype=torch.int64),
        },
        1.7777778,
    ],
]


class TestGIoULoss(unittest.TestCase):

    @parameterized.expand(TEST_CASES)
    def test_result(self, input_data, expected_val):
        loss = BoxGIoULoss()
        result = loss(**input_data)
        self.assertTrue(result.dtype.is_floating_point)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected_val, atol=1e-4, rtol=1e-4)

    @parameterized.expand(
        [
            (torch.float16, torch.float16),
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
            (torch.int32, torch.float32),
            (torch.int64, torch.float32),
            (torch.uint8, torch.float32),
        ]
    )
    def test_output_dtype(self, input_dtype, expected_dtype):
        loss = BoxGIoULoss()
        b1 = torch.tensor([[0, 0, 10, 10]], dtype=input_dtype)
        b2 = torch.tensor([[1, 1, 11, 11]], dtype=input_dtype)
        result = loss(b1, b2)
        self.assertEqual(result.dtype, expected_dtype)

    def test_ill_shape(self):
        loss = BoxGIoULoss()
        with self.assertRaisesRegex(ValueError, ""):
            loss(torch.ones((1, 2, 3)), torch.ones((1, 1, 2, 3)))

    def test_with_cuda(self):
        loss = BoxGIoULoss()
        i = torch.tensor([[1.0, 1.0, 2.0, 2.0]])
        j = torch.tensor([[1.0, 1.0, 2.0, 2.0]])
        if torch.cuda.is_available():
            i = i.cuda()
            j = j.cuda()
        output = loss(i, j)
        np.testing.assert_allclose(output.detach().cpu().numpy(), 0.0, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
