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

from monai.metrics import MMDMetric


def gaussian_kernel(a, b):
    return torch.exp(-torch.cdist(a, b).square() / 2)


def gaussian_reference(a, b):
    return np.exp(-np.sum((a - b) ** 2) / 2)


def reference_mmd(x, y, k):
    # Gretton et al. 2012, Eq. 3
    m, n = len(x), len(y)
    xx = sum(k(x[i], x[j]) for i in range(m) for j in range(m) if j != i) / (m * (m - 1))
    yy = sum(k(y[i], y[j]) for i in range(n) for j in range(n) if j != i) / (n * (n - 1))
    xy = sum(k(x[i], y[j]) for i in range(m) for j in range(n)) / (m * n)
    return xx + yy - 2 * xy


TEST_CASES = [
    [{"y_mapping": None}, {"y": torch.ones([3, 3, 144, 144]), "y_pred": torch.ones([3, 3, 144, 144])}, 0.0],
    [{"y_mapping": None}, {"y": torch.ones([3, 3, 144, 144, 144]), "y_pred": torch.ones([3, 3, 144, 144, 144])}, 0.0],
    [
        {"y_mapping": lambda x: x.square()},
        {"y": torch.ones([3, 3, 144, 144]), "y_pred": torch.ones([3, 3, 144, 144])},
        0.0,
    ],
    [
        {"y_mapping": lambda x: x.square()},
        {"y": torch.ones([3, 3, 144, 144, 144]), "y_pred": torch.ones([3, 3, 144, 144, 144])},
        0.0,
    ],
]

VALUE_TEST_CASES = [
    [None, None, np.dot],
    [None, gaussian_kernel, gaussian_reference],
    [torch.square, gaussian_kernel, gaussian_reference],
]


class TestMMDMetric(unittest.TestCase):

    @parameterized.expand(TEST_CASES)
    def test_results(self, input_param, input_data, expected_val):
        metric = MMDMetric(**input_param)
        results = metric(**input_data)
        np.testing.assert_allclose(results.detach().cpu().numpy(), expected_val, rtol=1e-4)

    @parameterized.expand(VALUE_TEST_CASES)
    def test_value(self, y_mapping, kernel, reference_kernel):
        g = torch.Generator().manual_seed(0)
        y = torch.randn([5, 1, 2, 2], generator=g, dtype=torch.float64)
        y_pred = torch.randn([5, 1, 2, 2], generator=g, dtype=torch.float64) + 1
        result = MMDMetric(y_mapping=y_mapping, kernel=kernel)(y, y_pred)
        if y_mapping is not None:
            y, y_pred = y_mapping(y), y_mapping(y_pred)
        expected = reference_mmd(y.view(5, -1).numpy(), y_pred.view(5, -1).numpy(), reference_kernel)
        np.testing.assert_allclose(result.numpy(), expected, rtol=1e-6)

    def test_if_inputs_different_shapes(self):
        with self.assertRaises(ValueError):
            MMDMetric()(torch.ones([3, 3, 144, 144]), torch.ones([3, 3, 145, 145]))

    def test_if_inputs_have_one_sample(self):
        with self.assertRaises(ValueError):
            MMDMetric()(torch.ones([1, 3, 144, 144]), torch.ones([1, 3, 144, 144]))


if __name__ == "__main__":
    unittest.main()
