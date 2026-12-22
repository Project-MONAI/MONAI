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

import math
import unittest

import numpy as np
import torch
from parameterized import parameterized

from monai.transforms.post.array import ProbNMS
from tests.test_utils import TEST_NDARRAYS, assert_allclose

TESTS = []
for p in TEST_NDARRAYS:
    probs_map_1 = p(np.random.rand(100, 100).clip(0, 0.5))
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.5, "box_size": 10}, probs_map_1, []])

    probs_map_2 = p(np.random.rand(100, 100).clip(0, 0.5))
    probs_map_2[33, 33] = 0.7
    probs_map_2[66, 66] = 0.9
    expected_2 = [[0.9, 66, 66], [0.7, 33, 33]]
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.5, "box_size": [10, 10]}, probs_map_2, expected_2])

    probs_map_3 = p(np.random.rand(100, 100).clip(0, 0.5))
    probs_map_3[56, 58] = 0.7
    probs_map_3[60, 66] = 0.8
    probs_map_3[66, 66] = 0.9
    expected_3 = [[0.9, 66, 66], [0.8, 60, 66]]
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.5, "box_size": (10, 20)}, probs_map_3, expected_3])

    probs_map_4 = p(np.random.rand(100, 100).clip(0, 0.5))
    probs_map_4[33, 33] = 0.7
    probs_map_4[66, 66] = 0.9
    expected_4 = [[0.9, 66, 66]]
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.8, "box_size": 10}, probs_map_4, expected_4])

    probs_map_5 = p(np.random.rand(100, 100).clip(0, 0.5))
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.5, "sigma": 0.1}, probs_map_5, []])

    probs_map_6 = p(np.random.rand(100, 100).clip(0, 0.5))
    probs_map_6[33, 33] = 0.7
    probs_map_6[66, 66] = 0.9
    expected_6 = [[0.9, 66, 66], [0.7, 33, 33]]
    TESTS.append([{"spatial_dims": 2, "prob_threshold": 0.5, "sigma": 0.1}, probs_map_6, expected_6])

    probs_map_3d = p(torch.rand([50, 50, 50]).uniform_(0, 0.5))
    probs_map_3d[25, 25, 25] = 0.7
    probs_map_3d[45, 45, 45] = 0.9
    expected_3d = [[0.9, 45, 45, 45], [0.7, 25, 25, 25]]
    TESTS.append([{"spatial_dims": 3, "prob_threshold": 0.5, "box_size": (10, 10, 10)}, probs_map_3d, expected_3d])

    # smoothing must remove an isolated high value and find the center of a 9-pixel wide block along every axis
    for spatial_dims in (2, 3):
        probs_map_smooth = p(np.zeros([40] * spatial_dims))
        probs_map_smooth[(5,) * spatial_dims] = 0.95
        probs_map_smooth[(slice(20, 29),) * spatial_dims] = 0.9
        expected_smooth = [[0.9 * math.erf(4.5 / (2.0 * math.sqrt(2.0))) ** spatial_dims] + [24] * spatial_dims]
        TESTS.append([{"spatial_dims": spatial_dims, "sigma": 2.0}, probs_map_smooth, expected_smooth])

        # integer maps must be smoothed in floating point
        probs_map_int = p(np.zeros([40] * spatial_dims, dtype=np.uint8))
        probs_map_int[(slice(20, 29),) * spatial_dims] = 200
        expected_int = [[200 * math.erf(4.5 / (2.0 * math.sqrt(2.0))) ** spatial_dims] + [24] * spatial_dims]
        TESTS.append([{"spatial_dims": spatial_dims, "sigma": 2.0, "prob_threshold": 127}, probs_map_int, expected_int])


class TestProbNMS(unittest.TestCase):
    @parameterized.expand(TESTS)
    def test_output(self, class_args, probs_map, expected):
        nms = ProbNMS(**class_args)
        output = nms(probs_map)
        assert_allclose(output, expected, rtol=1e-5)  # smoothing is computed in float32


if __name__ == "__main__":
    unittest.main()
