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
from parameterized import parameterized

from monai.metrics.utils import prepare_spacing

# singleton inner sequences are expanded to the image dimensions, as documented in
# hausdorff_distance.py, surface_distance.py and surface_dice.py
TEST_CASE_SINGLETON_INNER = [
    [[[0.8], [0.7], [1.2]], 3, 3, [[0.8, 0.8, 0.8], [0.7, 0.7, 0.7], [1.2, 1.2, 1.2]]],
    [[[0.8], [0.7]], 2, 3, [[0.8, 0.8, 0.8], [0.7, 0.7, 0.7]]],
    [[[0.8], [0.7]], 2, 2, [[0.8, 0.8], [0.7, 0.7]]],
    [[[0.8], [0.7]], 2, 1, [[0.8], [0.7]]],
]

TEST_CASE_MIXED_INNER = [
    [[[0.8, 0.5, 0.9], [1.0]], 2, 3, [[0.8, 0.5, 0.9], [1.0, 1.0, 1.0]]],
    [[[1.0], [0.8, 0.5, 0.9]], 2, 3, [[1.0, 1.0, 1.0], [0.8, 0.5, 0.9]]],
]

TEST_CASE_INVALID = [[[[0.8, 0.7]], 1, 3], [[[0.8], [0.7]], 3, 3], [[[0.8, 0.5], [0.7, 0.6]], 2, 3]]


class TestPrepareSpacing(unittest.TestCase):
    @parameterized.expand(TEST_CASE_SINGLETON_INNER + TEST_CASE_MIXED_INNER)
    def test_sequence_of_sequences(self, spacing, batch_size, img_dim, expected):
        result = prepare_spacing(spacing=spacing, batch_size=batch_size, img_dim=img_dim)
        self.assertEqual(len(result), batch_size)
        for value, expected_value in zip(result, expected):
            self.assertEqual(np.shape(value), (img_dim,))
            np.testing.assert_allclose(value, expected_value)

    @parameterized.expand(TEST_CASE_SINGLETON_INNER)
    def test_ndarray_input(self, spacing, batch_size, img_dim, expected):
        result = prepare_spacing(spacing=np.asarray(spacing, dtype=float), batch_size=batch_size, img_dim=img_dim)
        self.assertEqual(len(result), batch_size)
        for value, expected_value in zip(result, expected):
            self.assertEqual(np.shape(value), (img_dim,))
            np.testing.assert_allclose(value, expected_value)

    @parameterized.expand(TEST_CASE_INVALID)
    def test_invalid_spacing(self, spacing, batch_size, img_dim):
        with self.assertRaises(ValueError):
            prepare_spacing(spacing=spacing, batch_size=batch_size, img_dim=img_dim)

    def test_unchanged_forms(self):
        self.assertEqual(prepare_spacing(spacing=None, batch_size=2, img_dim=3), [None, None])
        self.assertEqual(prepare_spacing(spacing=0.8, batch_size=2, img_dim=3), [0.8, 0.8])
        self.assertEqual(
            prepare_spacing(spacing=[0.8, 0.5, 0.9], batch_size=2, img_dim=3), [[0.8, 0.5, 0.9], [0.8, 0.5, 0.9]]
        )
        spacing = [[0.8, 0.5, 0.9], [0.7, 0.6, 1.0]]
        self.assertEqual(prepare_spacing(spacing=spacing, batch_size=2, img_dim=3), spacing)


if __name__ == "__main__":
    unittest.main()
