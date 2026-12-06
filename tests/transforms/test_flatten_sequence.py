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

from monai.transforms import FlattenSequence


class TestFlattenSequence(unittest.TestCase):
    def setUp(self):
        self.transform = FlattenSequence()

    def test_flattens_lists_and_tuples_one_level(self):
        cases = [
            ([[1, 2], [3, 4]], [1, 2, 3, 4]),
            (((1, 2), (3, 4)), [1, 2, 3, 4]),
            ([[1, [2]], [3]], [1, [2], 3]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                self.assertEqual(self.transform(data), expected)

    def test_empty_and_non_nested_sequences_are_returned_unchanged(self):
        cases = [[], (), [1, 2], [1, [2, 3]], (1, 2)]
        for data in cases:
            with self.subTest(data=data):
                self.assertIs(self.transform(data), data)

    def test_non_sequence_values_are_returned_unchanged(self):
        tensor = torch.tensor([[1, 2], [3, 4]])
        for data in (1, None, "not-a-sequence", tensor):
            with self.subTest(data=type(data).__name__):
                self.assertIs(self.transform(data), data)


if __name__ == "__main__":
    unittest.main()
