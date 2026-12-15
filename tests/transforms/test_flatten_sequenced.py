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

from monai.transforms import FlattenSequenced


class TestFlattenSequenced(unittest.TestCase):
    def test_only_selected_keys_are_changed_without_mutating_input(self):
        selected = [[1, 2], [3]]
        other = [[4, 5], [6]]
        data = {"selected": selected, "other": other, "metadata": "unchanged"}

        result = FlattenSequenced(keys="selected")(data)

        self.assertEqual(result["selected"], [1, 2, 3])
        self.assertIs(result["other"], other)
        self.assertIs(result["metadata"], data["metadata"])
        self.assertIs(result["other"], data["other"])
        self.assertEqual(data["selected"], selected)

    def test_multiple_keys_are_flattened(self):
        data = {"a": [[1], [2]], "b": ((3, 4), (5,)), "c": [[6], [7]]}
        result = FlattenSequenced(keys=["a", "b"])(data)
        self.assertEqual(result["a"], [1, 2])
        self.assertEqual(result["b"], [3, 4, 5])
        self.assertEqual(result["c"], [[6], [7]])

    def test_allow_missing_keys(self):
        data = {"a": [[1], [2]]}
        result = FlattenSequenced(keys=["missing", "a"], allow_missing_keys=True)(data)
        self.assertEqual(result, {"a": [1, 2]})

    def test_missing_key_raises_by_default(self):
        with self.assertRaises(KeyError):
            FlattenSequenced(keys=["missing"])({"a": [[1], [2]]})


if __name__ == "__main__":
    unittest.main()
