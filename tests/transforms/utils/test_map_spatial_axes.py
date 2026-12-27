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

from monai.transforms.utils import map_spatial_axes


class TestMapSpatialAxes(unittest.TestCase):
    def test_channel_first(self):
        """Test channel-first mapping."""
         self.assertEqual(map_spatial_axes(4, None, channel_first=True), [1, 2, 3])
        self.assertEqual(map_spatial_axes(4, [0, 1], channel_first=True), [1, 2])
        self.assertEqual(map_spatial_axes(4, [0, -1], channel_first=True), [1, 3])

    def test_channel_last(self):
        """Test channel-last mapping."""
        self.assertEqual(map_spatial_axes(4, None, channel_first=False), [0, 1, 2])
        self.assertEqual(map_spatial_axes(4, [0, 1], channel_first=False), [0, 1])
        self.assertEqual(map_spatial_axes(4, [0, -1], channel_first=False), [0, -2])
        self.assertEqual(map_spatial_axes(4, [-3, -2, -1], channel_first=False), [-4, -3, -2])


if __name__ == "__main__":
    unittest.main()
