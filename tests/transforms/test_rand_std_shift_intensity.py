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

from monai.transforms import RandStdShiftIntensity
from tests.test_utils import TEST_NDARRAYS, NumpyImageTestCase2D, assert_allclose


class TestRandStdShiftIntensity(NumpyImageTestCase2D):
    @parameterized.expand([[p] for p in TEST_NDARRAYS])
    def test_value(self, p):
        np.random.seed(0)
        # simulate the randomize() of transform
        np.random.random()
        factor = np.random.uniform(low=-1.0, high=1.0)
        offset = factor * np.std(self.imt)
        expected = p(self.imt + offset)
        shifter = RandStdShiftIntensity(factors=1.0, prob=1.0)
        shifter.set_random_state(seed=0)
        _imt = p(self.imt)
        result = shifter(_imt)
        if isinstance(_imt, torch.Tensor):
            self.assertEqual(result.dtype, _imt.dtype)
        assert_allclose(result, expected, atol=0, rtol=1e-5, type_test="tensor")

    @parameterized.expand([[p] for p in TEST_NDARRAYS])
    def test_input_unchanged(self, p):
        """The input image is not modified, so repeated calls with a fixed factor give the same result."""
        image = p(self.imt.astype(np.float32))
        shifter = RandStdShiftIntensity(factors=(1.0, 1.0), prob=1.0)
        result = shifter(image)
        assert_allclose(image, self.imt, type_test=False)
        assert_allclose(result, shifter(image), type_test=False)


if __name__ == "__main__":
    unittest.main()
