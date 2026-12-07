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

from monai.data import MetaTensor
from monai.transforms import RandNonCentralChiNoiseD, RandNonCentralChiNoised, RandNonCentralChiNoiseDict
from tests.test_utils import TEST_NDARRAYS, NumpyImageTestCase2D

TESTS = []
for p in TEST_NDARRAYS:
    TESTS.append(["test_zero_mean_dof64", p, ["img1", "img2"], 0.0, 0.1, 64, True])
    TESTS.append(["test_non_zero_mean_dof64", p, ["img1", "img2"], 1.0, 0.5, 64, True])
    TESTS.append(["test_zero_mean_dof2", p, ["img1", "img2"], 0.0, 0.1, 2, True])
    TESTS.append(["test_non_zero_mean_dof2", p, ["img1", "img2"], 1.0, 0.5, 2, False])
    TESTS.append(["test_zero_mean_dof1", p, ["img1", "img2"], 0.0, 0.2, 1, False])

seed = 0


def _expected_noncentral_chi(
    rng: np.random.RandomState, img: np.ndarray, mean: float, std: float, dof: int, sample_std: bool, dtype: type
) -> np.ndarray:
    _std = float(rng.uniform(0, std)) if sample_std else float(std)
    n1 = rng.normal(0.0, _std, size=img.shape).astype(dtype, copy=False)
    chi2_scaled = ((_std**2) * rng.chisquare(df=dof - 1, size=img.shape)).astype(dtype, copy=False) if dof > 1 else None
    if mean == 0.0:
        signal_sq = (img + n1) ** 2
    else:
        signal = np.sqrt((img + mean) ** 2 + (dof - 1) * (mean**2))
        signal_sq = (signal + n1) ** 2
    if chi2_scaled is None:
        return np.sqrt(signal_sq)
    return np.sqrt(signal_sq + chi2_scaled)


class TestRandNonCentralChiNoised(NumpyImageTestCase2D):
    @parameterized.expand(TESTS)
    def test_correct_results(self, _, in_type, keys, mean, std, dof, sample_std):
        noise_fn = RandNonCentralChiNoised(
            keys=keys, prob=1.0, mean=mean, std=std, degrees_of_freedom=dof, sample_std=sample_std, dtype=np.float64
        )
        noise_fn.set_random_state(seed)
        noised = noise_fn({k: in_type(self.imt) for k in keys})

        rng = np.random.RandomState(seed)
        rng.random()  # single inner randomize(None) call before iterating over keys
        for k in keys:
            expected = _expected_noncentral_chi(rng, self.imt, mean, std, dof, sample_std, np.float64)
            if isinstance(noised[k], torch.Tensor):
                noised[k] = noised[k].cpu()
            np.testing.assert_allclose(expected, noised[k], atol=1e-5, rtol=1e-5)

    def test_different_shapes_and_missing_keys(self):
        noise_fn = RandNonCentralChiNoised(
            keys=["img1", "img2", "missing"], prob=1.0, std=0.1, degrees_of_freedom=16, allow_missing_keys=True
        )
        noise_fn.set_random_state(0)
        out = noise_fn({"img1": np.ones((2, 8, 8), dtype=np.float32), "img2": np.ones((1, 4, 6), dtype=np.float32)})
        self.assertEqual(tuple(out["img1"].shape), (2, 8, 8))
        self.assertEqual(tuple(out["img2"].shape), (1, 4, 6))
        self.assertNotIn("missing", out)

    def test_prob_zero_and_metatensor(self):
        affine = torch.eye(4, dtype=torch.float64) * 3.0
        affine[3, 3] = 1.0
        mt = MetaTensor(torch.ones((2, 8, 8), dtype=torch.float32), affine=affine, meta={"id": "case_1"})

        no_op = RandNonCentralChiNoised(keys=["img"], prob=0.0, std=0.5, degrees_of_freedom=32)
        no_op.set_random_state(0)
        out_skip = no_op({"img": mt})
        self.assertIsInstance(out_skip["img"], MetaTensor)
        torch.testing.assert_close(out_skip["img"].as_tensor(), mt.as_tensor())
        torch.testing.assert_close(out_skip["img"].affine, affine)

        applied = RandNonCentralChiNoised(
            keys=["img"], prob=1.0, std=0.1, degrees_of_freedom=32, channel_wise=True, relative=True
        )
        applied.set_random_state(0)
        out_applied = applied({"img": mt})
        self.assertIsInstance(out_applied["img"], MetaTensor)
        torch.testing.assert_close(out_applied["img"].affine, affine)
        self.assertEqual(out_applied["img"].meta["id"], "case_1")

    def test_aliases(self):
        self.assertIs(RandNonCentralChiNoiseD, RandNonCentralChiNoised)
        self.assertIs(RandNonCentralChiNoiseDict, RandNonCentralChiNoised)


if __name__ == "__main__":
    unittest.main()
