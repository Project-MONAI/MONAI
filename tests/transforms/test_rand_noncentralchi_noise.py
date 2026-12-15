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
from monai.transforms import RandNonCentralChiNoise
from tests.test_utils import TEST_NDARRAYS, NumpyImageTestCase2D

TESTS = []
for p in TEST_NDARRAYS:
    TESTS.append(("test_zero_mean_dof64", p, 0.0, 0.1, 64, True))
    TESTS.append(("test_non_zero_mean_dof64", p, 1.0, 0.5, 64, True))
    TESTS.append(("test_zero_mean_dof2", p, 0.0, 0.1, 2, True))
    TESTS.append(("test_non_zero_mean_dof2", p, 1.0, 0.5, 2, False))
    TESTS.append(("test_zero_mean_dof1", p, 0.0, 0.2, 1, False))
    TESTS.append(("test_non_zero_mean_dof1", p, 0.5, 0.2, 1, True))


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


class TestRandNonCentralChiNoise(NumpyImageTestCase2D):
    @parameterized.expand(TESTS)
    def test_correct_results(self, _, in_type, mean, std, dof, sample_std):
        seed = 0
        noise_fn = RandNonCentralChiNoise(prob=1.0, mean=mean, std=std, degrees_of_freedom=dof, sample_std=sample_std)
        noise_fn.set_random_state(seed)
        im = in_type(self.imt)
        noised = noise_fn(im)
        if isinstance(im, torch.Tensor):
            self.assertEqual(im.dtype, noised.dtype)

        rng = np.random.RandomState(seed)
        rng.random()
        expected = _expected_noncentral_chi(rng, self.imt, mean, std, dof, sample_std, np.float32)

        if isinstance(noised, torch.Tensor):
            noised = noised.cpu()
        np.testing.assert_allclose(expected, noised, atol=1e-5, rtol=1e-5)

    @parameterized.expand(
        [
            ("global_relative", False, True, 0.0, 0.1, 8, False),
            ("channel_wise_scalar", True, False, 0.0, 0.1, 16, True),
            ("channel_wise_seq", True, False, (0.0, 0.5, 1.0), (0.1, 0.2, 0.3), 8, False),
            ("channel_wise_relative", True, True, (0.0, 0.2, 0.0), (0.1, 0.2, 0.3), 16, False),
        ]
    )
    def test_channel_wise_and_relative(self, _, channel_wise, relative, mean, std, dof, sample_std):
        seed = 42
        base_np = np.arange(3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8) / 100.0
        for in_type in TEST_NDARRAYS:
            im = in_type(base_np.copy())
            im_before = im.clone() if isinstance(im, torch.Tensor) else im.copy()

            noise_fn = RandNonCentralChiNoise(
                prob=1.0,
                mean=mean,
                std=std,
                degrees_of_freedom=dof,
                channel_wise=channel_wise,
                relative=relative,
                sample_std=sample_std,
            )
            noise_fn.set_random_state(seed)
            noised = noise_fn(im)

            # Verify caller's input is not mutated in-place
            if isinstance(im, torch.Tensor):
                torch.testing.assert_close(im, im_before)
            else:
                np.testing.assert_array_equal(im, im_before)

            rng = np.random.RandomState(seed)
            rng.random()
            if channel_wise:
                means = mean if isinstance(mean, tuple) else (mean,) * len(base_np)
                stds = std if isinstance(std, tuple) else (std,) * len(base_np)
                expected = np.empty_like(base_np)
                for i in range(len(base_np)):
                    ch_std = float(torch.as_tensor(base_np[i]).std().item()) if relative else 1.0
                    eff_std = float(stds[i]) * ch_std if relative else float(stds[i])
                    expected[i] = _expected_noncentral_chi(
                        rng, base_np[i], float(means[i]), eff_std, dof, sample_std, np.float32
                    )
            else:
                img_std = float(torch.as_tensor(base_np).std().item()) if relative else 1.0
                eff_std = float(std) * img_std if relative else float(std)
                expected = _expected_noncentral_chi(rng, base_np, float(mean), eff_std, dof, sample_std, np.float32)

            if isinstance(noised, torch.Tensor):
                noised = noised.cpu()
            np.testing.assert_allclose(expected, noised, atol=1e-5, rtol=1e-5)

    def test_prob_zero_and_zero_std(self):
        im = torch.tensor(self.imt)
        no_op = RandNonCentralChiNoise(prob=0.0, std=0.5, degrees_of_freedom=64)
        no_op.set_random_state(0)
        out = no_op(im)
        torch.testing.assert_close(out.as_tensor() if isinstance(out, MetaTensor) else out, im)

        zero_std = RandNonCentralChiNoise(prob=1.0, mean=0.0, std=0.0, degrees_of_freedom=64, sample_std=False)
        zero_std.set_random_state(0)
        out_zero = zero_std(im)
        torch.testing.assert_close(
            out_zero.as_tensor() if isinstance(out_zero, MetaTensor) else out_zero, torch.abs(im)
        )

    def test_metatensor_preserved(self):
        affine = torch.eye(4, dtype=torch.float64) * 2.0
        affine[3, 3] = 1.0
        meta = {"filename_or_obj": "brain.nii.gz", "custom_tag": 123}
        mt = MetaTensor(torch.ones((3, 8, 8), dtype=torch.float32), affine=affine, meta=meta)

        for prob, channel_wise in [(1.0, False), (1.0, True), (0.0, False)]:
            noise_fn = RandNonCentralChiNoise(
                prob=prob, std=0.1, degrees_of_freedom=16, channel_wise=channel_wise, relative=True
            )
            noise_fn.set_random_state(0)
            out = noise_fn(mt)
            self.assertIsInstance(out, MetaTensor)
            torch.testing.assert_close(out.affine, affine)
            self.assertEqual(out.meta["filename_or_obj"], "brain.nii.gz")
            self.assertEqual(out.meta["custom_tag"], 123)

    @parameterized.expand(
        [
            ("zero_mean_k64", 2.0, 0.0, 0.25, 64),
            ("zero_mean_k2_rician", 1.5, 0.0, 0.4, 2),
            ("nonzero_mean_k10", 1.0, 0.3, 0.2, 10),
        ]
    )
    def test_distribution_matches_sum_of_squares(self, _, signal_val, mean, std, dof):
        """Verify O(1)-memory normal+chi2 sampling matches direct sum-of-squares of k Gaussians."""
        n_samples = 50000
        img = np.full((n_samples,), signal_val, dtype=np.float64)

        noise_fn = RandNonCentralChiNoise(
            prob=1.0, mean=mean, std=std, degrees_of_freedom=dof, sample_std=False, dtype=np.float64
        )
        noise_fn.set_random_state(123)
        fast_samples = noise_fn(img)
        if isinstance(fast_samples, torch.Tensor):
            fast_samples = fast_samples.cpu().numpy()

        ref_rng = np.random.RandomState(456)
        direct_noises = ref_rng.normal(mean, std, size=(dof, n_samples))
        direct_noises[0] += signal_val
        direct_samples = np.sqrt(np.sum(direct_noises**2, axis=0))

        # Compare first two moments (mean and variance) against direct Monte Carlo reference
        np.testing.assert_allclose(np.mean(fast_samples), np.mean(direct_samples), rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(np.var(fast_samples), np.var(direct_samples), rtol=3e-2, atol=1e-2)

    @parameterized.expand(
        [
            ("dof_zero", dict(degrees_of_freedom=0)),
            ("dof_negative", dict(degrees_of_freedom=-4)),
            ("dof_float", dict(degrees_of_freedom=2.5)),
            ("dof_bool_true", dict(degrees_of_freedom=True)),
            ("dof_bool_false", dict(degrees_of_freedom=False)),
            ("negative_std", dict(std=-0.1)),
            ("negative_std_channel_wise", dict(channel_wise=True, std=[0.1, -0.2])),
            ("seq_mean_not_channel_wise", dict(channel_wise=False, mean=[0.0, 1.0])),
            ("seq_std_not_channel_wise", dict(channel_wise=False, std=[0.1, 0.2])),
        ]
    )
    def test_invalid_inputs(self, _, kwargs):
        with self.assertRaises(ValueError):
            RandNonCentralChiNoise(**kwargs)


if __name__ == "__main__":
    unittest.main()
