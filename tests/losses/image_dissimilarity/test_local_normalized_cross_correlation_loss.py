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

from monai.losses.image_dissimilarity import LocalNormalizedCrossCorrelationLoss, make_gaussian_kernel

device = "cuda" if torch.cuda.is_available() else "cpu"

TEST_CASES = [
    [
        {"spatial_dims": 1, "kernel_type": "rectangular", "reduction": "sum"},
        {
            "pred": torch.arange(0, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
        },
        -1.0 * 3,
    ],
    [
        {"spatial_dims": 1, "kernel_type": "rectangular"},
        {
            "pred": torch.arange(0, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
        },
        -1.0,
    ],
    [
        {"spatial_dims": 1, "kernel_type": "triangular", "smooth_dr": 0.1},
        {
            "pred": torch.zeros(1, 2, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
            "target": torch.zeros(1, 2, 3).reshape(1, 1, -1).to(dtype=torch.float, device=device),
        },
        0.0,
    ],
    [
        {"spatial_dims": 2, "kernel_type": "rectangular"},
        {
            "pred": torch.arange(0, 3).reshape(1, 1, -1, 1).expand(1, 1, 3, 3).to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3).reshape(1, 1, -1, 1).expand(1, 1, 3, 3).to(dtype=torch.float, device=device),
        },
        -1.0,
    ],
    [
        {"spatial_dims": 3, "kernel_type": "rectangular"},
        {
            "pred": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 1, 3, 3, 3)
            .to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 1, 3, 3, 3)
            .to(dtype=torch.float, device=device),
        },
        -1.0,
    ],
    [
        {"spatial_dims": 3, "kernel_type": "rectangular"},
        {
            "pred": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 3, 3, 3)
            .to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 3, 3, 3)
            .to(dtype=torch.float, device=device)
            ** 2,
        },
        -0.95801723,
    ],
    [
        {"spatial_dims": 3, "kernel_type": "triangular", "kernel_size": 5},
        {
            "pred": torch.arange(0, 5)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 5, 5, 5)
            .to(dtype=torch.float, device=device),
            "target": torch.arange(0, 5)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 5, 5, 5)
            .to(dtype=torch.float, device=device)
            ** 2,
        },
        -0.918672,
    ],
    [
        {"spatial_dims": 3, "kernel_type": "gaussian"},
        {
            "pred": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 3, 3, 3)
            .to(dtype=torch.float, device=device),
            "target": torch.arange(0, 3)
            .reshape(1, 1, -1, 1, 1)
            .expand(1, 3, 3, 3, 3)
            .to(dtype=torch.float, device=device)
            ** 2,
        },
        -0.95406944,
    ],
    # Regression tests for gh-8780: gaussian kernel_size > 3 was broken due to
    # truncated parameter being passed as pixel radius instead of sigma multiplier.
    # Identical images must yield loss == -1.0 for any kernel size.
    [
        {"spatial_dims": 1, "kernel_type": "gaussian", "kernel_size": 5},
        {
            "pred": torch.arange(0, 5).reshape(1, 1, -1).to(dtype=torch.float, device=device),
            "target": torch.arange(0, 5).reshape(1, 1, -1).to(dtype=torch.float, device=device),
        },
        -1.0,
    ],
    [
        {"spatial_dims": 1, "kernel_type": "gaussian", "kernel_size": 9},
        {
            "pred": torch.arange(0, 9).reshape(1, 1, -1).to(dtype=torch.float, device=device),
            "target": torch.arange(0, 9).reshape(1, 1, -1).to(dtype=torch.float, device=device),
        },
        -1.0,
    ],
]


class TestLocalNormalizedCrossCorrelationLoss(unittest.TestCase):

    @parameterized.expand(TEST_CASES)
    def test_shape(self, input_param, input_data, expected_val):
        result = LocalNormalizedCrossCorrelationLoss(**input_param).forward(**input_data)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected_val, rtol=1e-5)

    def test_ill_shape(self):
        loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=3)
        # spatial_dims unmatch
        with self.assertRaisesRegex(ValueError, ""):
            loss.forward(
                torch.ones((1, 3, 3, 3), dtype=torch.float, device=device),
                torch.ones((1, 3, 3, 3), dtype=torch.float, device=device),
            )
        # pred, target shape unmatch
        with self.assertRaisesRegex(ValueError, ""):
            loss.forward(
                torch.ones((1, 3, 3, 3, 3), dtype=torch.float, device=device),
                torch.ones((1, 3, 4, 4, 4), dtype=torch.float, device=device),
            )

    def test_gaussian_kernel_shape_and_symmetry(self):
        # gh-8780: kernel must have correct length, be symmetric, and peak at center
        for kernel_size in [3, 5, 7, 9, 11, 15]:
            k = make_gaussian_kernel(kernel_size)
            self.assertEqual(len(k), kernel_size)
            self.assertTrue(torch.allclose(k, k.flip(0)), f"kernel_size={kernel_size} not symmetric")
            self.assertEqual(k.argmax().item(), kernel_size // 2)
            np.testing.assert_allclose(k.max().item(), 1.0, rtol=1e-6)

    def test_ill_opts(self):
        pred = torch.ones((1, 3, 3, 3, 3), dtype=torch.float)
        target = torch.ones((1, 3, 3, 3, 3), dtype=torch.float)
        with self.assertRaisesRegex(ValueError, ""):
            LocalNormalizedCrossCorrelationLoss(kernel_type="unknown")(pred, target)
        with self.assertRaisesRegex(ValueError, ""):
            LocalNormalizedCrossCorrelationLoss(kernel_type=None)(pred, target)
        with self.assertRaisesRegex(ValueError, ""):
            LocalNormalizedCrossCorrelationLoss(kernel_size=4)(pred, target)
        with self.assertRaisesRegex(ValueError, ""):
            LocalNormalizedCrossCorrelationLoss(reduction="unknown")(pred, target)
        with self.assertRaisesRegex(ValueError, ""):
            LocalNormalizedCrossCorrelationLoss(reduction=None)(pred, target)
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=0.0)
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=-1e-5)
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=float("nan"))
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=float("inf"))

    def test_low_variance_background_bounds_and_gradients(self):
        # gh-9178: float32 cancellation in low-variance CT-like backgrounds must not
        # push local squared NCC above 1 (loss below -1) or produce non-finite/exploding gradients.
        torch.manual_seed(0)
        bg = torch.full((1, 1, 24, 24, 24), -1000.0, dtype=torch.float32, device=device)
        target = bg + 1e-3 * torch.randn_like(bg)
        pred_base = bg + 1e-3 * torch.randn_like(bg)
        # Add a shifted structured foreground occupying ~8% of the volume
        fg = torch.linspace(0.0, 500.0, 10**3, dtype=torch.float32, device=device).reshape(1, 1, 10, 10, 10)
        target[:, :, 7:17, 7:17, 7:17] = fg
        pred_base[:, :, 8:18, 7:17, 7:17] = fg

        for smooth_dr in (1e-5, 1e-6):
            with self.subTest(smooth_dr=smooth_dr):
                pred = pred_base.clone().requires_grad_(True)
                loss_none = LocalNormalizedCrossCorrelationLoss(
                    spatial_dims=3, kernel_size=9, reduction="none", smooth_dr=smooth_dr
                )(pred, target)
                self.assertTrue(torch.isfinite(loss_none).all())
                self.assertGreaterEqual(loss_none.min().item(), -1.0)
                self.assertLessEqual(loss_none.max().item(), 0.0)

                loss_mean = loss_none.mean()
                loss_mean.backward()
                self.assertIsNotNone(pred.grad)
                self.assertTrue(torch.isfinite(pred.grad).all())

                pred64 = pred_base.double().requires_grad_(True)
                loss64 = LocalNormalizedCrossCorrelationLoss(
                    spatial_dims=3, kernel_size=9, reduction="mean", smooth_dr=smooth_dr
                )(pred64, target.double())
                loss64.backward()
                # Gradients should remain on the same order of magnitude as float64 rather than exploding ~100x
                self.assertLess(pred.grad.abs().max().item(), 10.0 * pred64.grad.abs().max().item())

        # Interior windows of pure constant non-zero inputs (away from zero-padded borders)
        # should yield exact zero loss and zero gradient without NaN/Inf.
        const_pred = torch.full((1, 1, 16, 16), -1000.0, dtype=torch.float32, device=device, requires_grad=True)
        const_target = torch.full((1, 1, 16, 16), -1000.0, dtype=torch.float32, device=device)
        const_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=9, reduction="none")(
            const_pred, const_target
        )
        interior = const_loss[:, :, 4:-4, 4:-4]
        self.assertTrue(torch.equal(interior, torch.zeros_like(interior)))
        interior.mean().backward()
        self.assertTrue(torch.equal(const_pred.grad, torch.zeros_like(const_pred)))


#     def test_script(self):
#         input_param, input_data, _ = TEST_CASES[0]
#         loss = LocalNormalizedCrossCorrelationLoss(**input_param)
#         test_script_save(loss, input_data["pred"], input_data["target"])

if __name__ == "__main__":
    unittest.main()
