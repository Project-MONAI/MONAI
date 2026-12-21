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
        with self.assertRaisesRegex(ValueError, "smooth_nr"):
            LocalNormalizedCrossCorrelationLoss(smooth_nr=-1e-5)
        with self.assertRaisesRegex(ValueError, "smooth_nr"):
            LocalNormalizedCrossCorrelationLoss(smooth_nr=float("nan"))
        with self.assertRaisesRegex(ValueError, "smooth_nr"):
            LocalNormalizedCrossCorrelationLoss(smooth_nr=float("inf"))
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=0.0)
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=-1e-5)
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=float("nan"))
        with self.assertRaisesRegex(ValueError, "smooth_dr"):
            LocalNormalizedCrossCorrelationLoss(smooth_dr=float("inf"))

    def test_low_variance_background_bounds_and_gradients(self):
        """Verify LNCC loss bounds, gradient bounds, and constant-window behavior (gh-9178).

        Checks that float32 cancellation in low-variance CT-like backgrounds keeps local losses
        finite and within [-1, 0], keeps gradients finite and bounded relative to float64, and
        produces exact zero loss and gradients on interior windows of constant non-zero inputs.
        """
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

        # Zero float16 inputs with default smooth_dr previously underflowed t_var * p_var to 0
        # in the masked-out branch and produced NaN gradients through torch.where.
        zero_pred = torch.zeros((1, 1, 16, 16), dtype=torch.float16, device=device, requires_grad=True)
        zero_target = torch.zeros((1, 1, 16, 16), dtype=torch.float16, device=device)
        zero_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=5)(zero_pred, zero_target)
        self.assertTrue(torch.isfinite(zero_loss).all())
        self.assertEqual(zero_loss.item(), 0.0)
        zero_loss.backward()
        self.assertIsNotNone(zero_pred.grad)
        self.assertTrue(torch.equal(zero_pred.grad, torch.zeros_like(zero_pred.grad)))

        # Tiny float32 smooth_dr where smooth_dr**2 underflows float32 must also stay finite.
        tiny_pred = torch.zeros((1, 1, 16, 16), dtype=torch.float32, device=device, requires_grad=True)
        tiny_target = torch.zeros((1, 1, 16, 16), dtype=torch.float32, device=device)
        tiny_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=5, smooth_dr=1e-25)(
            tiny_pred, tiny_target
        )
        self.assertTrue(torch.isfinite(tiny_loss).all())
        tiny_loss.backward()
        self.assertIsNotNone(tiny_pred.grad)
        self.assertTrue(torch.equal(tiny_pred.grad, torch.zeros_like(tiny_pred.grad)))

        # Valid windows whose variance product t_var * p_var underflows to 0 in float32
        # (2e-24 * 2e-24 = 4e-48 == 0.0f) must match float64 and keep gradients finite.
        uv_vals = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32, device=device).reshape(1, 1, 3) * 1e-12
        uv_pred = uv_vals.clone().requires_grad_(True)
        uv_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=1, kernel_size=3, reduction="none", smooth_dr=1e-25)(
            uv_pred, uv_vals
        )
        self.assertTrue(torch.isfinite(uv_loss).all())
        np.testing.assert_allclose(uv_loss[0, 0, 1].item(), -1.0, rtol=1e-5)
        uv_loss.mean().backward()
        self.assertIsNotNone(uv_pred.grad)
        self.assertTrue(torch.isfinite(uv_pred.grad).all())

        # Large float16 voxels (256^2 = 65536 > fp16 max 65504) must not overflow window moments.
        fp16_pred = torch.zeros((1, 1, 16, 16), dtype=torch.float16, device=device)
        fp16_target = torch.zeros((1, 1, 16, 16), dtype=torch.float16, device=device)
        fp16_pred[0, 0, 8, 8] = 256.0
        fp16_target[0, 0, 8, 8] = 256.0
        fp16_pred.requires_grad_(True)
        fp16_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=3, reduction="none")(
            fp16_pred, fp16_target
        )
        self.assertEqual(fp16_loss.dtype, torch.float16)
        self.assertTrue(torch.isfinite(fp16_loss).all())
        np.testing.assert_allclose(fp16_loss[0, 0, 8, 8].float().item(), -1.0, rtol=1e-3)
        fp16_loss.mean().backward()
        self.assertIsNotNone(fp16_pred.grad)
        self.assertTrue(torch.isfinite(fp16_pred.grad).all())

        # Vastly unequal float32 scales must not overflow forward ratios or backward intermediates
        # in either scale ordering.
        eq_small = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32, device=device).reshape(1, 1, 3) * 1e-22
        eq_large = torch.tensor([0.9, -2.0, 1.1], dtype=torch.float32, device=device).reshape(1, 1, 3) * 1e18
        eq_loss_fn = LocalNormalizedCrossCorrelationLoss(
            spatial_dims=1, kernel_size=3, reduction="none", smooth_dr=1e-45
        )
        for p_in, t_in in ((eq_large, eq_small), (eq_small, eq_large)):
            eq_pred = p_in.clone().requires_grad_(True)
            eq_loss = eq_loss_fn(eq_pred, t_in)
            eq_loss64 = eq_loss_fn(eq_pred.detach().double(), t_in.double())
            self.assertTrue(torch.isfinite(eq_loss).all())
            np.testing.assert_allclose(eq_loss[0, 0, 1].item(), eq_loss64[0, 0, 1].item(), atol=1e-4, rtol=1e-3)
            eq_loss.mean().backward()
            self.assertIsNotNone(eq_pred.grad)
            self.assertTrue(torch.isfinite(eq_pred.grad).all())

        # Mixed-dtype inputs (float32 pred with large float64 target) must retain float64 moments
        # instead of downcasting target to float32, while keeping the output dtype as pred.dtype.
        mix_pred = (
            torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32, device=device).reshape(1, 1, 3).requires_grad_(True)
        )
        mix_target = torch.tensor([-1e20, 0.0, 1e20], dtype=torch.float64, device=device).reshape(1, 1, 3)
        mix_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=1, kernel_size=3, reduction="none")(
            mix_pred, mix_target
        )
        self.assertEqual(mix_loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(mix_loss).all())
        np.testing.assert_allclose(mix_loss[0, 0, 1].item(), -1.0, rtol=1e-5)
        mix_loss.mean().backward()
        self.assertIsNotNone(mix_pred.grad)
        self.assertTrue(torch.isfinite(mix_pred.grad).all())

        # Autocast must not downcast moment convolutions back to float16 and overflow large voxels.
        device_type = torch.device(device).type
        amp_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16
        for in_dtype in (torch.float32, amp_dtype):
            amp_pred = torch.zeros((1, 1, 16, 16), dtype=in_dtype, device=device)
            amp_target = torch.zeros((1, 1, 16, 16), dtype=in_dtype, device=device)
            amp_pred[0, 0, 8, 8] = 256.0
            amp_target[0, 0, 8, 8] = 256.0
            amp_pred.requires_grad_(True)
            with torch.autocast(device_type=device_type, dtype=amp_dtype):
                amp_loss = LocalNormalizedCrossCorrelationLoss(spatial_dims=2, kernel_size=3, reduction="none")(
                    amp_pred, amp_target
                )
            self.assertTrue(torch.isfinite(amp_loss).all())
            np.testing.assert_allclose(amp_loss[0, 0, 8, 8].float().item(), -1.0, rtol=1e-3)
            amp_loss.mean().backward()
            self.assertIsNotNone(amp_pred.grad)
            self.assertTrue(torch.isfinite(amp_pred.grad).all())

        # Distant large values in the same channel must not squash a small valid local window.
        hdr_vals = torch.tensor([-1e-6, 0.0, 1e-6, 0.0, 0.0, 0.0, 1e18], dtype=torch.float32, device=device).reshape(
            1, 1, 7
        )
        hdr_pred = hdr_vals.clone().requires_grad_(True)
        hdr_loss = LocalNormalizedCrossCorrelationLoss(
            spatial_dims=1, kernel_size=3, reduction="none", smooth_dr=1e-15
        )(hdr_pred, hdr_vals)
        self.assertTrue(torch.isfinite(hdr_loss).all())
        np.testing.assert_allclose(hdr_loss[0, 0, 1].item(), -1.0, rtol=1e-5)
        hdr_loss.mean().backward()
        self.assertIsNotNone(hdr_pred.grad)
        self.assertTrue(torch.isfinite(hdr_pred.grad).all())

        # Positive smooth_nr with valid windows whose variance product underflows must stay finite.
        uv_nr_pred = uv_vals.clone().requires_grad_(True)
        uv_nr_loss = LocalNormalizedCrossCorrelationLoss(
            spatial_dims=1, kernel_size=3, reduction="none", smooth_nr=1e-5, smooth_dr=1e-25
        )(uv_nr_pred, uv_vals)
        self.assertTrue(torch.isfinite(uv_nr_loss).all())
        self.assertEqual(uv_nr_loss[0, 0, 1].item(), -1.0)
        uv_nr_loss.mean().backward()
        self.assertIsNotNone(uv_nr_pred.grad)
        self.assertTrue(torch.isfinite(uv_nr_pred.grad).all())

        # Apple Silicon MPS does not support float64; verify forward and backward stay on MPS dtypes.
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            for mps_dtype in (torch.float32, torch.float16):
                mps_pred = torch.tensor([-1.0, 0.0, 1.0], dtype=mps_dtype, device="mps").reshape(1, 1, 3)
                mps_target = mps_pred.clone()
                mps_pred.requires_grad_(True)
                mps_loss = LocalNormalizedCrossCorrelationLoss(
                    spatial_dims=1, kernel_size=3, reduction="none", smooth_nr=1e-5
                )(mps_pred, mps_target)
                self.assertEqual(mps_loss.dtype, mps_dtype)
                self.assertTrue(torch.isfinite(mps_loss).all())
                mps_loss.mean().backward()
                self.assertIsNotNone(mps_pred.grad)
                self.assertTrue(torch.isfinite(mps_pred.grad).all())


#     def test_script(self):
#         input_param, input_data, _ = TEST_CASES[0]
#         loss = LocalNormalizedCrossCorrelationLoss(**input_param)
#         test_script_save(loss, input_data["pred"], input_data["target"])

if __name__ == "__main__":
    unittest.main()
