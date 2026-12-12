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
from unittest.case import skipUnless

import numpy as np
import torch
import torch.nn as nn
from parameterized import parameterized

from monai.data import MetaTensor
from monai.losses import BlobLoss, DiceLoss, TverskyLoss
from monai.utils import optional_import

_, has_scipy = optional_import("scipy")


def _make_two_blob_2d(device: str = "cpu") -> torch.Tensor:
    """Create a synthetic 2D binary mask containing one 4x4 blob and one 2x2 blob."""
    target = torch.zeros((1, 1, 12, 12), device=device)
    target[:, :, 1:5, 1:5] = 1.0  # 16 pixels
    target[:, :, 9:11, 9:11] = 1.0  # 4 pixels
    return target


def _make_two_blob_3d(device: str = "cpu") -> torch.Tensor:
    """Create a synthetic 3D binary mask containing one 10x10x10 blob and one 2x2x2 blob."""
    target = torch.zeros((1, 1, 16, 16, 16), device=device)
    target[:, :, 1:11, 1:11, 1:11] = 1.0
    target[:, :, 13:15, 13:15, 13:15] = 1.0
    return target


RUN_CASES = []
for _device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
    _tgt_2d = _make_two_blob_2d(_device)
    _tgt_3d = _make_two_blob_3d(_device)
    RUN_CASES.extend(
        [
            [{"sigmoid": True}, {"input": torch.full_like(_tgt_2d, -2.0) + 4.0 * _tgt_2d, "target": _tgt_2d}],
            [{"sigmoid": False}, {"input": 0.1 + 0.8 * _tgt_2d, "target": _tgt_2d}],
            [
                {"sigmoid": True, "squared_pred": True},
                {"input": torch.full_like(_tgt_2d, -1.0) + 2.0 * _tgt_2d, "target": _tgt_2d},
            ],
            [
                {"sigmoid": True, "jaccard": True},
                {"input": torch.full_like(_tgt_2d, -1.0) + 2.0 * _tgt_2d, "target": _tgt_2d},
            ],
            [{"sigmoid": True}, {"input": torch.full_like(_tgt_3d, -2.0) + 4.0 * _tgt_3d, "target": _tgt_3d}],
            [{"sigmoid": False}, {"input": 0.1 + 0.8 * _tgt_3d, "target": _tgt_3d}],
            [
                {"softmax": True, "to_onehot_y": True, "include_background": False},
                {
                    "input": torch.tensor(
                        [
                            [
                                [[2.0, -2.0, 2.0, 2.0], [2.0, 2.0, 2.0, -2.0]],
                                [[-2.0, 2.0, -2.0, -2.0], [-2.0, -2.0, -2.0, 2.0]],
                                [[-2.0, -2.0, -2.0, -2.0], [-2.0, -2.0, -2.0, -2.0]],
                            ]
                        ],
                        device=_device,
                    ),
                    "target": torch.tensor([[[[0, 1, 0, 0], [0, 0, 0, 1]]]], device=_device),
                },
            ],
            [
                {"softmax": True, "to_onehot_y": True, "include_background": True},
                {
                    "input": torch.tensor(
                        [
                            [
                                [[2.0, -2.0, 2.0, 2.0], [2.0, 2.0, 2.0, -2.0]],
                                [[-2.0, 2.0, -2.0, -2.0], [-2.0, -2.0, -2.0, 2.0]],
                            ]
                        ],
                        device=_device,
                    ),
                    "target": torch.tensor([[[0, 1, 0, 0], [0, 0, 0, 1]]], device=_device),
                },
            ],
            [
                {"other_act": torch.sigmoid},
                {"input": torch.full_like(_tgt_2d, -1.0) + 2.0 * _tgt_2d, "target": _tgt_2d},
            ],
        ]
    )


class TestBlobLossValidation(unittest.TestCase):
    """Parameter validation tests that do not require SciPy."""

    def test_invalid_init_options(self):
        """Invalid constructor flags, weights, and callables raise ValueError or TypeError."""
        with self.assertRaises(ValueError):
            BlobLoss(sigmoid=True, softmax=True)
        with self.assertRaises(ValueError):
            BlobLoss(sigmoid=True, other_act=torch.tanh)
        with self.assertRaises(ValueError):
            BlobLoss(softmax=True, other_act=torch.tanh)
        with self.assertRaises(TypeError):
            BlobLoss(other_act="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BlobLoss(alpha=-0.1, beta=1.0)
        with self.assertRaises(ValueError):
            BlobLoss(alpha=1.0, beta=-0.1)
        with self.assertRaises(ValueError):
            BlobLoss(alpha=0.0, beta=0.0)
        with self.assertRaises(ValueError):
            BlobLoss(smooth_nr=-1e-5)
        with self.assertRaises(ValueError):
            BlobLoss(smooth_dr=-1e-5)
        with self.assertRaises(ValueError):
            BlobLoss(connectivity=0)
        with self.assertRaises(TypeError):
            BlobLoss(connectivity=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BlobLoss(connectivity=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BlobLoss(main_loss="not_callable")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BlobLoss(blob_loss="not_callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BlobLoss(reduction="unknown")
        # Reject logit-expecting blob_loss to prevent sigmoid(0)=0.5 false-positive leakage
        with self.assertRaises(ValueError):
            BlobLoss(blob_loss=DiceLoss(sigmoid=True))
        with self.assertRaises(ValueError):
            BlobLoss(blob_loss=DiceLoss(softmax=True))
        # Reject double activation on main_loss
        with self.assertRaises(ValueError):
            BlobLoss(sigmoid=True, main_loss=DiceLoss(sigmoid=True))

    def test_dimension_and_shape_validation(self):
        """Unsupported tensor ranks, shape mismatches, and invalid connectivity raise errors."""
        loss = BlobLoss(alpha=1.0, beta=0.0)
        with self.assertRaises(ValueError):
            loss(torch.ones((1, 1, 8)), torch.ones((1, 1, 8)))
        with self.assertRaises(ValueError):
            loss(torch.ones((1, 1, 2, 2, 2, 2)), torch.ones((1, 1, 2, 2, 2, 2)))
        with self.assertRaisesRegex(AssertionError, "ground truth has different shape"):
            loss(torch.ones((1, 2, 4, 4)), torch.ones((1, 3, 4, 4)))
        with self.assertRaises(ValueError):
            BlobLoss(connectivity=3)(torch.ones((1, 1, 4, 4)), torch.ones((1, 1, 4, 4)))


@skipUnless(has_scipy, "Scipy required")
class TestBlobLoss(unittest.TestCase):
    """Functional, numerical, and gradient tests for BlobLoss."""

    @parameterized.expand(RUN_CASES)
    def test_runs_and_backward(self, loss_params, input_data):
        """Forward and backward passes produce finite scalar loss and finite input gradients."""
        loss_fn = BlobLoss(**loss_params)
        pred = input_data["input"].clone().detach().requires_grad_(True)
        target = input_data["target"]
        val = loss_fn(pred, target)
        self.assertEqual(val.shape, torch.Size([]))
        self.assertTrue(torch.isfinite(val))
        val.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_vectorized_matches_explicit_dice_blob_loop(self):
        """Vectorized scatter_add Dice matches an explicit per-blob DiceLoss loop."""
        torch.manual_seed(42)
        for target in (_make_two_blob_2d(), _make_two_blob_3d()):
            logits = torch.randn_like(target)
            for squared_pred in (False, True):
                for jaccard in (False, True):
                    dice_ref = DiceLoss(squared_pred=squared_pred, jaccard=jaccard, smooth_nr=1e-5, smooth_dr=1e-5)
                    fast_loss = BlobLoss(sigmoid=True, squared_pred=squared_pred, jaccard=jaccard, alpha=0.6, beta=0.4)
                    explicit_loss = BlobLoss(sigmoid=True, alpha=0.6, beta=0.4, main_loss=dice_ref, blob_loss=dice_ref)
                    fast_val = fast_loss(logits, target)
                    explicit_val = explicit_loss(logits, target)
                    np.testing.assert_allclose(
                        fast_val.detach().cpu().numpy(), explicit_val.detach().cpu().numpy(), atol=1e-6, rtol=1e-5
                    )

    def test_empty_foreground_fallback(self):
        """Empty foreground targets fall back cleanly to L_main with no NaN and finite grads."""
        torch.manual_seed(0)
        for shape in ((2, 1, 8, 8), (1, 1, 6, 6, 6)):
            target = torch.zeros(shape)
            for sigmoid in (True, False):
                pred = (torch.randn(shape) if sigmoid else torch.rand(shape)).requires_grad_(True)
                blob_val = BlobLoss(sigmoid=sigmoid, alpha=0.5, beta=0.5)(pred, target)
                dice_val = DiceLoss(sigmoid=sigmoid)(pred.detach(), target)
                self.assertTrue(torch.isfinite(blob_val))
                np.testing.assert_allclose(blob_val.detach().numpy(), dice_val.numpy(), atol=1e-6, rtol=1e-5)
                blob_val.backward()
                self.assertIsNotNone(pred.grad)
                self.assertTrue(torch.isfinite(pred.grad).all())

            # Pure blob term (alpha=0, beta=1) also stays finite on empty targets
            pred_pure = torch.randn(shape, requires_grad=True)
            pure_val = BlobLoss(sigmoid=True, alpha=0.0, beta=1.0)(pred_pure, target)
            self.assertTrue(torch.isfinite(pure_val))
            pure_val.backward()
            self.assertTrue(torch.isfinite(pred_pure.grad).all())

    def test_single_connected_component_matches_dice(self):
        """When only one blob exists, BlobLoss(alpha=0.5, beta=0.5) equals DiceLoss."""
        torch.manual_seed(7)
        for target_shape, slc in (
            ((2, 1, 10, 10), (slice(None), slice(None), slice(2, 7), slice(3, 8))),
            ((1, 1, 8, 8, 8), (slice(None), slice(None), slice(2, 6), slice(2, 6), slice(2, 6))),
        ):
            target = torch.zeros(target_shape)
            target[slc] = 1.0
            logits = torch.randn(target_shape)

            blob_val = BlobLoss(sigmoid=True, alpha=0.5, beta=0.5)(logits, target)
            dice_val = DiceLoss(sigmoid=True)(logits, target)
            np.testing.assert_allclose(blob_val.numpy(), dice_val.numpy(), atol=1e-6, rtol=1e-5)

    def test_beta_zero_matches_scaled_main_loss(self):
        """Setting beta=0 disables the blob term and reduces to alpha * main_loss."""
        torch.manual_seed(11)
        target = _make_two_blob_2d()
        logits = torch.randn_like(target)
        val = BlobLoss(sigmoid=True, alpha=0.75, beta=0.0)(logits, target)
        ref = 0.75 * DiceLoss(sigmoid=True)(logits, target)
        np.testing.assert_allclose(val.numpy(), ref.numpy(), atol=1e-6, rtol=1e-5)

    def test_instance_imbalance_small_blob_penalty_and_gradient(self):
        """Missing a tiny 8-voxel blob alongside a 1000-voxel blob incurs much higher loss and gradient."""
        target = _make_two_blob_3d()
        huge_mask = torch.zeros_like(target, dtype=torch.bool)
        huge_mask[:, :, 1:11, 1:11, 1:11] = True
        tiny_mask = torch.zeros_like(target, dtype=torch.bool)
        tiny_mask[:, :, 13:15, 13:15, 13:15] = True

        # Predictions hitting both blobs vs missing the tiny blob
        hit_both = torch.full_like(target, -10.0)
        hit_both[huge_mask] = 10.0
        hit_both[tiny_mask] = 10.0

        miss_tiny = torch.full_like(target, -10.0)
        miss_tiny[huge_mask] = 10.0

        dice_fn = DiceLoss(sigmoid=True)
        blob_fn = BlobLoss(sigmoid=True, alpha=0.5, beta=0.5)

        dice_delta = (dice_fn(miss_tiny, target) - dice_fn(hit_both, target)).item()
        blob_delta = (blob_fn(miss_tiny, target) - blob_fn(hit_both, target)).item()

        # Plain Dice barely notices the missing 8-voxel lesion (~0.004), while BlobLoss jumps by ~0.25
        self.assertLess(dice_delta, 0.01)
        self.assertGreater(blob_delta, 0.20)
        self.assertGreater(blob_delta, 25.0 * dice_delta)

        # Gradient on tiny-blob voxels when prediction is uncertain (logit=0) on the tiny blob
        uncertain_tiny = torch.full_like(target, -8.0)
        uncertain_tiny[huge_mask] = 8.0
        uncertain_tiny[tiny_mask] = 0.0

        logits_dice = uncertain_tiny.clone().requires_grad_(True)
        dice_fn(logits_dice, target).backward()
        dice_tiny_grad = logits_dice.grad[tiny_mask].abs().mean().item()

        logits_blob = uncertain_tiny.clone().requires_grad_(True)
        blob_fn(logits_blob, target).backward()
        blob_tiny_grad = logits_blob.grad[tiny_mask].abs().mean().item()

        self.assertGreater(blob_tiny_grad, 10.0 * dice_tiny_grad)

    def test_logit_masking_no_sigmoid_zero_leak(self):
        """High positive logits on other blobs must not leak sigmoid(0)=0.5 false positives."""
        target = _make_two_blob_3d()
        huge_mask = torch.zeros_like(target, dtype=torch.bool)
        huge_mask[:, :, 1:11, 1:11, 1:11] = True
        tiny_mask = torch.zeros_like(target, dtype=torch.bool)
        tiny_mask[:, :, 13:15, 13:15, 13:15] = True

        # Perfect logits: if other blobs leaked sigmoid(0)=0.5, tiny blob Dice would be ~0.97!
        perfect_logits = torch.full_like(target, -12.0)
        perfect_logits[huge_mask] = 12.0
        perfect_logits[tiny_mask] = 12.0

        loss_sigmoid = BlobLoss(sigmoid=True, alpha=0.5, beta=0.5)(perfect_logits, target)
        loss_probs = BlobLoss(sigmoid=False, alpha=0.5, beta=0.5)(torch.sigmoid(perfect_logits), target)
        self.assertLess(loss_sigmoid.item(), 1e-3)
        np.testing.assert_allclose(loss_sigmoid.numpy(), loss_probs.numpy(), atol=1e-6, rtol=1e-5)

        # Pure blob loss with a missed huge blob vs strongly predicted huge blob:
        # raising logits on the huge blob must DECREASE (never increase) pure blob loss
        low_huge = torch.full_like(target, -12.0)
        low_huge[huge_mask] = 1.0
        low_huge[tiny_mask] = 12.0

        high_huge = low_huge.clone()
        high_huge[huge_mask] = 15.0

        pure_blob = BlobLoss(sigmoid=True, alpha=0.0, beta=1.0)
        self.assertLess(pure_blob(high_huge, target).item(), pure_blob(low_huge, target).item())
        self.assertLess(pure_blob(high_huge, target).item(), 1e-3)

    def test_connectivity_distinguishes_diagonal_touching_blobs(self):
        """Two diagonally adjacent pixels are 2 blobs under connectivity=1 and 1 blob under connectivity=2."""
        target = torch.zeros((1, 1, 6, 6))
        target[0, 0, 1:3, 1:3] = 1.0  # 4 pixels
        target[0, 0, 3, 3] = 1.0  # 1 pixel diagonally adjacent to (2, 2)

        # Predict the 2x2 block accurately but miss the single diagonal pixel
        probs = torch.zeros_like(target)
        probs[0, 0, 1:3, 1:3] = 1.0

        loss_4conn = BlobLoss(connectivity=1, alpha=0.0, beta=1.0)(probs, target)
        loss_8conn = BlobLoss(connectivity=2, alpha=0.0, beta=1.0)(probs, target)

        # Under 4-connectivity: 2 blobs (loss ~ 0 and ~ 1) -> mean ~ 0.5
        # Under 8-connectivity: 1 merged 5-pixel blob (4/5 hit) -> Dice loss = 1 - 8/9 ~ 0.111
        np.testing.assert_allclose(loss_4conn.item(), 0.5, atol=1e-4)
        np.testing.assert_allclose(loss_8conn.item(), 1.0 / 9.0, atol=1e-4)

    def test_custom_blob_and_main_loss_callables(self):
        """Custom MONAI losses, voxel-wise PyTorch losses, and plain callables all backpropagate cleanly."""
        torch.manual_seed(3)
        target = _make_two_blob_2d()
        logits = torch.randn_like(target, requires_grad=True)

        # Custom MONAI TverskyLoss
        tversky = TverskyLoss(alpha=0.3, beta=0.7)
        loss_tversky = BlobLoss(sigmoid=True, main_loss=tversky, blob_loss=tversky)(logits, target)
        self.assertTrue(torch.isfinite(loss_tversky))
        loss_tversky.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        # Custom voxel-wise unreduced BCELoss
        logits2 = torch.randn_like(target, requires_grad=True)
        bce_none = nn.BCELoss(reduction="none")
        loss_bce = BlobLoss(sigmoid=True, main_loss=bce_none, blob_loss=bce_none)(logits2, target)
        self.assertTrue(torch.isfinite(loss_bce))
        loss_bce.backward()
        self.assertTrue(torch.isfinite(logits2.grad).all())

        # Custom plain callable
        logits3 = torch.randn_like(target, requires_grad=True)
        loss_fn = BlobLoss(sigmoid=True, blob_loss=lambda p, y: ((p - y) ** 2).mean())
        val3 = loss_fn(logits3, target)
        self.assertTrue(torch.isfinite(val3))
        val3.backward()
        self.assertTrue(torch.isfinite(logits3.grad).all())

    def test_reduction_modes_and_shapes(self):
        """Reduction modes (none, mean, sum) and include_background produce expected shapes and values."""
        torch.manual_seed(5)
        logits = torch.randn((3, 3, 8, 8))
        target = torch.zeros((3, 3, 8, 8))
        target[:, 0] = 1.0
        target[:, 1, 1:3, 1:3] = 1.0
        target[:, 1, 5:7, 5:7] = 1.0
        target[:, 2, 2:5, 2:5] = 1.0

        none_all = BlobLoss(sigmoid=True, include_background=True, reduction="none")(logits, target)
        mean_all = BlobLoss(sigmoid=True, include_background=True, reduction="mean")(logits, target)
        sum_all = BlobLoss(sigmoid=True, include_background=True, reduction="sum")(logits, target)

        self.assertEqual(none_all.shape, torch.Size([3, 3]))
        self.assertEqual(mean_all.shape, torch.Size([]))
        self.assertEqual(sum_all.shape, torch.Size([]))
        np.testing.assert_allclose(mean_all.numpy(), none_all.mean().numpy(), atol=1e-6)
        np.testing.assert_allclose(sum_all.numpy(), none_all.sum().numpy(), atol=1e-6)

        none_fg = BlobLoss(sigmoid=True, include_background=False, reduction="none")(logits, target)
        self.assertEqual(none_fg.shape, torch.Size([3, 2]))
        np.testing.assert_allclose(none_fg.numpy(), none_all[:, 1:].numpy(), atol=1e-6)

    def test_single_channel_options_warn_and_are_ignored(self):
        """Single-channel predictions warn and ignore softmax, to_onehot_y, and include_background=False."""
        target = _make_two_blob_2d()
        logits = torch.randn_like(target, requires_grad=True)

        with self.assertWarns(Warning):
            val = BlobLoss(softmax=True)(logits, target)
        self.assertTrue(torch.isfinite(val))
        val.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

        with self.assertWarns(Warning):
            val = BlobLoss(to_onehot_y=True)(logits.detach(), target)
        self.assertTrue(torch.isfinite(val))

        # Channel-less target (B, H, W) with single-channel input (B, 1, H, W) and to_onehot_y=True
        with self.assertWarns(Warning):
            val_channelless = BlobLoss(to_onehot_y=True)(logits.detach(), target.squeeze(1))
        self.assertTrue(torch.isfinite(val_channelless))
        np.testing.assert_allclose(val_channelless.numpy(), val.numpy(), atol=1e-6)

        with self.assertWarns(Warning):
            val = BlobLoss(include_background=False)(logits.detach(), target)
        self.assertTrue(torch.isfinite(val))

    def test_float16_custom_voxelwise_loss_no_overflow(self):
        """Masked voxel-wise custom losses on >65,504 float16 voxels accumulate in float32 without overflow."""
        target_f32 = torch.zeros((1, 1, 256, 260), dtype=torch.float32)  # 66,560 voxels > float16 max (65,504)
        target_f32[:, :, 10:30, 10:30] = 1.0
        target_f32[:, :, 200:210, 200:210] = 1.0
        probs_f32 = torch.full_like(target_f32, 0.2)
        probs_f32[target_f32 > 0.5] = 0.8

        mse_none = nn.MSELoss(reduction="none")
        loss_fn = BlobLoss(alpha=0.0, beta=1.0, blob_loss=mse_none)

        val_f32 = loss_fn(probs_f32, target_f32)
        val_f16 = loss_fn(probs_f32.to(torch.float16), target_f32.to(torch.float16))
        self.assertEqual(val_f16.dtype, torch.float16)
        self.assertTrue(torch.isfinite(val_f16))
        self.assertGreater(val_f16.item(), 0.0)
        np.testing.assert_allclose(val_f16.float().item(), val_f32.item(), atol=1e-3, rtol=1e-2)

    def test_dtypes_and_metatensor(self):
        """Float32, float64, bfloat16, and MetaTensor inputs preserve dtypes and finite gradients."""
        torch.manual_seed(9)
        target_f32 = _make_two_blob_2d()
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            logits = torch.randn(target_f32.shape, dtype=dtype, requires_grad=True)
            target = target_f32.to(dtype=dtype)
            val = BlobLoss(sigmoid=True)(logits, target)
            self.assertEqual(val.dtype, dtype)
            self.assertTrue(torch.isfinite(val))
            val.backward()
            self.assertEqual(logits.grad.dtype, dtype)
            self.assertTrue(torch.isfinite(logits.grad).all())

        # MetaTensor inputs work cleanly
        meta_in = MetaTensor(torch.randn_like(target_f32)).requires_grad_(True)
        meta_tgt = MetaTensor(target_f32.clone())
        meta_val = BlobLoss(sigmoid=True)(meta_in, meta_tgt)
        self.assertTrue(torch.isfinite(meta_val))
        meta_val.backward()
        self.assertTrue(torch.isfinite(meta_in.grad).all())


if __name__ == "__main__":
    unittest.main()
