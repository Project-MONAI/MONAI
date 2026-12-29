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
from functools import partial

import torch
from parameterized import parameterized

from monai.losses import AsymmetricUnifiedFocalLoss, DiceCELoss, DiceLoss, FocalLoss, TverskyLoss

# Defining test cases: (LossClass, args)
TEST_CASES = [
    (DiceLoss, {"sigmoid": True}),
    (DiceCELoss, {"sigmoid": True}),
    (FocalLoss, {"use_softmax": False}),
    (TverskyLoss, {"sigmoid": True}),
    (AsymmetricUnifiedFocalLoss, {}),
]

CLASS_INDEX_TEST_CASES = [
    (DiceLoss, {"softmax": True, "to_onehot_y": True}),
    (DiceCELoss, {"softmax": True, "to_onehot_y": True}),
    (FocalLoss, {"use_softmax": True, "to_onehot_y": True}),
    (TverskyLoss, {"softmax": True, "to_onehot_y": True}),
    (AsymmetricUnifiedFocalLoss, {"to_onehot_y": True}),
]

SENTINEL_ONEHOT_TEST_CASES = [
    (DiceLoss, {"softmax": True}),
    (DiceCELoss, {"softmax": True}),
    (FocalLoss, {"use_softmax": True}),
    (TverskyLoss, {"softmax": True}),
]

# target format, ignore_index, extra arguments of DiceCELoss
DICE_CE_TEST_CASES = [
    (target_format, ignore_index, kwargs)
    for target_format, ignore_index in [
        ("label", 255),
        ("label", -1),
        ("label", 2),
        ("onehot", 255),
        ("onehot", 2),
        ("binary", 255),
    ]
    for kwargs in [
        {},
        {"reduction": "sum"},
        {"weight": True},
        {"include_background": False, "weight": True, "batch": True},
        {"label_smoothing": 0.1},
    ]
    if not (target_format == "binary" and ("label_smoothing" in kwargs or "include_background" in kwargs))
]


class TestIgnoreIndexLosses(unittest.TestCase):
    @parameterized.expand(TEST_CASES)
    def test_loss_ignore_consistency(self, loss_class, kwargs):
        ignore_index = 255
        loss_func = loss_class(ignore_index=ignore_index, **kwargs)

        # Create two inputs that are identical EXCEPT in the area designated as 'ignored'
        # Input shape: [Batch, Channel, H, W]
        input_base = torch.randn(1, 1, 4, 4)
        input_alt = input_base.clone()
        input_alt[0, 0, 2:, :] += 5.0  # Significant difference in the bottom half

        # Target: Top half is valid (0,1), Bottom half is ignored (255)
        target = torch.tensor(
            [[[[1, 0, 1, 0], [0, 1, 0, 1], [255, 255, 255, 255], [255, 255, 255, 255]]]], dtype=torch.float
        )

        # Execute
        loss_base = loss_func(input_base, target)
        loss_alt = loss_func(input_alt, target)

        # ASSERTION: The losses must be identical because the difference
        # occurred only in the ignored region.
        torch.testing.assert_close(loss_base, loss_alt, atol=1e-5, rtol=1e-5)

    @parameterized.expand(TEST_CASES)
    def test_no_ignore_behavior(self, loss_class, kwargs):
        # Ensure that when ignore_index is None, the loss functions normally
        loss_func = loss_class(ignore_index=None, **kwargs)
        input_data = torch.randn(1, 1, 4, 4)
        target = torch.randint(0, 2, (1, 1, 4, 4)).float()

        output = loss_func(input_data, target)
        self.assertFalse(torch.isnan(output))

    @parameterized.expand(
        [(loss_class, kwargs, ignore_index) for loss_class, kwargs in CLASS_INDEX_TEST_CASES for ignore_index in (0, 1)]
    )
    def test_loss_ignore_class_index(self, loss_class, kwargs, ignore_index):
        loss_func = loss_class(ignore_index=ignore_index, **kwargs)

        ignored_rows = slice(0, 2) if ignore_index == 0 else slice(2, 4)
        ignored_channel = ignore_index

        input_base = torch.randn(1, 2, 4, 4)
        input_alt = input_base.clone()
        input_alt[:, ignored_channel, ignored_rows, :] += 5.0

        target = torch.zeros((1, 1, 4, 4), dtype=torch.long)
        target[:, 0, 0:2, :] = 0
        target[:, 0, 2:, :] = 1

        loss_base = loss_func(input_base, target)
        loss_alt = loss_func(input_alt, target)

        torch.testing.assert_close(loss_base, loss_alt, atol=1e-5, rtol=1e-5)

    @parameterized.expand(SENTINEL_ONEHOT_TEST_CASES)
    def test_loss_ignore_sentinel_onehot(self, loss_class, kwargs):
        ignore_index = 255
        loss_func = loss_class(ignore_index=ignore_index, to_onehot_y=True, **kwargs)

        input_base = torch.randn(1, 3, 4, 4)
        input_alt = input_base.clone()
        input_alt[:, 1, 2:, :] += 5.0

        target = torch.tensor(
            [[[[1, 0, 1, 0], [0, 1, 0, 1], [255, 255, 255, 255], [255, 255, 255, 255]]]], dtype=torch.long
        )

        loss_base = loss_func(input_base, target)
        loss_alt = loss_func(input_alt, target)

        torch.testing.assert_close(loss_base, loss_alt, atol=1e-5, rtol=1e-5)

    def test_loss_ignore_zero_contribution(self):
        """Ignored voxels contribute zero per-element loss in none reduction."""
        loss_func = FocalLoss(ignore_index=255, use_softmax=False, reduction="none", to_onehot_y=True)
        input_data = torch.zeros(1, 3, 2, 4)
        target = torch.tensor([[[[255, 0, 1, 0], [1, 255, 0, 1]]]], dtype=torch.long)
        loss = loss_func(input_data, target)
        ignored_mask = (target[:, 0] == 255).unsqueeze(1).expand_as(loss)
        torch.testing.assert_close(loss[ignored_mask], torch.zeros_like(loss[ignored_mask]))

    @parameterized.expand(TEST_CASES)
    def test_loss_ignore_masked_mean(self, loss_class, kwargs):
        """Mean loss with ignore_index excludes ignored voxels from denominator."""
        loss_ign = loss_class(ignore_index=255, **kwargs)
        target = torch.tensor(
            [[[[1, 0, 255, 255], [0, 1, 255, 255], [0, 1, 255, 255], [0, 1, 255, 255]]]], dtype=torch.float
        )
        input_base = torch.randn(1, 1, 4, 4)
        input_alt = input_base.clone()
        input_alt[:, :, :, :2] = input_base[:, :, :, :2]
        input_alt[:, :, :, 2:] = input_base[:, :, :, 2:] + 10.0

        loss1 = loss_ign(input_base, target)
        loss2 = loss_ign(input_alt, target)
        torch.testing.assert_close(loss1, loss2, atol=1e-5, rtol=1e-5)

    @parameterized.expand([(True, True), (False, True), (True, False)])
    def test_focal_loss_masked_mean_scale(self, use_softmax, include_background):
        """Ignoring voxels gives the same mean as cropping them away; an unused ignore_index changes nothing.

        Args:
            use_softmax: whether FocalLoss uses softmax instead of sigmoid.
            include_background: whether the background channel is included in the loss.
        """
        kwargs = {"to_onehot_y": True, "use_softmax": use_softmax, "include_background": include_background}
        input_data = torch.randn(2, 3, 4, 4)
        target = torch.randint(0, 3, (2, 1, 4, 4))
        target_no_ignore = target.clone()
        target[:, :, :2] = 255
        loss_ign = FocalLoss(ignore_index=255, **kwargs)
        loss_ref = FocalLoss(**kwargs)
        torch.testing.assert_close(loss_ign(input_data, target), loss_ref(input_data[:, :, 2:], target[:, :, 2:]))
        torch.testing.assert_close(loss_ign(input_data, target_no_ignore), loss_ref(input_data, target_no_ignore))

    @staticmethod
    def _dice_ce_data(target_format, ignore_index, kwargs):
        """
        Return a loss factory, an input, and a target whose first two rows are ignored.

        Args:
            target_format: "label", "onehot" or "binary".
            ignore_index: label to ignore.
            kwargs: arguments of `DiceCELoss`, `weight` is a flag that is replaced by a tensor.

        Returns:
            Tuple of a `DiceCELoss` factory with these arguments, the input, and the target.
        """
        num_classes = 1 if target_format == "binary" else 3
        kwargs = dict(kwargs)
        if kwargs.pop("weight", False):
            kwargs["weight"] = torch.tensor([2.0]) if num_classes == 1 else torch.tensor([0.5, 1.0, 2.0])
        kwargs["sigmoid" if num_classes == 1 else "softmax"] = True
        kwargs["to_onehot_y"] = target_format == "label"

        input_data = torch.randn(2, num_classes, 6, 4)
        target = torch.randint(0, 2, (2, 1, 6, 4))
        target[:, :, :2] = ignore_index
        if target_format == "onehot":
            # voxels with a label outside of the class range have no channel set
            target = torch.cat([target == i for i in range(num_classes)], dim=1).long()
        return partial(DiceCELoss, **kwargs), input_data, target

    @parameterized.expand(DICE_CE_TEST_CASES)
    def test_dice_ce_loss_matches_crop(self, target_format, ignore_index, kwargs):
        """
        Ignoring voxels gives the same loss as cropping them away, and no gradient for them.

        Args:
            target_format: "label", "onehot" or "binary".
            ignore_index: label to ignore.
            kwargs: arguments of `DiceCELoss`, see `_dice_ce_data`.
        """
        loss_class, input_data, target = self._dice_ce_data(target_format, ignore_index, kwargs)
        input_data.requires_grad_()
        loss = loss_class(ignore_index=ignore_index)(input_data, target)
        expected = loss_class()(input_data[:, :, 2:], target[:, :, 2:])
        torch.testing.assert_close(loss, expected)

        (grad,) = torch.autograd.grad(loss, input_data)
        (expected_grad,) = torch.autograd.grad(expected, input_data)
        torch.testing.assert_close(grad, expected_grad)

    @parameterized.expand([("label", 255), ("label", 2), ("onehot", 255), ("onehot", 2), ("binary", 255)])
    def test_dice_ce_loss_all_ignored(self, target_format, ignore_index):
        """
        The loss and its gradient are zero, not NaN, if every voxel is ignored.

        Args:
            target_format: "label", "onehot" or "binary".
            ignore_index: label to ignore.
        """
        loss_class, input_data, target = self._dice_ce_data(target_format, ignore_index, {})
        input_data, target = input_data[:, :, :2].requires_grad_(), target[:, :, :2]
        loss = loss_class(ignore_index=ignore_index)(input_data, target)
        loss.backward()
        torch.testing.assert_close(loss, torch.zeros_like(loss))
        torch.testing.assert_close(input_data.grad, torch.zeros_like(input_data))

    @parameterized.expand([("label", 255), ("onehot", 255), ("binary", 255)])
    def test_dice_ce_loss_all_ignored_smoothing(self, target_format, ignore_index):
        """
        The loss is zero if every voxel is ignored, also if the Dice term alone would be `1 - smooth_nr / smooth_dr`.

        Args:
            target_format: "label", "onehot" or "binary".
            ignore_index: label to ignore.
        """
        loss_class, input_data, target = self._dice_ce_data(target_format, ignore_index, {})
        loss = loss_class(ignore_index=ignore_index, smooth_nr=0.0, smooth_dr=1e-5)
        result = loss(input_data[:, :, :2], target[:, :, :2])
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_dice_ce_loss_all_ignored_half(self):
        """The sum of the input overflows in half precision, the loss must still be zero."""
        input_data = torch.ones(1, 3, 256, 256, dtype=torch.float16, requires_grad=True)
        target = torch.full((1, 1, 256, 256), 255)
        loss = DiceCELoss(softmax=True, to_onehot_y=True, ignore_index=255)(input_data, target)
        loss.backward()
        torch.testing.assert_close(loss, torch.zeros_like(loss))
        torch.testing.assert_close(input_data.grad, torch.zeros_like(input_data))

    def test_dice_ce_loss_half_target(self):
        """The number of voxels overflows in half precision, the cross entropy term must not vanish."""
        input_data = torch.randn(1, 3, 258, 256, requires_grad=True)
        labels = torch.randint(0, 2, (1, 1, 258, 256))
        labels[:, :, :2] = 2
        target = torch.cat([labels == i for i in range(3)], dim=1).to(torch.float16)
        loss = DiceCELoss(softmax=True, ignore_index=2, lambda_dice=0.0)(input_data, target)
        expected = DiceCELoss(softmax=True, lambda_dice=0.0)(input_data[:, :, 2:], target[:, :, 2:])
        torch.testing.assert_close(loss, expected)

        (grad,) = torch.autograd.grad(loss, input_data)
        (expected_grad,) = torch.autograd.grad(expected, input_data)
        torch.testing.assert_close(grad, expected_grad)

    @parameterized.expand([(torch.float16,), (torch.bfloat16,), (torch.float64,)])
    def test_dice_ce_loss_input_dtype(self, dtype):
        """
        The sum of the cross entropy must not overflow in half precision, or lose double precision.

        Args:
            dtype: data type of the input and target.
        """
        input_data = torch.randn(1, 3, 258, 256, dtype=dtype, requires_grad=True)
        labels = torch.randint(0, 2, (1, 1, 258, 256))
        labels[:, :, :2] = 2
        target = torch.cat([labels == i for i in range(3)], dim=1).to(dtype)
        loss = DiceCELoss(softmax=True, ignore_index=2, lambda_dice=0.0)(input_data, target)

        ref_dtype = torch.promote_types(dtype, torch.float32)
        ref_input = input_data.detach()[:, :, 2:].to(ref_dtype).requires_grad_()
        expected = DiceCELoss(softmax=True, lambda_dice=0.0)(ref_input, target[:, :, 2:].to(ref_dtype))
        rtol = 1e-12 if dtype == torch.float64 else 1e-3
        torch.testing.assert_close(loss, expected, rtol=rtol, atol=0.0)

        (grad,) = torch.autograd.grad(loss, input_data)
        (expected_grad,) = torch.autograd.grad(expected, ref_input)
        torch.testing.assert_close(grad[:, :, 2:], expected_grad.to(dtype), rtol=1e-2, atol=1e-6)
        self.assertEqual(grad[:, :, :2].abs().max(), 0)

    def test_dice_ce_loss_ignored_large_logits_half(self):
        """Ignored logits at the limit of half precision must not affect the loss or gradient of other voxels."""
        input_data = torch.randn(1, 3, 4, 4, dtype=torch.float16)
        input_data[:, :, 0] = torch.tensor([65504.0, -65504.0, -65504.0]).view(1, 3, 1)
        input_data.requires_grad_()
        labels = torch.randint(0, 2, (1, 1, 4, 4))
        labels[:, :, 0] = 2
        target = torch.cat([labels == i for i in range(3)], dim=1).to(torch.float16)
        loss = DiceCELoss(softmax=True, ignore_index=2, lambda_dice=0.0, weight=torch.ones(3))(input_data, target)

        ref_input = input_data.detach()[:, :, 1:].float().requires_grad_()
        expected = DiceCELoss(softmax=True, lambda_dice=0.0)(ref_input, target[:, :, 1:].float())
        torch.testing.assert_close(loss, expected)

        (grad,) = torch.autograd.grad(loss, input_data)
        (expected_grad,) = torch.autograd.grad(expected, ref_input)
        torch.testing.assert_close(grad[:, :, 1:], expected_grad.half())
        self.assertEqual(grad[:, :, 0].abs().max(), 0)

    def test_dice_ce_loss_large_ignore_index_half(self):
        """An `ignore_index` that is out of range in half precision must not affect the loss or gradient."""
        input_data = torch.randn(1, 1, 4, 4, dtype=torch.float16, requires_grad=True)
        target = torch.randint(0, 2, (1, 1, 4, 4))
        target[:, :, 0] = 65535
        loss = DiceCELoss(sigmoid=True, ignore_index=65535)(input_data, target)

        ref_input = input_data.detach()[:, :, 1:].float().requires_grad_()
        expected = DiceCELoss(sigmoid=True)(ref_input, target[:, :, 1:])
        torch.testing.assert_close(loss, expected, rtol=1e-3, atol=0.0)

        (grad,) = torch.autograd.grad(loss, input_data)
        (expected_grad,) = torch.autograd.grad(expected, ref_input)
        torch.testing.assert_close(grad[:, :, 1:], expected_grad.half(), rtol=1e-2, atol=1e-4)
        self.assertEqual(grad[:, :, 0].abs().max(), 0)

    @parameterized.expand(
        [
            (smooth_nr, smooth_dr, target_format)
            for smooth_nr, smooth_dr in [(0.0, 0.0), (0.0, 1e-5), (1e-5, 1e-5)]
            for target_format in ["label", "onehot", "binary"]
        ]
    )
    def test_dice_ce_loss_ignored_item(self, smooth_nr, smooth_dr, target_format):
        """
        An item without labeled voxels adds nothing to the loss or gradient of the other items in the batch.

        Args:
            smooth_nr: smoothing constant of the numerator of the Dice loss.
            smooth_dr: smoothing constant of the denominator of the Dice loss.
            target_format: "label", "onehot" or "binary".
        """
        loss_class, input_data, target = self._dice_ce_data(target_format, 255, {})
        target[0] = 0 if target_format == "onehot" else 255
        input_data.requires_grad_()
        smooth = {"smooth_nr": smooth_nr, "smooth_dr": smooth_dr}

        for lambda_ce in (0.0, 1.0):  # 0.0 is the same as `DiceLoss`
            loss = loss_class(ignore_index=255, lambda_ce=lambda_ce, **smooth)(input_data, target)
            # the mean of the Dice loss is over both items, the mean of the cross entropy loss over labeled voxels
            loss_ref = loss_class(lambda_dice=0.5, lambda_ce=lambda_ce, **smooth)
            expected = loss_ref(input_data[1:, :, 2:], target[1:, :, 2:])
            torch.testing.assert_close(loss, expected)

            (grad,) = torch.autograd.grad(loss, input_data)
            (expected_grad,) = torch.autograd.grad(expected, input_data)
            torch.testing.assert_close(grad, expected_grad)


if __name__ == "__main__":
    unittest.main()
