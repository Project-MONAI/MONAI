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

from monai.metrics import AbsoluteVolumeDifferenceMetric, compute_absolute_volume_difference


class TestComputeAbsoluteVolumeDifference(unittest.TestCase):
    """Tests for the standalone compute_absolute_volume_difference function."""

    def test_perfect_prediction_returns_zero(self):
        """Identical prediction and ground truth should yield AVD of zero for all classes."""
        # identical masks → AVD = 0 for every class
        y = torch.zeros(2, 3, 4, 4)
        y[:, 1, :2, :2] = 1.0
        y[:, 2, 2:, 2:] = 1.0
        result = compute_absolute_volume_difference(y_pred=y, y=y, ignore_empty=False)
        self.assertEqual(result.shape, torch.Size([2, 3]))
        self.assertTrue(torch.all(result == 0.0))

    def test_known_volume_difference(self):
        """AVD should equal the absolute difference in foreground voxel counts between prediction and GT."""
        # batch=1, 2 classes (background + foreground), 1D spatial of length 10
        y_pred = torch.zeros(1, 2, 10)
        y_true = torch.zeros(1, 2, 10)
        y_pred[0, 1, :7] = 1.0  # 7 foreground voxels predicted
        y_true[0, 1, :4] = 1.0  # 4 foreground voxels in GT
        result = compute_absolute_volume_difference(y_pred=y_pred, y=y_true, ignore_empty=False)
        # channel 0: both all-zeros → AVD = 0
        # channel 1: |7 - 4| = 3
        self.assertAlmostEqual(result[0, 0].item(), 0.0)
        self.assertAlmostEqual(result[0, 1].item(), 3.0)

    def test_ignore_background(self):
        """Setting include_background=False should strip the first channel and reduce output shape accordingly."""
        y_pred = torch.zeros(2, 3, 8, 8)
        y_true = torch.zeros(2, 3, 8, 8)
        y_pred[:, 1, :3, :3] = 1.0
        y_true[:, 1, :4, :4] = 1.0
        result = compute_absolute_volume_difference(y_pred=y_pred, y=y_true, include_background=False)
        # background channel stripped → shape [2, 2]
        self.assertEqual(result.shape, torch.Size([2, 2]))

    def test_ignore_empty_sets_nan(self):
        """Channels with no ground-truth foreground voxels should be NaN when ignore_empty=True."""
        # channel 1 has no GT voxels → should be NaN when ignore_empty=True
        y_pred = torch.zeros(1, 2, 6)
        y_true = torch.zeros(1, 2, 6)
        y_pred[0, 0, :3] = 1.0
        result = compute_absolute_volume_difference(y_pred=y_pred, y=y_true, ignore_empty=True)
        # channel 0: GT is empty → NaN
        self.assertTrue(torch.isnan(result[0, 0]))
        # channel 1: GT is empty → NaN
        self.assertTrue(torch.isnan(result[0, 1]))

    def test_ignore_empty_false_returns_pred_volume(self):
        """With ignore_empty=False and empty GT, AVD should equal the predicted volume."""
        # when GT is all zero and ignore_empty=False, AVD = |V_pred - 0| = V_pred
        y_pred = torch.zeros(1, 2, 6)
        y_true = torch.zeros(1, 2, 6)
        y_pred[0, 1, :5] = 1.0
        result = compute_absolute_volume_difference(y_pred=y_pred, y=y_true, ignore_empty=False)
        self.assertAlmostEqual(result[0, 1].item(), 5.0)

    def test_shape_mismatch_raises(self):
        """Mismatched y_pred and y shapes should raise a ValueError."""
        with self.assertRaises(ValueError):
            compute_absolute_volume_difference(y_pred=torch.zeros(2, 3, 8, 8), y=torch.zeros(2, 3, 4, 4))

    def test_too_few_dims_raises(self):
        """Input tensors with fewer than 3 dimensions should raise a ValueError."""
        with self.assertRaises(ValueError):
            compute_absolute_volume_difference(y_pred=torch.zeros(2, 3), y=torch.zeros(2, 3))

    def test_3d_volumes(self):
        """AVD should correctly count voxel differences in 3-D spatial inputs."""
        # 3-D spatial (D, H, W)
        y_pred = torch.zeros(1, 2, 8, 8, 8)
        y_true = torch.zeros(1, 2, 8, 8, 8)
        y_pred[0, 1, :4, :4, :4] = 1.0  # 64 voxels
        y_true[0, 1, :3, :3, :3] = 1.0  # 27 voxels
        result = compute_absolute_volume_difference(y_pred=y_pred, y=y_true, ignore_empty=False)
        self.assertAlmostEqual(result[0, 1].item(), 37.0)

    def test_output_shape_multi_class(self):
        """Output shape should be [batch_size, num_classes] for multi-class inputs."""
        y = torch.randint(0, 2, (4, 5, 16, 16)).float()
        result = compute_absolute_volume_difference(y_pred=y, y=y, ignore_empty=False)
        self.assertEqual(result.shape, torch.Size([4, 5]))

    def test_spacing_isotropic_2d_and_3d(self):
        """Scalar spacing should scale 2D areas by s^2 and 3D volumes by s^3."""
        y_pred_2d = torch.zeros(1, 2, 8, 8)
        y_true_2d = torch.zeros(1, 2, 8, 8)
        y_pred_2d[0, 1, :4, :4] = 1.0  # 16 pixels
        y_true_2d[0, 1, :2, :2] = 1.0  # 4 pixels
        res_2d = compute_absolute_volume_difference(
            y_pred=y_pred_2d, y=y_true_2d, include_background=False, spacing=2.0
        )
        self.assertAlmostEqual(res_2d[0, 0].item(), 12.0 * 4.0)

        y_pred_3d = torch.zeros(1, 2, 8, 8, 8)
        y_true_3d = torch.zeros(1, 2, 8, 8, 8)
        y_pred_3d[0, 1, :4, :4, :4] = 1.0  # 64 voxels
        y_true_3d[0, 1, :3, :3, :3] = 1.0  # 27 voxels
        res_3d = compute_absolute_volume_difference(
            y_pred=y_pred_3d, y=y_true_3d, include_background=False, spacing=2.0
        )
        self.assertAlmostEqual(res_3d[0, 0].item(), 37.0 * 8.0)

    def test_spacing_anisotropic_3d(self):
        """Anisotropic spacing sequence should scale AVD by the voxel volume product."""
        y_pred = torch.zeros(1, 2, 8, 8, 8)
        y_true = torch.zeros(1, 2, 8, 8, 8)
        y_pred[0, 1, :4, :4, :4] = 1.0  # 64 voxels
        y_true[0, 1, :3, :3, :3] = 1.0  # 27 voxels
        res = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, spacing=(0.5, 0.5, 2.0)
        )
        self.assertAlmostEqual(res[0, 0].item(), 37.0 * 0.5)

    def test_spacing_per_batch_item(self):
        """Per-batch spacing sequence should scale each batch sample independently."""
        y_pred = torch.zeros(2, 2, 4, 4, 4)
        y_true = torch.zeros(2, 2, 4, 4, 4)
        y_pred[:, 1, :3, :2, :2] = 1.0  # 12 voxels
        y_true[:, 1, :2, :2, :2] = 1.0  # 8 voxels
        res = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, spacing=[[1.0, 1.0, 2.0], [0.5, 0.5, 1.0]]
        )
        self.assertAlmostEqual(res[0, 0].item(), 4.0 * 2.0)
        self.assertAlmostEqual(res[1, 0].item(), 4.0 * 0.25)

    def test_spacing_invalid_raises(self):
        """Invalid length, empty, non-positive, boolean, or non-finite spacing should raise ValueError."""
        y_pred = torch.zeros(1, 2, 4, 4, 4)
        y_true = torch.zeros(1, 2, 4, 4, 4)
        for bad_spacing in (
            (),
            [],
            [()],
            np.array([]),
            np.array([True, True, True]),
            (1.0, 2.0),
            0.0,
            -1.0,
            True,
            (1.0, -0.5, 1.0),
            float("nan"),
            float("inf"),
        ):
            with self.assertRaises(ValueError):
                compute_absolute_volume_difference(y_pred=y_pred, y=y_true, ignore_empty=False, spacing=bad_spacing)

    def test_spacing_numpy_float32(self):
        """NumPy float32 scalar, 1D, and 2D spacing arrays should scale AVD cleanly."""
        y_pred = torch.zeros(2, 2, 4, 4, 4)
        y_true = torch.zeros(2, 2, 4, 4, 4)
        y_pred[:, 1, :3, :2, :2] = 1.0  # 12 voxels
        y_true[:, 1, :2, :2, :2] = 1.0  # 8 voxels -> diff = 4 voxels

        res_scalar = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, spacing=np.float32(2.0)
        )
        self.assertAlmostEqual(res_scalar[0, 0].item(), 4.0 * 8.0)
        self.assertAlmostEqual(res_scalar[1, 0].item(), 4.0 * 8.0)

        res_1d = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, spacing=np.array([1.0, 1.0, 2.0], dtype=np.float32)
        )
        self.assertAlmostEqual(res_1d[0, 0].item(), 4.0 * 2.0)
        self.assertAlmostEqual(res_1d[1, 0].item(), 4.0 * 2.0)

        res_2d = compute_absolute_volume_difference(
            y_pred=y_pred,
            y=y_true,
            include_background=False,
            spacing=np.array([[1.0, 1.0, 2.0], [0.5, 0.5, 1.0]], dtype=np.float32),
        )
        self.assertAlmostEqual(res_2d[0, 0].item(), 4.0 * 2.0)
        self.assertAlmostEqual(res_2d[1, 0].item(), 4.0 * 0.25)

    def test_spacing_float16_small_voxel_volume(self):
        """float16 masks should not underflow small physical voxel volumes to zero before scaling."""
        y_pred = torch.zeros(1, 2, 10, 10, 10, dtype=torch.float16)
        y_true = torch.zeros(1, 2, 10, 10, 10, dtype=torch.float16)
        y_pred[0, 1] = 1.0  # 1000 voxels
        res = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, ignore_empty=False, spacing=0.001
        )
        self.assertEqual(res.dtype, torch.float16)
        self.assertGreater(res[0, 0].item(), 0.0)
        self.assertAlmostEqual(res[0, 0].item(), 1e-6, delta=1e-7)

    def test_spacing_with_ignore_empty(self):
        """Empty GT channels should stay NaN while non-empty channels are scaled by spacing."""
        y_pred = torch.zeros(1, 3, 4, 4, 4)
        y_true = torch.zeros(1, 3, 4, 4, 4)
        y_pred[0, 1, :2, :2, :2] = 1.0  # 8 voxels; channel 1 GT empty
        y_pred[0, 2, :3, :2, :2] = 1.0  # 12 voxels
        y_true[0, 2, :2, :2, :2] = 1.0  # 8 voxels -> diff = 4 voxels
        res = compute_absolute_volume_difference(
            y_pred=y_pred, y=y_true, include_background=False, ignore_empty=True, spacing=(0.5, 1.0, 4.0)
        )
        self.assertTrue(torch.isnan(res[0, 0]))
        self.assertAlmostEqual(res[0, 1].item(), 8.0)


class TestAbsoluteVolumeDifferenceMetric(unittest.TestCase):
    """Tests for the AbsoluteVolumeDifferenceMetric class (cumulative interface)."""

    def test_aggregate_mean(self):
        """Mean reduction over accumulated batches should return the correct per-class AVD."""
        y_pred = torch.zeros(2, 2, 8, 8)
        y_true = torch.zeros(2, 2, 8, 8)
        y_pred[:, 1, :6, :6] = 1.0  # 36 voxels per batch item
        y_true[:, 1, :4, :4] = 1.0  # 16 voxels per batch item
        metric = AbsoluteVolumeDifferenceMetric(include_background=False, reduction="mean", ignore_empty=False)
        metric(y_pred, y_true)
        agg = metric.aggregate()
        # single foreground channel, AVD = 20 for both batch items → mean = 20
        self.assertAlmostEqual(agg.item(), 20.0)
        metric.reset()

    def test_aggregate_returns_not_nans_when_requested(self):
        """When get_not_nans=True, aggregate should return a (metric, not_nans) tuple."""
        y_pred = torch.zeros(2, 2, 4, 4)
        y_true = torch.zeros(2, 2, 4, 4)
        y_pred[:, 1, :2, :2] = 1.0
        y_true[:, 1, :2, :2] = 1.0
        metric = AbsoluteVolumeDifferenceMetric(include_background=False, get_not_nans=True)
        metric(y_pred, y_true)
        result, not_nans = metric.aggregate()
        self.assertIsInstance(result, torch.Tensor)
        self.assertIsInstance(not_nans, torch.Tensor)
        metric.reset()

    def test_cumulative_accumulation(self):
        """Multiple forward calls before aggregate should use all accumulated data correctly."""
        # calling the metric twice and aggregating should use all accumulated data
        metric = AbsoluteVolumeDifferenceMetric(include_background=False, reduction="mean", ignore_empty=False)
        for _ in range(3):
            y_pred = torch.zeros(1, 2, 8)
            y_true = torch.zeros(1, 2, 8)
            y_pred[0, 1, :6] = 1.0
            y_true[0, 1, :4] = 1.0
            metric(y_pred, y_true)
        agg = metric.aggregate()
        self.assertAlmostEqual(agg.item(), 2.0)
        metric.reset()

    def test_reset_clears_buffer(self):
        """Calling reset() should clear the buffer so a subsequent aggregate() raises."""
        metric = AbsoluteVolumeDifferenceMetric(ignore_empty=False)
        y = torch.zeros(1, 2, 4)
        y[0, 1, :2] = 1.0
        metric(y, y)
        metric.reset()
        # after reset the buffer should be empty; calling aggregate raises
        with self.assertRaises(ValueError):
            metric.aggregate()

    def test_metric_with_spacing(self):
        """Passing spacing at call time should scale accumulated AVD in physical units."""
        y_pred = torch.zeros(2, 2, 4, 4, 4)
        y_true = torch.zeros(2, 2, 4, 4, 4)
        y_pred[:, 1, :3, :2, :2] = 1.0  # 12 voxels
        y_true[:, 1, :2, :2, :2] = 1.0  # 8 voxels -> diff = 4 voxels
        metric = AbsoluteVolumeDifferenceMetric(include_background=False, reduction="mean", ignore_empty=False)
        metric(y_pred, y_true, spacing=2.0)
        agg = metric.aggregate()
        self.assertAlmostEqual(agg.item(), 32.0)
        metric.reset()

    def test_metric_list_inputs_per_sample_spacing(self):
        """List inputs with differing spatial shapes should receive per-sample spacing rows."""
        p0, y0 = torch.zeros(2, 4, 4, 4), torch.zeros(2, 4, 4, 4)
        p1, y1 = torch.zeros(2, 6, 4, 4), torch.zeros(2, 6, 4, 4)
        p0[1, :3, :2, :2] = 1.0  # 12 voxels
        y0[1, :2, :2, :2] = 1.0  # 8 voxels -> diff = 4 voxels
        p1[1, :4, :2, :2] = 1.0  # 16 voxels
        y1[1, :2, :2, :2] = 1.0  # 8 voxels -> diff = 8 voxels

        metric = AbsoluteVolumeDifferenceMetric(include_background=False, reduction="mean", ignore_empty=False)
        per_item = metric([p0, p1], [y0, y1], spacing=[[1.0, 1.0, 2.0], [0.5, 0.5, 1.0]])
        self.assertAlmostEqual(per_item[0, 0].item(), 4.0 * 2.0)
        self.assertAlmostEqual(per_item[1, 0].item(), 8.0 * 0.25)
        self.assertAlmostEqual(metric.aggregate().item(), (8.0 + 2.0) / 2.0)
        metric.reset()

    def test_metric_list_inputs_scalar_and_shared_spacing(self):
        """List inputs should also work with scalar and shared 1D spatial spacing."""
        p0, y0 = torch.zeros(2, 4, 4, 4), torch.zeros(2, 4, 4, 4)
        p1, y1 = torch.zeros(2, 6, 4, 4), torch.zeros(2, 6, 4, 4)
        p0[1, :3, :2, :2] = 1.0
        y0[1, :2, :2, :2] = 1.0  # diff = 4 voxels
        p1[1, :3, :2, :2] = 1.0
        y1[1, :2, :2, :2] = 1.0  # diff = 4 voxels

        metric = AbsoluteVolumeDifferenceMetric(include_background=False, reduction="mean", ignore_empty=False)
        metric([p0, p1], [y0, y1], spacing=2.0)
        self.assertAlmostEqual(metric.aggregate().item(), 32.0)
        metric.reset()

        metric([p0, p1], [y0, y1], spacing=(0.5, 1.0, 4.0))
        self.assertAlmostEqual(metric.aggregate().item(), 8.0)
        metric.reset()

    def test_metric_list_inputs_mismatched_spacing_raises(self):
        """Per-sample spacing whose outer length disagrees with list length should raise ValueError."""
        p0, y0 = torch.zeros(2, 4, 4, 4), torch.zeros(2, 4, 4, 4)
        p1, y1 = torch.zeros(2, 4, 4, 4), torch.zeros(2, 4, 4, 4)
        metric = AbsoluteVolumeDifferenceMetric(include_background=False, ignore_empty=False)
        with self.assertRaises(ValueError):
            metric([p0, p1], [y0, y1], spacing=[[1.0, 1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
