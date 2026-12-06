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

from monai.metrics import (
    HausdorffDistanceMetric,
    MetricsReloadedBinary,
    MetricsReloadedCategorical,
    SurfaceDiceMetric,
    SurfaceDistanceMetric,
)
from monai.utils import optional_import

_, has_metrics = optional_import("MetricsReloaded")

# shape: (1, 1, 2, 2)
y_pred = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
y = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])
TEST_CASES_BINARY = [
    [{"metric_name": "False Positives"}, [y_pred, y], 0.0],
    [{"metric_name": "False Negatives"}, [y_pred, y], 1.0],
    [{"metric_name": "True Positives"}, [y_pred, y], 2.0],
    [{"metric_name": "True Negatives"}, [y_pred, y], 1.0],
    [{"metric_name": "Youden Index"}, [y_pred, y], 0.666654],
    [{"metric_name": "Sensitivity"}, [y_pred, y], 0.666664],
    [{"metric_name": "Specificity"}, [y_pred, y], 0.99999],
    [{"metric_name": "Balanced Accuracy"}, [y_pred, y], 0.833327],
    [{"metric_name": "Accuracy"}, [y_pred, y], 0.75],
    [{"metric_name": "False Positive Rate"}, [y_pred, y], 0.0],
    [{"metric_name": "Normalised Expected Cost"}, [y_pred, y], 0.333333],
    [{"metric_name": "Matthews Correlation Coefficient"}, [y_pred, y], 0.57735],
    [{"metric_name": "Cohens Kappa"}, [y_pred, y], 0.5],
    [{"metric_name": "Positive Likelihood Ratio"}, [y_pred, y], 66576.03],
    [{"metric_name": "Prediction Overlaps Reference"}, [y_pred, y], 1.0],
    [{"metric_name": "Positive Predictive Value"}, [y_pred, y], 0.999995],
    [{"metric_name": "Recall"}, [y_pred, y], 0.666664],
    [{"metric_name": "FBeta"}, [y_pred, y], 0.799992],
    [{"metric_name": "Net Benefit Treated"}, [y_pred, y], 0.5],
    [{"metric_name": "Negative Predictive Values"}, [y_pred, y], 0.5],
    [{"metric_name": "Dice Score"}, [y_pred, y], 0.799992],
    [{"metric_name": "False Positives Per Image"}, [y_pred, y], 0.0],
    [{"metric_name": "Intersection Over Reference"}, [y_pred, y], 0.666664],
    [{"metric_name": "Intersection Over Union"}, [y_pred, y], 0.666664],
    [{"metric_name": "Volume Difference"}, [y_pred, y], 0.333333],
    [{"metric_name": "Topology Precision"}, [y_pred, y], 1.0],
    [{"metric_name": "Topology Sensitivity"}, [y_pred, y], 1.0],
    [{"metric_name": "Centreline Dice Score"}, [y_pred, y], 1.0],
    [{"metric_name": "Boundary IoU"}, [y_pred, y], 0.666667],
    [{"metric_name": "Normalised Surface Distance"}, [y_pred, y], 1.0],
    [{"metric_name": "Average Symmetric Surface Distance"}, [y_pred, y], 0.2],
    [{"metric_name": "Mean Average Surfance Distance"}, [y_pred, y], 0.166666],
    [{"metric_name": "Hausdorff Distance"}, [y_pred, y], 1.0],
    [{"metric_name": "xTh Percentile Hausdorff Distance"}, [y_pred, y], 0.9],
]

# shape: (1, 3, 2, 2)
y_pred = torch.tensor([[[[0, 0], [0, 1]], [[0, 0], [0, 0]], [[1, 1], [1, 0]]]])
y = torch.tensor([[[[1, 0], [0, 1]], [[0, 1], [0, 0]], [[0, 0], [1, 0]]]])
TEST_CASES_CATEGORICAL = [
    [{"metric_name": "Balanced Accuracy"}, [y_pred, y], 0.5],
    [{"metric_name": "Weighted Cohens Kappa"}, [y_pred, y], 0.272727],
    [{"metric_name": "Matthews Correlation Coefficient"}, [y_pred, y], 0.387298],
    [{"metric_name": "Expected Cost"}, [y_pred, y], 0.5],
    [{"metric_name": "Normalised Expected Cost"}, [y_pred, y], 0.75],
]


@unittest.skipIf(not has_metrics, "MetricsReloaded not available.")
class TestMetricsReloaded(unittest.TestCase):

    @parameterized.expand(TEST_CASES_BINARY)
    def test_binary(self, input_param, input_data, expected_val):
        metric = MetricsReloadedBinary(**input_param)
        result = metric(*input_data)
        np.testing.assert_allclose(
            result.detach().cpu().numpy(), expected_val, rtol=1e-5, err_msg=input_param["metric_name"]
        )

    @parameterized.expand(
        [
            [{"metric_name": "Average Symmetric Surface Distance"}, 0.683247, 0.0],
            [{"metric_name": "Mean Average Surfance Distance"}, 0.683247, 0.0],
            [{"metric_name": "Hausdorff Distance"}, 2.236068, 0.0],
            [{"metric_name": "Normalised Surface Distance"}, 0.85, 1.0],
            [{"metric_name": "Boundary IoU"}, 0.25, 1.0],
        ]
    )
    def test_binary_surface_distance_batched(self, input_param, expected_val, identical_val):
        # regression test: border/surface-distance metrics must be computed per
        # batch item on the spatial dimensions only, so a batched input returns
        # the same values as the spatial-only computation for each sample
        def ellipsoid(centre, radii):
            grids = np.indices((12, 12, 12), dtype=float)
            centre = np.asarray(centre)[:, None, None, None]
            radii = np.asarray(radii)[:, None, None, None]
            return (((grids - centre) / radii) ** 2).sum(axis=0) <= 1.0

        y = torch.from_numpy(ellipsoid((6, 6, 6), (4, 3, 3)).astype(float))
        y_pred = torch.from_numpy(ellipsoid((7, 6, 5), (3, 3, 3)).astype(float))

        # single sample, shape (1, 1, 12, 12, 12)
        metric = MetricsReloadedBinary(**input_param)
        result = metric(y_pred[None, None], y[None, None])
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected_val, rtol=1e-5)
        # MetricsReloaded computes in float64, and the wrapper returns float64
        self.assertEqual(result.dtype, torch.float64)

        # batch of two, second sample has identical masks
        metric = MetricsReloadedBinary(**input_param, reduction="none")
        result = metric(torch.stack([y_pred, y])[:, None], torch.stack([y, y])[:, None])
        np.testing.assert_allclose(
            result.detach().cpu().numpy(),
            [[expected_val], [identical_val]],
            rtol=1e-5,
            err_msg=input_param["metric_name"],
        )

    @parameterized.expand(
        [
            [{"metric_name": "Average Symmetric Surface Distance"}, 0.0],
            [{"metric_name": "Hausdorff Distance"}, 0.0],
            [{"metric_name": "Normalised Surface Distance"}, 1.0],
        ]
    )
    def test_binary_surface_distance_native_reference(self, input_param, identical_val):
        # the expected values come from MONAI's native metrics, independent
        # implementations of the same definitions, instead of hard-coded numbers
        def ellipsoid(centre, radii):
            grids = np.indices((12, 12, 12), dtype=float)
            centre = np.asarray(centre)[:, None, None, None]
            radii = np.asarray(radii)[:, None, None, None]
            return (((grids - centre) / radii) ** 2).sum(axis=0) <= 1.0

        y = torch.from_numpy(ellipsoid((6, 6, 6), (4, 3, 3)).astype(float))
        y_pred = torch.from_numpy(ellipsoid((7, 6, 5), (3, 3, 3)).astype(float))

        native_metrics = {
            "Average Symmetric Surface Distance": SurfaceDistanceMetric(
                include_background=True, symmetric=True, reduction="none"
            ),
            "Hausdorff Distance": HausdorffDistanceMetric(include_background=True, reduction="none"),
            # the MetricsReloaded NSD uses a tolerance of tau=1 by default
            "Normalised Surface Distance": SurfaceDiceMetric(
                class_thresholds=[1.0], include_background=True, reduction="none"
            ),
        }
        expected_val = native_metrics[input_param["metric_name"]](y_pred[None, None], y[None, None])

        # single sample, shape (1, 1, 12, 12, 12)
        metric = MetricsReloadedBinary(**input_param)
        result = metric(y_pred[None, None], y[None, None])
        np.testing.assert_allclose(
            result.detach().cpu().numpy(),
            expected_val.detach().cpu().numpy(),
            rtol=1e-5,
            err_msg=input_param["metric_name"],
        )

        # batch of two, second sample has identical masks
        metric = MetricsReloadedBinary(**input_param, reduction="none")
        result = metric(torch.stack([y_pred, y])[:, None], torch.stack([y, y])[:, None])
        expected_batch = torch.cat([expected_val.reshape(1, 1), torch.full((1, 1), identical_val)])
        np.testing.assert_allclose(
            result.detach().cpu().numpy(), expected_batch.numpy(), rtol=1e-5, err_msg=input_param["metric_name"]
        )

    @parameterized.expand(TEST_CASES_CATEGORICAL)
    def test_categorical(self, input_param, input_data, expected_val):
        metric = MetricsReloadedCategorical(**input_param)
        result = metric(*input_data)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected_val, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
