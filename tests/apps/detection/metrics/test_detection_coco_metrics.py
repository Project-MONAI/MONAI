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

import random
import unittest

import numpy as np
import torch

from monai.apps.detection.metrics.coco import COCOMetric
from monai.apps.detection.metrics.matching import matching_batch
from monai.data.box_utils import box_iou


class TestCOCOMetrics(unittest.TestCase):

    def test_coco_run(self):
        coco_metric = COCOMetric(classes=["c0", "c1", "c2"], iou_list=[0.1], max_detection=[10])

        num_images = 10

        val_outputs_all = []
        val_targets_all = []
        for _ in range(num_images):
            # randomly generate gt boxes and pred boxes
            num_gt_boxes = random.randint(1, 3)
            num_pred_boxes = random.randint(0, 3)

            box_start = torch.randint(3, (num_pred_boxes, 3))
            box_stop = box_start + torch.randint(1, 32, (num_pred_boxes, 3))
            boxes = torch.cat((box_start, box_stop), dim=1).to(torch.float16)
            val_outputs_all.append(
                {
                    "boxes": boxes,
                    "labels": torch.randint(3, (num_pred_boxes,)),
                    "scores": torch.randn((num_pred_boxes,)).absolute(),
                }
            )

            box_start = torch.randint(3, (num_gt_boxes, 3))
            box_stop = box_start + torch.randint(1, 32, (num_gt_boxes, 3))
            boxes = torch.cat((box_start, box_stop), dim=1).to(torch.float16)
            val_targets_all.append({"boxes": boxes, "labels": torch.randint(3, (num_gt_boxes,))})

        results_metric = matching_batch(
            iou_fn=box_iou,
            iou_thresholds=coco_metric.iou_thresholds,
            pred_boxes=[val_data_i["boxes"].numpy() for val_data_i in val_outputs_all],
            pred_classes=[val_data_i["labels"].numpy() for val_data_i in val_outputs_all],
            pred_scores=[val_data_i["scores"].numpy() for val_data_i in val_outputs_all],
            gt_boxes=[val_data_i["boxes"].numpy() for val_data_i in val_targets_all],
            gt_classes=[val_data_i["labels"].numpy() for val_data_i in val_targets_all],
        )
        val_epoch_metric_dict = coco_metric(results_metric)[0]
        np.testing.assert_array_less([-16.01], [sum(val_epoch_metric_dict.values())])

    def test_classes_without_gt_excluded_from_map(self):
        # class 0: two GT boxes, three detections (scores 0.9 TP, 0.8 FP, 0.7 TP). With 101-point
        # interpolation, precision is 1 at recall thresholds 0..0.5 and 2/3 at 0.51..1.0.
        # class 1: perfect single detection -> AP = 1. class 2: only a false positive, no GT -> excluded.
        coco_metric = COCOMetric(
            classes=["c0", "c1", "c2"], iou_list=[0.5], iou_range=(0.5, 0.95, 0.05), max_detection=[100], verbose=False
        )
        gt_boxes = [np.array([[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], dtype=np.float32)]
        gt_classes = [np.array([0, 0, 1])]
        pred_boxes = [
            np.array(
                [[0, 0, 10, 10], [60, 60, 70, 70], [20, 20, 30, 30], [40, 40, 50, 50], [80, 80, 90, 90]],
                dtype=np.float32,
            )
        ]
        pred_classes = [np.array([0, 0, 0, 1, 2])]
        pred_scores = [np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32)]
        results_metric = matching_batch(
            iou_fn=box_iou,
            iou_thresholds=coco_metric.iou_thresholds,
            pred_boxes=pred_boxes,
            pred_classes=pred_classes,
            pred_scores=pred_scores,
            gt_boxes=gt_boxes,
            gt_classes=gt_classes,
        )
        out = coco_metric(results_metric)[0]
        ap_c0 = (51 * 1.0 + 50 * 2 / 3) / 101
        np.testing.assert_allclose(out["c0_AP_IoU_0.50_MaxDet_100"], ap_c0, rtol=1e-6)
        np.testing.assert_allclose(out["c1_AP_IoU_0.50_MaxDet_100"], 1.0, rtol=1e-6)
        self.assertEqual(out["c2_AP_IoU_0.50_MaxDet_100"], -1.0)
        np.testing.assert_allclose(out["AP_IoU_0.50_MaxDet_100"], (ap_c0 + 1.0) / 2, rtol=1e-6)
        np.testing.assert_allclose(out["mAP_IoU_0.50_0.95_0.05_MaxDet_100"], (ap_c0 + 1.0) / 2, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
