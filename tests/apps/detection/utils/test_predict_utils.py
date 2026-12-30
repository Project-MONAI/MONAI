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
from unittest.mock import patch

import torch
from parameterized import parameterized

from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.apps.detection.utils.predict_utils import predict_with_inferer
from monai.inferers import SlidingWindowInferer, SlidingWindowInfererAdapt


class _StrideNet2D(torch.nn.Module):
    spatial_dims, num_classes, num_anchors, size_divisible = 2, 1, 1, 8
    cls_key, box_reg_key = "cls", "box_reg"

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        score = torch.nn.functional.avg_pool2d(x, 8)
        return {"cls": score, "box_reg": torch.zeros_like(score).repeat(1, 4, 1, 1)}


class _MultiScaleNet3D(torch.nn.Module):
    spatial_dims, num_classes, num_anchors, size_divisible = 3, 1, 1, 8
    cls_key, box_reg_key = "cls", "box_reg"

    def forward(self, x: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        s1 = torch.nn.functional.avg_pool3d(x, (4, 4, 2))
        s2 = torch.nn.functional.avg_pool3d(x, (8, 8, 4))
        return {
            "cls": [s1, s2],
            "box_reg": [torch.zeros_like(s1).repeat(1, 6, 1, 1, 1), torch.zeros_like(s2).repeat(1, 6, 1, 1, 1)],
        }


class TestPredictWithInfererAlignment(unittest.TestCase):
    @parameterized.expand(
        [
            ("non_multiple_step", 136, 48, 0.25, 1, "constant"),
            ("smaller_than_window_96", 88, 96, 0.25, 1, "constant"),
            ("smaller_than_window_112", 88, 112, 0.25, 1, "constant"),
            ("unaligned_tail_pad", 144, 48, 0.25, 2, "gaussian"),
        ]
    )
    def test_retinanet_detector_zero_box_shift(self, _name, length, window, overlap, sw_batch_size, mode):
        detector = RetinaNetDetector(_StrideNet2D(), AnchorGeneratorWithAnchorShape((1,), ((2, 2),))).eval()
        detector.set_box_selector_parameters(score_thresh=0.0, apply_sigmoid=False)
        detector.set_sliding_window_inferer(
            roi_size=(8, window), overlap=overlap, sw_batch_size=sw_batch_size, mode=mode
        )
        image = (torch.arange(length, dtype=torch.float32) + 0.5).expand(1, 8, length)
        out = detector([image], use_inferer=True)[0]
        true_center = out["labels_scores"]
        box_center = out["boxes"][:, [1, 3]].mean(1)
        self.assertEqual(len(true_center), length // 8)
        shifts = (box_center - true_center)[box_center.argsort()][1:-1]
        torch.testing.assert_close(shifts, torch.zeros_like(shifts), atol=1e-4, rtol=0.0)

    def test_non_divisible_input_preserves_anchor_stride(self):
        class _UnalignedNet(_StrideNet2D):
            size_divisible = 1

        detector = RetinaNetDetector(_UnalignedNet(), AnchorGeneratorWithAnchorShape((1,), ((2, 2),))).eval()
        detector.set_box_selector_parameters(score_thresh=0.0, apply_sigmoid=False)
        detector.set_sliding_window_inferer(roi_size=(8, 8), overlap=0.0)
        image = (torch.arange(102, dtype=torch.float32) + 0.5).expand(1, 8, 102)
        out = detector([image], use_inferer=True)[0]
        true_center = out["labels_scores"]
        box_center = out["boxes"][:, [1, 3]].mean(1)
        self.assertEqual(len(true_center), 12)
        shifts = (box_center - true_center)[box_center.argsort()][1:-1]
        torch.testing.assert_close(shifts, torch.zeros_like(shifts), atol=1e-4, rtol=0.0)

    def test_reflect_padding_exceeding_input_falls_back(self):
        net = _StrideNet2D().eval()
        images = torch.zeros(1, 1, 8, 8)
        inferer = SlidingWindowInferer(roi_size=(16, 16), padding_mode="reflect", overlap=0.25)
        with patch.object(SlidingWindowInferer, "__call__", wraps=inferer.__call__) as mock_call:
            out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=inferer)
        mock_call.assert_called_once()
        self.assertEqual(out["cls"][0].shape, (1, 1, 2, 2))

    def test_circular_padding_exceeding_input_falls_back(self):
        net = _StrideNet2D().eval()
        images = torch.zeros(1, 1, 8, 40)
        inferer = SlidingWindowInferer(roi_size=(8, 96), padding_mode="circular", overlap=0.25)
        with patch.object(SlidingWindowInferer, "__call__", wraps=inferer.__call__) as mock_call:
            out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=inferer)
        mock_call.assert_called_once()
        self.assertEqual(out["cls"][0].shape, (1, 1, 1, 4))

    def test_anchor_cache_invalidated_when_feature_map_shape_changes(self):
        class _CeilPoolNet(torch.nn.Module):
            spatial_dims, num_classes, num_anchors, size_divisible = 2, 1, 1, 1
            cls_key, box_reg_key = "cls", "box_reg"

            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                score = torch.nn.functional.avg_pool2d(x, 8, ceil_mode=True)
                return {"cls": score, "box_reg": torch.zeros_like(score).repeat(1, 4, 1, 1)}

        detector = RetinaNetDetector(_CeilPoolNet(), AnchorGeneratorWithAnchorShape((1,), ((2, 2),))).eval()
        detector.set_box_selector_parameters(score_thresh=0.0, apply_sigmoid=False)
        detector.set_sliding_window_inferer(roi_size=(16, 16), overlap=0.0)
        image = torch.ones(1, 14, 14)

        direct_out = detector([image], use_inferer=False)
        inferer_out = detector([image], use_inferer=True)

        self.assertEqual(len(direct_out[0]["boxes"]), 4)
        self.assertEqual(len(inferer_out[0]["boxes"]), 1)

    def test_batch_dependent_network_keeps_sw_batch_size(self):
        class _BatchNormStrideNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(1, track_running_stats=False)

            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                score = self.bn(torch.nn.functional.avg_pool2d(x, 8))
                return {"cls": score, "box_reg": torch.zeros_like(score).repeat(1, 4, 1, 1)}

        net = _BatchNormStrideNet().eval()
        images = torch.randn(2, 1, 8, 8)
        inferer = SlidingWindowInferer(roi_size=(8, 8), sw_batch_size=2, overlap=0.0)
        out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=inferer)
        self.assertEqual(out["cls"][0].shape, (2, 1, 1, 1))

    def test_sliding_window_inferer_adapt_preserves_dispatch(self):
        net = _StrideNet2D().eval()
        images = torch.zeros(1, 1, 16, 16)
        inferer = SlidingWindowInfererAdapt(roi_size=(8, 8))
        with patch.object(SlidingWindowInfererAdapt, "__call__", wraps=inferer.__call__) as mock_call:
            out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=inferer)
        mock_call.assert_called_once()
        self.assertEqual(out["cls"][0].shape, (1, 1, 2, 2))

    def test_multiscale_3d_matches_direct_forward(self):
        net = _MultiScaleNet3D().eval()
        coords_x = (torch.arange(48, dtype=torch.float32) + 0.5).view(1, 1, 48, 1, 1).expand(2, 1, 48, 48, 64)
        coords_z = (torch.arange(64, dtype=torch.float32) + 0.5).view(1, 1, 1, 1, 64).expand(2, 1, 48, 48, 64)
        images = coords_x + coords_z * 100.0
        direct = net(images)

        inferer = SlidingWindowInferer(roi_size=(56, 56, 48), sw_batch_size=2, overlap=0.25, mode="constant")
        sw_out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=inferer)

        self.assertEqual(len(sw_out["cls"]), 2)
        for level in range(2):
            self.assertEqual(sw_out["cls"][level].shape, direct["cls"][level].shape)
            # Compare interior cells (away from right-edge padding).
            interior = (slice(None), slice(None), slice(0, -1), slice(0, -1), slice(0, -1))
            torch.testing.assert_close(sw_out["cls"][level][interior], direct["cls"][level][interior])

    def test_non_sliding_window_inferer_passthrough(self):
        called = False

        def dummy_inferer(images, fn, net, keys=None):
            nonlocal called
            called = True
            return fn(images, net, keys=keys)

        net = _StrideNet2D().eval()
        images = torch.zeros(1, 1, 16, 16)
        out = predict_with_inferer(images, net, keys=["cls", "box_reg"], inferer=dummy_inferer)
        self.assertTrue(called)
        self.assertEqual(out["cls"][0].shape, (1, 1, 2, 2))


if __name__ == "__main__":
    unittest.main()
