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
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from parameterized import parameterized

from monai.data import MetaTensor
from monai.transforms import (
    ApplyPendingd,
    CenterSpatialCropd,
    Compose,
    RandAffined,
    RandRotated,
    RandZoom,
    RandZoomd,
    Resize,
    Resized,
    ResizeWithPadOrCropd,
    Rotated,
    Spacingd,
    SpatialPadd,
    Zoom,
    Zoomd,
)
from monai.transforms.lazy.functional import apply_pending
from monai.transforms.lazy.utils import kwargs_from_pending, resample
from monai.transforms.utils import resolves_modes
from monai.utils import GridSampleMode, LazyAttr, ModeMappingMatch, TraceKeys
from tests.test_utils import assert_allclose

TEST_CASES = [
    ["spacing", [Spacingd("label", pixdim=1.3, mode="nearest")]],
    ["spacing_pad", [Spacingd("label", pixdim=1.3, mode="nearest"), SpatialPadd("label", 40)]],
    ["pad_spacing", [SpatialPadd("label", 40), Spacingd("label", pixdim=1.3, mode="nearest")]],
    ["spacing_crop", [Spacingd("label", pixdim=0.7, mode="nearest"), CenterSpatialCropd("label", 30)]],
    ["rotate_padcrop", [Rotated("label", 0.3, mode="nearest"), ResizeWithPadOrCropd("label", 36)]],
    [
        "zoom_affine",
        [Zoomd("label", 1.2, mode="nearest"), RandAffined("label", prob=1.0, rotate_range=0.3, mode="nearest")],
    ],
    ["resize", [Resized("label", (20, 20, 20), mode="nearest")]],
    # random dictionary transforms nest the array transform's record (and its mode) in the pending item
    ["rand_affine", [RandAffined("label", prob=1.0, rotate_range=(0, 0, 0.3), mode="nearest")]],
    ["rand_rotate", [RandRotated("label", range_z=0.3, prob=1.0, mode="nearest")]],
    ["rand_zoom", [RandZoomd("label", prob=1.0, min_zoom=1.1, max_zoom=1.3, mode="nearest")]],
]


class TestLazyInterpMode(unittest.TestCase):
    """Tests that lazy resampling honours the interpolation/padding modes set on each transform."""

    @parameterized.expand(TEST_CASES)
    def test_binary_label_stays_binary(self, _, transforms):
        """Check a binary label resampled lazily with ``mode="nearest"`` contains only 0 and 1.

        Args:
            _: name of the test case.
            transforms: dictionary transforms (all using ``mode="nearest"`` where applicable) to compose lazily.
        """
        torch.manual_seed(0)
        label = MetaTensor((torch.rand(1, 32, 32, 32) > 0.5).float(), affine=torch.eye(4))
        pipeline = Compose(transforms, lazy=True)
        pipeline.set_random_state(0)
        out = pipeline({"label": label})["label"]
        self.assertTrue(set(torch.unique(out).tolist()) <= {0.0, 1.0})

    def test_bilinear_key_still_interpolates(self):
        """Check per-key modes in one lazy pipeline: the bilinear key is interpolated, the nearest key stays binary."""
        torch.manual_seed(0)
        data = {
            "img": MetaTensor((torch.rand(1, 32, 32, 32) > 0.5).float(), affine=torch.eye(4)),
            "label": MetaTensor((torch.rand(1, 32, 32, 32) > 0.5).float(), affine=torch.eye(4)),
        }
        keys = ["img", "label"]
        pipeline = Compose([Spacingd(keys, pixdim=1.3, mode=("bilinear", "nearest")), SpatialPadd(keys, 40)], lazy=True)
        out = pipeline(data)
        self.assertTrue(set(torch.unique(out["label"]).tolist()) <= {0.0, 1.0})
        # a binary input only yields values strictly between 0 and 1 if it was actually interpolated
        self.assertTrue(((out["img"] > 0) & (out["img"] < 1)).any())

    def test_nearest_exact_resize_matches_eager(self):
        """Check lazy ``Resize(mode="nearest-exact")`` matches eager output when no sample lies on an exact tie."""
        torch.manual_seed(0)
        img = MetaTensor(torch.randint(0, 5, (1, 17, 23, 29)).float(), affine=torch.eye(4))
        eager = Resize((20, 20, 20), mode="nearest-exact")(img.clone())
        lazy = Compose([Resize((20, 20, 20), mode="nearest-exact")], lazy=True)(img.clone())
        assert_allclose(lazy, eager, type_test=False)

    def test_kwargs_from_pending_extra_info(self):
        """Check ``kwargs_from_pending`` reads, prioritises and normalises modes recorded in ``extra_info``."""
        kw = kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "nearest", "padding_mode": "border"}})
        self.assertEqual(kw[LazyAttr.INTERP_MODE], "nearest")
        self.assertEqual(kw[LazyAttr.PADDING_MODE], "border")
        # explicit lazy attributes take precedence
        kw = kwargs_from_pending({LazyAttr.INTERP_MODE: "bilinear", TraceKeys.EXTRA_INFO: {"mode": "nearest"}})
        self.assertEqual(kw[LazyAttr.INTERP_MODE], "bilinear")
        # padding modes recorded by pad transforms are not interpolation modes
        kw = kwargs_from_pending({TraceKeys.EXTRA_INFO: {"padded": ((0, 0),), "mode": "constant"}})
        self.assertIsNone(kw[LazyAttr.INTERP_MODE])
        # torch interpolate-only modes are mapped with a warning or rejected
        with self.assertWarnsRegex(UserWarning, "nearest-exact"):
            self.assertEqual(
                kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "nearest-exact"}})[LazyAttr.INTERP_MODE], "nearest"
            )
        self.assertEqual(
            kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "trilinear"}})[LazyAttr.INTERP_MODE], "bilinear"
        )
        with self.assertRaisesRegex(NotImplementedError, "area"):
            kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "area"}})
        self.assertEqual(kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": 0}})[LazyAttr.INTERP_MODE], 0)
        # records wrapped by random dictionary transforms are unwrapped
        wrapped = {
            TraceKeys.CLASS_NAME: "RandRotated",
            TraceKeys.EXTRA_INFO: {
                TraceKeys.CLASS_NAME: "RandRotate",
                TraceKeys.EXTRA_INFO: {"mode": "nearest", "padding_mode": "border", "align_corners": True},
            },
        }
        kw = kwargs_from_pending(wrapped)
        self.assertEqual(kw[LazyAttr.INTERP_MODE], "nearest")
        self.assertEqual(kw[LazyAttr.PADDING_MODE], "border")
        self.assertTrue(kw[LazyAttr.ALIGN_CORNERS])

    @parameterized.expand(
        [
            ("nearest", "border", 3, "nearest", "border", "exact", "exact"),
            (GridSampleMode.NEAREST, "nearest", 3, "nearest", "border", "exact", "exact"),
            ("nearest-exact", None, 3, "nearest-exact", None, "inexact", "exact"),
            ("trilinear", "zeros", 3, "bilinear", "zeros", "exact", "exact"),
            ("bicubic", None, 3, None, None, "unsupported", "exact"),
            ("bicubic", None, 2, "bicubic", None, "exact", "exact"),
            ("area", None, 3, None, None, "unsupported", "exact"),
            (np.int64(0), "border", 3, 0, "nearest", "exact", "exact"),
            (3, "reflection", 3, 3, "reflect", "exact", "inexact"),
            (1, "mirror", 3, 1, "mirror", "exact", "exact"),
            ("bilinear", "wrap", 3, "bilinear", "reflection", "exact", "inexact"),
            ("bilinear", "mirror", 3, "bilinear", None, "exact", "unsupported"),
            ("bilinear", "mean", 3, "bilinear", None, "exact", "unsupported"),
            ("bilinear", "edge", 3, "bilinear", "border", "exact", "exact"),
            (None, None, 3, None, None, "exact", "exact"),
            (True, None, 3, None, None, "unsupported", "exact"),
            (6, None, 3, None, None, "unsupported", "exact"),
        ]
    )
    def test_mode_mapping_matches(self, mode, padding, ndim, mapped, mapped_pad, interp_match, pad_match):
        _, m, p, _, im, pm = resolves_modes(mode, padding, backend=None, return_match=True, spatial_ndim=ndim)
        self.assertEqual(
            (m, p, im, pm), (mapped, mapped_pad, ModeMappingMatch(interp_match), ModeMappingMatch(pad_match))
        )
        self.assertEqual(len(resolves_modes("nearest", "border")), 4)  # default return is unchanged

    def test_interpolate_nearest_warns(self):
        with self.assertWarnsRegex(UserWarning, "mode='nearest'.*inexactly"):
            kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "nearest", "new_dim": 3}})

    def test_inexact_padding_warns(self):
        with self.assertWarnsRegex(UserWarning, "padding_mode=.*wrap.*inexactly"):
            kw = kwargs_from_pending({TraceKeys.EXTRA_INFO: {"mode": "bilinear", "padding_mode": "wrap"}})
        self.assertEqual(kw[LazyAttr.PADDING_MODE], "reflection")

    @parameterized.expand(
        [
            ("interpolation", {"mode": "nearest"}, {"mode": "bilinear"}),
            ("padding", {"padding_mode": "zeros"}, {"padding_mode": "border"}),
            ("alignment", {"align_corners": False}, {"align_corners": True}),
        ]
    )
    def test_incompatible_modes_split(self, _, first, second):
        torch.manual_seed(12)
        image = MetaTensor(torch.rand(1, 16, 16, 16))
        transforms = [
            Spacingd("img", pixdim=0.8, **first),
            Spacingd("img", pixdim=1.2, **second),
            Spacingd("img", pixdim=0.9, **first),
        ]
        reference = Compose(
            [
                deepcopy(transforms[0]),
                ApplyPendingd("img"),
                deepcopy(transforms[1]),
                ApplyPendingd("img"),
                deepcopy(transforms[2]),
            ],
            lazy=True,
        )({"img": image.clone()})["img"]
        with patch("monai.transforms.lazy.functional.resample", wraps=resample) as sampler:
            result = Compose(transforms, lazy=True)({"img": image.clone()})["img"]
        self.assertEqual(sampler.call_count, 3)
        assert_allclose(result, reference)
        self.assertFalse(result.has_pending_operations)
        self.assertEqual(len(result.applied_operations), 3)

    def test_overrides_avoid_unnecessary_split(self):
        image = MetaTensor(torch.arange(4096, dtype=torch.float32).reshape(1, 16, 16, 16))
        transforms = [Spacingd("img", pixdim=0.8, mode="nearest"), Spacingd("img", pixdim=1.2, mode="bilinear")]
        with patch("monai.transforms.lazy.functional.resample", wraps=resample) as sampler:
            result = Compose(transforms, lazy=True, overrides={"img": {"mode": "nearest"}})({"img": image})["img"]
        self.assertEqual(sampler.call_count, 1)
        self.assertTrue(torch.equal(result, result.round()))

    @parameterized.expand(
        [
            ("resize", Resize((10, 10, 10), mode="area")),
            ("zoom", Zoom(0.7, mode="area")),
            ("rand_zoom", RandZoom(prob=1, min_zoom=0.7, max_zoom=0.7, mode="area")),
            ("resized", Resized("img", (10, 10, 10), mode="area")),
            ("zoomd", Zoomd("img", 0.7, mode="area")),
            ("rand_zoomd", RandZoomd("img", prob=1, min_zoom=0.7, max_zoom=0.7, mode="area")),
        ]
    )
    def test_unsupported_modes_execute_eagerly(self, _, transform):
        torch.manual_seed(42)
        image = MetaTensor(torch.rand(1, 16, 16, 16))
        data = {"img": image} if hasattr(transform, "keys") else image
        expected_pipeline = Compose([deepcopy(transform)], lazy=False)
        pipeline = Compose([deepcopy(transform)], lazy=True)
        expected_pipeline.set_random_state(0)
        pipeline.set_random_state(0)
        expected = expected_pipeline(deepcopy(data))
        with self.assertWarnsRegex(UserWarning, "executing this transform eagerly"):
            result = pipeline(deepcopy(data))
        if isinstance(result, dict):
            result, expected = result["img"], expected["img"]
        assert_allclose(result, expected)
        self.assertFalse(result.has_pending_operations)
        self.assertEqual(len(result.applied_operations), 1)

    def test_unsupported_mode_flushes_pending_and_resumes_lazy(self):
        torch.manual_seed(7)
        image = MetaTensor(torch.rand(1, 16, 16, 16))
        transforms = [
            Spacingd("img", pixdim=0.8),
            Resized("img", (10, 10, 10), mode="area"),
            Spacingd("img", pixdim=1.2),
        ]
        expected = Compose(deepcopy(transforms), lazy=False)({"img": image.clone()})["img"]
        with self.assertWarnsRegex(UserWarning, "executing this transform eagerly"):
            result = Compose(transforms, lazy=True)({"img": image.clone()})["img"]
        assert_allclose(result, expected)
        self.assertEqual(len(result.applied_operations), 3)
        self.assertFalse(result.has_pending_operations)

    @parameterized.expand([("array", Zoom(0.7, mode="area")), ("dictionary", Zoomd("img", 0.7, mode="area"))])
    def test_supported_override_avoids_eager_fallback(self, _, transform):
        image = MetaTensor(torch.arange(4096, dtype=torch.float32).reshape(1, 16, 16, 16))
        data = {"img": image} if hasattr(transform, "keys") else image
        overrides = {"img": {"mode": "nearest"}} if isinstance(data, dict) else {"mode": "nearest"}
        with patch("monai.transforms.lazy.functional.resample", wraps=resample) as sampler:
            result = Compose([transform], lazy=True, overrides=overrides)(data)
        if isinstance(result, dict):
            result = result["img"]
        self.assertEqual(sampler.call_count, 1)
        self.assertTrue(torch.equal(result, result.round()))

    def test_unsupported_padding_executes_eagerly(self):
        image = MetaTensor(torch.arange(256, dtype=torch.float32).reshape(1, 16, 16))
        transform = Zoom(0.7, mode="bilinear", padding_mode="mean")
        expected = transform(image.clone())
        with self.assertWarnsRegex(UserWarning, "executing this transform eagerly"):
            result = Compose([transform], lazy=True)(image.clone())
        assert_allclose(result, expected)

    def test_dictionary_fallback_and_missing_keys(self):
        image = MetaTensor(torch.arange(256, dtype=torch.float32).reshape(1, 16, 16))
        transform = Resized(("img", "other"), (10, 10), mode=("bilinear", "area"), allow_missing_keys=True)
        with patch("monai.transforms.lazy.functional.resample", wraps=resample) as sampler:
            result = Compose([transform], lazy=True)({"img": image.clone()})
        self.assertEqual(sampler.call_count, 1)
        self.assertEqual(set(result), {"img"})

        data = {"img": image.clone(), "other": image.clone()}
        expected = Compose([deepcopy(transform)], lazy=False)(deepcopy(data))
        with self.assertWarnsRegex(UserWarning, "executing this transform eagerly"):
            result = Compose([transform], lazy=True)(data)
        for key in data:
            assert_allclose(result[key], expected[key])

    def test_unsupported_pending_mode_raises(self):
        pending = Resize((10, 10, 10), mode="area", lazy=True)(MetaTensor(torch.ones(1, 16, 16, 16)))
        with self.assertRaisesRegex(NotImplementedError, "area"):
            apply_pending(pending)
        self.assertEqual(len(pending.pending_operations), 1)

    def test_unsupported_mode_with_transform_lazy_flag(self):
        image = MetaTensor(torch.arange(256, dtype=torch.float32).reshape(1, 16, 16))
        transform = Resize((10, 10), mode="area", lazy=True)
        expected = Resize((10, 10), mode="area")(image.clone())
        with self.assertWarnsRegex(UserWarning, "executing this transform eagerly"):
            result = Compose([transform], lazy=None)(image.clone())
        assert_allclose(result, expected)
        self.assertTrue(transform.lazy)


if __name__ == "__main__":
    unittest.main()
