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

import tempfile
import unittest
import warnings

import numpy as np
import torch
from parameterized import parameterized

from monai.data import MetaTensor, list_data_collate
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensity,
    RandSpatialCropSamplesd,
    RepeatChanneld,
    Resize,
    Resized,
    ScaleIntensityd,
)
from monai.utils import optional_import
from monai.visualize.utils import matshow3d
from tests.test_utils import TESTING_DATA_PATH, SkipIfNoModule

compare_images, _ = optional_import("matplotlib.testing.compare", name="compare_images")
matplotlib, _ = optional_import("matplotlib")
plt, has_pyplot = optional_import("matplotlib", name="pyplot")

TOL = 5e-2

KEYS = "image"

BASE_XFORMS = [
    LoadImaged(keys=KEYS),
    EnsureChannelFirstd(keys=KEYS, channel_dim="no_channel"),
    ScaleIntensityd(keys=KEYS),
]

INPUT_IMAGE = TESTING_DATA_PATH / "anatomical.nii"


@SkipIfNoModule("matplotlib")
class TestMatshow3d(unittest.TestCase):
    def test_3d(self):
        xforms = Compose(BASE_XFORMS)
        ims = xforms({KEYS: INPUT_IMAGE})

        fig = plt.figure()  # external figure
        fig, _ = matshow3d(ims[KEYS], fig=fig, figsize=(2, 2), frames_per_row=5, every_n=2, frame_dim=-1, show=False)

        with tempfile.TemporaryDirectory() as tempdir:
            tempimg = f"{tempdir}/matshow3d_test.png"
            fig.savefig(tempimg)
            comp = compare_images(TESTING_DATA_PATH / "matshow3d_test.png", tempimg, TOL)
            self.assertIsNone(comp, f"compare_images result: {comp}")  # None indicates test passed

        _, axes = plt.subplots()
        matshow3d(ims[KEYS], fig=axes, figsize=(2, 2), frames_per_row=5, every_n=2, frame_dim=-1, show=False)

    def test_samples(self):
        xforms = Compose(
            [*BASE_XFORMS, RandSpatialCropSamplesd(keys=KEYS, roi_size=(8, 8, 5), random_size=True, num_samples=10)]
        )
        xforms.set_random_state(0)
        ims = [im[KEYS] for im in xforms({KEYS: INPUT_IMAGE})]
        fig, mat = matshow3d(ims, title=f"testing {KEYS}", figsize=(2, 2), frames_per_row=5, every_n=2, show=False)
        self.assertEqual(mat.dtype, np.float32)

        with tempfile.TemporaryDirectory() as tempdir:
            tempimg = f"{tempdir}/matshow3d_patch_test.png"
            fig.savefig(tempimg)
            comp = compare_images(TESTING_DATA_PATH / "matshow3d_patch_test.png", tempimg, TOL, in_decorator=True)
            if comp:
                # FIXME: tolerances are too high after changes to Matplotlib around version 3.11
                np.testing.assert_allclose(
                    comp["rms"], 30.786983, atol=3, rtol=0.1, err_msg=f"compare_images result: {comp}"
                )

    def test_3d_rgb(self):
        xforms = Compose([*BASE_XFORMS, RepeatChanneld(keys=KEYS, repeats=3)])  # RepeatChanneld makes a RGB color image
        ims = xforms({KEYS: INPUT_IMAGE})

        fig = plt.figure()  # external figure
        fig, _ = matshow3d(
            volume=ims[KEYS],
            fig=fig,
            figsize=(2, 2),
            frames_per_row=5,
            every_n=2,
            frame_dim=-1,
            channel_dim=0,
            fill_value=0,
            show=False,
        )

        with tempfile.TemporaryDirectory() as tempdir:
            tempimg = f"{tempdir}/matshow3d_rgb_test.png"
            fig.savefig(tempimg)
            comp = compare_images(TESTING_DATA_PATH / "matshow3d_rgb_test.png", tempimg, TOL)
            self.assertIsNone(comp, f"compare_images result: {comp}")  # None indicates test passed

    @staticmethod
    def _make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1.0, 2.0, 5.0), meta=None, spatial_ndim=None):
        """Create a deterministic `MetaTensor` with a diagonal affine encoding `spacings`.

        Args:
            shape: tensor shape to allocate.
            spacings: spatial voxel spacings placed along the diagonal of the affine matrix.
            meta: optional metadata dictionary forwarded to `MetaTensor`.
            spatial_ndim: optional explicit spatial rank forwarded to `MetaTensor`.

        Returns:
            A `MetaTensor` with values linearly spaced in `[0, 1]` and the requested affine.
        """
        affine = torch.diag(torch.tensor([*spacings, 1.0], dtype=torch.float64))
        data = torch.linspace(0.0, 1.0, int(np.prod(shape)), dtype=torch.float32).reshape(shape)
        meta_copy = dict(meta) if meta is not None else None
        return MetaTensor(data, affine=affine, meta=meta_copy, spatial_ndim=spatial_ndim)

    @parameterized.expand(
        [(-3, 2.0 / 5.0), (-2, 1.0 / 5.0), (-1, 1.0 / 2.0), (1, 2.0 / 5.0), (2, 1.0 / 5.0), (3, 1.0 / 2.0)]
    )
    def test_metatensor_aspect_3d(self, frame_dim, expected_aspect):
        """Verify `aspect='pixdim'` on 3D `MetaTensor` inputs across negative and positive `frame_dim`.

        Args:
            frame_dim: slicing axis passed to `matshow3d`.
            expected_aspect: expected `y_spacing / x_spacing` ratio on the rendered axes.
        """
        mt = self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1.0, 2.0, 5.0))
        fig, _ = matshow3d(mt, frame_dim=frame_dim, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig)

        # Also verify when passing an existing Axes directly
        fig2, axes = plt.subplots()
        try:
            matshow3d(mt, fig=axes, frame_dim=frame_dim, aspect="pixdim", show=False)
            self.assertAlmostEqual(axes.get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig2)

    def test_metatensor_aspect_rotated_affine(self):
        """Verify `aspect='pixdim'` uses column norms for rotated/oblique affine matrices."""
        theta = np.deg2rad(30.0)
        rot = torch.tensor(
            [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        scale = torch.diag(torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64))
        affine = torch.eye(4, dtype=torch.float64)
        affine[:3, :3] = rot @ scale
        mt = MetaTensor(torch.arange(4 * 6 * 8, dtype=torch.float32).reshape(1, 4, 6, 8), affine=affine)
        fig, _ = matshow3d(mt, frame_dim=-2, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 1.0 / 5.0, places=6)
        finally:
            plt.close(fig)

    @parameterized.expand(
        [
            # 4D RGB with channel_dim=0
            ((3, 4, 6, 8), 0, -1, None, False, 1.0 / 2.0),
            ((3, 4, 6, 8), 0, -2, None, False, 1.0 / 5.0),
            ((3, 4, 6, 8), 0, -3, None, False, 2.0 / 5.0),
            # 5D batched RGB with channel_dim=1
            ((3, 4, 6, 8), 1, -1, None, True, 1.0 / 2.0),
            ((3, 4, 6, 8), 1, -2, None, True, 1.0 / 5.0),
            # 5D batched single-channel with channel_dim=None (collated)
            ((1, 4, 6, 8), None, -1, None, True, 1.0 / 2.0),
            # 5D unflagged BCHWD MetaTensor (trailing spatial axes)
            ((2, 1, 4, 6, 8), None, -1, None, False, 1.0 / 2.0),
            # 4D channel-first after EnsureChannelFirst on 4D NIfTI (original_channel_dim=-1)
            (
                (3, 4, 6, 8),
                None,
                -1,
                {"original_channel_dim": -1, "spatial_shape": np.array([4, 6, 8])},
                False,
                1.0 / 2.0,
            ),
            # 4D cubic channel-first with original_channel_dim="no_channel"
            (
                (5, 5, 5, 5),
                None,
                -1,
                {"original_channel_dim": "no_channel", "spatial_shape": np.array([5, 5, 5])},
                False,
                1.0 / 2.0,
            ),
            # 4D channel-first with malformed non-finite spatial_shape metadata (must not crash)
            (
                (1, 4, 6, 8),
                None,
                -1,
                {"original_channel_dim": 0, "spatial_shape": (4, float("inf"), 8)},
                False,
                1.0 / 2.0,
            ),
            # 4D collated channel-less batch (B, H, W, D)
            ((4, 6, 8), None, -1, {"original_channel_dim": "no_channel"}, True, 1.0 / 2.0),
            # 3D channel-less MetaTensor (H, W, D)
            ((4, 6, 8), None, -1, {"original_channel_dim": "no_channel"}, False, 1.0 / 2.0),
            ((4, 6, 8), None, -3, {"original_channel_dim": "no_channel"}, False, 2.0 / 5.0),
        ]
    )
    def test_metatensor_aspect_channel_and_batch(self, shape, channel_dim, frame_dim, meta, batched, expected_aspect):
        """Verify `aspect='pixdim'` for multi-channel, batched, and channel-less 3D `MetaTensor` inputs.

        Args:
            shape: per-item tensor shape.
            channel_dim: `channel_dim` argument passed to `matshow3d`.
            frame_dim: `frame_dim` argument passed to `matshow3d`.
            meta: optional metadata dictionary for the `MetaTensor`.
            batched: if True, collate two items into a batched `MetaTensor`.
            expected_aspect: expected `y_spacing / x_spacing` ratio on the rendered axes.
        """
        if batched:
            mt = list_data_collate(
                [
                    self._make_anisotropic_mt(shape=shape, spacings=(1.0, 2.0, 5.0), meta=meta),
                    self._make_anisotropic_mt(shape=shape, spacings=(1.0, 2.0, 5.0), meta=meta),
                ]
            )
        else:
            mt = self._make_anisotropic_mt(shape=shape, spacings=(1.0, 2.0, 5.0), meta=meta)
        fig, _ = matshow3d(mt, channel_dim=channel_dim, frame_dim=frame_dim, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig)

    @parameterized.expand([((1, 6, 8), None, 2.0 / 5.0), ((6, 8), {"original_channel_dim": "no_channel"}, 2.0 / 5.0)])
    def test_metatensor_aspect_2d(self, shape, meta, expected_aspect):
        """Verify `aspect='pixdim'` on 2D `MetaTensor` inputs with and without a channel dimension.

        Args:
            shape: 2D or channel-first 2D tensor shape.
            meta: optional metadata dictionary for the `MetaTensor`.
            expected_aspect: expected `y_spacing / x_spacing` ratio on the rendered axes.
        """
        mt = self._make_anisotropic_mt(shape=shape, spacings=(2.0, 5.0), meta=meta)
        fig, _ = matshow3d(mt, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig)

    def test_metatensor_aspect_2d_oblique_4x4_affine(self):
        """Verify 2D oblique `MetaTensor` with a 4x4 affine preserves all 3 world-coordinate rows."""
        theta = np.deg2rad(60.0)
        rot_x = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)], [0.0, np.sin(theta), np.cos(theta)]],
            dtype=torch.float64,
        )
        scale = torch.diag(torch.tensor([2.0, 5.0, 1.0], dtype=torch.float64))
        affine = torch.eye(4, dtype=torch.float64)
        affine[:3, :3] = rot_x @ scale
        mt = MetaTensor(torch.linspace(0.0, 1.0, 6 * 8, dtype=torch.float32).reshape(1, 6, 8), affine=affine)
        fig, _ = matshow3d(mt, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 2.0 / 5.0, places=6)
        finally:
            plt.close(fig)

    def test_metatensor_aspect_small_unit_matching(self):
        """Verify matching sub-micron spacings (e.g. meters) still compute the physical aspect ratio."""
        ims = [
            self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1e-7, 2e-7, 5e-7)),
            self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1e-7, 2e-7, 5e-7)),
        ]
        fig, _ = matshow3d(ims, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 0.5, places=6)
        finally:
            plt.close(fig)

    def test_metatensor_aspect_after_transforms(self):
        """Verify `aspect='pixdim'` uses the real updated affine after `Resize` and `NormalizeIntensity`."""
        # Original (2, 4, 6) with spacings (1.0, 2.0, 5.0) resized to (4, 4, 12):
        # physical spacings become (1.0 * 2/4, 2.0 * 4/4, 5.0 * 6/12) = (0.5, 2.0, 2.5).
        mt_src = self._make_anisotropic_mt(
            shape=(1, 2, 4, 6),
            spacings=(1.0, 2.0, 5.0),
            meta={"original_channel_dim": float("nan"), "spatial_shape": np.array([2, 4, 6])},
            spatial_ndim=3,
        )
        mt_out = NormalizeIntensity()(Resize(spatial_size=(4, 4, 12))(mt_src))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = matshow3d(mt_out, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertFalse(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 0.5 / 2.0, places=6)
        finally:
            plt.close(fig)

    def test_metatensor_aspect_stale_spatial_shape_ignored(self):
        """Verify stale `spatial_shape` metadata matching a leading slice does not affect `aspect='pixdim'`."""
        mt = self._make_anisotropic_mt(
            shape=(1, 4, 6, 8),
            spacings=(1.0, 2.0, 5.0),
            meta={"original_channel_dim": float("nan"), "spatial_shape": np.array([1, 4, 6])},
            spatial_ndim=3,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = matshow3d(mt, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertFalse(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 0.5, places=6)
        finally:
            plt.close(fig)

    def test_aspect_rc_context_explicit_none_vs_default(self):
        """Verify omitted `aspect` and failed `pixdim` use `'equal'`, while explicit `None` defers to `rcParams`."""
        mt = self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1.0, 2.0, 5.0))
        arr = np.zeros((1, 4, 6, 8), dtype=np.float32)
        with matplotlib.rc_context({"image.aspect": "auto"}):
            fig_default, _ = matshow3d(mt, frame_dim=-1, show=False)
            fig_none, _ = matshow3d(mt, frame_dim=-1, aspect=None, show=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fig_fallback, _ = matshow3d(arr, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig_default.axes[0].get_aspect(), 1.0, places=6)
            self.assertEqual(fig_none.axes[0].get_aspect(), "auto")
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig_fallback.axes[0].get_aspect(), 1.0, places=6)
        finally:
            plt.close(fig_default)
            plt.close(fig_none)
            plt.close(fig_fallback)

    def test_metatensor_aspect_list(self):
        """Verify `aspect='pixdim'` on a list of `MetaTensor` volumes sharing the same spacing."""
        ims = [
            self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1.0, 2.0, 5.0)),
            self._make_anisotropic_mt(shape=(1, 5, 6, 8), spacings=(1.0, 2.0, 5.0)),
        ]
        fig, _ = matshow3d(ims, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 1.0 / 2.0, places=6)
        finally:
            plt.close(fig)

    @parameterized.expand([(None, 1.0), ("equal", 1.0), ("auto", "auto"), (2.5, 2.5)])
    def test_aspect_explicit_and_default(self, aspect, expected_aspect):
        """Verify default (`None`) and explicit Matplotlib `aspect` values pass through unchanged.

        Args:
            aspect: `aspect` argument passed to `matshow3d`.
            expected_aspect: expected value returned by `Axes.get_aspect()`.
        """
        mt = self._make_anisotropic_mt(shape=(1, 4, 6, 8), spacings=(1.0, 2.0, 5.0))
        fig, _ = matshow3d(mt, frame_dim=-1, aspect=aspect, show=False)
        try:
            if isinstance(expected_aspect, str):
                self.assertEqual(fig.axes[0].get_aspect(), expected_aspect)
            else:
                self.assertAlmostEqual(fig.axes[0].get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig)

    @parameterized.expand(
        [
            ("numpy", lambda: np.arange(4 * 6 * 8, dtype=np.float32).reshape(1, 4, 6, 8), -1),
            ("tensor", lambda: torch.arange(4 * 6 * 8, dtype=torch.float32).reshape(1, 4, 6, 8), -1),
            (
                "batched_mismatch",
                lambda: list_data_collate(
                    [
                        TestMatshow3d._make_anisotropic_mt(spacings=(1.0, 2.0, 5.0)),
                        TestMatshow3d._make_anisotropic_mt(spacings=(1.0, 3.0, 5.0)),
                    ]
                ),
                -1,
            ),
            (
                "list_mismatch",
                lambda: [
                    TestMatshow3d._make_anisotropic_mt(spacings=(1.0, 2.0, 5.0)),
                    TestMatshow3d._make_anisotropic_mt(spacings=(1.0, 3.0, 5.0)),
                ],
                -1,
            ),
            (
                "mixed_list",
                lambda: [
                    TestMatshow3d._make_anisotropic_mt(spacings=(1.0, 2.0, 5.0)),
                    np.zeros((1, 4, 6, 8), dtype=np.float32),
                ],
                -1,
            ),
            (
                "non_spatial_display_axis",
                lambda: TestMatshow3d._make_anisotropic_mt(shape=(1, 6, 8), spacings=(2.0, 5.0)),
                -1,
            ),
            (
                "non_finite_affine",
                lambda: MetaTensor(
                    torch.zeros(1, 4, 6, 8), affine=torch.diag(torch.tensor([float("nan"), 2.0, 5.0, 1.0]))
                ),
                -1,
            ),
            (
                "inf_affine",
                lambda: MetaTensor(
                    torch.zeros(1, 4, 6, 8), affine=torch.diag(torch.tensor([1.0, float("inf"), 5.0, 1.0]))
                ),
                -1,
            ),
            (
                "zero_affine",
                lambda: MetaTensor(torch.zeros(1, 4, 6, 8), affine=torch.diag(torch.tensor([0.0, 2.0, 5.0, 1.0]))),
                -1,
            ),
            (
                "ratio_overflow",
                lambda: MetaTensor(
                    torch.zeros(1, 4, 6, 8),
                    affine=torch.diag(torch.tensor([1e154, 1e-160, 1.0, 1.0], dtype=torch.float64)),
                ),
                -1,
            ),
            (
                "extreme_norm_spacing",
                lambda: MetaTensor(
                    torch.zeros(1, 4, 6, 8),
                    affine=torch.diag(torch.tensor([1e-200, 1e200, 1.0, 1.0], dtype=torch.float64)),
                ),
                -1,
            ),
            (
                "small_spacing_mismatch",
                lambda: [
                    TestMatshow3d._make_anisotropic_mt(spacings=(1e-7, 2e-7, 5e-7)),
                    TestMatshow3d._make_anisotropic_mt(spacings=(1e-7, 9e-7, 5e-7)),
                ],
                -1,
            ),
            ("none_affine", lambda: TestMatshow3d._make_mt_with_raw_meta_affine(None), -1),
            ("non_numeric_affine", lambda: TestMatshow3d._make_mt_with_raw_meta_affine("invalid"), -1),
            (
                "complex_affine",
                lambda: TestMatshow3d._make_mt_with_raw_meta_affine(np.diag([1.0 + 1.0j, 2.0, 5.0, 1.0])),
                -1,
            ),
            (
                "non_square_affine",
                lambda: TestMatshow3d._make_mt_with_raw_meta_affine(np.ones((3, 4), dtype=np.float64)),
                -1,
            ),
            (
                "low_rank_affine",
                lambda: TestMatshow3d._make_mt_with_raw_meta_affine(np.diag([1.0, 2.0, 1.0]), spatial_ndim=3),
                -1,
            ),
        ]
    )
    def test_metatensor_aspect_fallbacks(self, _name, vol_factory, frame_dim):
        """Verify invalid or incompatible inputs emit a `UserWarning` and fall back to equal aspect.

        Args:
            _name: descriptive case label for parameterized test output.
            vol_factory: zero-argument callable creating the input volume.
            frame_dim: `frame_dim` argument passed to `matshow3d`.
        """
        vol = vol_factory()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = matshow3d(vol, frame_dim=frame_dim, aspect="pixdim", show=False)
        try:
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 1.0, places=6)
        finally:
            plt.close(fig)

    @staticmethod
    def _make_mt_with_raw_meta_affine(raw_affine, shape=(1, 4, 6, 8), spatial_ndim=None):
        """Create a `MetaTensor` and overwrite `meta['affine']` directly to test malformed metadata.

        Args:
            raw_affine: raw value assigned directly to `mt.meta['affine']`.
            shape: tensor shape to allocate.
            spatial_ndim: optional explicit spatial rank to assign on the `MetaTensor`.

        Returns:
            A `MetaTensor` whose `meta['affine']` has been set to `raw_affine`.
        """
        mt = TestMatshow3d._make_anisotropic_mt(shape=shape, spacings=(1.0, 2.0, 5.0))
        mt.meta["affine"] = raw_affine
        if spatial_ndim is not None:
            mt.spatial_ndim = spatial_ndim
        return mt

    def test_metatensor_aspect_channel_dim_overlap_fallback(self):
        """Verify `channel_dim` overlapping a trailing spatial axis warns and falls back to equal aspect."""
        mt = MetaTensor(
            torch.linspace(0.0, 1.0, 3 * 4 * 6 * 8, dtype=torch.float32).reshape(3, 4, 6, 8),
            affine=torch.diag(torch.tensor([1.0, 2.0, 5.0, 3.0, 1.0], dtype=torch.float64)),
            meta={"original_channel_dim": "no_channel"},
            spatial_ndim=4,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = matshow3d(mt, channel_dim=0, frame_dim=-1, aspect="pixdim", show=False)
        try:
            self.assertTrue(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig.axes[0].get_aspect(), 1.0, places=6)
        finally:
            plt.close(fig)

    def test_metatensor_aspect_nifti_file(self):
        """Verify `aspect='pixdim'` on a loaded NIfTI `MetaTensor` preserves pixel values in `im`."""
        xforms = Compose(BASE_XFORMS)
        img = xforms({KEYS: INPUT_IMAGE})[KEYS]
        expected_aspect = float(img.pixdim[0] / img.pixdim[1])
        fig_default, im_default = matshow3d(img, frame_dim=-1, every_n=2, show=False)
        fig_pixdim, im_pixdim = matshow3d(img, frame_dim=-1, every_n=2, aspect="pixdim", show=False)
        try:
            self.assertAlmostEqual(fig_default.axes[0].get_aspect(), 1.0, places=6)
            self.assertAlmostEqual(fig_pixdim.axes[0].get_aspect(), expected_aspect, places=6)
            np.testing.assert_allclose(im_default, im_pixdim, equal_nan=True)
        finally:
            plt.close(fig_default)
            plt.close(fig_pixdim)

    def test_metatensor_aspect_resized_nifti_file(self):
        """Verify `aspect='pixdim'` works after `Resized` updates the affine while `spatial_shape` remains original."""
        xforms = Compose([*BASE_XFORMS, Resized(keys=KEYS, spatial_size=(16, 32, 25))])
        img = xforms({KEYS: INPUT_IMAGE})[KEYS]
        expected_aspect = float(img.pixdim[0] / img.pixdim[1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, _ = matshow3d(img, frame_dim=-1, every_n=2, aspect="pixdim", show=False)
        try:
            self.assertFalse(any(issubclass(w.category, UserWarning) for w in caught))
            self.assertAlmostEqual(fig.axes[0].get_aspect(), expected_aspect, places=6)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
