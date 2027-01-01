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

import numpy as np
import torch
from parameterized import parameterized

from monai.config import USE_COMPILED
from monai.data import MetaTensor
from monai.transforms import RandAffine, RandAffineGrid, Resample
from monai.utils.type_conversion import convert_data_type
from tests.lazy_transforms_utils import test_resampler_lazy
from tests.test_utils import TEST_NDARRAYS_ALL, assert_allclose, is_tf32_env

_rtol = 1e-3 if is_tf32_env() else 1e-4

TESTS = []
for p in TEST_NDARRAYS_ALL:
    for device in [None, "cpu", "cuda"] if torch.cuda.is_available() else [None, "cpu"]:
        TESTS.append(
            [dict(device=device), {"img": p(torch.arange(27).reshape((3, 3, 3)))}, p(np.arange(27).reshape((3, 3, 3)))]
        )
        TESTS.append(
            [
                dict(device=device, spatial_size=-1),
                {"img": p(torch.arange(27).reshape((3, 3, 3)))},
                p(np.arange(27).reshape((3, 3, 3))),
            ]
        )
        TESTS.append(
            [
                dict(device=device),
                {"img": p(torch.arange(27).reshape((3, 3, 3))), "spatial_size": (2, 2)},
                p(np.array([[[2.0, 3.0], [5.0, 6.0]], [[11.0, 12.0], [14.0, 15.0]], [[20.0, 21.0], [23.0, 24.0]]])),
            ]
        )
        TESTS.append(
            [
                dict(device=device),
                {"img": p(torch.ones((1, 3, 3, 3))), "spatial_size": (2, 2, 2)},
                p(torch.ones((1, 2, 2, 2))),
            ]
        )
        TESTS.append(
            [
                dict(device=device, spatial_size=(2, 2, 2), cache_grid=True),
                {"img": p(torch.ones((1, 3, 3, 3)))},
                p(torch.ones((1, 2, 2, 2))),
            ]
        )
        TESTS.append(
            [
                dict(
                    prob=0.9,
                    rotate_range=(np.pi / 2,),
                    shear_range=[1, 2],
                    translate_range=[2, 1],
                    padding_mode="zeros",
                    spatial_size=(2, 2, 2),
                    device=device,
                ),
                {"img": p(torch.ones((1, 3, 3, 3))), "mode": "bilinear"},
                p(torch.tensor([[[[0.3658, 1.0000], [1.0000, 1.0000]], [[1.0000, 1.0000], [1.0000, 0.9333]]]])),
            ]
        )
        TESTS.append(
            [
                dict(
                    prob=0.9,
                    rotate_range=(np.pi / 2,),
                    shear_range=[1, 2],
                    translate_range=[2, 1],
                    padding_mode="zeros",
                    spatial_size=(2, 2, 2),
                    cache_grid=True,
                    device=device,
                ),
                {"img": p(torch.ones((1, 3, 3, 3))), "mode": "bilinear"},
                p(torch.tensor([[[[0.3658, 1.0000], [1.0000, 1.0000]], [[1.0000, 1.0000], [1.0000, 0.9333]]]])),
            ]
        )
        TESTS.append(
            [
                dict(
                    prob=0.9,
                    rotate_range=(np.pi / 2,),
                    shear_range=[1, 2],
                    translate_range=[2, 1],
                    scale_range=[0.1, 0.2],
                    device=device,
                ),
                {"img": p(torch.arange(64).reshape((1, 8, 8))), "spatial_size": (3, 3)},
                p(
                    torch.tensor(
                        [[[18.7575, 15.5552, 12.3528], [27.4202, 24.2178, 21.0154], [36.0828, 32.8805, 29.6781]]]
                    )
                ),
            ]
        )
        TESTS.append(
            [
                dict(
                    prob=0.9,
                    rotate_range=(np.pi / 2,),
                    shear_range=[1, 2],
                    translate_range=[2, 1],
                    scale_range=[0.1, 0.2],
                    spatial_size=(3, 3),
                    cache_grid=True,
                    device=device,
                ),
                {"img": p(torch.arange(64).reshape((1, 8, 8)))},
                p(
                    torch.tensor(
                        [[[18.7575, 15.5552, 12.3528], [27.4202, 24.2178, 21.0154], [36.0828, 32.8805, 29.6781]]]
                    )
                ),
            ]
        )

TEST_CASES_SKIPPED_CONSISTENCY = []
for p in TEST_NDARRAYS_ALL:
    for in_dtype in (np.int32, np.float32):
        TEST_CASES_SKIPPED_CONSISTENCY.append((p(np.arange(9 * 10).reshape(1, 9, 10)), in_dtype))

TEST_RANDOMIZE = []
for cache_grid in (False, True):
    for initial_randomize in (False, True):
        TEST_RANDOMIZE.append((initial_randomize, cache_grid))


class TestRandAffine(unittest.TestCase):
    @parameterized.expand(TESTS)
    def test_rand_affine(self, input_param, input_data, expected_val):
        g = RandAffine(**input_param)
        g.set_random_state(123)
        result = g(**input_data)
        g.rand_affine_grid.affine = torch.eye(4, dtype=torch.float64)  # reset affine
        test_resampler_lazy(g, result, input_param, input_data, seed=123, rtol=_rtol)
        if input_param.get("cache_grid", False):
            # the identity grid cache is allocated lazily, only when the grid path runs
            if USE_COMPILED:
                self.assertIsNotNone(g._cached_grid)
            else:
                self.assertIsNone(g._cached_grid)
        assert_allclose(result, expected_val, rtol=_rtol, atol=1e-4, type_test="tensor")

    @parameterized.expand([(None,), ((1, 1, -1),)])
    def test_ill_cache(self, spatial_size):
        with self.assertWarns(UserWarning):
            RandAffine(cache_grid=True, spatial_size=spatial_size)

    @parameterized.expand(TEST_CASES_SKIPPED_CONSISTENCY)
    def test_skipped_transform_consistency(self, im, in_dtype):
        t1 = RandAffine(prob=0)
        t2 = RandAffine(prob=1, spatial_size=(10, 11))

        im, *_ = convert_data_type(im, dtype=in_dtype)

        out1 = t1(im)
        out2 = t2(im)

        # check same type
        self.assertEqual(type(out1), type(out2))
        # check matching dtype
        self.assertEqual(out1.dtype, out2.dtype)

    @parameterized.expand(TEST_RANDOMIZE)
    def test_no_randomize(self, initial_randomize, cache_grid):
        rand_affine = RandAffine(
            prob=1,
            rotate_range=(np.pi / 6, 0, 0),
            translate_range=((-2, 2), (-2, 2), (-2, 2)),
            scale_range=((-0.1, 0.1), (-0.1, 0.1), (-0.1, 0.1)),
            spatial_size=(16, 16, 16),
            cache_grid=cache_grid,
            padding_mode="zeros",
        )
        if initial_randomize:
            rand_affine.randomize(None)

        arr = torch.randn((1, 16, 16, 16)) * 100

        arr1 = rand_affine(arr, randomize=False)
        m1 = rand_affine.rand_affine_grid.get_transformation_matrix()

        arr2 = rand_affine(arr, randomize=False)
        m2 = rand_affine.rand_affine_grid.get_transformation_matrix()

        assert_allclose(m1, m2)
        assert_allclose(arr1, arr2)

    def _call_with_resample_spy(self, fn):
        calls = []
        orig = Resample._resample_affine

        def spy(inner_self, *args, **kwargs):
            calls.append((args, kwargs))
            return orig(inner_self, *args, **kwargs)

        with patch.object(Resample, "_resample_affine", new=spy):
            out = fn()
        return out, calls

    def test_fast_path_parity(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            cases = [
                ((2, 9, 10), None, 1.0, "bilinear", "reflection"),
                ((2, 9, 10), (7, 8), 1.0, "bilinear", "zeros"),
                ((2, 9, 10), (7, 8), 0.0, "bilinear", "reflection"),
                ((2, 9, 10), None, 1.0, "bicubic", "reflection"),
                ((2, 5, 6, 7), None, 1.0, "bilinear", "reflection"),
                ((2, 5, 6, 7), (4, 5, 6), 1.0, "bilinear", "zeros"),
            ]
            for shape, spatial_size, prob, mode, padding_mode in cases:
                img = torch.randn(shape)
                nd = len(shape) - 1
                kwargs = {
                    "prob": prob,
                    "rotate_range": (0.2, 0.2, 0.2)[:nd],
                    "translate_range": (2, 2, 2)[:nd],
                    "scale_range": (0.1, 0.1, 0.1)[:nd],
                    "spatial_size": spatial_size,
                    "mode": mode,
                    "padding_mode": padding_mode,
                }
                fast = RandAffine(**kwargs).set_random_state(123)
                out_fast, calls = self._call_with_resample_spy(lambda: fast(img))
                self.assertTrue(calls)
                with patch.object(Resample, "_supports_affine_grid", return_value=False):
                    grid = RandAffine(**kwargs).set_random_state(123)
                    out_grid = grid(img)
                assert_allclose(out_fast, out_grid, rtol=1e-4, atol=1e-4)
                assert_allclose(fast.rand_affine_grid.affine, grid.rand_affine_grid.affine)

    def test_compiled_mode_uses_grid_path(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", True):
            with patch("monai.transforms.spatial.array._compiled_unsupported", return_value=True):
                torch.manual_seed(0)
                img = torch.randn(2, 9, 10)
                tr = RandAffine(
                    prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8), cache_grid=True
                ).set_random_state(0)
                self.assertIsNone(tr._cached_grid)
                with patch.object(
                    Resample, "_resample_affine", side_effect=AssertionError("compiled mode should use grid path")
                ):
                    out = tr(img)
                self.assertEqual(out.shape, (2, 7, 8))
                self.assertIsNotNone(tr._cached_grid)
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            ref = RandAffine(prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8)).set_random_state(0)(img)
        assert_allclose(out, ref, rtol=1e-4, atol=1e-4, type_test=False)

    def test_nearest_uses_grid_path_with_ties(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            img = torch.arange(96, dtype=torch.float32).view(1, 1, 96).expand(1, 96, 96).clone()
            tr = RandAffine(prob=0.0, spatial_size=(95, 95), mode="nearest", padding_mode="zeros").set_random_state(0)
            out, calls = self._call_with_resample_spy(lambda: tr(img))
            self.assertEqual(calls, [])
            self.assertEqual(out[0, :5, 0].int().tolist(), [1, 1, 1, 1, 1])

            img3d = torch.arange(48, dtype=torch.float32).view(1, 1, 48).expand(1, 48, 48, 48).clone()
            tr3d = RandAffine(
                prob=0.0, spatial_size=(33, 33, 33), mode="nearest", padding_mode="zeros"
            ).set_random_state(0)
            out3d = tr3d(img3d)
            self.assertEqual(out3d[0, 0, 0, :10].int().tolist(), [8, 8, 10, 10, 12, 13, 14, 14, 16, 16])

    def test_fast_path_inverse_parity(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "mode": "bilinear",
            }
            img = MetaTensor(torch.randn(1, 9, 10))
            fast = RandAffine(**kwargs).set_random_state(123)
            out_fast, calls = self._call_with_resample_spy(lambda: fast(img.clone()))
            self.assertTrue(calls)
            inv_fast = fast.inverse(out_fast)
            with patch.object(Resample, "_supports_affine_grid", return_value=False):
                grid = RandAffine(**kwargs).set_random_state(123)
                out_grid = grid(img.clone())
                inv_grid = grid.inverse(out_grid)
            assert_allclose(out_fast, out_grid, rtol=1e-4, atol=1e-4, type_test=False)
            assert_allclose(inv_fast, inv_grid, rtol=1e-4, atol=1e-4, type_test=False)

    def test_probability_miss_metadata_is_identity(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            img = MetaTensor(torch.randn(1, 9, 10))
            for mode in ("bilinear", "nearest"):
                tr = RandAffine(
                    prob=1.0,
                    rotate_range=(0.2, 0.2),
                    translate_range=(2, 2),
                    scale_range=(0.1, 0.1),
                    mode=mode,
                    padding_mode="reflection",
                ).set_random_state(123)
                out_hit = tr(img.clone())
                self.assertEqual(out_hit.shape, (1, 9, 10))
                tr.prob = 0.0
                out_miss = tr(img.clone(), spatial_size=(7, 8))
                aff = out_miss.applied_operations[-1]["extra_info"]["affine"]
                assert_allclose(aff, torch.eye(3), rtol=1e-6, atol=1e-6, type_test=False)

    def test_float64_resampler_opt_in(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            img = torch.randn(2, 9, 10)
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            fast = RandAffine(**kwargs).set_random_state(123)
            fast.resampler.dtype = np.float64
            out_fast, calls = self._call_with_resample_spy(lambda: fast(img))
            self.assertTrue(calls)
            with patch.object(Resample, "_supports_affine_grid", return_value=False):
                grid = RandAffine(**kwargs).set_random_state(123)
                grid.resampler.dtype = np.float64
                out_grid = grid(img)
            assert_allclose(out_fast, out_grid, rtol=1e-4, atol=1e-4, type_test=False)

    def test_resampler_align_corners_uses_grid_path(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            img = torch.arange(42, dtype=torch.float32).reshape(1, 6, 7)
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (1, 1),
                "spatial_size": (5, 6),
                "padding_mode": "reflection",
            }
            tr = RandAffine(**kwargs).set_random_state(123)
            tr.resampler.align_corners = True
            out, calls = self._call_with_resample_spy(lambda: tr(img))
            self.assertEqual(calls, [])
            expected = torch.tensor(
                [
                    [
                        [13.658095, 14.000502, 14.342907, 14.685312, 15.027718, 15.370123],
                        [19.544115, 19.886520, 20.228926, 20.571331, 20.913736, 21.256142],
                        [25.430136, 25.772541, 26.114946, 26.457352, 26.799757, 27.142162],
                        [31.316156, 31.658560, 32.000965, 32.343372, 32.685776, 33.028183],
                        [35.604992, 36.970272, 37.886986, 38.229389, 38.571796, 38.914200],
                    ]
                ]
            )
            assert_allclose(out, expected, rtol=1e-4, atol=1e-4, type_test=False)

    def test_zero_channels(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            img = torch.randn(0, 8, 9)
            tr = RandAffine(prob=1.0, translate_range=(1, 1)).set_random_state(0)
            out = tr(img)
            self.assertEqual(out.shape, (0, 8, 9))
            self.assertEqual(out.dtype, torch.float32)

    def test_custom_resampler_without_fast_path_methods(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):

            class CustomResampler:
                def __init__(self):
                    self.inner = Resample()
                    self.device = None
                    self.align_corners = False
                    self.dtype = np.float32

                def __call__(self, img, grid, mode, padding_mode):
                    return self.inner(img, grid, mode, padding_mode)

            torch.manual_seed(0)
            img = MetaTensor(torch.randn(2, 9, 10))
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            ref_tr = RandAffine(**kwargs).set_random_state(123)
            ref = ref_tr(img.clone())
            ref_inv = ref_tr.inverse(ref.clone())
            tr = RandAffine(**kwargs).set_random_state(123)
            tr.resampler = CustomResampler()
            with patch.object(
                Resample, "_resample_affine", side_effect=AssertionError("custom resampler should use grid path")
            ):
                out = tr(img.clone())
                inv = tr.inverse(out.clone())
            assert_allclose(out, ref, rtol=1e-4, atol=1e-4, type_test=False)
            assert_allclose(inv, ref_inv, rtol=1e-3, atol=1e-3, type_test=False)

    def test_resample_subclass_override_uses_grid_path(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):

            class OverridingResample(Resample):
                def __call__(self, img, grid, mode=None, padding_mode=None):
                    return torch.full((img.shape[0], *grid.shape[1:]), 7.0)

            torch.manual_seed(0)
            img = MetaTensor(torch.randn(2, 9, 10))
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            tr = RandAffine(**kwargs).set_random_state(123)
            tr.resampler = OverridingResample()
            tr.resampler.dtype = np.float32
            with patch.object(
                Resample, "_resample_affine", side_effect=AssertionError("overriding subclass should use grid path")
            ):
                out = tr(img.clone())
                inv = tr.inverse(out.clone())
            self.assertEqual(tuple(out.shape), (2, 7, 8))
            self.assertTrue(torch.all(out == 7.0))
            self.assertEqual(tuple(inv.shape), (2, 9, 10))
            self.assertTrue(torch.all(inv == 7.0))

    def test_rand_affine_grid_subclass_override_is_called(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):

            class OverridingRandAffineGrid(RandAffineGrid):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.calls = 0

                def __call__(self, *args, **kwargs):
                    self.calls += 1
                    return super().__call__(*args, **kwargs)

            torch.manual_seed(0)
            img = torch.randn(2, 9, 10)
            kwargs = {
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            ref = RandAffine(**kwargs).set_random_state(123)(img)
            tr = RandAffine(**kwargs)
            grid = OverridingRandAffineGrid(rotate_range=(0.2, 0.2), translate_range=(2, 2))
            tr.rand_affine_grid = grid
            tr.set_random_state(123)
            with patch.object(
                RandAffineGrid,
                "_compute_affine",
                side_effect=AssertionError("overriding RandAffineGrid should use grid path"),
            ):
                out = tr(img)
            self.assertEqual(grid.calls, 1)
            assert_allclose(out, ref, rtol=1e-4, atol=1e-4, type_test=False)

    def test_skipped_transform_avoids_grid(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            tr = RandAffine(prob=0.0, spatial_size=(8, 9))
            img = torch.randn(2, 8, 9)
            with patch.object(RandAffine, "get_identity_grid", side_effect=AssertionError("grid should not be built")):
                out = tr(img)
            assert_allclose(out, img, rtol=1e-6, atol=1e-6, type_test=False)

    def test_cache_grid_dynamic_sizes(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            with self.assertWarns(UserWarning):
                tr = RandAffine(prob=1.0, mode="nearest", cache_grid=True).set_random_state(0)
            out1 = tr(torch.randn(1, 8, 8))
            out2 = tr(torch.randn(1, 10, 10))
            self.assertEqual(out1.shape, (1, 8, 8))
            self.assertEqual(out2.shape, (1, 10, 10))
            self.assertIsNone(tr._cached_grid)

    def test_cache_grid_per_call_override(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            tr = RandAffine(prob=1.0, mode="nearest", spatial_size=(8, 9), cache_grid=True).set_random_state(0)
            img = torch.randn(1, 10, 10)
            out_override = tr(img, spatial_size=(5, 6))
            self.assertEqual(out_override.shape, (1, 5, 6))
            self.assertIsNone(tr._cached_grid)
            out_default = tr(img)
            self.assertEqual(out_default.shape, (1, 8, 9))
            self.assertEqual(tuple(tr._cached_grid.shape), (3, 8, 9))

    def test_cache_grid_flag(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            tr_uncached = RandAffine(prob=1.0, spatial_size=(8, 9), cache_grid=False)
            self.assertIsNone(tr_uncached._cached_grid)
            tr_cached = RandAffine(prob=1.0, spatial_size=(8, 9), cache_grid=True)
            self.assertIsNone(tr_cached._cached_grid)

            img = torch.randn(2, 8, 9)
            with patch.object(Resample, "_supports_affine_grid", return_value=False):
                tr_cached(img)
                self.assertIsNotNone(tr_cached._cached_grid)
                cached = tr_cached._cached_grid
                tr_cached(img)
                self.assertIs(tr_cached._cached_grid, cached)
                tr_uncached(img)
            self.assertIsNone(tr_uncached._cached_grid)


if __name__ == "__main__":
    unittest.main()
