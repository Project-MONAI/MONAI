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

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch
from parameterized import parameterized

from monai.config import USE_COMPILED
from monai.data import MetaTensor, set_track_meta
from monai.transforms import RandAffine, RandAffined, RandAffineGrid, Resample
from monai.utils import GridSampleMode, ensure_tuple_rep, optional_import
from tests.lazy_transforms_utils import test_resampler_lazy
from tests.test_utils import assert_allclose, is_tf32_env

_rtol = 1e-3 if is_tf32_env() else 1e-4

TESTS = []

for device in [None, "cpu", "cuda"] if torch.cuda.is_available() else [None, "cpu"]:
    TESTS.append(
        [
            dict(device=device, spatial_size=None, keys=("img", "seg")),
            {
                "img": MetaTensor(torch.arange(27).reshape((3, 3, 3))),
                "seg": MetaTensor(torch.arange(27).reshape((3, 3, 3))),
            },
            torch.arange(27).reshape((3, 3, 3)),
        ]
    )
    TESTS.append(
        [
            dict(device=device, spatial_size=(2, 2), keys=("img", "seg")),
            {"img": MetaTensor(torch.ones((3, 3, 3))), "seg": MetaTensor(torch.ones((3, 3, 3)))},
            torch.ones((3, 2, 2)),
        ]
    )
    TESTS.append(
        [
            dict(device=device, spatial_size=(2, 2), cache_grid=True, keys=("img", "seg")),
            {"img": MetaTensor(torch.ones((3, 3, 3))), "seg": MetaTensor(torch.ones((3, 3, 3)))},
            torch.ones((3, 2, 2)),
        ]
    )
    TESTS.append(
        [
            dict(device=device, spatial_size=(2, 2, 2), keys=("img", "seg")),
            {"img": MetaTensor(torch.ones((1, 3, 3, 3))), "seg": MetaTensor(torch.ones((1, 3, 3, 3)))},
            torch.ones((1, 2, 2, 2)),
        ]
    )
    TESTS.append(
        [
            dict(
                prob=0.9,
                rotate_range=(np.pi / 2,),
                shear_range=[1, 2],
                translate_range=[2, 1],
                spatial_size=(2, 2, 2),
                padding_mode="zeros",
                device=device,
                keys=("img", "seg"),
                mode="bilinear",
            ),
            {"img": MetaTensor(torch.ones((1, 3, 3, 3))), "seg": MetaTensor(torch.ones((1, 3, 3, 3)))},
            torch.tensor([[[[0.3658, 1.0000], [1.0000, 1.0000]], [[1.0000, 1.0000], [1.0000, 0.9333]]]]),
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
                keys=("img", "seg"),
                device=device,
            ),
            {
                "img": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
                "seg": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
            },
            torch.tensor([[[18.7575, 15.5552, 12.3528], [27.4202, 24.2178, 21.0154], [36.0828, 32.8805, 29.6781]]]),
        ]
    )
    TESTS.append(
        [
            dict(
                prob=0.9,
                mode=("bilinear", "nearest"),
                rotate_range=(np.pi / 2,),
                shear_range=[1, 2],
                translate_range=[2, 1],
                scale_range=[0.1, 0.2],
                spatial_size=(3, 3),
                keys=("img", "seg"),
                device=device,
            ),
            {
                "img": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
                "seg": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
            },
            {
                "img": MetaTensor(
                    torch.tensor(
                        [
                            [
                                [18.757534, 15.55517, 12.352802],
                                [27.420181, 24.217815, 21.01545],
                                [36.08283, 32.880463, 29.678097],
                            ]
                        ]
                    )
                ),
                "seg": MetaTensor(torch.tensor([[[19.0, 12.0, 12.0], [27.0, 28.0, 20.0], [35.0, 36.0, 29.0]]])),
            },
        ]
    )
    TESTS.append(
        [
            dict(
                prob=0.9,
                rotate_range=(np.pi / 2,),
                shear_range=[1, 2],
                translate_range=[2, 1],
                spatial_size=(2, 2, 2),
                padding_mode="zeros",
                device=device,
                keys=("img", "seg"),
                mode=GridSampleMode.BILINEAR,
            ),
            {"img": MetaTensor(torch.ones((1, 3, 3, 3))), "seg": MetaTensor(torch.ones((1, 3, 3, 3)))},
            torch.tensor([[[[0.3658, 1.0000], [1.0000, 1.0000]], [[1.0000, 1.0000], [1.0000, 0.9333]]]]),
        ]
    )
    TESTS.append(
        [
            dict(
                prob=0.9,
                mode=(GridSampleMode.BILINEAR, GridSampleMode.NEAREST),
                rotate_range=(np.pi / 2,),
                shear_range=[1, 2],
                translate_range=[2, 1],
                scale_range=[0.1, 0.2],
                spatial_size=(3, 3),
                keys=("img", "seg"),
                device=device,
            ),
            {
                "img": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
                "seg": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
            },
            {
                "img": MetaTensor(
                    np.array(
                        [
                            [
                                [18.757534, 15.55517, 12.352802],
                                [27.420181, 24.217815, 21.01545],
                                [36.08283, 32.880463, 29.678097],
                            ]
                        ]
                    )
                ),
                "seg": MetaTensor(np.array([[[19.0, 12.0, 12.0], [27.0, 28.0, 20.0], [35.0, 36.0, 29.0]]])),
            },
        ]
    )
    TESTS.append(
        [
            dict(
                prob=0.9,
                mode=(GridSampleMode.BILINEAR, GridSampleMode.NEAREST),
                rotate_range=(np.pi / 2,),
                shear_range=[1, 2],
                translate_range=[2, 1],
                scale_range=[0.1, 0.2],
                spatial_size=(3, 3),
                cache_grid=True,
                keys=("img", "seg"),
                device=device,
            ),
            {
                "img": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
                "seg": MetaTensor(torch.arange(64).reshape((1, 8, 8))),
            },
            {
                "img": MetaTensor(
                    torch.tensor(
                        [
                            [
                                [18.757534, 15.55517, 12.352802],
                                [27.420181, 24.217815, 21.01545],
                                [36.08283, 32.880463, 29.678097],
                            ]
                        ]
                    )
                ),
                "seg": MetaTensor(torch.tensor([[[19.0, 12.0, 12.0], [27.0, 28.0, 20.0], [35.0, 36.0, 29.0]]])),
            },
        ]
    )


class TestRandAffined(unittest.TestCase):
    @parameterized.expand(x + [y] for x, y in itertools.product(TESTS, (False, True)))
    def test_rand_affined(self, input_param, input_data, expected_val, track_meta):
        set_track_meta(track_meta)
        g = RandAffined(**input_param).set_random_state(123)
        call_param = {"data": input_data}
        res = g(**call_param)
        # test lazy
        if track_meta and input_data["img"].ndim in (3, 4):
            if "mode" not in input_param.keys():
                input_param["mode"] = "bilinear"
            if not isinstance(input_param["keys"], str):
                input_param["mode"] = ensure_tuple_rep(input_param["mode"], len(input_param["keys"]))
            lazy_init_param = input_param.copy()
            for key, mode in zip(input_param["keys"], input_param["mode"]):
                lazy_init_param["keys"], lazy_init_param["mode"] = key, mode
                resampler = RandAffined(**lazy_init_param).set_random_state(123)
                expected_output = resampler(**call_param)
                test_resampler_lazy(
                    resampler, expected_output, lazy_init_param, call_param, seed=123, output_key=key, rtol=_rtol
                )
            resampler.lazy = False

        if input_param.get("cache_grid", False):
            fast_path = (
                not USE_COMPILED
                and not input_param.get("lazy", False)
                and all(
                    g.rand_affine.resampler._supports_affine_grid(mode, padding_mode, res["img"].shape[1:])
                    for mode, padding_mode in zip(g.mode, g.padding_mode)
                )
            )
            if fast_path:
                self.assertIsNone(g.rand_affine._cached_grid)
            else:
                self.assertIsNotNone(g.rand_affine._cached_grid)
        for key in res:
            if isinstance(key, str) and key.endswith("_transforms"):
                continue
            result = res[key]
            if track_meta:
                self.assertIsInstance(result, MetaTensor)
                self.assertEqual(len(result.applied_operations), 1)
            expected = expected_val[key] if isinstance(expected_val, dict) else expected_val
            assert_allclose(result, expected, rtol=_rtol, atol=1e-3, type_test=False)

        g.set_random_state(4)
        res = g(**call_param)
        if not track_meta:
            return

        # affine should be tensor because the resampler only supports pytorch backend
        if isinstance(res["img"], MetaTensor) and "extra_info" in res["img"].applied_operations[0]:
            if not res["img"].applied_operations[-1]["extra_info"]:
                return
            if not res["img"].applied_operations[-1]["extra_info"]["extra_info"]["do_resampling"]:
                return
            affine_img = res["img"].applied_operations[0]["extra_info"]["extra_info"]["affine"]
            affine_seg = res["seg"].applied_operations[0]["extra_info"]["extra_info"]["affine"]
            assert_allclose(affine_img, affine_seg, rtol=_rtol, atol=1e-3)

        res_inv = g.inverse(res)
        for k, v in res_inv.items():
            self.assertIsInstance(v, MetaTensor)
            self.assertEqual(len(v.applied_operations), 0)
            self.assertTupleEqual(v.shape, input_data[k].shape)

    @parameterized.expand([(None,), ((2, -1),)])  # spatial size is None  # spatial size is dynamic
    def test_ill_cache(self, spatial_size):
        with self.assertWarns(UserWarning):
            RandAffined(device=device, spatial_size=spatial_size, prob=1.0, cache_grid=True, keys=("img", "seg"))

    def test_fast_path_parity(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            kwargs = {
                "keys": ("img", "seg"),
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "spatial_size": (7, 8),
                "mode": ("bilinear", "bicubic"),
                "padding_mode": "reflection",
            }
            fast = RandAffined(**kwargs).set_random_state(123)
            calls = []
            orig = Resample._resample_affine

            def spy(inner_self, *args, **kwargs):
                calls.append((args, kwargs))
                return orig(inner_self, *args, **kwargs)

            with patch.object(Resample, "_resample_affine", new=spy):
                out_fast = fast({k: v.clone() for k, v in data.items()})
            self.assertEqual(len(calls), 2)
            with patch.object(Resample, "_supports_affine_grid", return_value=False):
                grid = RandAffined(**kwargs).set_random_state(123)
                out_grid = grid({k: v.clone() for k, v in data.items()})
            for key in ("img", "seg"):
                assert_allclose(out_fast[key], out_grid[key], rtol=1e-4, atol=1e-4, type_test=False)
                assert_allclose(
                    out_fast[key].applied_operations[-1]["extra_info"]["extra_info"]["affine"],
                    out_grid[key].applied_operations[-1]["extra_info"]["extra_info"]["affine"],
                )

    def test_different_key_sizes_use_first_key_output_size(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            base_data = {"a": MetaTensor(torch.randn(1, 10, 10)), "b": MetaTensor(torch.randn(1, 20, 24))}
            cases = [
                (
                    {"prob": 1.0, "rotate_range": (0.2, 0.2), "spatial_size": None, "mode": ("bilinear", "bilinear")},
                    (1, 10, 10),
                ),
                (
                    {"prob": 1.0, "rotate_range": (0.2, 0.2), "spatial_size": None, "mode": ("bilinear", "nearest")},
                    (1, 10, 10),
                ),
                ({"prob": 0.0, "spatial_size": (-1, 12), "mode": ("bilinear", "bilinear")}, (1, 10, 12)),
            ]
            for case_kwargs, expected_shape in cases:
                common = {"keys": ("a", "b"), "padding_mode": "reflection", **case_kwargs}
                tr = RandAffined(**common).set_random_state(123)
                out = tr({k: v.clone() for k, v in base_data.items()})
                for key in ("a", "b"):
                    self.assertEqual(out[key].shape, expected_shape)
                tr_grid = RandAffined(**common).set_random_state(123)
                with patch.object(Resample, "_supports_affine_grid", return_value=False):
                    out_grid = tr_grid({k: v.clone() for k, v in base_data.items()})
                for key in ("a", "b"):
                    self.assertEqual(out_grid[key].shape, expected_shape)
                    assert_allclose(out[key], out_grid[key], rtol=1e-4, atol=1e-4, type_test=False)
                    assert_allclose(
                        out[key].meta["affine"], out_grid[key].meta["affine"], rtol=1e-4, atol=1e-4, type_test=False
                    )

    def test_different_key_sizes_metadata_matches_output_size(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            data = {"a": MetaTensor(torch.randn(1, 9, 10)), "b": MetaTensor(torch.randn(1, 20, 24))}
            expected_affine = torch.tensor(
                [[1.0, 0.0, 0.0, 5.5], [0.0, 1.0, 0.0, 7.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
            )
            for mode in (("bilinear", "bilinear"), ("bilinear", "nearest")):
                tr = RandAffined(
                    keys=("a", "b"), prob=1.0, spatial_size=None, mode=mode, padding_mode="reflection"
                ).set_random_state(123)
                out = tr({k: v.clone() for k, v in data.items()})
                for key in ("a", "b"):
                    self.assertEqual(out[key].shape, (1, 9, 10))
                assert_allclose(out["b"].meta["affine"], expected_affine, rtol=1e-5, atol=1e-5, type_test=False)

    def test_resampler_align_corners_uses_grid_path(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            img = torch.arange(42, dtype=torch.float32).reshape(1, 6, 7)
            kwargs = {
                "keys": ("img",),
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (1, 1),
                "spatial_size": (5, 6),
                "padding_mode": "reflection",
            }
            tr = RandAffined(**kwargs).set_random_state(123)
            tr.rand_affine.resampler.align_corners = True
            calls = []
            orig = Resample._resample_affine

            def spy(inner_self, *args, **kwargs):
                calls.append((args, kwargs))
                return orig(inner_self, *args, **kwargs)

            with patch.object(Resample, "_resample_affine", new=spy):
                out = tr({"img": MetaTensor(img.clone())})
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
            assert_allclose(out["img"], expected, rtol=1e-4, atol=1e-4, type_test=False)

    def test_fast_path_fallback_mixed_modes(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            modes_cases = [("bilinear", "nearest"), ("nearest", "nearest")]
            if optional_import("scipy")[1]:
                modes_cases.append(("bilinear", 1))
            for modes in modes_cases:
                tr = RandAffined(
                    keys=("img", "seg"),
                    prob=1.0,
                    rotate_range=(0.2, 0.2),
                    translate_range=(2, 2),
                    spatial_size=(7, 8),
                    mode=modes,
                    padding_mode="reflection",
                ).set_random_state(123)
                with patch.object(
                    Resample, "_resample_affine", side_effect=AssertionError("mixed modes should use grid path")
                ):
                    out = tr({k: v.clone() for k, v in data.items()})
                for key in ("img", "seg"):
                    self.assertEqual(out[key].shape, (2, 7, 8))

    def test_custom_resampler_four_args_with_float32_dtype(self):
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
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            kwargs = {
                "keys": ("img", "seg"),
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "scale_range": (0.1, 0.1),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            ref_tr = RandAffined(**kwargs).set_random_state(123)
            ref = ref_tr({k: v.clone() for k, v in data.items()})
            ref_inv = ref_tr.inverse(ref)
            tr = RandAffined(**kwargs).set_random_state(123)
            tr.rand_affine.resampler = CustomResampler()
            with patch.object(
                Resample, "_resample_affine", side_effect=AssertionError("custom resampler should use grid path")
            ):
                out = tr({k: v.clone() for k, v in data.items()})
                inv = tr.inverse(out)
            for key in ("img", "seg"):
                assert_allclose(out[key], ref[key], rtol=1e-4, atol=1e-4, type_test=False)
                assert_allclose(inv[key], ref_inv[key], rtol=1e-3, atol=1e-3, type_test=False)

    def test_resample_subclass_override_uses_grid_path(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):

            class OverridingResample(Resample):
                def __call__(self, img, grid, mode=None, padding_mode=None):
                    return torch.full((img.shape[0], *grid.shape[1:]), 7.0)

            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            tr = RandAffined(
                keys=("img", "seg"), prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8), padding_mode="reflection"
            ).set_random_state(123)
            tr.rand_affine.resampler = OverridingResample()
            tr.rand_affine.resampler.dtype = np.float32
            with patch.object(
                Resample, "_resample_affine", side_effect=AssertionError("overriding subclass should use grid path")
            ):
                out = tr({k: v.clone() for k, v in data.items()})
                inv = tr.inverse(out)
            for key in ("img", "seg"):
                self.assertEqual(out[key].shape, (2, 7, 8))
                self.assertTrue(torch.all(out[key] == 7.0))
                self.assertEqual(inv[key].shape, (2, 9, 10))
                self.assertTrue(torch.all(inv[key] == 7.0))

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
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            kwargs = {
                "keys": ("img", "seg"),
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            ref = RandAffined(**kwargs).set_random_state(123)({k: v.clone() for k, v in data.items()})
            tr = RandAffined(**kwargs)
            grid = OverridingRandAffineGrid(rotate_range=(0.2, 0.2), translate_range=(2, 2))
            tr.rand_affine.rand_affine_grid = grid
            tr.set_random_state(123)
            with patch.object(
                RandAffineGrid,
                "_compute_affine",
                side_effect=AssertionError("overriding RandAffineGrid should use grid path"),
            ):
                out = tr({k: v.clone() for k, v in data.items()})
            self.assertEqual(grid.calls, 1)
            for key in ("img", "seg"):
                assert_allclose(out[key], ref[key], rtol=1e-4, atol=1e-4, type_test=False)

    def test_rand_affine_subclass_override_is_called(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):

            class OverridingRandAffine(RandAffine):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.calls = 0

                def __call__(
                    self, img, spatial_size=None, mode=None, padding_mode=None, randomize=True, grid=None, lazy=None
                ):
                    self.calls += 1
                    return super().__call__(img, spatial_size, mode, padding_mode, randomize, grid, lazy)

            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            kwargs = {
                "keys": ("img", "seg"),
                "prob": 1.0,
                "rotate_range": (0.2, 0.2),
                "translate_range": (2, 2),
                "spatial_size": (7, 8),
                "padding_mode": "reflection",
            }
            ref = RandAffined(**kwargs).set_random_state(123)({k: v.clone() for k, v in data.items()})
            tr = RandAffined(**kwargs)
            custom = OverridingRandAffine(
                prob=1.0, rotate_range=(0.2, 0.2), translate_range=(2, 2), spatial_size=(7, 8)
            )
            tr.rand_affine = custom
            tr.set_random_state(123)
            out = tr({k: v.clone() for k, v in data.items()})
            self.assertEqual(custom.calls, 2)
            for key in ("img", "seg"):
                assert_allclose(out[key], ref[key], rtol=1e-4, atol=1e-4, type_test=False)

    def test_probability_miss_metadata_is_identity(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(2, 9, 10)), "seg": MetaTensor(torch.randn(2, 9, 10))}
            for modes in (("bilinear", "bilinear"), ("nearest", "nearest")):
                tr = RandAffined(
                    keys=("img", "seg"),
                    prob=1.0,
                    rotate_range=(0.2, 0.2),
                    translate_range=(2, 2),
                    mode=modes,
                    padding_mode="reflection",
                ).set_random_state(123)
                out_hit = tr({k: v.clone() for k, v in data.items()})
                for key in ("img", "seg"):
                    self.assertEqual(out_hit[key].shape, (2, 9, 10))
                tr.prob = 0.0
                tr.rand_affine.spatial_size = (7, 8)
                out_miss = tr({k: v.clone() for k, v in data.items()})
                for key in ("img", "seg"):
                    aff = out_miss[key].applied_operations[-1]["extra_info"]["extra_info"]["affine"]
                    assert_allclose(aff, torch.eye(3), rtol=1e-6, atol=1e-6, type_test=False)

    def test_cache_grid_lazy_and_output(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            torch.manual_seed(0)
            data = {"img": MetaTensor(torch.randn(1, 8, 9))}
            fast = RandAffined(
                keys=("img",), prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8), cache_grid=True
            ).set_random_state(0)
            self.assertIsNone(fast.rand_affine._cached_grid)
            out_fast = fast({k: v.clone() for k, v in data.items()})
            self.assertEqual(out_fast["img"].shape, (1, 7, 8))
            self.assertIsNone(fast.rand_affine._cached_grid)

            cached = RandAffined(
                keys=("img",), prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8), mode="nearest", cache_grid=True
            ).set_random_state(0)
            uncached = RandAffined(
                keys=("img",), prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8), mode="nearest", cache_grid=False
            ).set_random_state(0)
            self.assertIsNone(cached.rand_affine._cached_grid)
            out_cached = cached({k: v.clone() for k, v in data.items()})
            out_uncached = uncached({k: v.clone() for k, v in data.items()})
            self.assertIsNotNone(cached.rand_affine._cached_grid)
            self.assertIsNone(uncached.rand_affine._cached_grid)
            assert_allclose(out_cached["img"], out_uncached["img"], rtol=1e-4, atol=1e-4, type_test=False)

    def test_cache_grid_dynamic_sizes(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            with self.assertWarns(UserWarning):
                tr = RandAffined(
                    keys=("img", "seg"), prob=1.0, mode=("bilinear", "nearest"), cache_grid=True
                ).set_random_state(0)

            def make_data(shape):
                return {"img": MetaTensor(torch.randn(1, *shape)), "seg": MetaTensor(torch.randn(1, *shape))}

            out1 = tr(make_data((8, 8)))
            out2 = tr(make_data((10, 10)))
            for key in ("img", "seg"):
                self.assertEqual(out1[key].shape, (1, 8, 8))
                self.assertEqual(out2[key].shape, (1, 10, 10))
            self.assertIsNone(tr.rand_affine._cached_grid)

    def test_cache_grid_rebuilds_on_static_size_change(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            tr = RandAffined(
                keys=("img",), prob=1.0, mode="nearest", spatial_size=(8, 9), cache_grid=True
            ).set_random_state(0)
            img = MetaTensor(torch.randn(1, 10, 10))
            out1 = tr({"img": img.clone()})
            self.assertEqual(out1["img"].shape, (1, 8, 9))
            self.assertEqual(tuple(tr.rand_affine._cached_grid.shape), (3, 8, 9))
            tr.rand_affine.spatial_size = (5, 6)
            out2 = tr({"img": img.clone()})
            self.assertEqual(out2["img"].shape, (1, 5, 6))
            self.assertEqual(tuple(tr.rand_affine._cached_grid.shape), (3, 5, 6))
            tr.rand_affine.spatial_size = (8, 9)
            out3 = tr({"img": img.clone()})
            self.assertEqual(out3["img"].shape, (1, 8, 9))
            self.assertEqual(tuple(tr.rand_affine._cached_grid.shape), (3, 8, 9))

    def test_fast_path_avoids_identity_grid(self):
        with patch("monai.transforms.spatial.array.USE_COMPILED", False):
            tr = RandAffined(keys=("img",), prob=1.0, rotate_range=(0.2, 0.2), spatial_size=(7, 8)).set_random_state(0)
            img = MetaTensor(torch.randn(1, 9, 10))
            calls = []
            orig = Resample._resample_affine

            def spy(inner_self, *args, **kwargs):
                calls.append((args, kwargs))
                return orig(inner_self, *args, **kwargs)

            with patch.object(
                tr.rand_affine, "get_identity_grid", side_effect=AssertionError("grid should not be built")
            ):
                with patch.object(Resample, "_resample_affine", new=spy):
                    out = tr({"img": img})
            self.assertEqual(len(calls), 1)
            self.assertEqual(out["img"].shape, (1, 7, 8))


if __name__ == "__main__":
    unittest.main()
