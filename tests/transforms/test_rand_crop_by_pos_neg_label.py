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

import pickle
import threading
import unittest
from copy import deepcopy

import numpy as np
from parameterized import parameterized

from monai.data.meta_tensor import MetaTensor
from monai.transforms import RandCropByPosNegLabel
from monai.transforms.lazy.functional import apply_pending
from tests.test_utils import TEST_NDARRAYS_ALL, assert_allclose

TESTS = [
    [
        {
            "label": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "spatial_size": [2, 2, -1],
            "pos": 1,
            "neg": 1,
            "num_samples": 2,
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "image_threshold": 0,
        },
        {"img": np.random.randint(0, 2, size=[3, 3, 3, 3])},
        (3, 2, 2, 3),
    ],
    [
        {
            "label": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "spatial_size": [2, 2, 2],
            "pos": 1,
            "neg": 1,
            "num_samples": 2,
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "image_threshold": 0,
        },
        {"img": np.random.randint(0, 2, size=[3, 3, 3, 3])},
        (3, 2, 2, 2),
    ],
    [
        {
            "label": None,
            "spatial_size": [2, 2, 2],
            "pos": 1,
            "neg": 1,
            "num_samples": 2,
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "image_threshold": 0,
        },
        {
            "img": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "label": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
        },
        (3, 2, 2, 2),
    ],
    [
        {
            "label": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "spatial_size": [4, 4, 2],
            "pos": 1,
            "neg": 1,
            "num_samples": 2,
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "allow_smaller": True,
        },
        {"img": np.random.randint(0, 2, size=[3, 3, 3, 3])},
        (3, 3, 3, 2),
    ],
    [
        {
            "label": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "spatial_size": [4, 4, 4],
            "pos": 1,
            "neg": 1,
            "num_samples": 2,
            "image": np.random.randint(0, 2, size=[3, 3, 3, 3]),
            "allow_smaller": True,
        },
        {"img": np.random.randint(0, 2, size=[3, 3, 3, 3])},
        (3, 3, 3, 3),
    ],
]


class TestRandCropByPosNegLabel(unittest.TestCase):
    @staticmethod
    def convert_data_type(im_type, d, keys=("img", "image", "label")):
        out = deepcopy(d)
        for k, v in out.items():
            if k in keys and isinstance(v, np.ndarray):
                out[k] = im_type(v)
        return out

    @parameterized.expand(TESTS)
    def test_type_shape(self, input_param, input_data, expected_shape):
        results = []
        for p in TEST_NDARRAYS_ALL:
            input_param_mod = self.convert_data_type(p, input_param)
            input_data_mod = self.convert_data_type(p, input_data)
            cropper = RandCropByPosNegLabel(**input_param_mod)
            cropper.set_random_state(0)
            result = cropper(**input_data_mod)
            self.assertListEqual(cropper.spatial_size, input_param["spatial_size"])

            self.assertIsInstance(result, list)
            self.assertTupleEqual(result[0].shape, expected_shape)

            # check for same results across numpy, torch.Tensor and torch.cuda.Tensor
            result = np.asarray([i if isinstance(i, np.ndarray) else i.cpu().numpy() for i in result])
            results.append(np.asarray(result))
            if len(results) > 1:
                np.testing.assert_allclose(results[0], results[-1])

    @parameterized.expand(TESTS)
    def test_pending_ops(self, input_param, input_data, _expected_shape):
        for p in TEST_NDARRAYS_ALL:
            input_param_mod = self.convert_data_type(p, input_param)
            input_data_mod = self.convert_data_type(p, input_data)
            cropper = RandCropByPosNegLabel(**input_param_mod)
            # non-lazy
            cropper.set_random_state(0)
            expected = cropper(**input_data_mod)
            self.assertIsInstance(expected[0], MetaTensor)
            # lazy
            cropper.set_random_state(0)
            cropper.lazy = True
            pending_result = cropper(**input_data_mod)
            for i, _pending_result in enumerate(pending_result):
                self.assertIsInstance(_pending_result, MetaTensor)
                assert_allclose(_pending_result.peek_pending_affine(), expected[i].affine)
                assert_allclose(_pending_result.peek_pending_shape(), expected[i].shape[1:])
                # only support nearest
                result = apply_pending(_pending_result, overrides={"mode": "nearest", "align_corners": False})[0]
                # compare
                assert_allclose(result, expected[i], rtol=1e-5)

    def test_pickle_and_deepcopy(self):
        cropper = RandCropByPosNegLabel(spatial_size=[4, 4, 4], pos=1, neg=1, num_samples=2, allow_smaller=False)
        cropper.set_random_state(0)
        rng = np.random.default_rng(0)
        img = rng.random((1, 8, 8, 8), dtype=np.float32)
        label = (rng.random((1, 8, 8, 8)) > 0.5).astype(np.float32)

        # before randomize
        unpickled_before = pickle.loads(pickle.dumps(cropper))
        self.assertIsNone(unpickled_before.centers)

        # after randomize
        cropper.randomize(label=label, image=img)
        expected = cropper(img, randomize=False)
        unpickled = pickle.loads(pickle.dumps(cropper))
        copied = deepcopy(cropper)
        self.assertEqual(unpickled.centers, cropper.centers)
        self.assertEqual(copied.centers, cropper.centers)
        for exp, res_p, res_c in zip(expected, unpickled(img, randomize=False), copied(img, randomize=False)):
            assert_allclose(res_p, exp)
            assert_allclose(res_c, exp)

    def test_unpickle_legacy_centers_state(self):
        cropper = RandCropByPosNegLabel(spatial_size=[4, 4, 4], pos=1, neg=1, num_samples=2, allow_smaller=False)
        cropper.set_random_state(0)
        rng = np.random.default_rng(0)
        img = rng.random((1, 8, 8, 8), dtype=np.float32)
        label = (rng.random((1, 8, 8, 8)) > 0.5).astype(np.float32)

        cropper.randomize(label=label, image=img)
        expected_centers = cropper.centers
        expected = cropper(img, randomize=False)

        # simulate legacy serialized state storing centers under "centers" without "_centers_state"
        legacy_dict = dict(cropper.__getstate__())
        legacy_dict.pop("_centers_state", None)
        legacy_dict["centers"] = expected_centers

        for legacy_state in (legacy_dict, (legacy_dict, {})):
            restored = RandCropByPosNegLabel.__new__(RandCropByPosNegLabel)
            restored.__setstate__(legacy_state)
            self.assertNotIn("centers", restored.__dict__)
            self.assertEqual(restored.centers, expected_centers)
            restored_patches = restored(img, randomize=False)
            self.assertEqual(len(restored_patches), len(expected))
            for exp, res in zip(expected, restored_patches):
                assert_allclose(res, exp)

    def test_thread_local_centers(self):
        cropper = RandCropByPosNegLabel(spatial_size=[8, 8, 8], pos=1, neg=1, num_samples=2, allow_smaller=False)
        cropper.set_random_state(0)
        rng = np.random.default_rng(0)
        small_img = rng.random((1, 10, 10, 10), dtype=np.float32)
        small_lbl = (rng.random((1, 10, 10, 10)) > 0.5).astype(np.float32)
        large_img = rng.random((1, 40, 40, 40), dtype=np.float32)
        large_lbl = (rng.random((1, 40, 40, 40)) > 0.5).astype(np.float32)

        small_randomized = threading.Event()
        large_randomized = threading.Event()
        recorded_centers: dict[str, tuple | None] = {}
        observed_centers: dict[str, tuple | None] = {}
        results: dict[str, list] = {}
        errors: list[Exception] = []

        def small_worker() -> None:
            try:
                cropper.randomize(label=small_lbl, image=small_img)
                recorded_centers["small"] = cropper.centers
                small_randomized.set()
                if not large_randomized.wait(timeout=5):
                    raise TimeoutError("Timed out waiting for large worker to randomize.")
                observed_centers["small"] = cropper.centers
                results["small"] = cropper(small_img, randomize=False)
            except Exception as exc:
                errors.append(exc)

        def large_worker() -> None:
            try:
                if not small_randomized.wait(timeout=5):
                    raise TimeoutError("Timed out waiting for small worker to randomize.")
                cropper.randomize(label=large_lbl, image=large_img)
                recorded_centers["large"] = cropper.centers
                large_randomized.set()
                observed_centers["large"] = cropper.centers
                results["large"] = cropper(large_img, randomize=False)
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=small_worker)
        t2 = threading.Thread(target=large_worker)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(observed_centers["small"], recorded_centers["small"])
        self.assertEqual(observed_centers["large"], recorded_centers["large"])
        for name in ("small", "large"):
            self.assertEqual(len(results[name]), 2)
            for patch in results[name]:
                self.assertTupleEqual(tuple(patch.shape), (1, 8, 8, 8))


if __name__ == "__main__":
    unittest.main()
