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

import sys
import unittest
from copy import deepcopy
from functools import partial

import numpy as np
import torch
from parameterized import parameterized

from monai.data import (
    DataLoader,
    MetaTensor,
    create_test_image_2d,
    create_test_image_3d,
    decollate_batch,
    list_data_collate,
    pad_list_data_collate,
)
from monai.transforms import (
    Compose,
    Flipd,
    PadListDataCollate,
    RandAffined,
    RandAxisFlipd,
    RandFlipd,
    RandRotate90d,
    RandRotated,
    RandZoomd,
    ResizeWithPadOrCropd,
    Rotated,
)
from monai.utils import set_determinism
from tests.test_utils import assert_allclose, dict_product

KEYS = ["image", "label"]
NUM_SAMPLES = 10
BATCH_SIZE = 7  # does not divide NUM_SAMPLES, so the last batch is smaller
IMAGE_SIZES = {2: (31, 20), 3: (21, 24, 27)}  # all sides differ, so transforms mixing up axes change the shape
MAX_SIZE = 64  # common size for the default collation, larger than any transformed image
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# these only reorder voxels, so inverting them must give back the exact input
LOSSLESS_TRANSFORMS = {
    "Flipd": Flipd(KEYS, spatial_axis=1),
    "RandFlipd": RandFlipd(KEYS, prob=0.5, spatial_axis=[0, 1]),
    "RandAxisFlipd": RandAxisFlipd(KEYS, prob=0.5),
    "RandRotate90d": RandRotate90d(KEYS, prob=0.5, spatial_axes=(0, 1)),
}
INTERPOLATING_TRANSFORMS = {
    "RandZoomd": RandZoomd(KEYS, prob=0.5, min_zoom=0.5, max_zoom=1.1, keep_size=True),
    "RandZoomd_resize": RandZoomd(KEYS, prob=0.5, min_zoom=0.5, max_zoom=1.1, keep_size=False),
    "Rotated": Rotated(KEYS, angle=np.pi / 2, dtype=np.float64),
    "RandRotated": RandRotated(KEYS, prob=0.5, range_x=np.pi, dtype=np.float64),
    "RandRotated_resize": RandRotated(KEYS, prob=0.5, range_x=np.pi, keep_size=False, dtype=np.float64),
    "RandAffined": RandAffined(KEYS, prob=0.5, rotate_range=np.pi, device=torch.device(DEVICE)),
}
TRANSFORMS = {**LOSSLESS_TRANSFORMS, **INTERPOLATING_TRANSFORMS}

COLLATE_FNS = {
    "default": list_data_collate,
    "pad_symmetric": pad_list_data_collate,
    "pad_end": partial(pad_list_data_collate, method="end"),
}

TEST_CASES = [
    (f"{params['name']}_{params['ndim']}d_{params['collate']}", params)
    for params in dict_product(collate=list(COLLATE_FNS), ndim=[2, 3], name=list(TRANSFORMS))
]


def make_sample(index: int, ndim: int) -> dict[str, MetaTensor]:
    """Create an image and label whose values and metadata are unique to `index`, so mixed up samples are noticed."""
    create_image = create_test_image_2d if ndim == 2 else create_test_image_3d
    arrays = create_image(
        *IMAGE_SIZES[ndim], num_objs=3, rad_max=6, rad_min=2, random_state=np.random.RandomState(index)
    )
    affine = torch.diag(torch.tensor([index + 1.0] * ndim + [1.0] * (4 - ndim), dtype=torch.float64))
    return {
        key: MetaTensor(torch.as_tensor(array)[None], affine=affine, meta={"filename_or_obj": f"{key}_{index}.nii"})
        for key, array in zip(KEYS, arrays)
    }


class TestInverseCollation(unittest.TestCase):
    """Test that transformed samples survive collation and decollation, and can be inverted afterwards."""

    def setUp(self):
        set_determinism(seed=0)

    def tearDown(self):
        set_determinism(seed=None)

    def check_same(self, actual: MetaTensor, expected: MetaTensor):
        """Check that two images have the same values, metadata and record of applied transforms."""
        self.assertIsInstance(actual, MetaTensor)
        assert_allclose(actual, expected, type_test=False)
        assert_allclose(actual.affine, expected.affine, type_test=False, atol=1e-6)
        self.assertEqual(actual.meta["filename_or_obj"], expected.meta["filename_or_obj"])
        self.assertEqual(
            [op["class"] for op in actual.applied_operations], [op["class"] for op in expected.applied_operations]
        )

    @parameterized.expand(TEST_CASES)
    def test_collation(self, _, params):
        """Collate transformed samples, then check that decollating and inverting recovers each of them in order."""
        transform = Compose([TRANSFORMS[params["name"]]])
        if params["collate"] == "default":
            transform = Compose([transform, ResizeWithPadOrCropd(KEYS, MAX_SIZE)])
        transform.set_random_state(seed=0)

        originals = [make_sample(i, params["ndim"]) for i in range(NUM_SAMPLES)]
        samples = [transform(deepcopy(d)) for d in originals]

        # num workers = 0 for mac or gpu transforms
        num_workers = 0 if sys.platform != "linux" or torch.cuda.is_available() else 2
        collate_fn = COLLATE_FNS[params["collate"]]
        loader = DataLoader(deepcopy(samples), num_workers=num_workers, batch_size=BATCH_SIZE, collate_fn=collate_fn)

        decollated = []
        for start, batch in zip(range(0, NUM_SAMPLES, BATCH_SIZE), loader):
            expected = samples[start : start + BATCH_SIZE]
            for key in KEYS:
                self.assertIsInstance(batch[key], MetaTensor)
                # every image is padded to the largest size in the batch
                max_shape = np.max([d[key].shape for d in expected], axis=0)
                self.assertEqual(tuple(batch[key].shape), (len(expected), *max_shape))
            decollated.extend(decollate_batch(batch))
        self.assertEqual(len(decollated), NUM_SAMPLES)

        for original, sample, item in zip(originals, samples, decollated):
            item = PadListDataCollate.inverse(item)  # does nothing if no padding was added
            inverted = transform.inverse(deepcopy(item))  # inverting modifies the record of applied transforms
            for key in KEYS:
                with self.subTest(key=key, filename=original[key].meta["filename_or_obj"]):
                    self.check_same(item[key], sample[key])
                    self.assertEqual(inverted[key].shape, original[key].shape)
                    self.assertEqual(inverted[key].applied_operations, [])
                    assert_allclose(inverted[key].affine, original[key].affine, type_test=False, atol=1e-4)
                    if params["name"] in LOSSLESS_TRANSFORMS:
                        assert_allclose(inverted[key], original[key], type_test=False)


if __name__ == "__main__":
    unittest.main()
