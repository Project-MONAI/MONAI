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

import math
import unittest

import torch
from parameterized import parameterized

from monai.data import DataLoader, Dataset, MetaTensor
from monai.transforms import BatchInverseTransform, Compose, DivisiblePadd, Lambdad, PadListDataCollate
from monai.transforms.traits import ReduceTrait

# padded to (5, 4): covers no padding, and odd and even amounts of padding for odd and even sizes
INVERSE_SHAPES = [(1, 4, 4), (1, 5, 3), (1, 2, 1), (1, 3, 2)]
INVERSE_CASES = [(method, use_compose) for method in ("symmetric", "end") for use_compose in (False, True)]


class TestPadListDataCollate(unittest.TestCase):
    def setUp(self):
        self.samples = [{"img": torch.zeros(1, 4, 4)}, {"img": torch.ones(1, 5, 3)}]

    def test_is_reduce_trait(self):
        self.assertIsInstance(PadListDataCollate(), ReduceTrait)

    def test_compose_applies_to_whole_batch(self):
        collate = PadListDataCollate(mode="constant", constant_values=-1)
        expected = collate([dict(sample) for sample in self.samples])
        result = Compose([PadListDataCollate(mode="constant", constant_values=-1)])(
            [dict(sample) for sample in self.samples]
        )
        self.assertEqual(tuple(result["img"].shape), (2, 1, 5, 4))
        torch.testing.assert_close(result["img"], expected["img"])
        self.assertEqual(result["img"][0, 0, 4, 0].item(), -1)
        self.assertEqual(result["img"][1, 0, 0, 3].item(), -1)

    def test_compose_as_dataloader_collate_fn(self):
        dataset = Dataset([dict(sample) for sample in self.samples])
        collate_fn = Compose([PadListDataCollate(mode="constant", constant_values=-1)])
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["img"].shape), (2, 1, 5, 4))
        self.assertTrue(torch.equal(batch["img"][0, :, :4, :4], torch.zeros(1, 4, 4)))
        self.assertTrue(torch.all(batch["img"][0, :, 4, :] == -1))
        self.assertTrue(torch.all(batch["img"][1, :, :, 3] == -1))

    def test_compose_sample_transform_then_collate(self):
        dataset = Dataset([dict(sample) for sample in self.samples])
        collate_fn = Compose(
            [Lambdad(keys="img", func=lambda x: x + 1), PadListDataCollate(mode="constant", constant_values=-1)]
        )
        loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["img"].shape), (2, 1, 5, 4))
        self.assertTrue(torch.equal(batch["img"][0, :, :4, :4], torch.ones(1, 4, 4)))
        self.assertTrue(torch.equal(batch["img"][1, :, :5, :3], torch.full((1, 5, 3), 2.0)))

    def test_compose_divisible_pad_then_collate(self):
        dataset = Dataset([dict(sample) for sample in self.samples])
        collate_fn = Compose([DivisiblePadd(keys="img", k=4), PadListDataCollate()])
        batch = next(iter(DataLoader(dataset, batch_size=2, collate_fn=collate_fn, num_workers=0)))
        # the channel dimension is kept, only the spatial dimensions are padded
        self.assertEqual(tuple(batch["img"].shape), (2, 1, 8, 4))
        self.assertEqual(batch["img"][0].sum().item(), 0)
        self.assertEqual(batch["img"][1].sum().item(), 15)

    @parameterized.expand(INVERSE_CASES)
    def test_batch_inverse_restores_samples(self, method, use_compose):
        # distinct values, so that a crop shifted by one voxel is detected
        images = [torch.arange(1.0, 1.0 + math.prod(shape)).reshape(shape) for shape in INVERSE_SHAPES]
        collate_fn = PadListDataCollate(method=method, mode="constant", constant_values=-1)
        if use_compose:
            collate_fn = Compose([collate_fn])
        dataset = Dataset([{"img": MetaTensor(image.clone())} for image in images])
        loader = DataLoader(dataset, batch_size=len(images), collate_fn=collate_fn, num_workers=0)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch["img"].shape), (len(images), 1, 5, 4))
        restored = BatchInverseTransform(Compose([]), loader)(batch)
        self.assertEqual(len(restored), len(images))
        for item, image in zip(restored, images):
            torch.testing.assert_close(item["img"].as_tensor(), image)
            torch.testing.assert_close(item["img"].affine, MetaTensor(image).affine)


if __name__ == "__main__":
    unittest.main()
