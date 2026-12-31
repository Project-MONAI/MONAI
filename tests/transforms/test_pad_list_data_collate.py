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

import torch

from monai.data import DataLoader, Dataset
from monai.transforms import BatchInverseTransform, Compose, Lambdad, PadListDataCollate
from monai.transforms.traits import ReduceTrait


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

    def test_compose_collate_batch_inverse_restores_shapes(self):
        inverted = []
        for collate_fn in (
            PadListDataCollate(mode="constant", constant_values=-1),
            Compose([PadListDataCollate(mode="constant", constant_values=-1)]),
        ):
            dataset = Dataset([{"img": sample["img"].clone()} for sample in self.samples])
            loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn, num_workers=0)
            batch = next(iter(loader))
            inverted.append(BatchInverseTransform(Compose([]), loader)(batch))
        direct, composed = inverted
        self.assertEqual(tuple(composed[0]["img"].shape), (1, 4, 4))
        self.assertEqual(tuple(composed[1]["img"].shape), (1, 5, 3))
        for direct_item, composed_item in zip(direct, composed):
            torch.testing.assert_close(composed_item["img"], direct_item["img"])


if __name__ == "__main__":
    unittest.main()
