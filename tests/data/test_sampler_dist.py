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

import numpy as np
import torch
import torch.distributed as dist
from torch.multiprocessing import Manager

from monai.data import CacheDataset, DataLoader, DistributedSampler, DistributedWeightedRandomSampler
from monai.transforms import ToTensor
from tests.test_utils import DistCall, DistTestCase, assert_allclose


class DistributedSamplerDropLastTest(unittest.TestCase):
    def test_even_divisible_false_drop_last(self):
        # even_divisible=False with drop_last=True used to raise torch's internal
        # AssertionError ("Number of subsampled indices ... does not match num_samples")
        # instead of dropping the remainder like the even_divisible=True case does.
        cases = [
            # (dataset length, num_replicas, expected indices per rank)
            (5, 2, [[0, 2], [1, 3]]),
            (7, 2, [[0, 2, 4], [1, 3, 5]]),
            (5, 3, [[0], [1], [2]]),
            (10, 3, [[0, 3, 6], [1, 4, 7], [2, 5, 8]]),
        ]
        for n, num_replicas, expected in cases:
            seen: set[int] = set()
            for rank, expected_indices in enumerate(expected):
                sampler = DistributedSampler(
                    dataset=list(range(n)),
                    shuffle=False,
                    even_divisible=False,
                    num_replicas=num_replicas,
                    rank=rank,
                    drop_last=True,
                )
                indices = list(sampler)
                self.assertEqual(indices, expected_indices)
                self.assertEqual(len(sampler), len(indices))
                seen.update(indices)
            # the remainder is dropped, not padded or duplicated across ranks
            self.assertEqual(seen, set(range(len(expected) * len(expected[0]))))

    def test_even_divisible_false_drop_last_weighted(self):
        sampler = DistributedWeightedRandomSampler(
            dataset=list(range(5)),
            weights=[1.0] * 5,
            shuffle=False,
            even_divisible=False,
            num_replicas=2,
            rank=0,
            drop_last=True,
        )
        indices = list(sampler)
        self.assertEqual(len(indices), 2)
        self.assertEqual(len(sampler), 2)
        self.assertTrue(all(i in (0, 2) for i in indices))

    def test_even_divisible_false_drop_last_less_data(self):
        with self.assertRaisesRegex(
            ValueError, "the dataset length is less than the number of participating ranks"
        ):
            DistributedSampler(
                dataset=[1], shuffle=False, even_divisible=False, num_replicas=2, rank=0, drop_last=True
            )


class DistributedSamplerTest(DistTestCase):
    @DistCall(nnodes=1, nproc_per_node=2)
    def test_even(self):
        data = [1, 2, 3, 4, 5]
        sampler = DistributedSampler(dataset=data, shuffle=False)
        samples = np.array([data[i] for i in list(sampler)])
        self.assertEqual(dist.get_rank(), sampler.rank)
        if dist.get_rank() == 0:
            np.testing.assert_allclose(samples, np.array([1, 3, 5]))

        if dist.get_rank() == 1:
            np.testing.assert_allclose(samples, np.array([2, 4, 1]))

    @DistCall(nnodes=1, nproc_per_node=2)
    def test_uneven(self):
        data = [1, 2, 3, 4, 5]
        sampler = DistributedSampler(dataset=data, shuffle=False, even_divisible=False)
        samples = np.array([data[i] for i in list(sampler)])
        self.assertEqual(dist.get_rank(), sampler.rank)
        if dist.get_rank() == 0:
            np.testing.assert_allclose(samples, np.array([1, 3, 5]))

        if dist.get_rank() == 1:
            np.testing.assert_allclose(samples, np.array([2, 4]))

    @DistCall(nnodes=1, nproc_per_node=2)
    def test_uneven_less_data(self):
        data = [1]
        with self.assertRaises(ValueError):
            DistributedSampler(dataset=data, shuffle=False, even_divisible=False)

    @DistCall(nnodes=1, nproc_per_node=2, timeout=120)
    def test_cachedataset(self):
        data = [1, 2, 3, 4, 5]
        obj_list = [Manager().list([None] * len(data))]
        dist.broadcast_object_list(obj_list, src=0)
        dataset = CacheDataset(
            data=data, transform=ToTensor(track_meta=False), cache_rate=1.0, runtime_cache=obj_list[0]
        )
        sampler = DistributedSampler(dataset=dataset, shuffle=False, even_divisible=False)
        dataloader = DataLoader(dataset=dataset, sampler=sampler, batch_size=1, num_workers=2)
        dist.barrier()
        for i in range(3):
            if i > 0:
                # verify the runtime cache content is completed after first epoch
                for j, c in enumerate(dataset._cache):
                    self.assertIsInstance(c, torch.Tensor)
                    assert_allclose(c, j + 1, type_test=False)
            for k, d in enumerate(dataloader):
                self.assertIsInstance(d, torch.Tensor)
                if dist.get_rank() == 0:
                    assert_allclose(d[0], k * 2 + 1, type_test=False)

                if dist.get_rank() == 1:
                    assert_allclose(d[0], (k + 1) * 2, type_test=False)
            dist.barrier()


if __name__ == "__main__":
    unittest.main()
