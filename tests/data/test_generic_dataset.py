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
import typing
import unittest
from typing import TypedDict, assert_type

import numpy as np
import torch
from parameterized import parameterized
from torch.utils.data import Subset

from monai.data import (
    ArrayDataset,
    CacheDataset,
    CacheNTransDataset,
    CSVDataset,
    DataLoader,
    Dataset,
    DatasetFunc,
    GDSDataset,
    LMDBDataset,
    NPZDictItemDataset,
    PersistentDataset,
    SmartCacheDataset,
    ThreadDataLoader,
    ZipDataset,
)


class MyData(TypedDict):
    img: torch.Tensor
    label: int


GENERIC_CLASSES = [
    [cls]
    for cls in (
        Dataset,
        DatasetFunc,
        PersistentDataset,
        CacheNTransDataset,
        LMDBDataset,
        CacheDataset,
        SmartCacheDataset,
        ZipDataset,
        ArrayDataset,
        NPZDictItemDataset,
        CSVDataset,
        GDSDataset,
        DataLoader,
        ThreadDataLoader,
    )
]


def _make_data(num: int = 4) -> list[MyData]:
    return [{"img": torch.full((1, 2), float(i)), "label": i} for i in range(num)]


class TestGenericDataset(unittest.TestCase):
    @parameterized.expand(GENERIC_CLASSES)
    def test_subscript(self, cls):
        alias = cls[MyData]
        self.assertIs(typing.get_origin(alias), cls)
        self.assertEqual(typing.get_args(alias), (MyData,))

    def test_dataset(self):
        data = _make_data()
        dataset: Dataset[MyData] = Dataset[MyData](data=data)
        self.assertIsInstance(dataset, Dataset)
        # `assert_type` is checked by static type checkers, and returns the value as is at runtime
        item = assert_type(dataset[1], MyData)
        self.assertEqual(item["label"], 1)
        # integer-like indices are accepted
        self.assertEqual(assert_type(dataset[np.int64(2)], MyData)["label"], 2)
        subset = assert_type(dataset[1:3], Subset[MyData])
        self.assertIsInstance(subset, Subset)
        self.assertEqual([i["label"] for i in subset], [1, 2])
        subset = assert_type(dataset[[0, 3]], Subset[MyData])
        self.assertIsInstance(subset, Subset)
        self.assertEqual([i["label"] for i in subset], [0, 3])

    def test_cache_dataset(self):
        dataset: CacheDataset[MyData] = CacheDataset[MyData](data=_make_data(), progress=False)
        self.assertIsInstance(dataset, CacheDataset)
        self.assertEqual(dataset[2]["label"], 2)

    @parameterized.expand(
        [[CacheDataset, {"hash_as_key": False}], [SmartCacheDataset, {"replace_rate": 0.5, "cache_num": 2}]]
    )
    def test_index_protocol(self, cls, kwargs):
        class Index:
            """An object that implements only the index protocol."""

            def __init__(self, value: int) -> None:
                self.value = value

            def __index__(self) -> int:
                return self.value

        dataset = cls(data=_make_data(), progress=False, **kwargs)
        for index in (1, np.int64(1), Index(1), torch.tensor(1)):
            self.assertEqual(dataset[index]["label"], dataset[1]["label"])

    def test_array_dataset(self):
        dataset: ArrayDataset[MyData] = ArrayDataset[MyData](img=_make_data())
        self.assertIsInstance(dataset, ArrayDataset)
        self.assertEqual(assert_type(dataset[1], MyData)["label"], 1)
        self.assertEqual(assert_type(dataset[np.int64(2)], MyData)["label"], 2)
        subset = assert_type(dataset[1:3], Subset[MyData])
        self.assertIsInstance(subset, Subset)
        self.assertEqual([i["label"] for i in subset], [1, 2])
        subset = assert_type(dataset[[0, 3]], Subset[MyData])
        self.assertIsInstance(subset, Subset)
        self.assertEqual([i["label"] for i in subset], [0, 3])

    def test_pickle(self):
        # the datasets are pickled to be sent to the workers of a DataLoader
        dataset = Dataset[MyData](data=_make_data())
        restored = pickle.loads(pickle.dumps(dataset))
        self.assertEqual(restored[3]["label"], 3)

    @parameterized.expand([[DataLoader], [ThreadDataLoader]])
    def test_dataloader(self, cls):
        dataset: Dataset[MyData] = Dataset(data=_make_data())
        loader = cls[MyData](dataset, batch_size=2)
        self.assertIsInstance(loader, cls)
        batches = list(loader)
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[1]["label"].tolist(), [2, 3])
        self.assertEqual(tuple(batches[0]["img"].shape), (2, 1, 2))


if __name__ == "__main__":
    unittest.main()
