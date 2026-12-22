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

from monai.config import KeysCollection
from monai.transforms.traits import InvertibleTrait
from monai.transforms.transform import MapTransform

__all__ = ["ApplyPendingd", "ApplyPendingD", "ApplyPendingDict"]


class ApplyPendingd(InvertibleTrait, MapTransform):
    """
    ApplyPendingd can be inserted into a :class:`monai.transforms.Compose` (or
    ``monai.transforms.compose.execute_compose`` / ``monai.transforms.apply_transform``) execution flow in order to
    ensure resampling happens before the next transform for the specified ``keys`` (other keys keep their pending
    operations). It doesn't do anything itself, but its presence causes MONAI's transform executor to evaluate
    pending operations for the selected keys because it doesn't implement ``LazyTrait``.

    Note:
        ``ApplyPendingd`` must be executed through :class:`monai.transforms.Compose`,
        ``monai.transforms.compose.execute_compose``, or ``monai.transforms.apply_transform`` (which evaluate
        pending operations for ``keys`` even when ``lazy=False``). It will not apply pending transforms when called
        directly or used with third-party ``Compose`` classes such as ``torchvision.transforms.Compose``.

    See :class:`monai.transforms.Compose` and the :ref:`Lazy Resampling topic<lazy_resampling>` for a detailed
    explanation of the lazy resampling feature.

    Args:
        keys: the keys for tensors that should have their pending transforms executed
    """

    def __init__(self, keys: KeysCollection):
        super().__init__(keys)

    def __call__(self, data):
        return data

    def inverse(self, data):
        return data


ApplyPendingD = ApplyPendingDict = ApplyPendingd
