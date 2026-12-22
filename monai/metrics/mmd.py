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

from collections.abc import Callable

import torch

from monai.metrics.metric import Metric


class MMDMetric(Metric):
    """
    Maximum Mean Discrepancy (MMD) is a kernel-based measure of how different two distributions are. A smaller
    value means the two distributions are closer. This metric returns the unbiased estimate of MMD squared. The
    true MMD is never negative, but this estimate can go below zero, for example when both sets of samples come
    from the same distribution.

    Gretton, A., et al., 2012. A kernel two-sample test. The Journal of Machine Learning Research, 13(1), pp.723-773.

    Args:
        y_mapping: Callable to transform the y tensors before computing the metric. It is usually a Gaussian or Laplace
            filter, but it can be any function that takes a tensor as input and returns a tensor as output such as a
            feature extractor or an Identity function, e.g. `y_mapping = lambda x: x.square()`. It is applied before
            `kernel`.
        kernel: Callable that gets two batches of flattened samples with shapes (m, d) and (n, d) and returns the
            (m, n) matrix of kernel values. If None (default), the linear kernel `k(a, b) = <a, b>` is used. Then the
            metric is the squared distance between the mean vectors of `y` and `y_pred` (after `y_mapping` and
            flattening), estimated without bias. For a Gaussian kernel with bandwidth `sigma` (a positive float you
            choose), use `kernel = lambda a, b: torch.exp(-torch.cdist(a, b).square() / (2 * sigma**2))`. With a
            Gaussian kernel, the true MMD is zero only when the two distributions are the same.
    """

    def __init__(
        self,
        y_mapping: Callable | None = None,
        kernel: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.y_mapping = y_mapping
        self.kernel = kernel

    def __call__(self, y: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        return compute_mmd(y, y_pred, self.y_mapping, self.kernel)


def compute_mmd(
    y: torch.Tensor,
    y_pred: torch.Tensor,
    y_mapping: Callable | None,
    kernel: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """
    Args:
        y: first sample (e.g., the reference image). Its shape is (B,C,W,H) for 2D data and (B,C,W,H,D) for 3D.
        y_pred: second sample (e.g., the reconstructed image). It has similar shape as y.
        y_mapping: Callable to transform the y tensors before computing the metric.
        kernel: Callable that gets two batches of flattened samples with shapes (m, d) and (n, d) and returns the
            (m, n) matrix of kernel values. If None, the linear kernel is used. See :py:class:`monai.metrics.MMDMetric`.
    """
    if y_pred.shape[0] == 1 or y.shape[0] == 1:
        raise ValueError("MMD metric requires at least two samples in y and y_pred.")

    if y_mapping is not None:
        y = y_mapping(y)
        y_pred = y_mapping(y_pred)

    if y_pred.shape != y.shape:
        raise ValueError(
            "y_pred and y shapes dont match after being processed "
            f"by their transforms, received y_pred: {y_pred.shape} and y: {y.shape}"
        )

    for d in range(len(y.shape) - 1, 1, -1):
        y = y.squeeze(dim=d)
        y_pred = y_pred.squeeze(dim=d)

    y = y.view(y.shape[0], -1)
    y_pred = y_pred.view(y_pred.shape[0], -1)

    if kernel is None:
        kernel = _linear_kernel

    y_y = kernel(y, y)
    y_pred_y_pred = kernel(y_pred, y_pred)
    y_pred_y = kernel(y_pred, y)

    m = y.shape[0]
    n = y_pred.shape[0]

    # Ref. 1 Eq. 3 (found under Lemma 6)
    # term 1
    c1 = 1 / (m * (m - 1))
    a = torch.sum(y_y - torch.diag(torch.diagonal(y_y)))

    # term 2
    c2 = 1 / (n * (n - 1))
    b = torch.sum(y_pred_y_pred - torch.diag(torch.diagonal(y_pred_y_pred)))

    # term 3
    c3 = 2 / (m * n)
    c = torch.sum(y_pred_y)

    mmd = c1 * a + c2 * b - c3 * c
    return mmd


def _linear_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, b.t())
