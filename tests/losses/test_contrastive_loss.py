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

import numpy as np
import torch
from parameterized import parameterized

from monai.losses import ContrastiveLoss

TEST_CASES = [
    [  # shape: (1, 4), (1, 4)
        {"temperature": 0.5},
        {"input": torch.tensor([[1.0, 1.0, 0.0, 0.0]]), "target": torch.tensor([[1.0, 1.0, 0.0, 0.0]])},
        0.0,
    ],
    [  # shape: (2, 4), (2, 4)
        {"temperature": 0.5},
        {
            "input": torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]),
            "target": torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]),
        },
        1.0986,
    ],
    [  # shape: (1, 4), (1, 4)
        {"temperature": 0.5},
        {
            "input": torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 0.0, 0.0]]),
            "target": torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]),
        },
        0.8719,
    ],
    [  # shape: (1, 4), (1, 4)
        {"temperature": 0.5},
        {"input": torch.tensor([[0.0, 0.0, 1.0, 1.0]]), "target": torch.tensor([[1.0, 1.0, 0.0, 0.0]])},
        0.0,
    ],
    [  # shape: (1, 4), (1, 4)
        {"temperature": 0.05},
        {"input": torch.tensor([[0.0, 0.0, 1.0, 1.0]]), "target": torch.tensor([[1.0, 1.0, 0.0, 0.0]])},
        0.0,
    ],
]

REDUCED_PRECISION_CASES = [
    (temperature, dtype) for temperature in (0.5, 0.01, 0.001) for dtype in (torch.float16, torch.bfloat16)
]

SMALL_TEMPERATURE_CANCELLATION_CASES = [
    (1e-7, torch.float32),
    (1e-8, torch.float32),
    (1e-12, torch.float64),
    (1e-50, torch.float64),
]

AUTOCAST_DTYPE_CASES = [(torch.float16,), (torch.bfloat16,)]

LOW_TEMPERATURE_CASES = [
    (temperature, dtype) for temperature in (0.01, 0.001) for dtype in (torch.float32, torch.float64)
]

REFERENCE_CASES = [
    (temperature, dtype) for temperature in (0.5, 0.05, 0.01) for dtype in (torch.float32, torch.float64)
]

CAST_EQUIVALENCE_CASES = [
    (dtype, temperature)
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    for temperature in (0.5, 0.001)
] + [(torch.float32, 1e-8), (torch.float64, 1e-8)]

OUTPUT_DTYPE_CASES = [
    (input_dtype, compute_dtype)
    for input_dtype in (torch.float32, torch.float64)
    for compute_dtype in (None, torch.float32, torch.float64)
]


class TestContrastiveLoss(unittest.TestCase):

    @parameterized.expand(REDUCED_PRECISION_CASES)
    def test_reduced_precision_loss_and_gradients(self, temperature, dtype):
        # All nonself similarities are 0.5, but the embedding gradients are nonzero.
        vectors = torch.cat([torch.ones(4, 1), torch.eye(4)], dim=1).to(dtype)
        inputs = vectors[:2].clone().requires_grad_()
        targets = vectors[2:].clone().requires_grad_()
        ref_inputs = inputs.detach().double().requires_grad_()
        ref_targets = targets.detach().double().requires_grad_()
        representations = torch.nn.functional.normalize(torch.cat([ref_inputs, ref_targets]), dim=1)
        logits = (representations @ representations.T / temperature).masked_fill(
            torch.eye(4, dtype=torch.bool), -torch.inf
        )
        expected = torch.nn.functional.cross_entropy(logits, torch.tensor([2, 3, 0, 1]))
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result.double(), expected, atol=1e-5, rtol=1e-5)
        result.backward()
        expected.backward()
        torch.testing.assert_close(inputs.grad, ref_inputs.grad.to(dtype), atol=1e-4, rtol=1e-2)
        torch.testing.assert_close(targets.grad, ref_targets.grad.to(dtype), atol=1e-4, rtol=1e-2)

    @parameterized.expand(SMALL_TEMPERATURE_CANCELLATION_CASES)
    def test_small_temperature_cancellation(self, temperature, dtype):
        inputs = torch.ones((2, 4), dtype=dtype, requires_grad=True)
        targets = torch.ones_like(inputs, requires_grad=True)
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        torch.testing.assert_close(result, result.new_tensor(math.log(3)), atol=1e-7, rtol=1e-7)
        result.backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(torch.isfinite(targets.grad).all())

    def test_float16_batch_reduction(self):
        # The mean is finite although a float16 sum of the per-anchor losses overflows.
        batch_size, temperature = 1280, 0.1
        inputs = torch.tensor([[1.0, 0.0]], dtype=torch.float16).repeat(batch_size, 1)
        result = ContrastiveLoss(temperature=temperature)(inputs, -inputs)
        expected = 2 / temperature + math.log(batch_size - 1 + batch_size * math.exp(-2 / temperature))
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, result.new_tensor(expected))

    @parameterized.expand(AUTOCAST_DTYPE_CASES)
    def test_cpu_autocast(self, dtype):
        vectors = torch.cat([torch.ones(4, 1), torch.eye(4)], dim=1).to(dtype)
        inputs = vectors[:2].clone().requires_grad_()
        targets = vectors[2:].clone().requires_grad_()
        with torch.autocast(device_type="cpu", dtype=dtype):
            result = ContrastiveLoss(temperature=0.001)(inputs, targets)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, result.new_tensor(math.log(3)))
        result.backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(torch.isfinite(targets.grad).all())

    def test_gradcheck(self):
        inputs = torch.tensor([[1.0, 0.2, -0.3], [-0.1, 0.7, 0.5]], dtype=torch.float64, requires_grad=True)
        targets = torch.tensor([[0.8, -0.4, 0.1], [0.3, 0.6, -0.2]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(ContrastiveLoss(temperature=0.1), (inputs, targets)))

    @parameterized.expand(LOW_TEMPERATURE_CASES)
    def test_identical_low_temperature(self, temperature, dtype):
        inputs = torch.ones((2, 4), dtype=dtype, requires_grad=True)
        targets = torch.ones((2, 4), dtype=dtype, requires_grad=True)
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        # Every anchor has three equally similar candidates, including its positive.
        torch.testing.assert_close(result, result.new_tensor(math.log(3)), atol=1e-4, rtol=1e-4)
        result.backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(torch.isfinite(targets.grad).all())

    @parameterized.expand(LOW_TEMPERATURE_CASES)
    def test_antipodal_low_temperature(self, temperature, dtype):
        inputs = torch.eye(2, dtype=dtype, requires_grad=True)
        targets = (-torch.eye(2, dtype=dtype)).requires_grad_()
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        # Positive similarity is -1, and both other candidates have similarity 0.
        expected = 1 / temperature + math.log(2 + math.exp(-1 / temperature))
        torch.testing.assert_close(result, result.new_tensor(expected))
        result.backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(torch.isfinite(targets.grad).all())

    @parameterized.expand(REFERENCE_CASES)
    def test_reference_loss_and_gradients(self, temperature, dtype):
        inputs = torch.tensor([[1.0, 0.2, -0.3], [-0.1, 0.7, 0.5]], dtype=dtype, requires_grad=True)
        targets = torch.tensor([[0.8, -0.4, 0.1], [0.3, 0.6, -0.2]], dtype=dtype, requires_grad=True)
        reference_inputs = inputs.detach().double().requires_grad_()
        reference_targets = targets.detach().double().requires_grad_()
        representations = torch.nn.functional.normalize(torch.cat([reference_inputs, reference_targets]), dim=1)
        logits = representations @ representations.T / temperature
        logits = logits.masked_fill(torch.eye(4, dtype=torch.bool), -torch.inf)
        # The positive for each anchor is the corresponding sample in the other view.
        expected = torch.nn.functional.cross_entropy(logits, torch.tensor([2, 3, 0, 1]))
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        torch.testing.assert_close(result.double(), expected, atol=1e-4, rtol=1e-4)
        result.backward()
        expected.backward()
        torch.testing.assert_close(inputs.grad.double(), reference_inputs.grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(targets.grad.double(), reference_targets.grad, atol=1e-4, rtol=1e-4)

    @parameterized.expand([(temperature, sign) for temperature in (0.01, 0.001) for sign in (1, -1)])
    def test_single_pair_low_temperature(self, temperature, sign):
        inputs = torch.tensor([[1.0, 0.0]], requires_grad=True)
        targets = (sign * inputs.detach()).requires_grad_()
        result = ContrastiveLoss(temperature=temperature)(inputs, targets)
        torch.testing.assert_close(result, torch.zeros_like(result))
        result.backward()
        torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs))
        torch.testing.assert_close(targets.grad, torch.zeros_like(targets))

    @parameterized.expand(TEST_CASES)
    def test_result(self, input_param, input_data, expected_val):
        contrastiveloss = ContrastiveLoss(**input_param)
        result = contrastiveloss(**input_data)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected_val, atol=1e-4, rtol=1e-4)

    def test_ill_shape(self):
        loss = ContrastiveLoss(temperature=0.5)
        with self.assertRaisesRegex(ValueError, ""):
            loss(torch.ones((1, 2, 3)), torch.ones((1, 1, 2, 3)))

    def test_with_cuda(self):
        loss = ContrastiveLoss(temperature=0.5)
        i = torch.ones((1, 10))
        j = torch.ones((1, 10))
        if torch.cuda.is_available():
            i = i.cuda()
            j = j.cuda()
        output = loss(i, j)
        np.testing.assert_allclose(output.detach().cpu().numpy(), 0.0, atol=1e-4, rtol=1e-4)

    def check_warning_rasied(self):
        with self.assertWarns(Warning):
            ContrastiveLoss(temperature=0.5, batch_size=1)


class TestContrastiveComputeDtype(unittest.TestCase):

    @parameterized.expand([(features, seed) for features in (3, 5, 17) for seed in range(8)])
    def test_identical_extreme_temperature_gradients(self, features, seed):
        generator = torch.Generator().manual_seed(seed)
        vector = torch.randn((1, features), generator=generator)
        inputs = vector.repeat(2, 1).requires_grad_()
        targets = vector.repeat(2, 1).requires_grad_()
        result = ContrastiveLoss(temperature=1e-8, compute_dtype=torch.float64)(inputs, targets)
        self.assertEqual(result.dtype, torch.float64)
        torch.testing.assert_close(result, result.new_tensor(math.log(3)))
        result.backward()
        # Each cosine is stationary at identical nonzero vectors; its mathematical gradient is zero.
        torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs), atol=1e-7, rtol=0)
        torch.testing.assert_close(targets.grad, torch.zeros_like(targets), atol=1e-7, rtol=0)

    @parameterized.expand(CAST_EQUIVALENCE_CASES)
    def test_equivalent_to_casting_inputs(self, dtype, temperature):
        vectors = torch.cat([torch.ones(4, 1), torch.eye(4)], dim=1).to(dtype)
        inputs = vectors[:2].clone().requires_grad_()
        targets = vectors[2:].clone().requires_grad_()
        original_inputs, original_targets = inputs.detach().clone(), targets.detach().clone()
        ref_inputs = inputs.detach().clone().requires_grad_()
        ref_targets = targets.detach().clone().requires_grad_()
        result = ContrastiveLoss(temperature=temperature, compute_dtype=torch.float64)(inputs, targets)
        expected = ContrastiveLoss(temperature=temperature)(ref_inputs.double(), ref_targets.double())
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        result.backward()
        expected.backward()
        torch.testing.assert_close(inputs.grad, ref_inputs.grad, atol=0, rtol=0)
        torch.testing.assert_close(targets.grad, ref_targets.grad, atol=0, rtol=0)
        torch.testing.assert_close(inputs, original_inputs, atol=0, rtol=0)
        torch.testing.assert_close(targets, original_targets, atol=0, rtol=0)
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assertTrue(torch.isfinite(targets.grad).all())

    @parameterized.expand(OUTPUT_DTYPE_CASES)
    def test_output_dtype(self, input_dtype, compute_dtype):
        inputs = torch.ones((2, 3), dtype=input_dtype)
        result = ContrastiveLoss(compute_dtype=compute_dtype)(inputs, inputs)
        self.assertEqual(result.dtype, input_dtype if compute_dtype is None else compute_dtype)

    @parameterized.expand([(None,), (torch.float32,), (torch.float64,)])
    def test_mixed_input_dtype_backward(self, compute_dtype):
        inputs = torch.tensor([[1.0, 0.2, -0.3], [-0.1, 0.7, 0.5]], requires_grad=True)
        targets = torch.tensor([[0.8, -0.4, 0.1], [0.3, 0.6, -0.2]], dtype=torch.float64, requires_grad=True)
        ref_inputs = inputs.detach().clone().requires_grad_()
        ref_targets = targets.detach().clone().requires_grad_()
        result = ContrastiveLoss(temperature=0.001, compute_dtype=compute_dtype)(inputs, targets)
        expected_dtype = torch.float64 if compute_dtype is None else compute_dtype
        expected = ContrastiveLoss(temperature=0.001)(ref_inputs.to(expected_dtype), ref_targets.to(expected_dtype))
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        result.backward()
        expected.backward()
        torch.testing.assert_close(inputs.grad, ref_inputs.grad, atol=0, rtol=0)
        torch.testing.assert_close(targets.grad, ref_targets.grad, atol=0, rtol=0)
        self.assertEqual(inputs.grad.dtype, torch.float32)
        self.assertEqual(targets.grad.dtype, torch.float64)

    @parameterized.expand([(torch.float16,), (torch.bfloat16,), (torch.int64,), (torch.bool,), ("float64",)])
    def test_invalid_compute_dtype(self, compute_dtype):
        with self.assertRaisesRegex(ValueError, "compute_dtype"):
            ContrastiveLoss(compute_dtype=compute_dtype)

    @parameterized.expand(AUTOCAST_DTYPE_CASES)
    def test_cpu_autocast_respects_compute_dtype(self, autocast_dtype):
        inputs = torch.ones((2, 3), requires_grad=True)
        targets = torch.ones_like(inputs, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=autocast_dtype):
            result = ContrastiveLoss(temperature=1e-8, compute_dtype=torch.float64)(inputs, targets)
        self.assertEqual(result.dtype, torch.float64)
        result.backward()
        torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs), atol=1e-7, rtol=0)
        torch.testing.assert_close(targets.grad, torch.zeros_like(targets), atol=1e-7, rtol=0)

    def test_singleton_high_precision(self):
        inputs = torch.tensor([[0.3, -0.7, 0.2]], requires_grad=True)
        targets = torch.tensor([[-0.4, 0.1, 0.8]], requires_grad=True)
        result = ContrastiveLoss(temperature=1e-8, compute_dtype=torch.float64)(inputs, targets)
        torch.testing.assert_close(result, torch.zeros_like(result))
        result.backward()
        torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs))
        torch.testing.assert_close(targets.grad, torch.zeros_like(targets))

    def test_legacy_arguments_preserved(self):
        with self.assertWarnsRegex(Warning, "batch_size"):
            loss = ContrastiveLoss(0.5, 2, torch.float64)
        inputs = torch.ones((2, 3))
        self.assertEqual(loss(inputs, inputs).dtype, torch.float64)


if __name__ == "__main__":
    unittest.main()
