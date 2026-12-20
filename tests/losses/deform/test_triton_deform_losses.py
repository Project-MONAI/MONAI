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
from unittest import mock

import torch

from monai.data import MetaTensor
from monai.losses import BendingEnergyLoss, DiffusionLoss
from monai.losses import deform as deform_mod
from monai.losses._triton_deform import (
    HAS_TRITON,
    _is_triton_runtime_ready,
    triton_bending_energy_3d,
    triton_diffusion_loss_3d,
)


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON and _is_triton_runtime_ready(), "Requires CUDA and a usable Triton runtime"
)
class TestTritonDeformLosses3D(unittest.TestCase):
    """Parity and edge-case tests for the 3D Triton :class:`DiffusionLoss` and :class:`BendingEnergyLoss` backends."""

    def setUp(self) -> None:
        """Seed PyTorch RNGs deterministically before each test case."""
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    def test_diffusion_loss_3d_fwd_bwd_parity(self) -> None:
        """Compare FP32 Triton ``DiffusionLoss`` against PyTorch fallback across all normalize/reduction modes.

        Spies on ``triton_diffusion_loss_3d`` to ensure each candidate arm executes the
        Triton kernel while reference arms are forced onto the PyTorch implementation.
        """
        device = torch.device("cuda:0")
        for normalize in (False, True):
            for reduction in ("mean", "sum", "none"):
                pred = torch.randn(2, 3, 9, 11, 13, device=device, dtype=torch.float32)
                pred_tri = pred.clone().requires_grad_(True)
                pred_ref = pred.clone().requires_grad_(True)

                loss_fn = DiffusionLoss(normalize=normalize, reduction=reduction)
                with mock.patch.object(deform_mod, "triton_diffusion_loss_3d", wraps=triton_diffusion_loss_3d) as spy:
                    out_tri = loss_fn(pred_tri)
                    self.assertEqual(spy.call_count, 1)
                with mock.patch.object(deform_mod, "can_use_triton_diffusion_3d", return_value=False):
                    out_ref = loss_fn(pred_ref)

                grad_out = torch.randn_like(out_tri) if reduction == "none" else torch.tensor(1.37, device=device)
                out_tri.backward(grad_out)
                out_ref.backward(grad_out)

                self.assertEqual(out_tri.shape, out_ref.shape)
                self.assertLess((out_tri - out_ref).abs().max().item() / (out_ref.abs().max().item() + 1e-6), 1e-4)
                assert pred_tri.grad is not None and pred_ref.grad is not None
                self.assertLess(
                    (pred_tri.grad - pred_ref.grad).abs().max().item() / (pred_ref.grad.abs().max().item() + 1e-6), 1e-4
                )

    def test_bending_energy_3d_fwd_bwd_parity(self) -> None:
        """Compare FP32 Triton ``BendingEnergyLoss`` against PyTorch fallback across all normalize/reduction modes.

        Spies on ``triton_bending_energy_3d`` to ensure each candidate arm executes the
        Triton kernel while reference arms are forced onto the PyTorch implementation.
        """
        device = torch.device("cuda:0")
        for normalize in (False, True):
            for reduction in ("mean", "sum", "none"):
                pred = torch.randn(2, 3, 9, 11, 13, device=device, dtype=torch.float32)
                pred_tri = pred.clone().requires_grad_(True)
                pred_ref = pred.clone().requires_grad_(True)

                loss_fn = BendingEnergyLoss(normalize=normalize, reduction=reduction)
                with mock.patch.object(deform_mod, "triton_bending_energy_3d", wraps=triton_bending_energy_3d) as spy:
                    out_tri = loss_fn(pred_tri)
                    self.assertEqual(spy.call_count, 1)
                with mock.patch.object(deform_mod, "can_use_triton_bending_3d", return_value=False):
                    out_ref = loss_fn(pred_ref)

                grad_out = torch.randn_like(out_tri) if reduction == "none" else torch.tensor(1.37, device=device)
                out_tri.backward(grad_out)
                out_ref.backward(grad_out)

                self.assertEqual(out_tri.shape, out_ref.shape)
                self.assertLess((out_tri - out_ref).abs().max().item() / (out_ref.abs().max().item() + 1e-6), 1e-4)
                assert pred_tri.grad is not None and pred_ref.grad is not None
                self.assertLess(
                    (pred_tri.grad - pred_ref.grad).abs().max().item() / (pred_ref.grad.abs().max().item() + 1e-6), 1e-4
                )

    def test_autocast_fp16_bf16_and_default_dtype_semantics(self) -> None:
        """Verify autocast FP16 range, non-autocast FP16 overflow, BF16 Triton parity, and FP64 default dtype."""
        device = torch.device("cuda:0")

        # 1. CUDA FP16 autocast: derivative of 256 squares to finite FP32 65536 (not FP16 inf)
        for loss_cls, val, mock_fn in (
            (DiffusionLoss, 512.0, "can_use_triton_diffusion_3d"),
            (BendingEnergyLoss, 256.0, "can_use_triton_bending_3d"),
        ):
            x = torch.zeros(1, 3, 3, 3, 3, device=device, dtype=torch.float16)
            x[0, 0, 2, 1, 1] = val
            fn = loss_cls(normalize=False, reduction="sum")
            with torch.autocast("cuda", dtype=torch.float16):
                y_cand = fn(x)
                with mock.patch.object(deform_mod, mock_fn, return_value=False):
                    y_ref = fn(x)
            self.assertEqual(y_cand.dtype, y_ref.dtype)
            self.assertEqual(y_cand.dtype, torch.float32)
            self.assertAlmostEqual(y_cand.item(), 65536.0, places=2)
            self.assertEqual(y_cand.item(), y_ref.item())

            # Outside autocast, FP16 unnormalized mean matches PyTorch overflow semantics (inf)
            fn_mean = loss_cls(normalize=False, reduction="mean")
            y_noac = fn_mean(x)
            with mock.patch.object(deform_mod, mock_fn, return_value=False):
                y_noac_ref = fn_mean(x)
            self.assertEqual(y_noac.dtype, y_noac_ref.dtype)
            self.assertTrue(torch.isinf(y_noac) and torch.isinf(y_noac_ref))

        # 2. BF16 outside autocast runs Triton and matches PyTorch dtype & values
        for loss_cls, spy_name, spy_fn, mock_fn in (
            (DiffusionLoss, "triton_diffusion_loss_3d", triton_diffusion_loss_3d, "can_use_triton_diffusion_3d"),
            (BendingEnergyLoss, "triton_bending_energy_3d", triton_bending_energy_3d, "can_use_triton_bending_3d"),
        ):
            for normalize in (False, True):
                x1 = torch.randn(1, 3, 7, 9, 11, device=device, dtype=torch.bfloat16, requires_grad=True)
                x2 = x1.detach().clone().requires_grad_(True)
                fn = loss_cls(normalize=normalize, reduction="mean")
                with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                    y1 = fn(x1)
                    self.assertEqual(spy.call_count, 1)
                y1.backward()
                with mock.patch.object(deform_mod, mock_fn, return_value=False):
                    y2 = fn(x2)
                    y2.backward()
                self.assertEqual(y1.dtype, y2.dtype)
                self.assertLess((y1.float() - y2.float()).abs().item() / (y2.float().abs().item() + 1e-5), 2e-2)

        # 3. Non-float32 default dtype (float64) with normalized BendingEnergyLoss matches FP64 fallback
        orig_default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            x = torch.randn(1, 3, 5, 6, 7, device=device, dtype=torch.float32)
            fn = BendingEnergyLoss(normalize=True, reduction="mean")
            y_cand = fn(x)
            with mock.patch.object(deform_mod, "can_use_triton_bending_3d", return_value=False):
                y_ref = fn(x)
            self.assertEqual(y_cand.dtype, torch.float64)
            self.assertEqual(y_cand.dtype, y_ref.dtype)
            self.assertLess(abs(y_cand.item() - y_ref.item()), 1e-10)
        finally:
            torch.set_default_dtype(orig_default)

    def test_metatensor_determinism_empty_batch_double_bwd_and_func_grad(self) -> None:
        """Verify MetaTensor affine/meta preservation, deterministic mode, empty batches, double bwd, and ``torch.func.grad``."""
        device = torch.device("cuda:0")
        aff = torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0], dtype=torch.float64))

        for loss_cls, spy_name, spy_fn, mock_fn in (
            (DiffusionLoss, "triton_diffusion_loss_3d", triton_diffusion_loss_3d, "can_use_triton_diffusion_3d"),
            (BendingEnergyLoss, "triton_bending_energy_3d", triton_bending_energy_3d, "can_use_triton_bending_3d"),
        ):
            # 1. MetaTensor metadata & non-identity affine preservation for all reductions
            mt = MetaTensor(
                torch.randn(1, 3, 6, 7, 8, device=device, requires_grad=True), affine=aff, meta={"custom_tag": "lumir"}
            )
            for reduction in ("mean", "sum", "none"):
                with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                    out = loss_cls(normalize=True, reduction=reduction)(mt)
                    self.assertEqual(spy.call_count, 1)
                self.assertIsInstance(out, MetaTensor)
                self.assertEqual(out.meta.get("custom_tag"), "lumir")
                self.assertTrue(torch.allclose(out.affine, aff))

            # 2. Deterministic mode keeps every reduction on Triton (no atomics in the losses)
            x_det = torch.randn(1, 3, 6, 7, 8, device=device)
            prev_det = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                    loss_cls(reduction="mean")(x_det)
                    loss_cls(reduction="sum")(x_det)
                    loss_cls(reduction="none")(x_det)
                    self.assertEqual(spy.call_count, 3)
            finally:
                torch.use_deterministic_algorithms(prev_det)

            # 3. Empty batch (0, 3, 3, 3, 3) stays on PyTorch fallback without ZeroDivisionError
            x_empty = torch.empty(0, 3, 3, 3, 3, device=device, requires_grad=True)
            with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                y_empty = loss_cls(reduction="mean")(x_empty)
                self.assertEqual(spy.call_count, 0)
            y_empty.backward()
            self.assertTrue(torch.isnan(y_empty))
            assert x_empty.grad is not None
            self.assertEqual(x_empty.grad.shape, (0, 3, 3, 3, 3))

            # 4. Double backward (create_graph=True) parity against PyTorch fallback
            x_h1 = torch.randn(1, 3, 6, 7, 8, device=device, requires_grad=True)
            x_h2 = x_h1.detach().clone().requires_grad_(True)
            fn = loss_cls(normalize=True, reduction="mean")
            with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                g1_tri = torch.autograd.grad(fn(x_h1), x_h1, create_graph=True)[0]
                self.assertEqual(spy.call_count, 1)
            g2_tri = torch.autograd.grad((g1_tri**2).sum(), x_h1)[0]
            with mock.patch.object(deform_mod, mock_fn, return_value=False):
                g1_ref = torch.autograd.grad(fn(x_h2), x_h2, create_graph=True)[0]
                g2_ref = torch.autograd.grad((g1_ref**2).sum(), x_h2)[0]
            self.assertLess((g2_tri - g2_ref).abs().max().item() / (g2_ref.abs().max().item() + 1e-6), 1e-4)

            # 5. torch.func.grad parity against PyTorch fallback
            x_fg = torch.randn(1, 3, 6, 7, 8, device=device)
            with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                gf_tri = torch.func.grad(lambda t: fn(t))(x_fg)
                self.assertEqual(spy.call_count, 1)
            with mock.patch.object(deform_mod, mock_fn, return_value=False):
                gf_ref = torch.func.grad(lambda t: fn(t))(x_fg)
            self.assertLess((gf_tri - gf_ref).abs().max().item() / (gf_ref.abs().max().item() + 1e-6), 1e-4)

    @unittest.skipIf(torch.cuda.device_count() < 2, "Requires at least 2 CUDA devices")
    def test_deform_losses_non_current_cuda_device(self) -> None:
        """Verify Triton loss kernels launch on ``pred.device`` when another CUDA device is current."""
        torch.cuda.set_device(0)
        dev1 = torch.device("cuda:1")
        for loss_cls, spy_name, spy_fn in (
            (DiffusionLoss, "triton_diffusion_loss_3d", triton_diffusion_loss_3d),
            (BendingEnergyLoss, "triton_bending_energy_3d", triton_bending_energy_3d),
        ):
            x = torch.randn(1, 3, 7, 8, 9, device=dev1, requires_grad=True)
            with mock.patch.object(deform_mod, spy_name, wraps=spy_fn) as spy:
                out = loss_cls(normalize=True, reduction="mean")(x)
                self.assertEqual(spy.call_count, 1)
            out.backward()
            self.assertEqual(out.device, dev1)
            assert x.grad is not None
            self.assertEqual(x.grad.device, dev1)

    def test_losses_3d_torch_compile_grad(self) -> None:
        """Reduced-loss gradients under ``torch.compile`` match eager (they must not come back zero)."""
        device = torch.device("cuda:0")
        pred = torch.randn(1, 3, 10, 11, 12, device=device, dtype=torch.float32)
        for loss_cls in (DiffusionLoss, BendingEnergyLoss):
            for reduction in ("mean", "sum"):
                with self.subTest(loss=loss_cls.__name__, reduction=reduction):
                    loss = loss_cls(reduction=reduction)
                    x = pred.clone().requires_grad_(True)
                    (g_eager,) = torch.autograd.grad(loss(x), x)
                    torch._dynamo.reset()
                    (g_comp,) = torch.autograd.grad(torch.compile(loss, backend="aot_eager")(x), x)
                    self.assertGreater(g_eager.norm().item(), 0.0)
                    torch.testing.assert_close(g_comp, g_eager, rtol=1e-4, atol=1e-7)

    def test_losses_3d_create_graph_default_dtype_change(self) -> None:
        """Normalization factors in the ``create_graph`` backward come from forward time.

        Changing the default dtype to FP16 between forward and backward must not rebuild the
        factors in FP16 (``512**2 / 3`` and ``262144 / 3`` overflow there), matching the native
        losses, whose graph keeps the forward-time factors.
        """
        device = torch.device("cuda:0")
        cases = (
            (BendingEnergyLoss(normalize=True), (1, 3, 3, 3, 512)),
            (DiffusionLoss(normalize=True), (1, 3, 3, 3, 262144)),
        )
        for loss, shape in cases:
            with self.subTest(loss=type(loss).__name__):
                x = torch.zeros(shape, device=device, requires_grad=True)
                out = loss(x)
                previous = torch.get_default_dtype()
                torch.set_default_dtype(torch.float16)
                try:
                    (g,) = torch.autograd.grad(out, x, create_graph=True)
                finally:
                    torch.set_default_dtype(previous)
                self.assertTrue(torch.isfinite(g).all().item())

    def test_losses_3d_reduced_values_bitwise_reproducible(self) -> None:
        """Reduced loss values are bitwise identical across runs (no atomic accumulation order)."""
        device = torch.device("cuda:0")
        pred = torch.randn(2, 3, 40, 44, 48, device=device) * 2
        for loss_cls in (DiffusionLoss, BendingEnergyLoss):
            for reduction in ("mean", "sum"):
                with self.subTest(loss=loss_cls.__name__, reduction=reduction):
                    loss = loss_cls(reduction=reduction)
                    first = loss(pred)
                    for _ in range(10):
                        self.assertTrue(torch.equal(loss(pred), first))


if __name__ == "__main__":
    unittest.main()
