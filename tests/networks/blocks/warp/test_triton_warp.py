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
from monai.networks.blocks import DVF2DDF, Warp
from monai.networks.blocks import warp as warp_mod
from monai.networks.blocks._triton_warp import HAS_TRITON, _is_triton_runtime_ready, triton_warp_3d


@unittest.skipUnless(
    torch.cuda.is_available() and HAS_TRITON and _is_triton_runtime_ready(), "Requires CUDA and a usable Triton runtime"
)
class TestTritonWarp3D(unittest.TestCase):
    """Parity and edge-case tests for the optional 3D Triton :class:`Warp` backend."""

    def setUp(self) -> None:
        """Seed PyTorch RNGs deterministically before each test case."""
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

    def test_warp_3d_fwd_bwd_parity(self) -> None:
        """Compare FP32 Triton ``Warp`` against native PyTorch ``grid_sample``.

        Verifies forward values, image gradients (when requested), and DDF gradients
        across ``zeros`` and ``border`` padding modes with ``USE_COMPILED=False``,
        asserting that the candidate arm invokes ``triton_warp_3d``.
        """
        device = torch.device("cuda:0")
        for padding_mode in ("zeros", "border"):
            for img_req_grad in (False, True):
                img = torch.randn(2, 3, 12, 14, 16, device=device, dtype=torch.float32)
                ddf = torch.randn(2, 3, 12, 14, 16, device=device, dtype=torch.float32) * 1.5
                grad_out = torch.randn_like(img)

                img_tri = img.clone().requires_grad_(img_req_grad)
                ddf_tri = ddf.clone().requires_grad_(True)
                img_ref = img.clone().requires_grad_(img_req_grad)
                ddf_ref = ddf.clone().requires_grad_(True)

                with mock.patch.object(warp_mod, "USE_COMPILED", False):
                    warp_layer = Warp(mode="bilinear", padding_mode=padding_mode).to(device)
                    with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                        out_tri = warp_layer(img_tri, ddf_tri)
                        self.assertEqual(spy.call_count, 1)
                    out_tri.backward(grad_out)

                    with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                        out_ref = warp_layer(img_ref, ddf_ref)
                        out_ref.backward(grad_out)

                self.assertLess((out_tri - out_ref).abs().max().item(), 1e-5)
                assert ddf_tri.grad is not None and ddf_ref.grad is not None
                self.assertLess((ddf_tri.grad - ddf_ref.grad).abs().max().item(), 1e-4)
                if img_req_grad:
                    assert img_tri.grad is not None and img_ref.grad is not None
                    self.assertLess((img_tri.grad - img_ref.grad).abs().max().item(), 1e-4)

    def test_warp_3d_fp16_and_bf16_parity(self) -> None:
        """Compare FP16 and BF16 Triton ``Warp`` against FP32 native PyTorch reference.

        Evaluates exact FP16/BF16-representable inputs and excludes exact integer
        voxel knots from DDF gradient comparisons because ``F.grid_sample``'s
        ``2/(dim-1)-1`` round-trip can flip left vs. right subgradients at knots.
        """
        device = torch.device("cuda:0")
        for dtype, fwd_tol, grad_tol in ((torch.float16, 2e-2, 5e-2), (torch.bfloat16, 5e-2, 8e-2)):
            img_lp = torch.randn(1, 2, 10, 12, 14, device=device, dtype=dtype)
            ddf_lp = ((torch.randn(1, 3, 10, 12, 14, device=device) * 1.5).round() + 0.25).to(dtype)
            grad_lp = torch.randn_like(img_lp)

            img_t = img_lp.clone().requires_grad_(True)
            ddf_t = ddf_lp.clone().requires_grad_(True)
            img_32 = img_lp.float().requires_grad_(True)
            ddf_32 = ddf_lp.float().requires_grad_(True)

            with mock.patch.object(warp_mod, "USE_COMPILED", False):
                warp_layer = Warp(mode="bilinear", padding_mode="border").to(device)
                with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                    out_t = warp_layer(img_t, ddf_t)
                    self.assertEqual(spy.call_count, 1)
                out_t.backward(grad_lp)

                with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                    out_32 = warp_layer(img_32, ddf_32)
                    out_32.backward(grad_lp.float())

            self.assertEqual(out_t.dtype, dtype)
            self.assertLess((out_t.float() - out_32).abs().max().item(), fwd_tol)
            assert img_t.grad is not None and img_32.grad is not None
            assert ddf_t.grad is not None and ddf_32.grad is not None
            self.assertLess((img_t.grad.float() - img_32.grad).abs().max().item(), grad_tol)
            # Exclude exact integer voxel knots where piecewise-linear subgradients are discontinuous.
            non_knot = (ddf_32.detach() - ddf_32.detach().round()).abs() > 1e-2
            self.assertLess((ddf_t.grad.float() - ddf_32.grad)[non_knot].abs().max().item(), grad_tol)

    def test_warp_3d_border_face_zero_ddf_grad(self) -> None:
        """Verify border-face coordinates yield zero DDF gradient under ``border`` padding.

        Matches PyTorch's ``clip_coordinates_set_grad``, which treats coordinates on
        ``0`` and ``dim - 1`` as out-of-bounds for the displacement derivative.
        """
        device = torch.device("cuda:0")
        img = torch.zeros(1, 1, 2, 2, 2, device=device)
        img[0, 0, 1, :, :] = 1.0
        ddf_tri = torch.zeros(1, 3, 2, 2, 2, device=device, requires_grad=True)
        ddf_ref = torch.zeros(1, 3, 2, 2, 2, device=device, requires_grad=True)

        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            warp_layer = Warp(mode="bilinear", padding_mode="border").to(device)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                warp_layer(img, ddf_tri).sum().backward()
                self.assertEqual(spy.call_count, 1)
            with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                warp_layer(img, ddf_ref).sum().backward()

        assert ddf_tri.grad is not None and ddf_ref.grad is not None
        self.assertEqual(ddf_tri.grad.abs().max().item(), 0.0)
        self.assertEqual((ddf_tri.grad - ddf_ref.grad).abs().max().item(), 0.0)

    def test_dvf2ddf_3d_fwd_bwd_parity(self) -> None:
        """Compare 7-step scaling-and-squaring :class:`DVF2DDF` against native PyTorch."""
        device = torch.device("cuda:0")
        dvf = torch.randn(1, 3, 12, 14, 16, device=device, dtype=torch.float32) * 0.5
        grad_out = torch.randn_like(dvf)

        dvf_tri = dvf.clone().requires_grad_(True)
        dvf_ref = dvf.clone().requires_grad_(True)

        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            dvf2ddf = DVF2DDF(num_steps=7).to(device)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                out_tri = dvf2ddf(dvf_tri)
                self.assertEqual(spy.call_count, 7)
            out_tri.backward(grad_out)

            with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                out_ref = dvf2ddf(dvf_ref)
                out_ref.backward(grad_out)

        self.assertLess((out_tri - out_ref).abs().max().item(), 1e-4)
        assert dvf_tri.grad is not None and dvf_ref.grad is not None
        rel_grad = (dvf_tri.grad - dvf_ref.grad).norm().item() / (dvf_ref.grad.norm().item() + 1e-8)
        self.assertLess(rel_grad, 1e-3)

    def test_dvf2ddf_3d_create_graph_parity(self) -> None:
        """``create_graph=True`` gradients through :class:`DVF2DDF` match native ``grid_sample``.

        DVF2DDF passes the same tensor as ``image`` and ``ddf``; the differentiable reference VJP
        must not return the total derivative in both input slots (which would double-count it).
        """
        device = torch.device("cuda:0")
        dvf = torch.randn(1, 3, 8, 9, 10, device=device, dtype=torch.float32) * 0.5
        grads = []
        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            dvf2ddf = DVF2DDF(num_steps=2).to(device)
            for use_triton in (True, False):
                x = dvf.clone().requires_grad_(True)
                if use_triton:
                    with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                        out = dvf2ddf(x)
                        self.assertEqual(spy.call_count, 2)
                else:
                    with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                        out = dvf2ddf(x)
                (g,) = torch.autograd.grad(out.square().sum(), x, create_graph=True)
                grads.append(g.detach())
        rel = (grads[0] - grads[1]).norm().item() / (grads[1].norm().item() + 1e-8)
        self.assertLess(rel, 1e-3)

    def test_warp_3d_oob_noncontig_metatensor_and_transforms(self) -> None:
        """Test OOB displacements, non-contiguous tensors, MetaTensor, empty batch, double bwd, and ``torch.func``."""
        device = torch.device("cuda:0")
        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            # 1. Extreme & border-straddling out-of-bounds coordinates
            for pad_mode in ("zeros", "border"):
                img = torch.randn(2, 2, 7, 9, 11, device=device, requires_grad=True)
                ddf = (torch.randn(2, 3, 7, 9, 11, device=device) * 4.0 + 0.37123).detach().requires_grad_(True)
                grad_out = torch.randn_like(img)
                warp_layer = Warp(mode="bilinear", padding_mode=pad_mode).to(device)
                with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                    y_tri = warp_layer(img, ddf)
                    self.assertEqual(spy.call_count, 1)
                y_tri.backward(grad_out)

                img_ref = img.detach().clone().requires_grad_(True)
                ddf_ref = ddf.detach().clone().requires_grad_(True)
                with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                    y_ref = warp_layer(img_ref, ddf_ref)
                    y_ref.backward(grad_out)

                self.assertLess((y_tri - y_ref).abs().max().item(), 1e-5)
                assert img.grad is not None and img_ref.grad is not None
                assert ddf.grad is not None and ddf_ref.grad is not None
                self.assertLess((img.grad - img_ref.grad).abs().max().item(), 1e-4)
                self.assertLess((ddf.grad - ddf_ref.grad).abs().max().item(), 1e-4)

            # 2. Non-contiguous inputs and grad_out
            img_nc = torch.randn(1, 2, 6, 8, 7, device=device).transpose(-1, -2).detach().requires_grad_(True)
            ddf_nc = (
                (torch.randn(1, 3, 6, 8, 7, device=device) * 0.7 + 0.13).transpose(-1, -2).detach().requires_grad_(True)
            )
            go_nc = torch.randn(1, 2, 6, 8, 7, device=device).transpose(-1, -2)
            warp_layer = Warp(mode="bilinear", padding_mode="border").to(device)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                y_tri = warp_layer(img_nc, ddf_nc)
                self.assertEqual(spy.call_count, 1)
            y_tri.backward(go_nc)

            img_ref = img_nc.detach().requires_grad_(True)
            ddf_ref = ddf_nc.detach().requires_grad_(True)
            with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                y_ref = warp_layer(img_ref, ddf_ref)
                y_ref.backward(go_nc)
            self.assertLess((y_tri - y_ref).abs().max().item(), 1e-5)
            assert img_nc.grad is not None and img_ref.grad is not None
            assert ddf_nc.grad is not None and ddf_ref.grad is not None
            self.assertLess((img_nc.grad - img_ref.grad).abs().max().item(), 1e-4)
            self.assertLess((ddf_nc.grad - ddf_ref.grad).abs().max().item(), 1e-4)

            # 3. MetaTensor preservation with custom metadata and non-identity affine
            aff = torch.diag(torch.tensor([2.0, 3.0, 4.0, 1.0], dtype=torch.float64))
            mt_img = MetaTensor(torch.randn(1, 1, 8, 8, 8, device=device), affine=aff, meta={"space": "RAS"})
            mt_ddf = MetaTensor(torch.randn(1, 3, 8, 8, 8, device=device) * 0.5, affine=aff, meta={"space": "RAS"})
            y_mt = warp_layer(mt_img, mt_ddf)
            self.assertIsInstance(y_mt, MetaTensor)
            self.assertEqual(y_mt.meta.get("space"), "RAS")
            self.assertTrue(torch.allclose(y_mt.affine, aff))

            # 4. Empty batch falls back cleanly to PyTorch (preserving its RuntimeError)
            img_empty = torch.empty(0, 2, 4, 4, 4, device=device, requires_grad=True)
            ddf_empty = torch.empty(0, 3, 4, 4, 4, device=device, requires_grad=True)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                with self.assertRaises(RuntimeError):
                    warp_layer(img_empty, ddf_empty)
                self.assertEqual(spy.call_count, 0)

            # 5. torch.func.grad parity against PyTorch native grid_sample
            im_h = torch.randn(1, 1, 6, 6, 6, device=device)
            dd_h = torch.randn(1, 3, 6, 6, 6, device=device) * 0.5 + 0.13
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                gf_tri = torch.func.grad(lambda d: warp_layer(im_h, d).sum())(dd_h)
                self.assertEqual(spy.call_count, 1)
            with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                gf_ref = torch.func.grad(lambda d: warp_layer(im_h, d).sum())(dd_h)
            self.assertLess((gf_tri - gf_ref).abs().max().item(), 1e-4)

    @unittest.skipIf(torch.cuda.device_count() < 2, "Requires at least 2 CUDA devices")
    def test_warp_3d_non_current_cuda_device(self) -> None:
        """Verify Triton ``Warp`` launches on ``image.device`` when another CUDA device is current."""
        torch.cuda.set_device(0)
        dev1 = torch.device("cuda:1")
        img = torch.randn(1, 2, 8, 8, 8, device=dev1, requires_grad=True)
        ddf = (torch.randn(1, 3, 8, 8, 8, device=dev1) * 0.5 + 0.13).detach().requires_grad_(True)
        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            warp_layer = Warp(mode="bilinear", padding_mode="border").to(dev1)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                out = warp_layer(img, ddf)
                self.assertEqual(spy.call_count, 1)
            out.sum().backward()
        assert img.grad is not None and ddf.grad is not None
        self.assertEqual(out.device, dev1)
        self.assertEqual(img.grad.device, dev1)
        self.assertEqual(ddf.grad.device, dev1)

    def test_dvf2ddf_3d_torch_compile_grad(self) -> None:
        """Gradients through :class:`DVF2DDF` under ``torch.compile`` match eager.

        DVF2DDF passes one tensor as both ``image`` and ``ddf``; compiled autograd must still
        combine both input slots' gradients.
        """
        device = torch.device("cuda:0")
        dvf = torch.randn(1, 3, 8, 9, 10, device=device, dtype=torch.float32) * 0.5
        with mock.patch.object(warp_mod, "USE_COMPILED", False):
            dvf2ddf = DVF2DDF(num_steps=2).to(device)

            def fn(x: torch.Tensor) -> torch.Tensor:
                return dvf2ddf(x).square().sum()

            x = dvf.clone().requires_grad_(True)
            with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                (g_eager,) = torch.autograd.grad(fn(x), x)
                self.assertEqual(spy.call_count, 2)
            torch._dynamo.reset()
            (g_comp,) = torch.autograd.grad(torch.compile(fn, backend="aot_eager")(x), x)
        torch.testing.assert_close(g_comp, g_eager, rtol=1e-4, atol=1e-6)

    def test_torch_compile_cold_probe_no_graph_break(self) -> None:
        """A cold runtime probe must not graph-break under ``torch.compile``.

        The break fragmented the compiled graph, and ``mode="reduce-overhead"`` (CUDA graphs)
        then replayed the fragments with wrong gradients.
        """
        from monai.losses import BendingEnergyLoss
        from monai.losses import _triton_deform as tdeform
        from monai.networks.blocks import _triton_warp as twarp

        device = torch.device("cuda:0")
        x = (torch.randn(1, 3, 8, 9, 10, device=device) * 0.5).requires_grad_(True)
        mov = torch.rand(1, 1, 8, 9, 10, device=device)

        with (
            mock.patch.object(warp_mod, "USE_COMPILED", False),
            mock.patch.object(twarp, "_TRITON_RUNTIME_READY", None),
            mock.patch.object(tdeform, "_TRITON_RUNTIME_READY", None),
        ):
            dvf2ddf, warp, bending = DVF2DDF(num_steps=2), Warp(), BendingEnergyLoss()

            def fn(dvf: torch.Tensor) -> torch.Tensor:
                ddf = dvf2ddf(dvf)
                return warp(mov, ddf).sum() + bending(ddf)

            torch._dynamo.reset()
            explained = torch._dynamo.explain(fn)(x)
        self.assertEqual(explained.graph_break_count, 0, explained.break_reasons)

    def test_warp_3d_deterministic_enabled_after_forward(self) -> None:
        """Deterministic mode turned on between forward and backward is honoured at backward time.

        The Triton image gradient uses atomics, so backward defers to native ``grid_sample``:
        it raises by default, and with ``warn_only=True`` it warns and returns native gradients.
        """
        device = torch.device("cuda:0")
        img0 = torch.rand(1, 2, 8, 9, 10, device=device)
        ddf0 = torch.randn(1, 3, 8, 9, 10, device=device) * 1.5
        prev, prev_warn = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        try:
            with mock.patch.object(warp_mod, "USE_COMPILED", False):
                warp = Warp(padding_mode="zeros")
                img, ddf = img0.clone().requires_grad_(True), ddf0.clone().requires_grad_(True)
                torch.use_deterministic_algorithms(False)
                with mock.patch.object(warp_mod, "triton_warp_3d", wraps=triton_warp_3d) as spy:
                    out = warp(img, ddf)
                    self.assertEqual(spy.call_count, 1)
                torch.use_deterministic_algorithms(True)
                with self.assertRaisesRegex(RuntimeError, "deterministic"):
                    torch.autograd.grad(out.sum(), (img, ddf))

                torch.use_deterministic_algorithms(False)
                out = warp(img, ddf)
                torch.use_deterministic_algorithms(True, warn_only=True)
                with self.assertWarnsRegex(UserWarning, "deterministic"):
                    g_img, g_ddf = torch.autograd.grad(out.sum(), (img, ddf))
                with mock.patch.object(warp_mod, "can_use_triton_warp_3d", return_value=False):
                    ref = warp(img, ddf)
                    r_img, r_ddf = torch.autograd.grad(ref.sum(), (img, ddf))
            torch.testing.assert_close(g_img, r_img, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(g_ddf, r_ddf, rtol=1e-4, atol=1e-5)
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=prev_warn)


if __name__ == "__main__":
    unittest.main()
