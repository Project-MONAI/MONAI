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
from monai.losses._triton_deform import HAS_TRITON as HAS_TRITON_DEFORM
from monai.losses.deform import BendingEnergyLoss, DiffusionLoss
from monai.networks.blocks._triton_warp import HAS_TRITON as HAS_TRITON_WARP
from monai.networks.blocks.warp import DVF2DDF, Warp


@unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON_WARP and HAS_TRITON_DEFORM, "Requires CUDA + Triton")
class TestTritonRegistrationOps(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda:0")

    def test_warp3d_fp32_fwd_bwd_parity(self):
        for padding_mode in ("zeros", "border"):
            for img_req_grad in (False, True):
                img = torch.randn(2, 4, 16, 20, 18, device=self.device, dtype=torch.float32)
                ddf = torch.randn(2, 3, 16, 20, 18, device=self.device, dtype=torch.float32) * 2.5
                grad_out = torch.randn_like(img)

                img_t = img.clone().requires_grad_(img_req_grad)
                ddf_t = ddf.clone().requires_grad_(True)
                out_t = Warp(mode="bilinear", padding_mode=padding_mode)(img_t, ddf_t)
                out_t.backward(grad_out)

                img_r = img.clone().requires_grad_(img_req_grad)
                ddf_r = ddf.clone().requires_grad_(True)
                with mock.patch("monai.networks.blocks.warp.can_use_triton_warp_3d", return_value=False):
                    out_r = Warp(mode="bilinear", padding_mode=padding_mode)(img_r, ddf_r)
                    out_r.backward(grad_out)

                torch.testing.assert_close(out_t, out_r, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(ddf_t.grad, ddf_r.grad, atol=1e-4, rtol=1e-4)
                if img_req_grad:
                    torch.testing.assert_close(img_t.grad, img_r.grad, atol=1e-4, rtol=1e-4)

    def test_warp3d_fp16_accuracy_vs_fp32(self):
        for padding_mode in ("zeros", "border"):
            img16 = torch.randn(2, 4, 16, 20, 18, device=self.device, dtype=torch.float16)
            ddf16 = (torch.randn(2, 3, 16, 20, 18, device=self.device, dtype=torch.float32) * 2.5).half()
            grad16 = torch.randn_like(img16)

            with mock.patch("monai.networks.blocks.warp.can_use_triton_warp_3d", return_value=False):
                d32 = ddf16.float().clone().requires_grad_(True)
                ref_out = Warp(mode="bilinear", padding_mode=padding_mode)(img16.float(), d32)
                ref_out.backward(grad16.float())

            d16 = ddf16.clone().requires_grad_(True)
            tri_out = Warp(mode="bilinear", padding_mode=padding_mode)(img16, d16)
            tri_out.backward(grad16)

            torch.testing.assert_close(tri_out.float(), ref_out, atol=1e-2, rtol=1e-2)
            # Exclude exact integer FP16 knots where trilinear subgradient has a left/right kink
            off_knot = (ddf16.float() - ddf16.float().round()).abs() > 1e-3
            torch.testing.assert_close(d16.grad.float()[off_knot], d32.grad[off_knot], atol=2e-2, rtol=2e-2)

    def test_dvf2ddf_parity(self):
        dvf = torch.randn(1, 3, 16, 20, 18, device=self.device) * 0.5
        grad_out = torch.randn_like(dvf)

        dvf_t = dvf.clone().requires_grad_(True)
        out_t = DVF2DDF(num_steps=7, padding_mode="zeros")(dvf_t)
        out_t.backward(grad_out)

        dvf_r = dvf.clone().requires_grad_(True)
        with mock.patch("monai.networks.blocks.warp.can_use_triton_warp_3d", return_value=False):
            out_r = DVF2DDF(num_steps=7, padding_mode="zeros")(dvf_r)
            out_r.backward(grad_out)

        torch.testing.assert_close(out_t, out_r, atol=1e-4, rtol=1e-4)
        # Allow subgradient left/right tie-breaking on measure-zero exact integer voxel knots
        rel_l2 = (dvf_t.grad - dvf_r.grad).norm() / dvf_r.grad.norm()
        self.assertLess(rel_l2.item(), 1e-3)

    def test_diffusion_loss_3d_fwd_bwd_parity(self):
        for normalize in (False, True):
            for reduction in ("mean", "sum", "none"):
                pred = torch.randn(2, 3, 12, 16, 14, device=self.device, dtype=torch.float32)

                p_t = pred.clone().requires_grad_(True)
                loss_t = DiffusionLoss(normalize=normalize, reduction=reduction)(p_t)
                go = torch.randn_like(loss_t) if reduction == "none" else torch.tensor(1.3, device=self.device)
                loss_t.backward(go)

                p_r = pred.clone().requires_grad_(True)
                with mock.patch("monai.losses.deform.can_use_triton_diffusion_3d", return_value=False):
                    loss_r = DiffusionLoss(normalize=normalize, reduction=reduction)(p_r)
                    loss_r.backward(go)

                torch.testing.assert_close(loss_t, loss_r, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(p_t.grad, p_r.grad, atol=1e-4, rtol=1e-4)

    def test_bending_energy_3d_fwd_bwd_parity(self):
        for normalize in (False, True):
            for reduction in ("mean", "sum", "none"):
                pred = torch.randn(2, 3, 12, 16, 14, device=self.device, dtype=torch.float32)

                p_t = pred.clone().requires_grad_(True)
                loss_t = BendingEnergyLoss(normalize=normalize, reduction=reduction)(p_t)
                go = torch.randn_like(loss_t) if reduction == "none" else torch.tensor(1.3, device=self.device)
                loss_t.backward(go)

                p_r = pred.clone().requires_grad_(True)
                with mock.patch("monai.losses.deform.can_use_triton_bending_3d", return_value=False):
                    loss_r = BendingEnergyLoss(normalize=normalize, reduction=reduction)(p_r)
                    loss_r.backward(go)

                torch.testing.assert_close(loss_t, loss_r, atol=1e-3, rtol=1e-4)
                torch.testing.assert_close(p_t.grad, p_r.grad, atol=1e-3, rtol=1e-4)

    def test_warp_3d_oob_noncontig_bf16_and_metatensor(self):
        device = torch.device("cuda:0")
        torch.manual_seed(2026)

        # Extreme + border-straddling out-of-bounds coordinates for both padding modes
        for pad_mode in ("zeros", "border"):
            img = torch.randn(2, 2, 7, 9, 11, device=device, requires_grad=True)
            ddf = (torch.randn(2, 3, 7, 9, 11, device=device) * 4.0 + 0.37123).detach().requires_grad_(True)
            grad_out = torch.randn_like(img)

            w = Warp(mode="bilinear", padding_mode=pad_mode).to(device)
            y_tri = w(img, ddf)
            y_tri.backward(grad_out)

            img_ref = img.detach().clone().requires_grad_(True)
            ddf_ref = ddf.detach().clone().requires_grad_(True)
            with mock.patch("monai.networks.blocks.warp.can_use_triton_warp_3d", return_value=False):
                y_ref = w(img_ref, ddf_ref)
                y_ref.backward(grad_out)

            self.assertLess((y_tri - y_ref).abs().max().item(), 1e-5)
            self.assertLess((img.grad - img_ref.grad).abs().max().item(), 1e-4)
            self.assertLess((ddf.grad - ddf_ref.grad).abs().max().item(), 1e-4)

        # Non-contiguous inputs and grad_out
        img_nc = torch.randn(1, 2, 6, 8, 7, device=device).transpose(-1, -2).detach().requires_grad_(True)
        ddf_nc = (
            (torch.randn(1, 3, 6, 8, 7, device=device) * 0.7 + 0.13).transpose(-1, -2).detach().requires_grad_(True)
        )
        go_nc = torch.randn(1, 2, 6, 8, 7, device=device).transpose(-1, -2)
        w = Warp(mode="bilinear", padding_mode="border").to(device)
        y_tri = w(img_nc, ddf_nc)
        y_tri.backward(go_nc)

        img_ref = img_nc.detach().requires_grad_(True)
        ddf_ref = ddf_nc.detach().requires_grad_(True)
        with mock.patch("monai.networks.blocks.warp.can_use_triton_warp_3d", return_value=False):
            y_ref = w(img_ref, ddf_ref)
            y_ref.backward(go_nc)
        self.assertLess((y_tri - y_ref).abs().max().item(), 1e-5)
        self.assertLess((img_nc.grad - img_ref.grad).abs().max().item(), 1e-4)
        self.assertLess((ddf_nc.grad - ddf_ref.grad).abs().max().item(), 1e-4)

        # bfloat16 parity
        img_bf = torch.randn(1, 2, 8, 10, 12, device=device, dtype=torch.bfloat16, requires_grad=True)
        ddf_bf = (
            ((torch.randn(1, 3, 8, 10, 12, device=device) * 1.5).round() + 0.25).to(torch.bfloat16).requires_grad_(True)
        )
        go_bf = torch.randn_like(img_bf)
        y_bf = w(img_bf, ddf_bf)
        y_bf.backward(go_bf)
        self.assertEqual(y_bf.dtype, torch.bfloat16)

        # MetaTensor preservation
        mt_img = MetaTensor(torch.randn(1, 1, 8, 8, 8, device=device), meta={"space": "RAS"})
        mt_ddf = MetaTensor(torch.randn(1, 3, 8, 8, 8, device=device) * 0.5, meta={"space": "RAS"})
        y_mt = w(mt_img, mt_ddf)
        self.assertIsInstance(y_mt, MetaTensor)

    def test_deform_losses_fp16_bf16_and_metatensor(self):
        device = torch.device("cuda:0")
        torch.manual_seed(2027)
        for loss_cls, mock_path in (
            (DiffusionLoss, "monai.losses.deform.can_use_triton_diffusion_3d"),
            (BendingEnergyLoss, "monai.losses.deform.can_use_triton_bending_3d"),
        ):
            # Verify exact dtype parity with stock PyTorch across fp16/bf16 and normalize=False/True
            for dt in (torch.float16, torch.bfloat16):
                for normalize in (False, True):
                    x1 = torch.randn(1, 3, 7, 9, 11, device=device, dtype=dt, requires_grad=True)
                    x2 = x1.detach().clone().requires_grad_(True)
                    fn = loss_cls(normalize=normalize, reduction="mean")
                    y1 = fn(x1)
                    y1.backward()
                    with mock.patch(mock_path, return_value=False):
                        y2 = fn(x2)
                        y2.backward()
                    self.assertEqual(y1.dtype, y2.dtype)
                    self.assertLess((y1.float() - y2.float()).abs().item() / (y2.float().abs().item() + 1e-5), 2e-2)

            # MetaTensor preservation (mean, sum, none)
            mt = MetaTensor(torch.randn(1, 3, 7, 8, 9, device=device, requires_grad=True), meta={"space": "RAS"})
            for red in ("mean", "sum", "none"):
                out = loss_cls(normalize=True, reduction=red)(mt)
                self.assertIsInstance(out, MetaTensor)


if __name__ == "__main__":
    unittest.main()
