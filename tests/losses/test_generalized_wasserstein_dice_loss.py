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
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from monai.losses import GeneralizedWassersteinDiceLoss
from tests.test_utils import test_script_save


class TestGeneralizedWassersteinDiceLoss(unittest.TestCase):
    def test_bin_seg_2d(self):
        target = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])

        # add another dimension corresponding to the batch (batch size = 1 here)
        target = target.unsqueeze(0)
        pred_very_good = 1000 * F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()
        pred_very_poor = 1000 * F.one_hot(1 - target, num_classes=2).permute(0, 3, 1, 2).float()

        for weight_mode in ["default", "GDL"]:
            # initialize the loss
            loss = GeneralizedWassersteinDiceLoss(
                dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=weight_mode
            )

            # the loss for pred_very_good should be close to 0
            loss_good = float(loss.forward(pred_very_good, target))
            self.assertAlmostEqual(loss_good, 0.0, places=3)

            # same test, but with target with a class dimension
            target_4dim = target.unsqueeze(1)
            loss_good = float(loss.forward(pred_very_good, target_4dim))
            self.assertAlmostEqual(loss_good, 0.0, places=3)

            # the loss for pred_very_poor should be close to 1
            loss_poor = float(loss.forward(pred_very_poor, target))
            self.assertAlmostEqual(loss_poor, 1.0, places=3)

    def test_different_target_data_type(self):
        """
        Test if the loss is compatible with all the integer types
        for the target segmentation.
        """
        # define 2d examples
        target = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])

        # add another dimension corresponding to the batch (batch size = 1 here)
        target = target.unsqueeze(0)  # shape (1, H, W)
        pred_very_good = 1000 * F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()

        target_uint8 = target.to(torch.uint8)
        target_int8 = target.to(torch.int8)
        target_short = target.short()
        target_int = target.int()
        target_long = target.long()
        target_list = [target_uint8, target_int8, target_short, target_int, target_long]

        for w_mode in ["default", "GDL"]:
            # initialize the loss
            loss = GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode)

            # The test should pass irrespectively of the integer type used
            for t in target_list:
                # the loss for pred_very_good should be close to 0
                loss_good = float(loss.forward(pred_very_good, t))
                self.assertAlmostEqual(loss_good, 0.0, places=3)

    def test_empty_class_2d(self):
        num_classes = 2
        target = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])

        # add another dimension corresponding to the batch (batch size = 1 here)
        target = target.unsqueeze(0)
        pred_very_good = 1000 * F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
        pred_very_poor = 1000 * F.one_hot(1 - target, num_classes=num_classes).permute(0, 3, 1, 2).float()

        for w_mode in ["default", "GDL"]:
            # initialize the loss
            loss = GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode)

            # loss for pred_very_good should be close to 0
            loss_good = float(loss.forward(pred_very_good, target))
            self.assertAlmostEqual(loss_good, 0.0, places=3)

            # loss for pred_very_poor should be close to 1
            loss_poor = float(loss.forward(pred_very_poor, target))
            self.assertAlmostEqual(loss_poor, 1.0, places=3)

    def test_bin_seg_3d(self):
        # define 3d examples
        target = torch.tensor(
            [
                # raw 0
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                # raw 1
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                # raw 2
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
            ]
        )

        # add another dimension corresponding to the batch (batch size = 1 here)
        target = target.unsqueeze(0)  # shape (1, H, W, D)
        pred_very_good = 1000 * F.one_hot(target, num_classes=2).permute(0, 4, 1, 2, 3).float()
        pred_very_poor = 1000 * F.one_hot(1 - target, num_classes=2).permute(0, 4, 1, 2, 3).float()

        for w_mode in ["default", "GDL"]:
            # initialize the loss
            loss = GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode)

            # mean dice loss for pred_very_good should be close to 0
            loss_good = float(loss.forward(pred_very_good, target))
            self.assertAlmostEqual(loss_good, 0.0, places=3)

            # mean dice loss for pred_very_poor should be close to 1
            loss_poor = float(loss.forward(pred_very_poor, target))
            self.assertAlmostEqual(loss_poor, 1.0, places=3)

    def test_convergence(self):
        """
        The goal of this test is to assess if the gradient of the loss function
        is correct by testing if we can train a one layer neural network
        to segment one image.
        We verify that the loss is decreasing in almost all SGD steps.
        """
        learning_rate = 0.001
        max_iter = 50

        # define a simple 3d example
        target_seg = torch.tensor(
            [
                # raw 0
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                # raw 1
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                # raw 2
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
            ]
        )
        target_seg = torch.unsqueeze(target_seg, dim=0)
        image = 12 * target_seg + 27  # dummy image to segment
        image = image.float()
        num_classes = 2
        num_voxels = 3 * 4 * 4

        # define a model with one layer
        class OnelayerNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(num_voxels, num_voxels * num_classes)

            def forward(self, x):
                x = x.view(-1, num_voxels)
                x = self.layer(x)
                x = x.view(-1, num_classes, 3, 4, 4)
                return x

        for w_mode in ["default", "GDL"]:
            # initialise the network
            net = OnelayerNet()

            # initialize the loss
            loss = GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode)

            # initialize an optimizer
            optimizer = optim.Adam(net.parameters(), lr=learning_rate)

            # initial difference between pred and target
            pred_start = torch.argmax(net(image), dim=1)
            diff_start = torch.norm(pred_start.float() - target_seg.float())

            loss_history = []
            # train the network
            for _ in range(max_iter):
                # set the gradient to zero
                optimizer.zero_grad()

                # forward pass
                output = net(image)
                loss_val = loss(output, target_seg)

                # backward pass
                loss_val.backward()
                optimizer.step()

                # stats
                loss_history.append(loss_val.item())

            # difference between pred and target after training
            pred_end = torch.argmax(net(image), dim=1)
            diff_end = torch.norm(pred_end.float() - target_seg.float())

            # count the number of SGD steps in which the loss decreases
            num_decreasing_steps = 0
            for i in range(len(loss_history) - 1):
                if loss_history[i] > loss_history[i + 1]:
                    num_decreasing_steps += 1
            decreasing_steps_ratio = float(num_decreasing_steps) / (len(loss_history) - 1)

            # verify that the loss is decreasing for sufficiently many SGD steps
            self.assertTrue(decreasing_steps_ratio > 0.75)

            # check that the predicted segmentation has improved
            self.assertGreater(diff_start, diff_end)

    def test_batch_size_greater_than_one(self):
        """
        Regression test for https://github.com/Project-MONAI/MONAI/issues/4650
        With M=identity and batch_size > 1, the GWDL should produce the same
        per-sample loss values as with batch_size=1.
        """
        target_single = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
        target_single = target_single.unsqueeze(0)  # shape (1, H, W)
        pred_single = 1000 * F.one_hot(target_single, num_classes=2).permute(0, 3, 1, 2).float()

        # Create a batch of size 2 by repeating the same sample
        target_batch = target_single.repeat(2, 1, 1)  # shape (2, H, W)
        pred_batch = pred_single.repeat(2, 1, 1, 1)  # shape (2, C, H, W)

        for w_mode in ["default", "GDL"]:
            loss_fn = GeneralizedWassersteinDiceLoss(
                dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode, reduction="none"
            )

            loss_single = loss_fn(pred_single, target_single)
            loss_batch = loss_fn(pred_batch, target_batch)

            # Each sample in the batch should produce the same loss as the single sample
            for i in range(2):
                self.assertAlmostEqual(
                    float(loss_batch[i]),
                    float(loss_single[0]),
                    places=5,
                    msg=f"Batch loss[{i}] != single loss for weighting_mode={w_mode}",
                )

        # Also test with mean reduction using a non-trivial (poor) prediction
        # so the expected loss is not near zero
        pred_poor = 1000 * F.one_hot(1 - target_single, num_classes=2).permute(0, 3, 1, 2).float()
        pred_poor_batch = pred_poor.repeat(2, 1, 1, 1)

        for w_mode in ["default", "GDL"]:
            loss_fn = GeneralizedWassersteinDiceLoss(
                dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode, reduction="mean"
            )

            loss_single = float(loss_fn(pred_poor, target_single))
            loss_batch = float(loss_fn(pred_poor_batch, target_batch))

            # Verify the loss is non-trivial (close to 1 for poor predictions)
            self.assertGreater(loss_single, 0.5, msg=f"Expected non-trivial loss for weighting_mode={w_mode}")
            self.assertAlmostEqual(
                loss_batch,
                loss_single,
                places=5,
                msg=f"Batch mean loss != single mean loss for weighting_mode={w_mode}",
            )

    def test_batch_size_different_samples(self):
        """
        Regression test for https://github.com/Project-MONAI/MONAI/issues/4650
        Verify loss is computed correctly when batch contains different samples.
        """
        target_a = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]).unsqueeze(0)
        target_b = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]).unsqueeze(0)

        pred_a = 1000 * F.one_hot(target_a, num_classes=2).permute(0, 3, 1, 2).float()
        # Use a poor prediction for sample b so its loss is non-trivial (~1.0)
        pred_b = 1000 * F.one_hot(1 - target_b, num_classes=2).permute(0, 3, 1, 2).float()

        # Combine into a batch
        target_batch = torch.cat([target_a, target_b], dim=0)
        pred_batch = torch.cat([pred_a, pred_b], dim=0)

        for w_mode in ["default", "GDL"]:
            loss_fn = GeneralizedWassersteinDiceLoss(
                dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode=w_mode, reduction="none"
            )

            loss_a = float(loss_fn(pred_a, target_a))
            loss_b = float(loss_fn(pred_b, target_b))
            loss_batch = loss_fn(pred_batch, target_batch)

            self.assertAlmostEqual(
                float(loss_batch[0]), loss_a, places=5, msg=f"Batch loss[0] != loss_a for weighting_mode={w_mode}"
            )
            self.assertAlmostEqual(
                float(loss_batch[1]), loss_b, places=5, msg=f"Batch loss[1] != loss_b for weighting_mode={w_mode}"
            )

    def test_script(self):
        target = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])

        # add another dimension corresponding to the batch (batch size = 1 here)
        target = target.unsqueeze(0)
        pred_very_good = 1000 * F.one_hot(target, num_classes=2).permute(0, 3, 1, 2).float()

        loss = GeneralizedWassersteinDiceLoss(dist_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), weighting_mode="default")

        test_script_save(loss, pred_very_good, target)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton parity test")
    def test_cuda_triton_parity(self):
        """Verify CUDA fused Triton path matches pure-PyTorch reference in forward and backward."""
        import monai.losses.dice as dice_mod

        if not dice_mod._has_triton_wdice:
            self.skipTest("Triton is not installed")

        torch.manual_seed(0)
        configs = [
            # (B, C, spatial, weighting_mode, reduction, dtype, target_dtype)
            (2, 3, (16, 16), "default", "mean", torch.float32, torch.int64),
            (2, 3, (16, 16), "GDL", "mean", torch.float32, torch.int64),
            (2, 4, (8, 8, 8), "default", "sum", torch.float32, torch.int32),
            (2, 4, (8, 8, 8), "GDL", "none", torch.float32, torch.uint8),
            (2, 14, (8, 8, 8), "GDL", "mean", torch.float32, torch.int64),
            (1, 24, (6, 6, 6), "default", "mean", torch.float32, torch.int64),
            (1, 24, (6, 6, 6), "GDL", "mean", torch.float32, torch.int64),
            (2, 4, (8, 8, 8), "default", "mean", torch.float64, torch.int64),
            (2, 4, (8, 8, 8), "GDL", "mean", torch.float64, torch.int64),
            (1, 24, (6, 6, 6), "GDL", "mean", torch.float64, torch.int64),
            (2, 4, (8, 8, 8), "default", "mean", torch.float16, torch.int64),
            (2, 4, (8, 8, 8), "GDL", "mean", torch.bfloat16, torch.int64),
        ]

        for b, c, spatial, w_mode, red, dtype, tgt_dtype in configs:
            dist_m = np.ones((c, c), dtype=np.float32)
            np.fill_diagonal(dist_m, 0.0)
            for i in range(1, c):
                for j in range(1, c):
                    if i != j:
                        dist_m[i, j] = 0.25 + 0.5 * (abs(i - j) / max(1, c - 1))

            loss_fn = GeneralizedWassersteinDiceLoss(dist_matrix=dist_m, weighting_mode=w_mode, reduction=red)
            x_base = torch.randn((b, c, *spatial), device="cuda", dtype=dtype)
            y = torch.randint(0, c, (b, *spatial), device="cuda", dtype=torch.long).to(tgt_dtype)

            x_ref = x_base.detach().clone().requires_grad_(True)
            orig_flag = dice_mod._has_triton_wdice
            dice_mod._has_triton_wdice = False
            try:
                l_ref = loss_fn(x_ref, y)
                (l_ref.sum() if red == "none" else l_ref).backward()
            finally:
                dice_mod._has_triton_wdice = orig_flag

            x_tri = x_base.detach().clone().requires_grad_(True)
            l_tri = loss_fn(x_tri, y)
            (l_tri.sum() if red == "none" else l_tri).backward()

            self.assertEqual(l_tri.dtype, l_ref.dtype)
            self.assertEqual(x_tri.grad.dtype, x_ref.grad.dtype)
            tol = 1e-12 if dtype == torch.float64 else (1e-5 if dtype == torch.float32 else 5e-3)
            self.assertLessEqual(
                float((l_tri.double() - l_ref.double()).abs().max().item()),
                tol,
                msg=f"Forward mismatch for C={c}, mode={w_mode}, red={red}, dtype={dtype}",
            )
            self.assertLessEqual(
                float((x_tri.grad.double() - x_ref.grad.double()).abs().max().item()),
                tol,
                msg=f"Backward mismatch for C={c}, mode={w_mode}, red={red}, dtype={dtype}",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton edge-case tests")
    def test_cuda_triton_edge_cases(self):
        """Verify inference_mode matrix, numpy mutation isolation, double precision, -inf prefix, OOB labels, and create_graph."""
        import monai.losses.dice as dice_mod

        if not dice_mod._has_triton_wdice:
            self.skipTest("Triton is not installed")

        def _run_ref(loss_fn, inp, tgt):
            orig_flag = dice_mod._has_triton_wdice
            dice_mod._has_triton_wdice = False
            try:
                return loss_fn(inp, tgt)
            finally:
                dice_mod._has_triton_wdice = orig_flag

        # 1. Inference-mode distance matrix (no _version access error)
        with torch.inference_mode():
            inf_m = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
        loss_inf = GeneralizedWassersteinDiceLoss(dist_matrix=inf_m)
        x_small = torch.randn((1, 2, 4, 4), device="cuda", dtype=torch.float32)
        y_small = torch.randint(0, 2, (1, 4, 4), device="cuda", dtype=torch.int64)
        self.assertAlmostEqual(float(loss_inf(x_small, y_small)), float(_run_ref(loss_inf, x_small, y_small)), places=5)

        # 2. Mutating caller-owned NumPy distance matrix must not desync cached CUDA copy
        np_m = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.5], [1.0, 0.5, 0.0]], dtype=np.float32)
        loss_np = GeneralizedWassersteinDiceLoss(dist_matrix=np_m)
        x3 = torch.randn((1, 3, 4, 4), device="cuda", dtype=torch.float32)
        y3 = torch.randint(0, 3, (1, 4, 4), device="cuda", dtype=torch.int64)
        l_before = float(loss_np(x3, y3))
        np_m[1, 2] = 0.0
        np_m[2, 1] = 0.0
        l_after = float(loss_np(x3, y3))
        l_after_ref = float(_run_ref(loss_np, x3, y3))
        self.assertAlmostEqual(l_after, l_before, places=6)
        self.assertAlmostEqual(l_after, l_after_ref, places=5)

        # 3. Promoted float64 precision when dist_matrix is float64 and logits are float32
        dist_f64 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
        loss_f64 = GeneralizedWassersteinDiceLoss(dist_matrix=dist_f64, smooth_nr=1e-50, smooth_dr=1e-50)
        x_extreme = torch.tensor([[[1000.0], [0.0]]], device="cuda", dtype=torch.float32)
        y_zero = torch.tensor([[0]], device="cuda", dtype=torch.int64)
        out_f64 = loss_f64(x_extreme, y_zero)
        ref_f64 = _run_ref(loss_f64, x_extreme, y_zero)
        self.assertFalse(torch.isnan(out_f64).any())
        self.assertAlmostEqual(float(out_f64), float(ref_f64), places=12)

        # 4. Leading -inf logits in streaming kernels (C=24)
        c_stream = 24
        dist_24 = np.ones((c_stream, c_stream), dtype=np.float32)
        np.fill_diagonal(dist_24, 0.0)
        for mode in ("default", "GDL"):
            loss_24 = GeneralizedWassersteinDiceLoss(dist_matrix=dist_24, weighting_mode=mode)
            x_inf = torch.zeros((1, c_stream, 4, 4), device="cuda", dtype=torch.float32)
            x_inf[:, 0, :, :] = float("-inf")
            x_inf[:, 1, :, :] = float("-inf")
            y_24 = torch.randint(0, c_stream, (1, 4, 4), device="cuda", dtype=torch.int64)

            x_tri = x_inf.clone().requires_grad_(True)
            l_tri = loss_24(x_tri, y_24)
            l_tri.backward()

            x_ref = x_inf.clone().requires_grad_(True)
            l_ref = _run_ref(loss_24, x_ref, y_24)
            l_ref.backward()

            self.assertFalse(torch.isnan(l_tri).any())
            self.assertFalse(torch.isnan(x_tri.grad).any())
            self.assertAlmostEqual(float(l_tri.detach()), float(l_ref.detach()), places=5)
            self.assertLessEqual(float((x_tri.grad - x_ref.grad).abs().max().item()), 1e-5)

        # 5. Out-of-bounds target labels (including int64 2**32 that would wrap in int32)
        for bad_val in (2**32, -1, 3):
            y_bad = torch.tensor([[[bad_val, 0], [1, 2]]], device="cuda", dtype=torch.int64)
            x_ok = torch.randn((1, 3, 2, 2), device="cuda", dtype=torch.float32)
            with self.assertRaises(IndexError):
                loss_np(x_ok, y_bad)

        # 6. Higher-order gradients (create_graph=True / Hessian-vector product)
        for mode in ("default", "GDL"):
            loss_ho = GeneralizedWassersteinDiceLoss(dist_matrix=dist_f64.float(), weighting_mode=mode)
            v = torch.randn((1, 2, 4, 4), device="cuda", dtype=torch.float32)

            x_tri = x_small.detach().clone().requires_grad_(True)
            l_tri = loss_ho(2.0 * x_tri, y_small)
            (g_tri,) = torch.autograd.grad(l_tri, x_tri, create_graph=True)
            self.assertTrue(g_tri.requires_grad)
            (hvp_tri,) = torch.autograd.grad((g_tri * v).sum(), x_tri)

            x_ref = x_small.detach().clone().requires_grad_(True)
            l_ref = _run_ref(loss_ho, 2.0 * x_ref, y_small)
            (g_ref,) = torch.autograd.grad(l_ref, x_ref, create_graph=True)
            (hvp_ref,) = torch.autograd.grad((g_ref * v).sum(), x_ref)

            self.assertLessEqual(float((g_tri - g_ref).abs().max().item()), 1e-5)
            self.assertLessEqual(float((hvp_tri - hvp_ref).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
