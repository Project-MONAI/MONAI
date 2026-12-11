# Copyright 2026 MONAI Consortium
#
# Regression test: sliding_window_inference must derive each output's blending
# weight map from the original importance map. The old code re-bound the shared
# `w_t` inside the per-output loop, so a second output with a different resolution
# got either a wrong (chained-interpolated) weight map or a shape-mismatch crash.

from __future__ import annotations

import unittest

import torch

from monai.inferers.utils import sliding_window_inference


class TestSlidingWindowMultiResolution(unittest.TestCase):
    def test_tuple_outputs_different_resolutions(self):
        # Spatially varying input so that incorrect Gaussian weights produce
        # different values, not just a wrong shape.
        x = torch.arange(16 * 16, dtype=torch.float32).reshape(1, 1, 16, 16) / 255

        def small(patch):
            return patch[..., :4, :4].clone()

        def full(patch):
            # Patch-specific offset: overlapping windows must predict different
            # values for the same pixel, otherwise a wrong weight map cancels
            # out in the blending/normalization ratio.
            return (patch[..., :8, :8] + patch.mean(dim=(-2, -1), keepdim=True)).clone()

        def predictor(patch):
            return small(patch), full(patch)

        kwargs = dict(roi_size=(8, 8), sw_batch_size=2, overlap=0.5, mode="gaussian")
        # Before the fix this raised RuntimeError due to w_t being 4x4 for the
        # second (8x8) output. After the fix both outputs blend correctly.
        out = sliding_window_inference(x, predictor=predictor, **kwargs)
        self.assertIsInstance(out, (tuple, list))
        # A 4x4 prediction from an 8x8 ROI keeps the 0.5 scale, so the small
        # output is 8x8; the 8x8 prediction is at ROI resolution and stays 16x16.
        self.assertEqual(tuple(out[0].shape), (1, 1, 8, 8))
        self.assertEqual(tuple(out[1].shape), (1, 1, 16, 16))
        self.assertTrue(torch.isfinite(out[0]).all())
        self.assertTrue(torch.isfinite(out[1]).all())

        # Blended values must match independent single-output inference; shape
        # and finiteness alone cannot detect a wrong (chained-interpolated) map.
        ref_small = sliding_window_inference(x, predictor=small, **kwargs)
        ref_full = sliding_window_inference(x, predictor=full, **kwargs)
        # Small floating-point differences come from a different accumulation
        # order when several outputs are blended in one pass.
        torch.testing.assert_close(out[0], ref_small, atol=2e-4, rtol=0)
        torch.testing.assert_close(out[1], ref_full, atol=2e-4, rtol=0)

    def test_dict_outputs_different_resolutions(self):
        x = torch.ones(1, 1, 16, 16)

        def predictor(patch):
            return {"small": torch.ones(patch.shape[0], 1, 4, 4), "full": torch.ones(patch.shape[0], 1, 8, 8)}

        out = sliding_window_inference(x, (8, 8), 2, predictor, overlap=0.5, mode="gaussian")
        self.assertIsInstance(out, dict)
        self.assertEqual(tuple(out["small"].shape), (1, 1, 8, 8))
        self.assertEqual(tuple(out["full"].shape), (1, 1, 16, 16))


if __name__ == "__main__":
    unittest.main()
