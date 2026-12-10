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

import torch
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss

from monai.networks.layers import separable_filtering
from monai.utils import LossReduction
from monai.utils.module import look_up_option


def make_rectangular_kernel(kernel_size: int) -> torch.Tensor:
    return torch.ones(kernel_size)


def make_triangular_kernel(kernel_size: int) -> torch.Tensor:
    fsize = (kernel_size + 1) // 2
    if fsize % 2 == 0:
        fsize -= 1
    f = torch.ones((1, 1, fsize), dtype=torch.float).div(fsize)
    padding = (kernel_size - fsize) // 2 + fsize // 2
    return F.conv1d(f, f, padding=padding).reshape(-1)


def make_gaussian_kernel(kernel_size: int) -> torch.Tensor:
    sigma = kernel_size / 3.0
    half = kernel_size // 2
    x = torch.arange(-half, half + 1, dtype=torch.float)
    kernel = torch.exp(-0.5 / (sigma * sigma) * x**2)
    return kernel


kernel_dict = {
    "rectangular": make_rectangular_kernel,
    "triangular": make_triangular_kernel,
    "gaussian": make_gaussian_kernel,
}


class LocalNormalizedCrossCorrelationLoss(_Loss):
    """
    Local squared zero-normalized cross-correlation.

    The loss is based on a moving kernel/window over the y_true/y_pred,
    within the window the square of zncc is calculated.
    The kernel can be a rectangular / triangular / gaussian window.
    The final loss is the averaged loss over all windows.

    Adapted from:
        https://github.com/voxelmorph/voxelmorph/blob/legacy/src/losses.py
        DeepReg (https://github.com/DeepRegNet/DeepReg)

    Args:
        spatial_dims: number of spatial dimensions, {``1``, ``2``, ``3``}. Defaults to 3.
        kernel_size: kernel spatial size, must be odd.
        kernel_type: {``"rectangular"``, ``"triangular"``, ``"gaussian"``}. Defaults to ``"rectangular"``.
        reduction: {``"none"``, ``"mean"``, ``"sum"``}
            Specifies the reduction to apply to the output. Defaults to ``"mean"``.

            - ``"none"``: no reduction will be applied.
            - ``"mean"``: the sum of the output will be divided by the number of elements in the output.
            - ``"sum"``: the output will be summed.
        smooth_nr: a small constant added to the numerator to avoid nan.
        smooth_dr: a positive constant used both as a minimum local variance threshold
            (windows with raw variance ``<= smooth_dr`` contribute zero) and as a denominator
            floor to avoid division by zero.

    Returns:
        torch.Tensor: The computed loss value. The output range is approximately [-1, 0], where:
            - Values closer to -1 indicate higher correlation (better match)
            - Values closer to 0 indicate lower correlation (worse match)
            - This loss should be **minimized** during optimization

    Note:
        The implementation computes the squared normalized cross-correlation coefficient
        and then negates it, transforming the correlation maximization problem into a
        loss minimization problem suitable for standard PyTorch optimizers.

        Interpretation:
            - Loss ≈ -1: Perfect correlation between images
            - Loss ≈ 0: No correlation between images
            - Lower (more negative) values indicate better alignment
    """

    def __init__(
        self,
        spatial_dims: int = 3,
        kernel_size: int = 3,
        kernel_type: str = "rectangular",
        reduction: LossReduction | str = LossReduction.MEAN,
        smooth_nr: float = 0.0,
        smooth_dr: float = 1e-5,
    ) -> None:
        super().__init__(reduction=LossReduction(reduction).value)

        self.ndim = spatial_dims
        if self.ndim not in {1, 2, 3}:
            raise ValueError(f"Unsupported ndim: {self.ndim}-d, only 1-d, 2-d, and 3-d inputs are supported")

        self.kernel_size = kernel_size
        if self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {self.kernel_size}")

        _kernel = look_up_option(kernel_type, kernel_dict)
        self.kernel: torch.Tensor
        self.kernel_vol: torch.Tensor
        self.register_buffer("kernel", _kernel(self.kernel_size), persistent=False)
        self.register_buffer("kernel_vol", self.get_kernel_vol(), persistent=False)

        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)
        if not math.isfinite(self.smooth_dr) or self.smooth_dr <= 0.0:
            raise ValueError(f"smooth_dr must be a finite positive number, got {self.smooth_dr}")

    def get_kernel_vol(self) -> torch.Tensor:
        assert self.kernel is not None
        vol = self.kernel
        for _ in range(self.ndim - 1):
            vol = torch.matmul(vol.unsqueeze(-1), self.kernel.unsqueeze(0))
        return torch.sum(vol)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: the shape should be BNH[WD].
            target: the shape should be BNH[WD].
        Raises:
            ValueError: When ``self.reduction`` is not one of ["mean", "sum", "none"].
        """
        if pred.ndim - 2 != self.ndim:
            raise ValueError(f"expecting pred with {self.ndim} spatial dimensions, got pred of shape {pred.shape}")
        if target.shape != pred.shape:
            raise ValueError(f"ground truth has differing shape ({target.shape}) from pred ({pred.shape})")

        t2, p2, tp = target * target, pred * pred, target * pred
        assert self.kernel is not None
        assert self.kernel_vol is not None
        kernel, kernel_vol = self.kernel.to(pred), self.kernel_vol.to(pred)
        kernels = [kernel] * self.ndim
        # sum over kernel
        t_sum = separable_filtering(target, kernels=kernels)
        p_sum = separable_filtering(pred, kernels=kernels)
        t2_sum = separable_filtering(t2, kernels=kernels)
        p2_sum = separable_filtering(p2, kernels=kernels)
        tp_sum = separable_filtering(tp, kernels=kernels)

        # average over kernel
        t_avg = t_sum / kernel_vol
        p_avg = p_sum / kernel_vol

        # normalized cross correlation between t and p
        # sum[(t - mean[t]) * (p - mean[p])] / std[t] / std[p]
        # denoted by num / denom
        # assume we sum over N values
        # num = sum[t * p - mean[t] * p - t * mean[p] + mean[t] * mean[p]]
        #     = sum[t*p] - sum[t] * sum[p] / N * 2 + sum[t] * sum[p] / N
        #     = sum[t*p] - sum[t] * sum[p] / N
        #     = sum[t*p] - sum[t] * mean[p] = cross
        # the following is actually squared ncc
        cross = tp_sum - p_avg * t_sum
        t_var_raw = t2_sum - t_avg * t_sum
        p_var_raw = p2_sum - p_avg * p_sum
        valid = (t_var_raw > self.smooth_dr) & (p_var_raw > self.smooth_dr)
        t_var = torch.clamp(t_var_raw, min=self.smooth_dr)
        p_var = torch.clamp(p_var_raw, min=self.smooth_dr)
        ncc: torch.Tensor = torch.where(
            valid, torch.clamp((cross * cross + self.smooth_nr) / (t_var * p_var), max=1.0), torch.zeros_like(cross)
        )

        if self.reduction == LossReduction.SUM.value:
            return torch.sum(ncc).neg()  # sum over the batch, channel and spatial ndims
        if self.reduction == LossReduction.NONE.value:
            return ncc.neg()
        if self.reduction == LossReduction.MEAN.value:
            return torch.mean(ncc).neg()  # average over the batch, channel and spatial ndims
        raise ValueError(f'Unsupported reduction: {self.reduction}, available options are ["mean", "sum", "none"].')


class GlobalMutualInformationLoss(_Loss):
    """
    Differentiable global mutual information loss via Parzen windowing method.

    Reference:
        https://dspace.mit.edu/handle/1721.1/123142, Section 3.1, equation 3.1-3.5, Algorithm 1
    """

    def __init__(
        self,
        kernel_type: str = "gaussian",
        num_bins: int = 23,
        sigma_ratio: float = 0.5,
        reduction: LossReduction | str = LossReduction.MEAN,
        smooth_nr: float = 1e-7,
        smooth_dr: float = 1e-7,
    ) -> None:
        """
        Args:
            kernel_type: {``"gaussian"``, ``"b-spline"``}
                ``"gaussian"``: adapted from DeepReg
                Reference: https://dspace.mit.edu/handle/1721.1/123142, Section 3.1, equation 3.1-3.5, Algorithm 1.
                ``"b-spline"``: based on the method of Mattes et al [1,2] and adapted from ITK
                References:
                  [1] "Nonrigid multimodality image registration"
                      D. Mattes, D. R. Haynor, H. Vesselle, T. Lewellen and W. Eubank
                      Medical Imaging 2001: Image Processing, 2001, pp. 1609-1620.
                  [2] "PET-CT Image Registration in the Chest Using Free-form Deformations"
                      D. Mattes, D. R. Haynor, H. Vesselle, T. Lewellen and W. Eubank
                      IEEE Transactions in Medical Imaging. Vol.22, No.1,
                      January 2003. pp.120-128.

            num_bins: number of bins for intensity. The Gaussian kernel requires
                more than 1 bin, and the B-spline kernel requires more than 4 bins.
            sigma_ratio: a hyper param for gaussian function
            reduction: {``"none"``, ``"mean"``, ``"sum"``}
                Specifies the reduction to apply to the output. Defaults to ``"mean"``.

                - ``"none"``: no reduction will be applied.
                - ``"mean"``: the sum of the output will be divided by the number of elements in the output.
                - ``"sum"``: the output will be summed.
            smooth_nr: a small constant added to the numerator to avoid nan.
            smooth_dr: a small constant added to the denominator to avoid nan.

        Raises:
            ValueError: if a Gaussian kernel has fewer than two bins or a non-finite, non-positive ``sigma_ratio``.
            ValueError: if a B-spline kernel is configured with four or fewer bins.
        """
        super().__init__(reduction=LossReduction(reduction).value)
        self.kernel_type = look_up_option(kernel_type, ["gaussian", "b-spline"])
        if num_bins <= 0:
            raise ValueError(f"num_bins must > 0, got {num_bins}")
        if self.kernel_type == "gaussian":
            if num_bins < 2:
                raise ValueError(f"Gaussian kernel requires num_bins >= 2, got {num_bins}")
            if not math.isfinite(sigma_ratio) or sigma_ratio <= 0.0:
                raise ValueError(f"Gaussian kernel requires a finite, positive sigma_ratio, got {sigma_ratio}")
        elif self.kernel_type == "b-spline" and num_bins <= 4:
            raise ValueError(f"num_bins must be greater than 4 for b-spline kernel, got {num_bins}")
        bin_centers = torch.linspace(0.0, 1.0, num_bins)  # (num_bins,)
        sigma = torch.mean(bin_centers[1:] - bin_centers[:-1]) * sigma_ratio
        self.num_bins = num_bins
        # declared as buffers so they move with the module (e.g. ``.to(device)``); only populated for the
        # gaussian kernel, hence the ``Tensor`` annotation reflects the type at the use sites in that path.
        self.preterm: torch.Tensor | None
        self.bin_centers: torch.Tensor | None
        self._preterm_value: float | None = None
        self.register_buffer("preterm", None, persistent=False)
        self.register_buffer("bin_centers", None, persistent=False)
        if self.kernel_type == "gaussian":
            preterm = 1 / (2 * sigma**2)
            preterm_value = float(preterm)
            if not math.isfinite(preterm_value) and num_bins > 1 and sigma_ratio != 0.0:
                preterm_value = (num_bins - 1) ** 2 / (2.0 * sigma_ratio**2)
            if not bool(torch.isfinite(preterm)):
                preterm = torch.as_tensor(preterm_value, dtype=torch.float32)
            self._preterm_value = preterm_value
            self.register_buffer("preterm", preterm, persistent=False)
            self.register_buffer("bin_centers", bin_centers[None, None, ...], persistent=False)

        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)

    def parzen_windowing(
        self, pred: torch.Tensor, target: torch.Tensor, restore_input_dtype: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the configured Parzen window to both inputs.

        Args:
            pred: the prediction tensor.
            target: the target tensor.
            restore_input_dtype: whether Gaussian weights and probabilities
                should use the input dtype.

        Returns:
            The prediction weights and probabilities followed by the target
            weights and probabilities.

        Raises:
            ValueError: if the configured kernel type is unsupported.
        """
        if self.kernel_type == "gaussian":
            pred_weight, pred_probability = self.parzen_windowing_gaussian(pred, restore_input_dtype)
            target_weight, target_probability = self.parzen_windowing_gaussian(target, restore_input_dtype)
        elif self.kernel_type == "b-spline":
            # a third order BSpline kernel is used for the pred image intensity PDF.
            pred_weight, pred_probability = self.parzen_windowing_b_spline(pred, order=3)
            # a zero order (box car) BSpline kernel is used for the target image intensity PDF.
            target_weight, target_probability = self.parzen_windowing_b_spline(target, order=0)
        else:
            raise ValueError
        return pred_weight, pred_probability, target_weight, target_probability

    def parzen_windowing_b_spline(self, img: torch.Tensor, order: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parzen windowing with b-spline kernel (adapted from ITK)

        Args:
            img: the shape should be B[NDHW].
            order: int.
        """

        # Compute binsize for the histograms.
        #
        # The binsize for the image intensities needs to be adjusted so that
        # we can avoid dealing with boundary conditions using the cubic
        # spline as the Parzen window.  We do this by increasing the size
        # of the bins so that the joint histogram becomes "padded" at the
        # borders. Because we are changing the binsize,
        # we also need to shift the minimum by the padded amount in order to
        # avoid minimum values filling in our padded region.
        #
        # Note that there can still be non-zero bin values in the padded region,
        # it's just that these bins will never be a central bin for the Parzen
        # window.
        compute_img = (
            img.float() if not torch.is_floating_point(img) or img.dtype in (torch.float16, torch.bfloat16) else img
        )
        # Bin each image from its own intensity range (as in ITK's Mattes MI): a batch-wide min/max would make one
        # sample's loss depend on the other images in the batch.
        reduce_dims = tuple(range(1, compute_img.ndim))
        _max = torch.amax(compute_img, dim=reduce_dims, keepdim=True)
        _min = torch.amin(compute_img, dim=reduce_dims, keepdim=True)
        padding = 2
        interior_bins = self.num_bins - 2 * padding
        value_range = _max - _min
        raw_bin_size = value_range / interior_bins
        # Fall back only when the promoted bin size is non-finite or too small
        # to remain a nonzero normal value in the compute dtype.
        valid_bin_size = torch.isfinite(raw_bin_size) & (raw_bin_size >= torch.finfo(compute_img.dtype).tiny)
        bin_size = torch.where(valid_bin_size, raw_bin_size, torch.ones_like(raw_bin_size))
        norm_min = torch.div(_min, bin_size) - padding

        # assign bin/window index to each voxel
        window_term = torch.div(compute_img, bin_size) - norm_min  # B[NDHW]
        # make sure the extreme values are in valid (non-padded) bins
        window_term = torch.clamp(window_term, padding, self.num_bins - padding - 1)  # B[NDHW]
        window_term = window_term.reshape(window_term.shape[0], -1, 1)  # (batch, num_sample, 1)
        bins = torch.arange(self.num_bins, device=window_term.device).reshape(1, 1, -1)  # (1, 1, num_bins)
        sample_bin_matrix = torch.abs(bins - window_term)  # (batch, num_sample, num_bins)

        # b-spleen kernel
        # (4 - 6 * abs ** 2 + 3 * abs ** 3) / 6 when 0 <= abs < 1
        # (2 - abs) ** 3 / 6 when 1 <= abs < 2
        weight = torch.zeros_like(sample_bin_matrix, dtype=torch.float)  # (batch, num_sample, num_bins)
        if order == 0:
            weight = weight + (sample_bin_matrix < 0.5) + (sample_bin_matrix == 0.5) * 0.5
        elif order == 3:
            weight = weight + (4 - 6 * sample_bin_matrix**2 + 3 * sample_bin_matrix**3) * (sample_bin_matrix < 1) / 6
            weight = weight + (2 - sample_bin_matrix) ** 3 * (sample_bin_matrix >= 1) * (sample_bin_matrix < 2) / 6
        else:
            raise ValueError(f"Do not support b-spline {order}-order parzen windowing")

        weight = weight / torch.sum(weight, dim=-1, keepdim=True)  # (batch, num_sample, num_bins)
        probability = torch.mean(weight, dim=-2, keepdim=True)  # (batch, 1, num_bins)
        return weight, probability

    def parzen_windowing_gaussian(
        self, img: torch.Tensor, restore_input_dtype: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Gaussian Parzen windowing adapted from DeepReg.

        The input is expected to range between 0 and 1.

        Args:
            img: the shape should be B[NDHW].
            restore_input_dtype: whether weights and probabilities should use
                the input dtype.

        Returns:
            A tuple containing per-sample Gaussian bin weights and the
            corresponding marginal probability.

        Raises:
            ValueError: if the Gaussian kernel buffers are unavailable.
        """
        output_dtype = img.dtype
        compute_dtype = torch.float32 if output_dtype in (torch.float16, torch.bfloat16) else output_dtype
        img = torch.clamp(img.to(dtype=compute_dtype), 0, 1)
        img = img.reshape(img.shape[0], -1, 1)  # (batch, num_sample, 1)
        if self.bin_centers is None or self.preterm is None or self._preterm_value is None:
            raise ValueError("bin_centers and preterm must be defined for gaussian parzen windowing.")
        preterm = self.preterm.to(device=img.device, dtype=compute_dtype)
        preterm = torch.where(
            torch.isfinite(preterm),
            preterm,
            torch.as_tensor(self._preterm_value, device=img.device, dtype=compute_dtype),
        )
        bin_centers = self.bin_centers.to(device=img.device, dtype=compute_dtype)
        weight = torch.exp(-preterm * (img - bin_centers) ** 2)  # (batch, num_sample, num_bin)
        weight = weight / torch.sum(weight, dim=-1, keepdim=True)  # (batch, num_sample, num_bin)
        probability = torch.mean(weight, dim=-2, keepdim=True)  # (batch, 1, num_bin)
        if restore_input_dtype and output_dtype in (torch.float16, torch.bfloat16):
            weight = weight.to(dtype=output_dtype)
            probability = probability.to(dtype=output_dtype)
        return weight, probability

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: the shape should be B[NDHW].
            target: the shape should be same as the pred shape.
        Returns:
            Reduced negative mutual information loss.

        Raises:
            ValueError: if ``pred`` and ``target`` have different shapes, or
                if ``self.reduction`` is not one of ``"mean"``, ``"sum"``,
                or ``"none"``.
        """
        if target.shape != pred.shape:
            raise ValueError(f"ground truth has differing shape ({target.shape}) from pred ({pred.shape})")
        wa, pa, wb, pb = self.parzen_windowing(
            pred, target, restore_input_dtype=False
        )  # (batch, num_sample, num_bin), (batch, 1, num_bin)

        # A half-precision matrix product can overflow while accumulating the
        # unnormalized joint histogram. Eager execution disables autocast for
        # this operation. TorchScript cannot compile a dynamic autocast device,
        # so it computes the normalized histogram directly by scaling both
        # operands by sqrt(N).
        output_dtype = pred.dtype if self.kernel_type == "gaussian" else wa.dtype
        compute_dtype = torch.float32 if wa.dtype in (torch.float16, torch.bfloat16) else wa.dtype
        wa = wa.to(dtype=compute_dtype)
        wb = wb.to(wa)
        pa = pa.to(dtype=compute_dtype)
        pb = pb.to(pa)
        if torch.jit.is_scripting():
            sample_scale = float(wa.shape[1]) ** 0.5
            pab = torch.bmm((wa / sample_scale).permute(0, 2, 1), wb / sample_scale).to(
                dtype=compute_dtype
            )  # (batch, num_bins, num_bins)
            papb = torch.bmm(pa.permute(0, 2, 1), pb).to(dtype=compute_dtype)  # (batch, num_bins, num_bins)
        else:
            with torch.autocast(device_type=wa.device.type, enabled=False):
                pab = torch.bmm(wa.permute(0, 2, 1), wb).div(wa.shape[1])  # (batch, num_bins, num_bins)
                papb = torch.bmm(pa.permute(0, 2, 1), pb)  # (batch, num_bins, num_bins)
        mi = torch.sum(
            pab * torch.log((pab + self.smooth_nr) / (papb + self.smooth_dr) + self.smooth_dr), dim=(1, 2)
        )  # (batch)

        if self.reduction == LossReduction.SUM.value:
            loss = torch.sum(mi).neg()  # sum over the batch and channel ndims
        elif self.reduction == LossReduction.NONE.value:
            loss = mi.neg()
        elif self.reduction == LossReduction.MEAN.value:
            loss = torch.mean(mi).neg()  # average over the batch and channel ndims
        else:
            raise ValueError(f'Unsupported reduction: {self.reduction}, available options are ["mean", "sum", "none"].')
        return loss.to(dtype=output_dtype)
