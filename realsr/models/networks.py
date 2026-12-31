# Copyright Larry. All Rights Reserved.
# Copyright 2022 Dakewe Biotech Corporation. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from realsr.config import ModelConfig

_KERNEL_STRIP_PIXELS = 256 * 1024


class _ChannelAttention(nn.Module):
    """Reweight channels using pooled image features."""

    def __init__(self, channels: int, reduction: int) -> None:
        """Build the bottleneck used to predict one weight per channel.

        Args:
            channels (int): Input and output feature width.
            reduction (int): Divisor for the hidden width after spatial pooling.
        """
        super().__init__()
        hidden = channels // reduction
        self.channel_attention_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale each channel by its attention weight.

        Args:
            x (torch.Tensor): NCHW feature maps before channel attention.

        Returns:
            torch.Tensor: Features of the same shape, with one gain per sample and channel.
        """
        return x * self.channel_attention_layer(x)


class _ResidualChannelAttentionBlock(nn.Module):
    """Apply channel attention to a two-convolution residual."""

    def __init__(self, channels: int, reduction: int) -> None:
        """Build two convolutions followed by channel attention.

        Args:
            channels (int): Width of both convolutions and the residual path.
            reduction (int): Divisor for the attention bottleneck width.
        """
        super().__init__()
        self.residual_channel_attention_block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            _ChannelAttention(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the attention-filtered residual.

        Args:
            x (torch.Tensor): NCHW input to the residual block.

        Returns:
            torch.Tensor: Updated features with unchanged spatial and channel dimensions.
        """
        return x + self.residual_channel_attention_block(x)


class _ResidualGroup(nn.Module):
    """Stack residual attention blocks behind a group skip connection."""

    def __init__(self, channels: int, reduction: int, num_rcab: int) -> None:
        """Stack the residual blocks and a final fusion convolution.

        Args:
            channels (int): Feature width throughout the group.
            reduction (int): Divisor for the attention bottleneck width.
            num_rcab (int): Number of residual channel attention blocks in the group.
        """
        super().__init__()
        self.residual_group = nn.Sequential(
            *(_ResidualChannelAttentionBlock(channels, reduction) for _ in range(num_rcab)),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse the block outputs with the group input.

        Args:
            x (torch.Tensor): NCHW features at the coarsest pyramid level.

        Returns:
            torch.Tensor: Sum of the transformed features and the group skip connection.
        """
        return x + self.residual_group(x)


class _GaussianBlur(nn.Module):
    """Filter RGB channels independently with the fixed binomial kernel."""

    def __init__(self, *, expand: bool = False) -> None:
        """Initialize the fixed binomial filter.

        Args:
            expand (bool): Insert zeros and use fourfold gain to double the spatial resolution.
        """
        super().__init__()
        self.expand = expand
        gain = 4 if expand else 1
        taps = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        self.gaussian = nn.Conv2d(3, 3, 5, padding=2, groups=3, bias=False).requires_grad_(False)
        self.gaussian.weight.copy_(torch.outer(taps, taps) * (gain / 256))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the filter with zero padding.

        Args:
            x (torch.Tensor): RGB image or low-pass band of shape (N, 3, H, W).

        Returns:
            torch.Tensor: Filtered channels at the input size or twice that size when expanding.
        """
        if self.expand:
            b, c, h, w = x.shape
            expanded = x.new_zeros(b, c, h * 2, w * 2)
            expanded[:, :, ::2, ::2] = x
            x = expanded
        return self.gaussian(x)


class _LaplacianReconstruction(nn.Module):
    """Expand a coarse image and add the finer Laplacian band."""

    def __init__(self) -> None:
        """Create the synthesis filter."""
        super().__init__()
        self.gaussian_blur_up = _GaussianBlur(expand=True)

    def forward(self, band: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        """Reconstruct one finer pyramid level.

        Args:
            band (torch.Tensor): RGB detail band of shape (N, 3, H, W).
            coarse (torch.Tensor): Coarser reconstruction of shape (N, 3, H/2, W/2).

        Returns:
            torch.Tensor: Expanded reconstruction plus the matching detail band.
        """
        return band + self.gaussian_blur_up(coarse)


class _LaplacianPyramid(nn.Module):
    """Decompose one image into two detail bands and a low-pass base."""

    def __init__(self) -> None:
        """Create the analysis and synthesis filters."""
        super().__init__()
        self.gaussian_blur = _GaussianBlur()
        self.gaussian_blur_up = _GaussianBlur(expand=True)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Separate the image into detail bands and a low-pass base.

        Args:
            image (torch.Tensor): NCHW RGB input with both spatial dimensions divisible by four.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Full- and half-resolution details and the quarter-resolution base.
        """
        half = self.gaussian_blur(image)[:, :, ::2, ::2]
        base = self.gaussian_blur(half)[:, :, ::2, ::2]
        return image - self.gaussian_blur_up(half), half - self.gaussian_blur_up(base), base


# Adapted from Alan-xw/RealSR (model/common.py). Keep the original state dictionary keys.
class _ApplyPerPixelKernels(nn.Module):
    """Predict and apply a separate 5x5 RGB kernel at every spatial location."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        """Build three linear convolutions that predict the interleaved RGB kernels.

        Args:
            channels (int): Feature width after the branch's pixel shuffle.
            hidden_channels (int): Width of the first two convolutions.
        """
        super().__init__()
        self.kernel_conv = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.Conv2d(hidden_channels, 75, 3, padding=1),
        )

    def forward(self, features: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """Apply predicted kernels without constructing a per-pixel coordinate grid.

        Args:
            features (torch.Tensor): Shuffled trunk features at the current level.
            image (torch.Tensor): Matching RGB band or low-pass image.

        Returns:
            torch.Tensor: Filtered band of shape (N, 3, H, W) at the input resolution.
        """
        batch, _, height, width = image.shape
        windows = F.pad(image, (2, 2, 2, 2)).unfold(2, 5, 1).unfold(3, 5, 1)
        rows = height if torch.is_grad_enabled() else max(1, _KERNEL_STRIP_PIXELS // (batch * width))
        outputs = []
        for top in range(0, height, rows):
            bottom = min(top + rows, height)
            # Each of the three 3x3 predictor convolutions needs one row of context.
            start = max(top - 3, 0)
            kernels = self.kernel_conv(features[:, :, start : bottom + 3])
            kernels = kernels[:, :, top - start : bottom - start]
            # Checkpoints interleave RGB within each row-major spatial offset.
            weights = kernels.reshape(batch, 5, 5, 3, bottom - top, width).permute(0, 3, 4, 5, 1, 2)
            outputs.append((windows[:, :, top:bottom] * weights).sum(dim=(-2, -1)))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)


class RealSRRCAN(nn.Module):
    """Reconstruct RGB images with an RCAN trunk and a three-level kernel prediction network."""

    def __init__(
        self, in_channels: int = 3, channels: int = 64, reduction: int = 16, num_rg: int = 10, num_rcab: int = 20, upscale_factor: int = 4
    ) -> None:
        """Build a model compatible with the original RealSR-RCAN weights.

        Args:
            in_channels (int): Number of input channels. The learned kernels require RGB.
            channels (int): Trunk width, divisible by 16.
            reduction (int): Channel attention reduction factor.
            num_rg (int): Number of residual groups.
            num_rcab (int): Number of attention blocks in each group.
            upscale_factor (int): Magnification of the input image, independent of the pyramid depth.
        """
        super().__init__()
        self.architecture = ModelConfig(
            in_channels, channels, reduction, num_rg=num_rg, num_rcab=num_rcab, upscale_factor=upscale_factor
        ).architecture
        self.upscale_factor = upscale_factor
        self.conv1 = nn.Conv2d(in_channels, channels // 16, 3, padding=1)
        self.trunk = nn.Sequential(*(_ResidualGroup(channels, reduction, num_rcab) for _ in range(num_rg)))
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.laplacian_pyramid = _LaplacianPyramid()
        self.laplacian_reconstruction = _LaplacianReconstruction()
        self.branch1 = _ApplyPerPixelKernels(channels // 16, channels)
        self.branch2 = _ApplyPerPixelKernels(channels // 4, channels)
        self.branch3 = _ApplyPerPixelKernels(channels, channels)

    def forward(self, x: torch.Tensor, *, same_size: bool = False) -> torch.Tensor:
        """Reconstruct an RGB batch on the target grid.

        Args:
            x (torch.Tensor): Floating-point low-resolution images with values in [0, 1].
            same_size (bool): Skip enlargement for V1 inputs already registered at HR resolution.

        Returns:
            torch.Tensor: RGB predictions in [0, 1] at input size for V1 or at the model's usual scale.

        Raises:
            ValueError: If the input is empty or is not a floating-point NCHW RGB batch.
        """
        if x.ndim != 4 or x.size(1) != 3 or min(x.shape) <= 0 or not x.is_floating_point():
            raise ValueError("Expected a nonempty NCHW batch of floating-point RGB images")
        image = x if same_size else F.interpolate(x, scale_factor=self.upscale_factor, mode="nearest")
        height, width = image.shape[-2:]
        # Pixel unshuffle always uses four, even for 2x and 3x models.
        if height % 4 or width % 4:
            image = F.pad(image, (0, -width % 4, 0, -height % 4), mode="replicate")
        fine, middle, base = self.laplacian_pyramid(image)
        features = self.conv2(self.trunk(F.pixel_unshuffle(self.conv1(image), 4)))
        coarse = self.branch3(features, base)
        half = self.laplacian_reconstruction(self.branch2(F.pixel_shuffle(features, 2), middle), coarse)
        full = self.laplacian_reconstruction(self.branch1(F.pixel_shuffle(features, 4), fine), half)
        return full[:, :, :height, :width].clamp_(0, 1)


def realsr_rcan_x2(**kwargs: Any) -> RealSRRCAN:
    """Build the 2× RealSR-RCAN network.

    Args:
        **kwargs (Any): Additional RealSRRCAN architecture settings.

    Returns:
        RealSRRCAN: Model with a fixed magnification of two.
    """
    return RealSRRCAN(upscale_factor=2, **kwargs)


def realsr_rcan_x3(**kwargs: Any) -> RealSRRCAN:
    """Build the 3× RealSR-RCAN network.

    Args:
        **kwargs (Any): Additional RealSRRCAN architecture settings.

    Returns:
        RealSRRCAN: Model with a fixed magnification of three.
    """
    return RealSRRCAN(upscale_factor=3, **kwargs)


def realsr_rcan_x4(**kwargs: Any) -> RealSRRCAN:
    """Build the 4× RealSR-RCAN network.

    Args:
        **kwargs (Any): Additional RealSRRCAN architecture settings.

    Returns:
        RealSRRCAN: Model with a fixed magnification of four.
    """
    return RealSRRCAN(upscale_factor=4, **kwargs)
