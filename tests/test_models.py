# Copyright Larry. All Rights Reserved.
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
from collections.abc import Callable

import pytest
import torch
from torch.nn import functional as F

from realsr.models.networks import RealSRRCAN, _ApplyPerPixelKernels, realsr_rcan_x2, realsr_rcan_x3, realsr_rcan_x4


@pytest.mark.parametrize("factory,scale", [(realsr_rcan_x2, 2), (realsr_rcan_x3, 3), (realsr_rcan_x4, 4)])
@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (8, 12)])
def test_spatial_extent_and_gradients(factory: Callable[..., torch.nn.Module], scale: int, shape: tuple[int, int]) -> None:
    """Exercise padding, exact output size and differentiation through all three branches.

    Args:
        factory (Callable[..., torch.nn.Module]): Constructor for the selected magnification.
        scale (int): Expected output size multiplier.
        shape (tuple[int, int]): Input height and width.
    """
    model = factory(channels=16, reduction=4, num_rg=1, num_rcab=1)
    x = torch.rand(2, 3, *shape, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 3, shape[0] * scale, shape[1] * scale)
    assert y.min() >= 0 and y.max() <= 1
    y.mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, param in model.named_parameters():
        if "gaussian" in name:
            assert not param.requires_grad and param.grad is None
        else:
            assert param.grad is not None and torch.isfinite(param.grad).all()


@pytest.mark.parametrize("shape", [(1, 3, 3), (2, 7, 11)])
def test_kernel_order_and_padding(shape: tuple[int, int, int]) -> None:
    """Compare the window view to a separate im2col implementation with interleaved RGB weights.

    Args:
        shape (tuple[int, int, int]): Batch size, height and width of the RGB band.
    """
    batch, height, width = shape
    torch.manual_seed(1)
    op = _ApplyPerPixelKernels(4, 16)
    features = torch.rand(batch, 4, height, width)
    image = torch.rand(batch, 3, height, width)
    kernels = op.kernel_conv(features).reshape(batch, 25, 3, -1)
    patches = F.unfold(image, kernel_size=5, padding=2).reshape(batch, 3, 25, -1)
    expected = (patches * kernels.transpose(1, 2)).sum(2).reshape_as(image)
    torch.testing.assert_close(op(features, image), expected)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_registered_input_skips_upsampling(scale: int) -> None:
    """Run an already aligned input through the same kernels without a second enlargement.

    Args:
        scale (int): Optical scale of the paired inputs.
    """
    model = RealSRRCAN(channels=16, num_rg=1, num_rcab=1, upscale_factor=scale)
    x = torch.rand(1, 3, 11, 13)
    aligned = F.interpolate(x, scale_factor=scale, mode="nearest").requires_grad_()
    y = model(aligned, same_size=True)
    torch.testing.assert_close(y, model(x))
    y.mean().backward()
    assert aligned.grad is not None and torch.isfinite(aligned.grad).all()


def test_pyramid_round_trip() -> None:
    """Verify that the two detail bands recover the original when added to the expanded base."""
    model = RealSRRCAN(channels=16, num_rg=1, num_rcab=1)
    x = torch.rand(2, 3, 16, 20)
    fine, middle, coarse = model.laplacian_pyramid(x)
    up = model.laplacian_reconstruction
    assert fine.shape[-2:] == (16, 20) and middle.shape[-2:] == (8, 10) and coarse.shape[-2:] == (4, 5)
    torch.testing.assert_close(up(fine, up(middle, coarse)), x, rtol=0, atol=1e-7)


def test_inference_stripes_match_full_kernel_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check boundary context when the three kernel predictors span several strips.

    Args:
        monkeypatch (pytest.MonkeyPatch): Reduce the strip size to exercise internal boundaries.
    """
    import realsr.models.networks as networks

    torch.manual_seed(2)
    model = RealSRRCAN(channels=16, num_rg=1, num_rcab=1).eval()
    x = torch.rand(1, 3, 11, 13)
    expected = model(x)
    monkeypatch.setattr(networks, "_KERNEL_STRIP_PIXELS", 96)
    with torch.inference_mode():
        actual = model(x)
    torch.testing.assert_close(actual, expected)


def test_lp_kpn_identity_filters_preserve_odd_extents() -> None:
    """Check the comparison model's padding, pyramid and channel order with unit impulse kernels."""
    from tools.compare_pretrained import _lp_kpn

    weights = {f"conv{i}": (torch.zeros(16, 16, 3, 3), torch.zeros(16)) for i in range(1, 35)}
    for branch, channels in (("A", 16), ("B", 4), ("C", 1)):
        weights[f"conv{branch}35"] = torch.zeros(4, channels, 3, 3), torch.zeros(4)
        weights[f"conv{branch}36"] = torch.zeros(4, 4, 3, 3), torch.zeros(4)
        center = torch.zeros(25)
        center[12] = 1
        weights[f"Kernel{branch}"] = torch.zeros(25, 4, 3, 3), center
    image = torch.rand(1, 1, 19, 26)
    torch.testing.assert_close(_lp_kpn(image, weights), image)


@pytest.mark.parametrize("x", [torch.zeros(1, 3, 2), torch.zeros(1, 1, 1, 1), torch.zeros(1, 3, 0, 4), torch.zeros(1, 3, 4, 4, dtype=torch.uint8)])
def test_invalid_image(x: torch.Tensor) -> None:
    """Reject invalid RGB model inputs with a single clear error.

    Args:
        x (torch.Tensor): Input with invalid dimensions, channels or dtype.
    """
    with pytest.raises(ValueError, match="RGB"):
        RealSRRCAN(channels=16, num_rg=1, num_rcab=1)(x)
