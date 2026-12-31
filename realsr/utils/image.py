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
from pathlib import Path

import cv2
import numpy as np
import torch

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


def bgr_to_tensor(bgr: np.ndarray | Path, *, normalize: bool = True) -> torch.Tensor:
    """Convert a BGR array or image file to a CHW RGB tensor.

    Args:
        bgr (np.ndarray | Path): Unsigned 8-bit HWC image in BGR order or a path to decode.
        normalize (bool, optional): Scale to [0, 1]. Disable to defer conversion until after batching.

    Returns:
        torch.Tensor: RGB image in CHW order, as normalized float32 or original uint8.

    Raises:
        ValueError: If OpenCV cannot decode the file or the input is not an
            8-bit HWC image with three channels.
    """
    if isinstance(bgr, Path):
        image = cv2.imread(str(bgr), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {bgr}")
        bgr = image
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    return rgb.float().div_(255) if normalize else rgb


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized RGB tensor to an OpenCV image.

    Args:
        image (torch.Tensor): A single RGB image of shape (3, H, W).

    Returns:
        np.ndarray: An HWC array in BGR order, rounded and clipped to [0, 255] as uint8.
    """
    rgb = image.detach().permute(1, 2, 0).float().mul(255).round().clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def rgb_to_y(image: torch.Tensor) -> torch.Tensor:
    """Convert a batch of RGB images to unrounded BT.601 luminance.

    Args:
        image (torch.Tensor): Floating-point RGB images of shape (N, 3, H, W) in [0, 1].

    Returns:
        torch.Tensor: Luminance images of shape (N, 1, H, W) in [16, 235] / 255.

    Raises:
        ValueError: If the input is not a floating-point NCHW RGB batch.
    """
    if image.ndim != 4 or image.size(1) != 3 or not image.is_floating_point():
        raise ValueError("Expected floating-point RGB images in NCHW layout")
    weights = image.new_tensor([[65.481], [128.553], [24.966]])
    return ((image.permute(0, 2, 3, 1) @ weights).permute(0, 3, 1, 2) + 16) / 255


def save_image(path: Path, bgr: np.ndarray) -> None:
    """Save an image and report encoder failures.

    Args:
        path (Path): Destination including the file extension.
        bgr (np.ndarray): OpenCV image.

    Raises:
        OSError: If the parent directory cannot be created or OpenCV reports a failed write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot write image: {path}")
