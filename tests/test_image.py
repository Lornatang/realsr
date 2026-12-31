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
import pytest
import torch

from realsr.utils.image import bgr_to_tensor, rgb_to_y, save_image, tensor_to_bgr


def test_rgb_to_y_range_and_layout() -> None:
    """Keep the video-range endpoints and RGB channel order without rounding luminance."""
    colors = torch.cat((torch.zeros(1, 3), torch.ones(1, 3), torch.eye(3)))[:, :, None, None]
    expected = torch.tensor([16, 235, 81.481, 144.553, 40.966])[:, None, None, None] / 255
    torch.testing.assert_close(rgb_to_y(colors), expected, rtol=0, atol=1e-7)
    for invalid in (colors[0], colors[:, :1], colors.byte()):
        with pytest.raises(ValueError, match="RGB"):
            rgb_to_y(invalid)


def test_bgr_file_and_array_round_trip(tmp_path: Path) -> None:
    """Keep RGB model inputs and OpenCV BGR outputs consistent.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
    """
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    path = Path(tmp_path, "nested", "image.png")
    save_image(path, image)
    tensor = bgr_to_tensor(path)
    assert tensor.shape == (3, 12, 8)
    torch.testing.assert_close(tensor, bgr_to_tensor(image), rtol=0, atol=0)
    np.testing.assert_array_equal(tensor_to_bgr(tensor), cv2.imread(str(path)))


@pytest.mark.parametrize("image", [np.zeros((5, 7), np.uint8), np.zeros((5, 7, 3), np.float32)])
def test_reject_invalid_bgr_arrays(image: np.ndarray) -> None:
    """Reject grayscale and floating point inputs before inference.

    Args:
        image (np.ndarray): Array with an unsupported dtype or channel count.
    """
    with pytest.raises(ValueError, match="BGR"):
        bgr_to_tensor(image)
