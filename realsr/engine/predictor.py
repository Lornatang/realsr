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
from itertools import batched
from math import gcd
from pathlib import Path

import numpy as np
import torch

from realsr.config import SUPPORTED_SCALES
from realsr.utils.checkpoint import load_model
from realsr.utils.files import WEIGHTS
from realsr.utils.image import IMAGE_SUFFIXES, bgr_to_tensor, save_image, tensor_to_bgr

from .runtime import select_device


class Predictor:
    """Reuse a RealSR-RCAN model for OpenCV arrays, single files and image folders.

    Attributes:
        model (RealSRRCAN): RGB generator in evaluation mode.
        device (torch.device): Device used for inference.
        scale (int): Magnification factor read from the generator weights.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "auto",
        *,
        scale: int | None = None,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ):
        """Load the generator for full-image or tiled prediction.

        Args:
            weights (str | Path | None, optional): Released weights or a standalone trained model.
            device (str, optional): CPU, CUDA or automatic selection.
            scale (int | None, optional): Expected magnification. With no weights, select the downloaded model at this scale (default 4).
            batch_size (int, optional): Maximum number of folder images per batch.
            tile_size (int | None, optional): Size of each tile's central LR region.
            tile_overlap (int | None, optional): Context on each side in LR pixels. Defaults to 32.

        Raises:
            ValueError: If the tiling settings are invalid or batch_size is not positive.
        """
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        if scale is not None and (type(scale) is not int or scale not in SUPPORTED_SCALES):
            raise ValueError(f"Unsupported scale: {scale}")
        self.weights = Path(weights) if weights is not None else WEIGHTS[f"realsr-rcan-x{scale or 4}"]
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device, scale=scale)
        self.scale = self.model.upscale_factor
        self.tile_overlap = tile_overlap if tile_overlap is not None else 32
        if self.device.type == "cuda":
            torch.nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor]) -> list[np.ndarray]:
        """Run matching shapes together and convert predictions to uint8 BGR arrays.

        Args:
            images (list[torch.Tensor]): Equal-size CHW RGB inputs in [0, 1].

        Returns:
            list[np.ndarray]: Reconstructed uint8 BGR predictions matching the input order.
        """
        batch = torch.stack(images).to(self.device)
        if self.device.type == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            sr = self.model(batch)
        return [tensor_to_bgr(image) for image in sr]

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale one image, using overlapping tiles when configured.

        Args:
            image (np.ndarray | Path): HWC uint8 BGR array or path to an image file.

        Returns:
            np.ndarray: Upscaled uint8 image in BGR order.

        Raises:
            ValueError: If the image cannot be decoded or is not an 8-bit BGR image.
        """
        tensor = bgr_to_tensor(image)
        height, width = tensor.shape[-2:]
        size, margin, scale = self.tile_size, self.tile_overlap, self.scale
        if size is None or max(height, width) <= size:
            return self._predict_batch([tensor])[0]
        # Keep only the center of each padded tile. Stitch on the CPU to bound GPU memory.
        result = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
        # Keep each tile on the full image's 4x pixel-unshuffle grid, including at 2x and 3x.
        grid = 4 // gcd(4, scale)
        for y in range(0, height, size):
            for x in range(0, width, size):
                top = max(0, y - margin) // grid * grid
                left = max(0, x - margin) // grid * grid
                bottom, right = min(height, y + size), min(width, x + size)
                tile = tensor[:, top : min(height, bottom + margin), left : min(width, right + margin)]
                sr = self._predict_batch([tile])[0]
                result[y * scale : bottom * scale, x * scale : right * scale] = sr[
                    (y - top) * scale : (bottom - top) * scale, (x - left) * scale : (right - left) * scale
                ]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the weights
                or the input directory contains no supported images.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if output.resolve() in {source.resolve(), self.weights.resolve()}:
            raise ValueError("Output cannot overwrite an input")
        if not source.is_dir():
            save_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                save_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size, strict=False):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = bgr_to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    save_image(Path(output, path.name), result)
