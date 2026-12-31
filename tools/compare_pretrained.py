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
import argparse
import csv
import hashlib
import re
from math import isfinite
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from realsr.config import SUPPORTED_SCALES, load_config
from realsr.data.dataset import PairedImageDataset
from realsr.metrics.quality import compute_psnr_ssim
from realsr.utils.checkpoint import load_model
from realsr.utils.files import download_weights
from realsr.utils.image import rgb_to_y

_SOURCE = "https://raw.githubusercontent.com/csjcai/RealSR/f8c724ad8363b6f51c1ccfe8ccd9a08f9c845e7c/Test"
_DIGESTS = {
    "LP-KPN.prototxt": "336520c04dc04e55ca32dfa69bdaf510fb64810f56d085325129c00f3ffed88b",
    "Models/2/LP-KPN.caffemodel": "088d4634a6b20b65b7d4c333ab327fe980a0e63ce3833970918e5f909c05ac80",
    "Models/3/LP-KPN.caffemodel": "c96b0bcdfc724db19cc979057909806bf83f6d5a2c9f482286cba69d730cb40c",
    "Models/4/LP-KPN.caffemodel": "4777124db00b74a7798314c653c89d15636449f23e3dea2560eee52564019761",
}
_Weights = dict[str, tuple[torch.Tensor, torch.Tensor]]


def get_opts() -> argparse.Namespace:
    """Parse comparison settings.

    Returns:
        argparse.Namespace: Scale, scoring protocol and destination for per-image scores.
    """
    parser = argparse.ArgumentParser(description="Compare RealSR-RCAN, LP-KPN and bicubic interpolation on RealSR V3")
    parser.add_argument(
        "--scale",
        type=int,
        choices=SUPPORTED_SCALES,
        help="Compare one scale (default: all three)",
    )
    parser.add_argument(
        "--full-image",
        action="store_true",
        help="Evaluate full images. Defaults to center crops.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Directory for per-image CSV scores. Defaults to the results directory for the selected mode.",
    )
    return parser.parse_args()


def _fetch(path: str) -> bytes:
    """Read a pinned LP-KPN benchmark file and verify its digest.

    Args:
        path (str): File relative to the benchmark directory.

    Returns:
        bytes: The verified graph or weights.

    Raises:
        ValueError: If the downloaded bytes fail verification.
    """
    with urlopen(f"{_SOURCE}/{path}", timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != _DIGESTS[path]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def _load_lp_kpn(scale: int) -> _Weights:
    """Read the 43 Caffe convolution layers with OpenCV 4.

    Args:
        scale (int): Magnification of the quantitative LP-KPN checkpoint.

    Returns:
        _Weights: Convolution kernels and biases indexed by layer name.

    Raises:
        RuntimeError: If the OpenCV build lacks the Caffe importer.
        ValueError: If a file fails checksum verification or the layer count differs.
    """
    if not hasattr(cv2.dnn, "readNetFromCaffe"):
        raise RuntimeError("The Caffe importer requires OpenCV 4. See docs/experiments.md for the isolated comparison command.")
    # The PyTorch implementation below handles custom layers outside the Caffe parser.
    graph = re.sub(rb"(dtow|laplacianpyramid)_param\s*\{[^}]*\}", b"", _fetch("LP-KPN.prototxt"))
    binary = _fetch(f"Models/{scale}/LP-KPN.caffemodel")
    net = cv2.dnn.readNetFromCaffe(np.frombuffer(graph, np.uint8), np.frombuffer(binary, np.uint8))
    weights = {}
    for name in net.getLayerNames():
        if name.startswith(("conv", "Kernel")):
            weight, bias = net.getLayer(name).blobs
            weights[name] = torch.from_numpy(weight), torch.from_numpy(bias.ravel())
    if len(weights) != 43:
        raise ValueError("Incomplete LP-KPN model")
    return weights


def _lp_kpn(luma: torch.Tensor, weights: _Weights) -> torch.Tensor:
    """Apply LP-KPN to luminance on the target grid.

    Args:
        luma (torch.Tensor): Bicubic luminance of shape (N, 1, H, W) in [0, 1].
        weights (_Weights): Convolutions from the matching Caffe model.

    Returns:
        torch.Tensor: Restored luminance in [0, 1] at the input size.
    """
    height, width = luma.shape[-2:]
    if height % 4 or width % 4:
        luma = F.pad(luma, (0, -width % 4, 0, -height % 4), mode="replicate")
    # MatCaffe receives the MATLAB image in column-major order.
    image = luma.transpose(-2, -1).contiguous()
    taps = image.new_tensor([1, 4, 6, 4, 1])
    kernel = torch.outer(taps, taps)[None, None] / 256

    def expand(x: torch.Tensor) -> torch.Tensor:
        """Interpolate a coarser band with the synthesis filter.

        Args:
            x (torch.Tensor): Single-channel input at the coarser resolution.

        Returns:
            torch.Tensor: Filtered band at twice the height and width.
        """
        return F.conv_transpose2d(x, 4 * kernel, stride=2, padding=2, output_padding=1)

    def conv(x: torch.Tensor, name: str) -> torch.Tensor:
        """Apply a named 3 × 3 convolution with one pixel of zero padding.

        Args:
            x (torch.Tensor): Input feature maps in NCHW order.
            name (str): Layer name from the Caffe graph.

        Returns:
            torch.Tensor: Output features at the same spatial resolution.
        """
        return F.conv2d(x, *weights[name], padding=1)

    half = F.conv2d(image, kernel, stride=2, padding=2)
    base = F.conv2d(half, kernel, stride=2, padding=2)
    skip = conv(F.pixel_unshuffle(image, 4), "conv1")
    features = skip
    for index in range(2, 34, 2):
        features = features + conv(conv(features, f"conv{index}").relu_(), f"conv{index + 1}")
    features = skip + conv(features, "conv34")

    def filter_band(band: torch.Tensor, branch: str, factor: int) -> torch.Tensor:
        """Predict and apply a separate filter at each spatial position.

        Args:
            band (torch.Tensor): Detail or base band to filter.
            branch (str): Caffe branch A, B or C.
            factor (int): Pixel shuffle factor relative to the coarsest level.

        Returns:
            torch.Tensor: Single-channel band filtered by the predicted 5 × 5 kernels.
        """
        x = F.pixel_shuffle(features, factor) if factor > 1 else features
        x = conv(x, f"conv{branch}35").relu_()
        kernels = conv(conv(x, f"conv{branch}36").relu_(), f"Kernel{branch}")
        return (F.unfold(band, 5, padding=2).view_as(kernels) * kernels).sum(1, keepdim=True)

    coarse = filter_band(base, "A", 1)
    middle = filter_band(half - expand(base), "B", 2) + expand(coarse)
    fine = filter_band(image - expand(half), "C", 4) + expand(middle)
    return fine.transpose(-2, -1)[..., :height, :width].clamp(0, 1)


@torch.inference_mode()
def compare(scale: int, output: Path, *, full_image: bool = False, indices: slice = slice(None)) -> None:
    """Compare the models on the same registered pairs and write per-image scores.

    Args:
        scale (int): Magnification of the paired images and models.
        output (Path): Directory for the CSV file at this scale.
        full_image (bool): Use the evaluator's border on full frames. The default scores central 144 × 144 regions.
        indices (slice): Select disjoint image indices for benchmark workers.
    """
    name = f"realsr-rcan-x{scale}"
    pairs = PairedImageDataset(load_config(name).evaluation.benchmarks[0], scale)
    rcan = load_model(download_weights(name), torch.device("cpu"), scale=scale)
    weights = _load_lp_kpn(scale)
    size = 192 // scale
    rows = []
    border = scale if full_image else 24
    for index in range(len(pairs))[indices]:
        pair = pairs[index]
        rgb, gt = pair["lr"][None], pair["gt"][None]
        if not full_image:
            top, left = ((side - size) // 2 for side in rgb.shape[-2:])
            if min(top, left) < 0:
                raise ValueError(f"{pair['name']} is too small for the selected crop")
            rgb = rgb[..., top : top + size, left : left + size].contiguous()
            hr_top, hr_left = top * scale, left * scale
            gt = gt[..., hr_top : hr_top + 192, hr_left : hr_left + 192]
        scores = [float(value) for value in compute_psnr_ssim(rcan(rgb), gt, border)]
        # The released V2 model requires an input already on the HR grid.
        bicubic = F.interpolate(rgb_to_y(rgb), scale_factor=scale, mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
        target = rgb_to_y(gt)
        for prediction in (_lp_kpn(bicubic, weights), bicubic):
            scores.extend(float(value) for value in compute_psnr_ssim(prediction, target, border))
        if not all(map(isfinite, scores)):
            raise ValueError(f"Non-finite metrics for {pair['name']}")
        rows.append((pair["name"], *scores))
        if full_image:
            print(f"{scale}x {pair['name']} RealSR-RCAN {scores[0]:.4f} / {scores[1]:.6f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with Path(output, f"x{scale}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "rcan_psnr", "rcan_ssim", "lp_kpn_psnr", "lp_kpn_ssim", "bicubic_psnr", "bicubic_ssim"))
        writer.writerows(rows)
    for camera in ("Canon", "Nikon", ""):
        subset = [row for row in rows if row[0].startswith(camera)]
        if not subset:
            continue
        print(f"{scale}x {camera or 'All'}, {len(subset)} pairs, mean PSNR (dB) / SSIM")
        for i, label in enumerate(("RealSR-RCAN", "LP-KPN", "Bicubic")):
            psnr, ssim = (fmean(row[j] for row in subset) for j in (2 * i + 1, 2 * i + 2))
            print(f"  {label:12s} {psnr:.4f} / {ssim:.6f}", flush=True)


def main() -> None:
    """Run the CPU comparison for the requested scales."""
    opts = get_opts()
    cv2.setNumThreads(1)
    if not opts.full_image:
        torch.set_num_threads(1)
    output = opts.output or Path("results", "full_comparison" if opts.full_image else "pretrained_comparison")
    for scale in (opts.scale,) if opts.scale else SUPPORTED_SCALES:
        compare(scale, output, full_image=opts.full_image)


if __name__ == "__main__":
    main()
