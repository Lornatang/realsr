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
"""Compare the released RGB RealSR-RCAN models and the authors' Y-only LP-KPN on V3 crops."""

import argparse
import csv
import hashlib
import re
from pathlib import Path
from statistics import fmean
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from realsr import load_config
from realsr.data.dataset import PairedImageDataset
from realsr.metrics.quality import compute_psnr_ssim, rgb_to_y
from realsr.utils.checkpoint import load_model
from realsr.utils.files import download_weights

_SOURCE = "https://raw.githubusercontent.com/csjcai/RealSR/f8c724ad8363b6f51c1ccfe8ccd9a08f9c845e7c/Test"
_DIGESTS = {
    "LP-KPN.prototxt": "336520c04dc04e55ca32dfa69bdaf510fb64810f56d085325129c00f3ffed88b",
    "Models/2/LP-KPN.caffemodel": "088d4634a6b20b65b7d4c333ab327fe980a0e63ce3833970918e5f909c05ac80",
    "Models/3/LP-KPN.caffemodel": "c96b0bcdfc724db19cc979057909806bf83f6d5a2c9f482286cba69d730cb40c",
    "Models/4/LP-KPN.caffemodel": "4777124db00b74a7798314c653c89d15636449f23e3dea2560eee52564019761",
}
_Weights = dict[str, tuple[torch.Tensor, torch.Tensor]]


def get_opts() -> argparse.Namespace:
    """Parse the optional scale and output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(2, 3, 4), help="Compare one scale (default: all three)")
    parser.add_argument("--output", type=Path, default=Path("results/pretrained_comparison"), help="Directory for per-image CSV scores")
    return parser.parse_args()


def _fetch(path: str) -> bytes:
    """Read a pinned file from the authors' quantitative model release."""
    with urlopen(f"{_SOURCE}/{path}", timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != _DIGESTS[path]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def _load_lp_kpn(scale: int) -> _Weights:
    """Use OpenCV 4 only to decode the 43 Caffe convolution layers."""
    if not hasattr(cv2.dnn, "readNetFromCaffe"):
        raise RuntimeError("The Caffe importer requires OpenCV 4. See docs/experiments.md for the isolated comparison command.")
    # Stock Caffe parsers do not know the authors' custom layer options. Their operations are implemented below.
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
    """Apply the authors' Test/LP-KPN.prototxt and custom pyramid, shuffle and pixel convolution layers."""
    # MatCaffe receives the MATLAB image in column-major order.
    image = luma.transpose(-2, -1).contiguous()
    taps = image.new_tensor([1, 4, 6, 4, 1])
    kernel = torch.outer(taps, taps)[None, None] / 256

    def expand(x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose2d(x, 4 * kernel, stride=2, padding=2, output_padding=1)

    def conv(x: torch.Tensor, name: str) -> torch.Tensor:
        return F.conv2d(x, *weights[name], padding=1)

    half = F.conv2d(image, kernel, stride=2, padding=2)
    base = F.conv2d(half, kernel, stride=2, padding=2)
    skip = conv(F.pixel_unshuffle(image, 4), "conv1")
    features = skip
    for index in range(2, 34, 2):
        features = features + conv(conv(features, f"conv{index}").relu_(), f"conv{index + 1}")
    features = skip + conv(features, "conv34")

    def filter_band(band: torch.Tensor, branch: str, factor: int) -> torch.Tensor:
        x = F.pixel_shuffle(features, factor) if factor > 1 else features
        x = conv(x, f"conv{branch}35").relu_()
        kernels = conv(conv(x, f"conv{branch}36").relu_(), f"Kernel{branch}")
        return (F.unfold(band, 5, padding=2).view_as(kernels) * kernels).sum(1, keepdim=True)

    coarse = filter_band(base, "A", 1)
    middle = filter_band(half - expand(base), "B", 2) + expand(coarse)
    fine = filter_band(image - expand(half), "C", 4) + expand(middle)
    return fine.transpose(-2, -1).clamp(0, 1)


@torch.inference_mode()
def compare(scale: int, output: Path) -> None:
    """Measure each registered pair on a common 144 × 144 area inside a 192 × 192 HR crop."""
    name = f"realsr-rcan-x{scale}"
    pairs = PairedImageDataset(load_config(name).evaluation.benchmarks[0], scale)
    rcan = load_model(download_weights(name), torch.device("cpu"), scale=scale)
    weights = _load_lp_kpn(scale)
    size = 192 // scale
    rows = []
    for index in range(len(pairs)):
        pair = pairs[index]
        top, left = ((side - size) // 2 for side in pair["lr"].shape[1:])
        if min(top, left) < 0:
            raise ValueError(f"{pair['name']} is too small for the selected crop")
        rgb = pair["lr"][None, :, top : top + size, left : left + size].contiguous()
        hr_top, hr_left = top * scale, left * scale
        target = rgb_to_y(pair["gt"][None, :, hr_top : hr_top + 192, hr_left : hr_left + 192])
        # The released V2 model requires an input already on the HR grid.
        bicubic = F.interpolate(rgb_to_y(rgb), scale_factor=scale, mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
        predictions = (rgb_to_y(rcan(rgb)), _lp_kpn(bicubic, weights), bicubic)
        scores = [float(value) for pred in predictions for value in compute_psnr_ssim(pred, target, border=24)]
        rows.append((pair["name"], *scores))

    output.mkdir(parents=True, exist_ok=True)
    with Path(output, f"x{scale}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "rcan_psnr", "rcan_ssim", "lp_kpn_psnr", "lp_kpn_ssim", "bicubic_psnr", "bicubic_ssim"))
        writer.writerows(rows)
    for camera in ("Canon", "Nikon", ""):
        subset = [row for row in rows if row[0].startswith(camera)]
        print(f"{scale}x {camera or 'All'}, {len(subset)} pairs, mean PSNR (dB) / SSIM")
        for i, label in enumerate(("RealSR-RCAN", "LP-KPN", "Bicubic")):
            psnr, ssim = (fmean(row[j] for row in subset) for j in (2 * i + 1, 2 * i + 2))
            print(f"  {label:12s} {psnr:.4f} / {ssim:.6f}", flush=True)


def main() -> None:
    """Run the CPU comparison for the requested scales."""
    opts = get_opts()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for scale in (opts.scale,) if opts.scale else (2, 3, 4):
        compare(scale, opts.output)


if __name__ == "__main__":
    main()
