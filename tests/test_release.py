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
import os
from importlib.resources import files
from urllib.request import urlopen

import pytest
import torch

from realsr import load_config
from realsr.data.dataset import PairedImageDataset
from realsr.utils.checkpoint import load_model
from realsr.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("REALSR_RELEASE_TESTS") != "1", reason="Set REALSR_RELEASE_TESTS=1 to check public weights and data")


def test_release_manifest_matches_package():
    """Verify that the public checksum list matches the one used by the installed CLI."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=60) as response:
        assert response.read() == files("realsr").joinpath("SHA256SUMS").read_bytes()


@pytest.mark.parametrize(
    "scale,means,pixel",
    [
        (2, [0.381132511, 0.472498335, 0.478904334], [0.11752443, 0.74550951, 0.58287346]),
        (3, [0.353063242, 0.425551308, 0.442051235], [0.05299136, 0.72289848, 0.42747790]),
        (4, [0.373203323, 0.454134717, 0.485955684], [0.05407570, 0.88387251, 0.55902445]),
    ],
)
def test_released_weights(scale, means, pixel):
    """Check each release against the unmodified f91d0a2 CPU model's predictions.

    Args:
        scale (int): Magnification of the model under test.
        means (list[float]): Reference output mean for each RGB channel.
        pixel (list[float]): Reference output at row 4 and column 7.
    """
    path = download_weights(f"realsr-rcan-x{scale}")
    assert path.name == f"realsr-rcan-x{scale}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert set(payload) == {"kind", "architecture", "parameters"}
    assert payload["kind"] == "realsr.model.v1" and payload["architecture"]["upscale_factor"] == scale
    model = load_model(path, torch.device("cpu"))
    assert model.upscale_factor == scale and len(model.state_dict()) == 1645
    x = torch.arange(3 * 12 * 16).reshape(1, 3, 12, 16).remainder(251).float() / 250
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (1, 3, 12 * scale, 16 * scale)
    assert y.mean((0, 2, 3)).tolist() == pytest.approx(means, abs=1e-5)
    assert y[0, :, 4, 7].tolist() == pytest.approx(pixel, abs=1e-5)
    with pytest.raises(ValueError, match="scale"):
        load_model(path, torch.device("cpu"), scale=3 if scale == 2 else 2)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_real_capture_pairs(scale):
    """Check the image count and shape of a sample from each camera.

    Args:
        scale (int): Magnification of the pinned test shard.
    """
    config = load_config(f"realsr-rcan-x{scale}")
    dataset = PairedImageDataset(config.evaluation.benchmarks[0], scale)
    assert len(dataset) == 100
    assert list(dataset.metadata["sha256"]) == [f"data/test-x{scale}.parquet"]
    for camera in ("Canon", "Nikon"):
        indices = [i for i, name in enumerate(dataset.names) if name.startswith(camera)]
        assert len(indices) == 50
        pair = dataset[indices[0]]
        assert pair["gt"].shape[1:] == tuple(dim * scale for dim in pair["lr"].shape[1:])
