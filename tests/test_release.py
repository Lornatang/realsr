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
from collections import Counter
from importlib.resources import files
from urllib.request import urlopen

import pyarrow.parquet as pq
import pytest
import torch
from huggingface_hub import hf_hub_download

from datasets import Features, Image, Value
from realsr import load_config
from realsr.data.dataset import PairedImageDataset, TrainingDataset
from realsr.utils.checkpoint import load_model
from realsr.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("REALSR_RELEASE_TESTS") != "1", reason="Set REALSR_RELEASE_TESTS=1 to check public weights and data")


def test_release_manifest_matches_package() -> None:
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
def test_released_weights(scale: int, means: list[float], pixel: list[float]) -> None:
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
def test_real_capture_pairs(scale: int) -> None:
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


@pytest.mark.parametrize("scale,canon,nikon", [(2, 71, 82), (3, 102, 102), (4, 71, 77)])
def test_real_training_shard(scale: int, canon: int, nikon: int) -> None:
    """Verify the hosted split, paired Image columns, camera counts and registered crops.

    Args:
        scale (int): Optical scale of the selected Hub shard.
        canon (int): Number of Canon training pairs.
        nikon (int): Number of Nikon training pairs.
    """
    config = load_config(f"realsr-rcan-x{scale}")
    source = config.data.train
    filename = f"data/train-x{scale}.parquet"
    dataset = TrainingDataset(config)
    assert dataset.metadata["revision"] == source.revision
    assert list(dataset.metadata["sha256"]) == [filename]
    path = hf_hub_download(source.dataset, filename, repo_type="dataset", revision=source.revision)
    assert Features.from_arrow_schema(pq.read_schema(path)) == Features(
        filename=Value("string"),
        scale=Value("int16"),
        degradation=Value("string"),
        camera=Value("string"),
        lr=Image(),
        gt=Image(),
    )
    cameras = pq.read_table(path, columns=["camera"])["camera"].to_pylist()
    assert Counter(cameras) == {"Canon": canon, "Nikon": nikon}
    assert all(name.startswith(f"{camera}_") for name, camera in zip(dataset.names, cameras, strict=True))
    for camera in ("Canon", "Nikon"):
        pair = dataset[cameras.index(camera)]
        assert pair["lr"].shape == pair["gt"].shape == (3, 192, 192)
