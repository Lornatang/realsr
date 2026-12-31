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
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from conftest import make_image_pair, write_shard

from realsr.config import Config, DatasetSource, load_config
from realsr.data.dataset import PairedImageDataset, TrainingDataset, build_training_data


def test_real_capture_shard_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Request only the pinned scale and avoid reading unrelated training or test scales.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replace the Hub download with a local snapshot.
        tmp_path (Path): Snapshot with one matching and one unrelated scale.
    """
    cfg = load_config("realsr-rcan-x3")
    source = cfg.evaluation.benchmarks[0]
    write_shard(tmp_path, [make_image_pair(scale=3)], "test-x3.parquet")
    write_shard(tmp_path, [{"invalid": True}], "test-x4.parquet")

    def snapshot(dataset: str, *, repo_type: str, revision: str | None, allow_patterns: list[str]) -> str:
        """Check remote access before returning the local mock snapshot.

        Args:
            dataset (str): Requested Hub repository ID.
            repo_type (str): Type of Hub repository.
            revision (str | None): Snapshot commit pinned by the recipe.
            allow_patterns (list[str]): File patterns requested by the loader.

        Returns:
            str: Path to the local snapshot.
        """
        assert (dataset, repo_type, revision) == ("ChangyuLiu/RealSRV3", "dataset", source.revision)
        assert "data/test-x3.parquet" in allow_patterns
        assert "data/test-x4.parquet" not in allow_patterns
        return str(tmp_path)

    monkeypatch.setattr("realsr.data.dataset.snapshot_download", snapshot)
    with pytest.raises(ValueError, match="expected 100"):
        PairedImageDataset(source, 3)
    ds = PairedImageDataset(replace(source, expected_count=1), 3)
    assert ds.metadata["revision"] == tmp_path.name
    assert list(ds.metadata["sha256"]) == ["data/test-x3.parquet"]
    assert ds[0]["gt"].shape == (3, 48, 60)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_hub_training_pairs_keep_registered_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scale: int) -> None:
    """Load just the selected V1 shard with the same row schema as the V3 benchmark.

    Args:
        tmp_path (Path): Local snapshot returned by the Hub mock.
        monkeypatch (pytest.MonkeyPatch): Redirect downloads and check the requested files.
        scale (int): Magnification of the original camera captures.
    """
    cfg = load_config(f"realsr-rcan-x{scale}")
    source = replace(cfg.data.train, expected_count=2)
    cfg = replace(cfg, data=replace(cfg.data, train=source, batch_size=2, workers=0))
    image = np.random.default_rng(31).integers(0, 150, (213, 241, 3), dtype=np.uint8)
    rows = [make_image_pair(f"{camera}_001.png", scale, lr_image=image, gt_image=image + 3) | {"camera": camera} for camera in ("Canon", "Nikon")]
    write_shard(tmp_path, rows, f"train-x{scale}.parquet")
    write_shard(tmp_path, [{"invalid": True}], f"test-x{scale}.parquet")

    def snapshot(dataset: str, *, repo_type: str, revision: str | None, allow_patterns: list[str]) -> str:
        """Check the pinned training request and return the mock snapshot.

        Args:
            dataset (str): Requested Hub repository.
            repo_type (str): Type of Hub resource.
            revision (str | None): Pinned snapshot.
            allow_patterns (list[str]): Files allowed in this request.

        Returns:
            str: Path to the snapshot on disk.
        """
        assert (dataset, repo_type, revision) == ("ChangyuLiu/RealSRV1", "dataset", source.revision)
        assert allow_patterns == [f"data/train-x{scale}.parquet", "data/train-[0-9]*-of-*.parquet"]
        return str(tmp_path)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("realsr.data.dataset.snapshot_download", snapshot)
    pairs = TrainingDataset(cfg)
    assert list(pairs.metadata["sha256"]) == [f"data/train-x{scale}.parquet"]
    assert pairs.spatial_scale == 1 and pairs.scale == scale
    for pair in (pairs[0], pairs[1]):
        assert pair["lr"].shape == pair["gt"].shape == (3, 192, 192)
        torch.testing.assert_close(pair["gt"], pair["lr"] + 3)
    with pytest.raises(ValueError, match="size mismatch"):
        PairedImageDataset(replace(source, same_size=False), scale)[0]
    Path(tmp_path, "data", f"train-x{scale}.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="train Parquet"):
        TrainingDataset(cfg)


def test_mixed_scale_numbered_shards(tmp_path: Path) -> None:
    """Select rows across shards and correctly map nonconsecutive row indices.

    Args:
        tmp_path (Path): Directory containing the numbered Parquet files.
    """
    write_shard(tmp_path, [make_image_pair("b.png", 2), make_image_pair("a.png", 3)], "test-00000-of-00002.parquet")
    source = DatasetSource(str(tmp_path))
    with pytest.raises(ValueError, match="Incomplete"):
        PairedImageDataset(source, 3)
    write_shard(tmp_path, [make_image_pair("a.png", 2), make_image_pair("b.png", 3, value=1)], "test-00001-of-00002.parquet")
    pairs = PairedImageDataset(source, 3)
    assert pairs.names == ["a.png", "b.png"]
    assert pairs[1]["lr"].shape == (3, 16, 20) and pairs[1]["lr"][0, 0, 0].item() == pytest.approx(1 / 255)


@pytest.mark.parametrize(
    "update,error",
    [
        ({"scale": 4}, "Unexpected scale"),
        ({"degradation": "bicubic"}, "degradation"),
        ({"filename": "../bad.png"}, "filename"),
        ({"filename": "a\\b.png"}, "filename"),
        ({"filename": "unsafe.jpg:alternate.png"}, "filename"),
        ({"scale": 2.0}, "integer scale"),
        ({"lr": "elsewhere.png"}, "embedded lr"),
    ],
)
def test_reject_invalid_shard(tmp_path: Path, update: dict, error: str) -> None:
    """Reject inconsistent metadata before inference and saving.

    Args:
        tmp_path (Path): Directory for the invalid shard.
        update (dict): Replacement values for one field of a valid row.
        error (str): Expected fragment of the validation error.
    """
    write_shard(tmp_path, [make_image_pair() | update], "test-x2.parquet")
    with pytest.raises(ValueError, match=error):
        PairedImageDataset(DatasetSource(str(tmp_path)), 2)


def test_duplicate_and_invalid_target(tmp_path: Path) -> None:
    """Reject duplicate targets across case-insensitive filesystems and misaligned images.

    Args:
        tmp_path (Path): Local snapshot for the filename and shape checks.
    """
    source = DatasetSource(str(tmp_path))
    write_shard(tmp_path, [make_image_pair("a.png"), make_image_pair("A.png")])
    with pytest.raises(ValueError, match="Duplicate"):
        PairedImageDataset(source, 2)
    write_shard(tmp_path, [make_image_pair(gt_image=np.zeros((32, 39, 3), dtype=np.uint8))])
    with pytest.raises(ValueError, match="size mismatch"):
        PairedImageDataset(source, 2)[0]


@pytest.mark.parametrize("camera", ["", "Nikon"])
def test_local_pair_by_name(tmp_path: Path, camera: str) -> None:
    """Match filenames even if source and target were created in opposite orders.

    Args:
        tmp_path (Path): Root of the training split.
        camera (str): Camera folder name or an empty string for the combined layout.
    """
    for side, factor in (("LR", 1), ("HR", 3)):
        root = Path(tmp_path, camera, "train", "x3", side)
        root.mkdir(parents=True)
        for v in (21, 61) if side == "LR" else (61, 21):
            assert cv2.imwrite(str(Path(root, f"Nikon_{v}.png")), np.full((9 * factor, 11 * factor, 3), v, np.uint8))
    source = DatasetSource(str(tmp_path), "train")
    dataset = PairedImageDataset(source, 3)
    assert len(dataset) == 2 and len(dataset.fingerprints()) == 4
    for i in range(len(dataset)):
        pair = dataset[i]
        assert pair["gt"].shape == (3, 27, 33)
        assert pair["gt"][0, 0, 0] == pair["lr"][0, 0, 0]
    Path(tmp_path, camera, "train", "x3", "LR", "Nikon_61.png").unlink()
    with pytest.raises(ValueError, match="matching"):
        PairedImageDataset(source, 3)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_paper_pairs_keep_the_registered_grid(tmp_path: Path, scale: int) -> None:
    """Match the original archive by camera, split and scale, keeping equal-sized crops.

    Args:
        tmp_path (Path): Temporary root for an unmodified archive layout.
        scale (int): Camera scale, independent of the stored pixel dimensions.
    """
    cfg = load_config(f"realsr-rcan-x{scale}")
    source = replace(cfg.data.train, dataset=str(tmp_path), revision=None, expected_count=2)
    image = np.random.default_rng(7).integers(0, 200, (205, 221, 3), dtype=np.uint8)
    for camera in ("Canon", "Nikon"):
        for split, offset in (("Train", 1), ("Test", 2)):
            root = Path(tmp_path, camera, split, str(scale))
            root.mkdir(parents=True)
            assert cv2.imwrite(str(Path(root, f"{camera}_001_LR{scale}.png")), image)
            assert cv2.imwrite(str(Path(root, f"{camera}_001_HR.png")), image + offset)
    cfg = replace(cfg, data=replace(cfg.data, train=source, batch_size=2, workers=0))
    training = TrainingDataset(cfg)
    assert training.names == ["Canon_001.png", "Nikon_001.png"]
    assert training.metadata["scale"] == scale
    for i in range(2):
        pair = training[i]
        assert pair["lr"].shape == pair["gt"].shape == (3, 192, 192)
        torch.testing.assert_close(pair["lr"] + 1, pair["gt"])
    test = PairedImageDataset(replace(source, split="test"), scale)[0]
    assert test["lr"].shape == (3, 205, 221)
    torch.testing.assert_close(test["lr"] + 2 / 255, test["gt"])

    lr = Path(tmp_path, "Nikon", "Train", str(scale), f"Nikon_001_LR{scale}.png")
    assert cv2.imwrite(str(lr), image[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        TrainingDataset(cfg)[1]
    lr.unlink()
    with pytest.raises(ValueError, match="matching"):
        TrainingDataset(cfg)


def test_augmentation_preserves_correspondence(sample_config: Config) -> None:
    """Use a single spatial transform per real pair and reproduce it independently of read order.

    Args:
        sample_config (Config): Training recipe with aligned synthetic pairs and a fixed seed.
    """
    data = TrainingDataset(sample_config)
    first = data[1]
    assert first["lr"].shape == (3, 8, 8)
    assert first["lr"].dtype == first["gt"].dtype == torch.uint8
    for epoch in (0, 1, 2, 0):
        data.epoch.fill_(epoch)
        pair = data[1]
        torch.testing.assert_close(pair["gt"], pair["lr"].repeat_interleave(2, 1).repeat_interleave(2, 2))
        assert torch.equal(pair["gt"], first["gt"]) == (epoch == 0)


def test_partitions_and_training_overlap(sample_config: Config) -> None:
    """Partition validation without duplicates and detect reused images across splits.

    Args:
        sample_config (Config): Local training and validation sources to partition across ranks.
    """
    cpu = torch.device("cpu")
    cfg = sample_config
    loaders = [build_training_data(cfg, cpu, rank=i, world_size=2) for i in (0, 1)]
    assert [len(validation["A"]) for _, validation, _ in loaders] == [1, 0]
    assert [len(validation["B"]) for _, validation, _ in loaders] == [1, 1]
    assert loaders[0][2] == loaders[1][2]
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(cfg, cpu, world_size=3)
    with pytest.raises(ValueError, match="overlap"):
        build_training_data(replace(cfg, evaluation=replace(cfg.evaluation, benchmarks=(cfg.data.train,))), cpu)
    with pytest.raises(ValueError, match="smaller"):
        TrainingDataset(replace(cfg, data=replace(cfg.data, patch_size=192)))[0]
