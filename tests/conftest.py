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
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from realsr.config import Config, DataConfig, DatasetSource, EvaluationConfig, ModelConfig, OptimizerConfig, TrainingConfig


@pytest.fixture(scope="session", autouse=True)
def single_thread() -> Iterator[None]:
    """Keep small CPU regressions deterministic and inexpensive.

    Yields:
        None: Control to the test session with one CPU thread.
    """
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def encode_image(image: np.ndarray) -> dict:
    """Encode an image as a Hugging Face image cell.

    Args:
        image (np.ndarray): OpenCV image to encode as PNG.

    Returns:
        dict: Embedded PNG bytes and a null path.
    """
    return {"bytes": cv2.imencode(".png", image)[1].tobytes(), "path": None}


def write_shard(root: Path, rows: list[dict], file: str = "test-00000-of-00001.parquet") -> Path:
    """Write one Parquet shard under the snapshot's data directory.

    Args:
        root (Path): Snapshot root directory.
        rows (list[dict]): Records to serialize in order.
        file (str): Shard filename. Defaults to a single test shard.

    Returns:
        Path: Path to the written shard.
    """
    path = Path(root, "data", file)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def make_image_pair(
    name: str = "a.png",
    scale: int = 2,
    value: int = 127,
    lr_size: tuple[int, int] = (16, 20),
    lr_image: np.ndarray | None = None,
    gt_image: np.ndarray | None = None,
) -> dict:
    """Build a benchmark pair at the requested scale.

    Args:
        name (str): Filename stored with the pair. Defaults to a.png.
        scale (int): Ratio of target to input dimensions. Defaults to 2.
        value (int): Intensity shared by all channels. Defaults to 127.
        lr_size (tuple[int, int]): LR height and width. Defaults to 16x20.
        lr_image (np.ndarray | None): Explicit LR image instead of a constant color.
        gt_image (np.ndarray | None): Explicit GT image instead of a constant color.

    Returns:
        dict: Benchmark row with embedded low-resolution and ground truth images.
    """
    height, width = lr_size
    if lr_image is None:
        lr_image = np.full((height, width, 3), value, np.uint8)
    if gt_image is None:
        gt_image = np.full((height * scale, width * scale, 3), value, np.uint8)
    return {"filename": name, "scale": scale, "degradation": "real_capture", "lr": encode_image(lr_image), "gt": encode_image(gt_image)}


@pytest.fixture
def sample_config(tmp_path: Path) -> Config:
    """Create a small training recipe with two synthetic benchmarks.

    Args:
        tmp_path (Path): Temporary directory for the three local snapshots.

    Returns:
        Config: One-epoch recipe with three originals and two benchmarks of unequal size.
    """
    rng = np.random.default_rng(7)
    pairs = []
    for i in range(3):
        lr = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
        gt = lr.repeat(2, axis=0).repeat(2, axis=1)
        pairs.append(make_image_pair(f"{i}.png", lr_image=lr, gt_image=gt))
    originals = Path(tmp_path, "originals")
    benchmark_a = Path(tmp_path, "A")
    benchmark_b = Path(tmp_path, "B")
    write_shard(originals, pairs, "train-x2.parquet")
    write_shard(benchmark_a, [make_image_pair(scale=scale, value=0) for scale in (2, 3, 4)])
    write_shard(benchmark_b, [make_image_pair(name, value=value) for name, value in (("a.png", 127), ("b.png", 230))], "test-x2.parquet")
    return Config(
        model=ModelConfig(upscale_factor=2, channels=16, reduction=4, num_rg=1, num_rcab=1),
        data=DataConfig(train=DatasetSource(str(originals), "train", expected_count=3), workers=0, batch_size=2, patch_size=16),
        train=TrainingConfig(epochs=1, ema_decay=0.9),
        optimizer=OptimizerConfig(step_size=1),
        evaluation=EvaluationConfig(benchmarks=(DatasetSource(str(benchmark_a)), DatasetSource(str(benchmark_b)))),
    )
