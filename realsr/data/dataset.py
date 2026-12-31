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
import hashlib
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from realsr.config import SUPPORTED_SCALES, Config, DatasetSource
from realsr.utils.image import IMAGE_SUFFIXES, bgr_to_tensor


class PairedImageDataset(Dataset):
    """Read registered camera pairs without synthesizing low-resolution images."""

    def __init__(self, source: DatasetSource, scale: int) -> None:
        """Resolve the selected split and validate its filenames and count.

        Args:
            source (DatasetSource): Local or Hub split, optional revision and expected image count.
            scale (int): Magnification used to select a shard or a pair of image folders.

        Raises:
            FileNotFoundError: If the selected split has no paired images or Parquet shards.
            ValueError: If the requested scale, schema, image count or filenames are invalid.
        """
        if type(scale) is not int or scale not in SUPPORTED_SCALES:
            raise ValueError(f"Unsupported scale: {scale}")
        self.scale = scale
        self.spatial_scale = 1 if source.same_size else scale
        root = Path(source.dataset)
        split = source.split
        shard = f"{split}-x{scale}.parquet"
        numbered = f"{split}-[0-9]*-of-*.parquet"
        revision = None
        if not root.is_dir():
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", source.dataset):
                raise FileNotFoundError(f"Dataset directory not found: {root}")
            root = Path(
                snapshot_download(source.dataset, repo_type="dataset", revision=source.revision, allow_patterns=[f"data/{shard}", f"data/{numbered}"])
            )
            revision = root.name
        elif source.revision is not None:
            raise ValueError("Omit revision for local datasets")
        folder = Path(root, "data")
        paths = [Path(folder, shard)] if Path(folder, shard).is_file() else sorted(folder.glob(numbered))
        self.rows: ArrowDataset | None = None
        self.paths: list[tuple[Path, Path]] = []
        if paths:
            self.rows = _read_parquet(paths, source, scale)
            self.names = self.rows["filename"].to_pylist()
        elif revision is not None:
            raise FileNotFoundError(f"No {split} Parquet shards for x{scale} in {source.dataset} at {revision}")
        else:
            self.paths = _paper_pairs(root, split, scale)
            if self.paths:
                # In V1 the camera scale identifies the capture, not a difference in pixel dimensions.
                self.spatial_scale = 1
                self.names = [hr.name.removesuffix("_HR.png") + ".png" for _, hr in self.paths]
            else:
                self.paths = _image_pairs(root, split, scale)
                self.names = [lr.name for lr, _ in self.paths]
            paths = [path for pair in self.paths for path in pair]
        if not self.names or (source.expected_count is not None and len(self) != source.expected_count):
            raise ValueError(f"{source.name} x{scale} expected {source.expected_count or 'at least one'} pairs, found {len(self)}")
        if any(
            not isinstance(n, str) or Path(n).name != n or "\\" in n or ":" in n or Path(n).suffix.lower() not in IMAGE_SUFFIXES for n in self.names
        ):
            raise ValueError(f"Invalid image filename in {root}")
        if len(set(map(str.casefold, self.names))) != len(self.names):
            raise ValueError(f"Duplicate filename in {source.name} x{scale}")
        digests = {}
        for path in paths:
            with path.open("rb") as file:
                digests[path.relative_to(root).as_posix()] = hashlib.file_digest(file, "sha256").hexdigest()
        self.metadata: dict = {
            "dataset": source.dataset,
            "revision": revision,
            "split": split,
            "scale": scale,
            "num_images": len(self),
            "sha256": digests,
        }

    def __len__(self) -> int:
        """Return the number of registered pairs for this scale.

        Returns:
            int: Number of selected image pairs.
        """
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        """Prepare a full RGB pair for evaluation.

        Args:
            index (int): Position in the validation or test split.

        Returns:
            dict: Filename and aligned CHW float32 tensors in [0, 1] under `name`, `lr` and `gt`.
        """
        lr, gt = self._decode_pair(index)
        return {"lr": bgr_to_tensor(lr), "gt": bgr_to_tensor(gt), "name": self.names[index]}

    def fingerprints(self) -> set[str]:
        """Identify exact encoded image reuse across training and validation.

        Returns:
            set[str]: SHA-256 digests of both LR and HR files before decoding.
        """
        if self.rows is None:
            return set(self.metadata["sha256"].values())
        return {hashlib.sha256(blob).hexdigest() for i in range(len(self)) for blob in self._encoded_pair(i)}

    def _encoded_pair(self, index: int) -> tuple[bytes, bytes]:
        """Retrieve both encoded images from the same row or filename.

        Args:
            index (int): Position in the selected split after filtering by scale.

        Returns:
            tuple[bytes, bytes]: Encoded LR and HR images in that order.

        Raises:
            ValueError: If a Parquet record lacks embedded image bytes.
        """
        if self.rows is None:
            lr, gt = self.paths[index]
            return lr.read_bytes(), gt.read_bytes()
        row = self.rows[index]
        lr_bytes, gt_bytes = (row.column(side)[0].as_py() for side in ("lr", "gt"))
        if not lr_bytes or not gt_bytes or not lr_bytes["bytes"] or not gt_bytes["bytes"]:
            raise ValueError(f"Missing image bytes for {self.names[index]}")
        return lr_bytes["bytes"], gt_bytes["bytes"]

    def _decode_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode BGR images and validate both axes before cropping or scoring.

        Args:
            index (int): Pair to decode.

        Returns:
            tuple[np.ndarray, np.ndarray]: LR and HR images in HWC order with uint8 BGR channels.

        Raises:
            ValueError: If either image is unreadable or their dimensions disagree with the scale.
        """
        blobs = self._encoded_pair(index)
        if not all(blobs):
            raise ValueError(f"Empty image for {self.names[index]}")
        lr, gt = (cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR) for blob in blobs)
        if lr is None or gt is None:
            raise ValueError(f"Cannot decode image pair: {self.names[index]}")
        if gt.shape[:2] != tuple(side * self.spatial_scale for side in lr.shape[:2]):
            raise ValueError(f"Image size mismatch at x{self.scale}: {self.names[index]} requires HR dimensions {self.spatial_scale} times LR")
        return lr, gt


class TrainingDataset(PairedImageDataset):
    """Draw deterministic aligned LR and HR crops for each epoch."""

    def __init__(self, config: Config) -> None:
        """Initialize the shared epoch counter used by persistent workers.

        Args:
            config (Config): Training split, scale, patch size, batch size and seed.

        Raises:
            ValueError: If the training set cannot supply one complete global batch.
        """
        super().__init__(config.data.train, config.model.upscale_factor)
        if len(self) < config.data.batch_size:
            raise ValueError("Training images must fill at least one global batch")
        self.size = config.data.patch_size // self.spatial_scale
        self.seed = config.train.seed
        self.epoch = torch.zeros((), dtype=torch.long)
        if config.data.workers:
            self.epoch.share_memory_()

    def __getitem__(self, index: int) -> dict:
        """Apply the same crop, rotation and reflection to both sides of a pair.

        Args:
            index (int): Position in the training split.

        Returns:
            dict: Filename and paired RGB crops in CHW uint8 format. The training loop normalizes them after batching.

        Raises:
            ValueError: If an image is too small for the requested crop.
        """
        name = self.names[index]
        lr, gt = self._decode_pair(index)
        if min(lr.shape[:2]) < self.size:
            raise ValueError(f"Image is smaller than the requested training patch: {name}")
        rng = random.Random(f"{self.seed}:{int(self.epoch)}:{name}")
        y, x = (rng.randint(0, side - self.size) for side in lr.shape[:2])
        turns, flip = rng.randrange(4), rng.randrange(2)

        def transform(image: np.ndarray, factor: int) -> torch.Tensor:
            """Transform a crop in the coordinate system of its source image.

            Args:
                image (np.ndarray): Uncropped BGR image.
                factor (int): Coordinate multiplier. Both sides of a V1 pair use one.

            Returns:
                torch.Tensor: Rotated and optionally reflected RGB patch.
            """
            patch = image[y * factor : (y + self.size) * factor, x * factor : (x + self.size) * factor]
            patch = np.rot90(patch, turns)
            return bgr_to_tensor(patch[:, ::-1] if flip else patch, normalize=False)

        return {"lr": transform(lr, 1), "gt": transform(gt, self.spatial_scale), "name": name}


def _image_pairs(root: Path, split: str, scale: int) -> list[tuple[Path, Path]]:
    """Match local LR/HR files by exact filename, allowing one directory per camera.

    Args:
        root (Path): Dataset root containing split directories or Canon and Nikon subdirectories.
        split (str): Training or test partition.
        scale (int): Requested magnification.

    Returns:
        list[tuple[Path, Path]]: Matching paths in stable camera and filename order.
    """
    folder = Path(root, split, f"x{scale}")
    folders = [folder] if folder.is_dir() else [Path(root, camera, split, f"x{scale}") for camera in ("Canon", "Nikon")]
    pairs: list[tuple[Path, Path]] = []
    for path in folders:
        if not path.is_dir():
            continue
        lr_dir, hr_dir = Path(path, "LR"), Path(path, "HR")
        lr, hr = ({p.name for p in side.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES} for side in (lr_dir, hr_dir))
        if not lr or lr != hr:
            raise ValueError(f"Expected matching nonempty LR/HR folders at {path}, unmatched names: {sorted(lr ^ hr)[:5]}")
        pairs.extend((Path(lr_dir, name), Path(hr_dir, name)) for name in sorted(lr))
    if not pairs:
        raise FileNotFoundError(f"No RealSR camera folders, paired images at {folder} or Parquet files under {root}/data")
    return pairs


def _initialize_worker(worker_id: int) -> None:
    """Limit OpenCV and PyTorch to one thread per data loader worker.

    Args:
        worker_id (int): Worker index supplied by the data loader.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def _paper_pairs(root: Path, split: str, scale: int) -> list[tuple[Path, Path]]:
    """Match the registered LR and HR files in the original RealSR V1 archive.

    Args:
        root (Path): Extracted directory containing Canon and Nikon.
        split (str): Training or test partition.
        scale (int): Optical scale in the directory and LR suffix.

    Returns:
        list[tuple[Path, Path]]: Ordered pairs, or an empty list for other directory layouts.

    Raises:
        ValueError: If a camera folder contains incomplete pairs at the selected scale.
    """
    pairs: list[tuple[Path, Path]] = []
    for camera in ("Canon", "Nikon"):
        folder = Path(root, camera, split.capitalize(), str(scale))
        if not folder.is_dir():
            continue
        lr_suffix = f"_LR{scale}.png"
        lr = {p.name.removesuffix(lr_suffix) for p in folder.glob(f"{camera}_*{lr_suffix}")}
        hr = {p.name.removesuffix("_HR.png") for p in folder.glob(f"{camera}_*_HR.png")}
        if not lr or lr != hr:
            raise ValueError(f"Expected matching RealSR pairs at {folder}, unmatched names: {sorted(lr ^ hr)[:5]}")
        pairs.extend((Path(folder, name + lr_suffix), Path(folder, name + "_HR.png")) for name in sorted(lr))
    return pairs


def _read_parquet(paths: list[Path], source: DatasetSource, scale: int) -> ArrowDataset:
    """Read embedded image pairs from one scale shard or a complete numbered split.

    Args:
        paths (list[Path]): Ordered local shard paths.
        source (DatasetSource): Split name and required degradation.
        scale (int): Scale to select from a mixed split.

    Returns:
        ArrowDataset: A memory-mapped dataset containing just the selected pairs.
    """
    columns = ["filename", "lr", "gt", "scale", "degradation"]
    single_scale = paths[0].name == f"{source.split}-x{scale}.parquet"
    for index, path in enumerate(paths):
        if not single_scale and path.name != f"{source.split}-{index:05d}-of-{len(paths):05d}.parquet":
            raise ValueError(f"Incomplete or inconsistent shard set at {path}")
        schema = pq.read_schema(path)
        if missing := set(columns).difference(schema.names):
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        if not pa.types.is_integer(schema.field("scale").type):
            raise ValueError(f"Expected integer scale in {path}")
        for side in ("lr", "gt"):
            cell = schema.field(side).type
            if not pa.types.is_struct(cell) or cell.get_field_index("bytes") < 0:
                raise ValueError(f"Expected embedded {side}.bytes in {path}")
    rows = ArrowDataset.from_parquet([str(p) for p in paths], split=source.split, columns=columns, batch_size=8)
    factors = rows.data.column("scale").to_pylist()
    methods = rows.data.column("degradation").to_pylist()
    indices = [i for i, factor in enumerate(factors) if factor == scale]
    if single_scale and len(indices) != len(rows):
        raise ValueError(f"Unexpected scale in {paths[0]}")
    if any(methods[i] != source.degradation for i in indices):
        raise ValueError(f"{source.name} x{scale} requires {source.degradation} degradation")
    # Keep encoded bytes on disk and avoid a PIL decode in each worker.
    return rows.select(indices).with_format("arrow")


def build_training_data(
    config: Config,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[DataLoader, dict[str, DataLoader], dict]:
    """Build sharded training and full-image validation loaders.

    Args:
        config (Config): Recipe defining the data sources and global batch.
        device (torch.device): Rank-local device.
        rank (int): Process index.
        world_size (int): Number of processes sharing a global batch.

    Returns:
        tuple[DataLoader, dict[str, DataLoader], dict]: Training loader, disjoint validation loaders and data provenance for resume checks.
    """
    data = config.data
    if not 0 <= rank < world_size or data.batch_size % world_size:
        raise ValueError("Use a valid rank and a global batch_size divisible by world_size")
    dataset = TrainingDataset(config)
    pin = device.type == "cuda"
    sampler: DistributedSampler[dict] = DistributedSampler(dataset, world_size, rank, shuffle=True, seed=config.train.seed, drop_last=True)
    training = DataLoader(
        dataset,
        batch_size=data.batch_size // world_size,
        sampler=sampler,
        num_workers=data.workers,
        persistent_workers=data.workers > 0,
        prefetch_factor=data.prefetch_factor if data.workers else None,
        multiprocessing_context="spawn" if data.workers else None,
        generator=torch.Generator().manual_seed(config.train.seed + rank),
        pin_memory=pin,
        drop_last=True,
        worker_init_fn=_initialize_worker,
    )
    validation, benchmarks = {}, {}
    originals = dataset.fingerprints()
    for source in config.evaluation.benchmarks:
        pairs = PairedImageDataset(source, config.model.upscale_factor)
        if originals.intersection(pairs.fingerprints()):
            raise ValueError(f"Training images overlap with {source.name}")
        benchmarks[source.name] = pairs.metadata
        # RealSR images vary in size. Stream them instead of caching decoded full frames on every rank.
        validation[source.name] = DataLoader(pairs, batch_size=1, sampler=range(rank, len(pairs), world_size), pin_memory=pin)
    return training, validation, {"train": dataset.metadata, "benchmarks": benchmarks}
