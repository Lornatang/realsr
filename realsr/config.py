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
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import yaml

SUPPORTED_SCALES = (2, 3, 4)
PRETRAINED_DIR = Path("results", "pretrained_models")
TRAIN_DIR = Path("results", "train")


def _validate_int(name: str, value: int, minimum: int = 1) -> None:
    """Require an integer in range and reject booleans.

    Args:
        name (str): Configuration field to report.
        value (int): Field value to check.
        minimum (int): Inclusive lower bound.

    Raises:
        ValueError: If the value is not an integer or is below the minimum.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class DatasetSource:
    """Identify one paired split on the Hub or in a local dataset.

    Attributes:
        dataset (str): Hub repository ID or path to a local snapshot directory.
        split (str): Split prefix used in the Parquet filenames.
        revision (str | None): Hub commit, tag or branch. Leave unset for local snapshots.
        degradation (str): Required acquisition label for Parquet pairs.
        expected_count (int | None): Optional pair count at the selected scale.
        same_size (bool): Require LR and HR images on the same pixel grid, as in RealSR V1 and V2.
    """

    dataset: str
    split: str = "test"
    revision: str | None = None
    degradation: str = "real_capture"
    expected_count: int | None = None
    same_size: bool = False

    def __post_init__(self) -> None:
        """Validate the source fields before resolving any files.

        Raises:
            ValueError: If the dataset, split or optional revision is invalid.
        """
        if not isinstance(self.dataset, str) or not self.dataset.strip() or Path(self.dataset).name in ("", "..") or "\\" in Path(self.dataset).name:
            raise ValueError("Expected a named dataset or snapshot")
        if not isinstance(self.split, str) or not self.split.replace("_", "").isalnum():
            raise ValueError("Invalid dataset split")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Invalid dataset revision")

        if not isinstance(self.degradation, str) or not self.degradation.strip():
            raise ValueError("Expected a degradation label")
        if self.expected_count is not None:
            _validate_int("expected_count", self.expected_count)
        if type(self.same_size) is not bool:
            raise ValueError("same_size must be boolean")

    @property
    def name(self) -> str:
        """The repository or directory basename used in evaluation reports.

        Returns:
            str: Name used in reports and saved runs.
        """
        return Path(self.dataset).name


@dataclass(frozen=True)
class ModelConfig:
    """Define the RGB RCAN backbone, magnification and optional initialization.

    Attributes:
        in_channels (int): Three input channels in RGB order.
        channels (int): Trunk width, divisible by the 16 positions in a 4 × 4 block.
        reduction (int): Channel reduction factor for each attention bottleneck.
        num_rg (int): Number of residual groups.
        num_rcab (int): Number of residual channel attention blocks per group.
        upscale_factor (int): Magnification of the LR input, independent of the three pyramid levels.
        initial_weights (str | None): Model file used to initialize a fresh training run.
    """

    in_channels: int = 3
    channels: int = 64
    reduction: int = 16
    num_rg: int = 10
    num_rcab: int = 20
    upscale_factor: int = 4
    initial_weights: str | None = None

    def __post_init__(self) -> None:
        """Check channel counts before building the pyramid and attention modules."""
        if type(self.upscale_factor) is not int or self.upscale_factor not in SUPPORTED_SCALES:
            raise ValueError(f"upscale_factor must be one of {SUPPORTED_SCALES}")
        if type(self.in_channels) is not int or self.in_channels != 3:
            raise ValueError("RealSR requires three RGB channels")
        for name in ("channels", "reduction", "num_rg", "num_rcab"):
            _validate_int(name, getattr(self, name))
        if self.channels % 16:
            raise ValueError("channels must be divisible by 16 for 4x pixel unshuffle")
        if self.reduction > self.channels:
            raise ValueError("reduction must not exceed channels")
        if self.initial_weights is not None and (not isinstance(self.initial_weights, str) or not self.initial_weights.strip()):
            raise ValueError("Invalid initial_weights")

    @property
    def architecture(self) -> dict[str, int]:
        """Arguments used to construct the network, excluding initial weights.

        Returns:
            dict[str, int]: Constructor arguments for the network.
        """
        values = asdict(self)
        del values["initial_weights"]
        return values


@dataclass(frozen=True)
class DataConfig:
    """Configure aligned HR crops and rank-local input pipelines.

    Attributes:
        train (DatasetSource): Registered training pairs for the selected scale.
        patch_size (int): HR crop side in pixels. V1 uses the same coordinates and extent for both images.
        batch_size (int): Global number of pairs divided evenly among training processes.
        workers (int): Data loader workers per process. Zero loads samples in the training process.
        prefetch_factor (int): Number of batches queued by each worker when workers are enabled.
    """

    train: DatasetSource
    patch_size: int = 192
    batch_size: int = 16
    workers: int = 4
    prefetch_factor: int = 2

    def __post_init__(self) -> None:
        """Validate the training source, patch dimensions and loader settings."""
        if not isinstance(self.train, DatasetSource):
            raise ValueError("Provide a training source")
        _validate_int("patch_size", self.patch_size)
        _validate_int("batch_size", self.batch_size)
        _validate_int("workers", self.workers, minimum=0)
        _validate_int("prefetch_factor", self.prefetch_factor)


@dataclass(frozen=True)
class TrainingConfig:
    """Specify the epoch budget, reproducibility and optional moving average.

    Attributes:
        epochs (int): Target number of completed epochs, including a resumed prefix.
        seed (int): Base seed for model initialization, sampling and augmentation.
        ema_decay (float | None): Exponential decay or None to evaluate the current network.
        amp (bool): Enable mixed precision on CUDA during training.
        log_interval (int): Number of global steps between loss reports.
    """

    epochs: int = 1000
    seed: int = 0
    ema_decay: float | None = 0.99998
    amp: bool = True
    log_interval: int = 100

    def __post_init__(self) -> None:
        """Validate epoch counts, logging frequency and EMA settings.

        Raises:
            ValueError: If a field is invalid.
        """
        _validate_int("epochs", self.epochs)
        if type(self.amp) is not bool:
            raise ValueError("amp must be boolean")
        _validate_int("seed", self.seed, minimum=0)
        _validate_int("log_interval", self.log_interval)
        if self.ema_decay is not None and (type(self.ema_decay) not in (int, float) or not isfinite(self.ema_decay) or not 0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must be in [0, 1) or null")


@dataclass(frozen=True)
class OptimizerConfig:
    """Configure Adam and its epoch-based learning rate schedule.

    Attributes:
        lr (float): Base Adam learning rate.
        betas (tuple[float, float]): Exponential decay rates for the two Adam moments.
        eps (float): Constant added to the denominator in the Adam update.
        weight_decay (float): Optional L2 penalty applied by Adam.
        step_size (int): Number of completed epochs between learning rate changes.
        gamma (float): Learning rate multiplier at each milestone.
    """

    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    step_size: int = 200
    gamma: float = 0.5

    def __post_init__(self) -> None:
        """Require positive Adam parameters and learning rate schedule values.

        Raises:
            ValueError: If a field is invalid.
        """
        for name, value in (("lr", self.lr), ("eps", self.eps), ("gamma", self.gamma)):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}")
        if type(self.weight_decay) not in (int, float) or not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid weight_decay")
        if not isinstance(self.betas, tuple) or len(self.betas) != 2:
            raise ValueError("betas must contain two values")
        if any(type(beta) not in (int, float) or not isfinite(beta) or not 0 <= beta < 1 for beta in self.betas):
            raise ValueError("betas must be in [0, 1)")
        _validate_int("step_size", self.step_size)


@dataclass(frozen=True)
class LossConfig:
    """Set the positive mean absolute RGB reconstruction coefficient.

    Attributes:
        pixel (float): Multiplier applied to the RGB L1 loss between prediction and target.
    """

    pixel: float = 1.0

    def __post_init__(self) -> None:
        """Reject a nonfinite or disabled reconstruction loss.

        Raises:
            ValueError: If pixel is not a positive finite number.
        """
        if type(self.pixel) not in (int, float) or not isfinite(self.pixel) or self.pixel <= 0:
            raise ValueError("Invalid pixel loss weight")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configure benchmark scoring and checkpoint selection settings.

    Attributes:
        benchmarks (tuple[DatasetSource, ...]): Datasets with equal weight in the reported mean.
        selection_metric (str): Maximize mean PSNR or SSIM.
        y_only (bool): Measure BT.601 luminance instead of RGB.
    """

    benchmarks: tuple[DatasetSource, ...]
    selection_metric: str = "psnr"
    y_only: bool = True

    def __post_init__(self) -> None:
        """Validate benchmark identities, metric selection and pair policy.

        Raises:
            ValueError: If a field is invalid.
        """
        if not self.benchmarks or not all(isinstance(source, DatasetSource) for source in self.benchmarks):
            raise ValueError("Provide at least one benchmark")
        if len({source.name.casefold() for source in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("Benchmarks must have unique names")
        if self.selection_metric not in ("psnr", "ssim"):
            raise ValueError("selection_metric must be psnr or ssim")
        if type(self.y_only) is not bool:
            raise ValueError("y_only must be boolean")


@dataclass(frozen=True)
class Config:
    """Combine validated settings for one training or evaluation recipe.

    Attributes:
        model (ModelConfig): Architecture and initialization.
        data (DataConfig): Training source, crop sampling and batching.
        train (TrainingConfig): Runtime settings and target epoch.
        optimizer (OptimizerConfig): Adam and learning rate schedule settings.
        loss (LossConfig): Pixel loss coefficient.
        evaluation (EvaluationConfig): Checkpoint selection and benchmark settings.
    """

    data: DataConfig
    evaluation: EvaluationConfig
    model: ModelConfig = ModelConfig()
    train: TrainingConfig = TrainingConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    loss: LossConfig = LossConfig()

    def __post_init__(self) -> None:
        """Require divisible HR patches when the LR image is smaller.

        Raises:
            ValueError: If the HR patch cannot be mapped to an integer LR patch.
        """
        if not self.data.train.same_size and self.data.patch_size % self.model.upscale_factor:
            raise ValueError("data.patch_size must be divisible by model.upscale_factor")

    @property
    def name(self) -> str:
        """Use the scale identifier shared by runs and released weights.

        Returns:
            str: Name used in reports and saved runs.
        """
        return f"realsr-rcan-x{self.model.upscale_factor}"

    def build_resume_settings(self) -> dict:
        """Collect the settings that must match when resuming a run.

        Returns:
            dict: Recipe fields that affect the training state or checkpoint selection.
                The target epoch, logging, I/O settings and initial weights may change between invocations.
        """
        settings = asdict(self)
        # Keep the original resume settings for scaled pairs from older recipes.
        for source in (settings["data"]["train"], *settings["evaluation"]["benchmarks"]):
            if not source["same_size"]:
                del source["same_size"]
        for section, name in (
            ("model", "initial_weights"),
            ("train", "epochs"),
            ("train", "log_interval"),
            ("data", "workers"),
            ("data", "prefetch_factor"),
        ):
            del settings[section][name]
        return settings


def load_config(path: Config | str | Path = "realsr-rcan-x4") -> Config:
    """Load a nested YAML recipe or reuse an existing configuration.

    Args:
        path (Config | str | Path): Validated configuration, built-in recipe name or path to a YAML file.

    Returns:
        Config: Recipe with defaults applied and cross-section constraints checked.

    Raises:
        OSError: If the recipe cannot be read.
        yaml.YAMLError: If the file contains malformed YAML.
        ValueError: If the top level is not a mapping or a recipe field is unknown or invalid.
    """
    if isinstance(path, Config):
        return path
    recipe = Path(path)
    if not recipe.suffix and recipe.name == str(path) and not recipe.is_file():
        recipe = Path(Path(__file__).parent, "configs", f"{recipe.name}.yaml")
    values = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    try:
        data = values.pop("data")
        data["train"] = DatasetSource(**data["train"])
        evaluation = values.pop("evaluation")
        evaluation["benchmarks"] = tuple(DatasetSource(**item) for item in evaluation["benchmarks"])
        optimizer = values.pop("optimizer", {})
        if "betas" in optimizer:
            optimizer["betas"] = tuple(optimizer["betas"])
        return Config(
            model=ModelConfig(**values.pop("model", {})),
            data=DataConfig(**data),
            train=TrainingConfig(**values.pop("train", {})),
            optimizer=OptimizerConfig(**optimizer),
            loss=LossConfig(**values.pop("loss", {})),
            evaluation=EvaluationConfig(**evaluation),
            **values,
        )
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid recipe {path}: {error}") from error


def resolve_dataset(dataset: str, base: DatasetSource | None = None) -> DatasetSource:
    """Resolve a dataset override without carrying counts or revisions across RealSR versions.

    Args:
        dataset (str): Hub ID or local dataset root.
        base (DatasetSource | None): Training source to override. Omit for a new test source.

    Returns:
        DatasetSource: The requested split with the matching image dimensions.
    """
    if base is not None and dataset == base.dataset:
        return base
    same_size = {"ChangyuLiu/RealSRV1": True, "ChangyuLiu/RealSRV2": True, "ChangyuLiu/RealSRV3": False}
    if dataset in same_size:
        return DatasetSource(dataset, split=base.split if base else "test", same_size=same_size[dataset])
    return replace(base, dataset=dataset, revision=None) if base else DatasetSource(dataset)
