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
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from realsr.config import Config, DatasetSource, EvaluationConfig, ModelConfig, load_config


@pytest.mark.parametrize("scale,count", [(2, 153), (3, 204), (4, 148)])
def test_scale_recipes(scale: int, count: int) -> None:
    """Train on the paper's RealSR pairs and keep the pinned V3 benchmark.

    Args:
        scale (int): Magnification of the packaged recipe.
        count (int): Training pairs from both cameras at this scale.
    """
    cfg = load_config(f"realsr-rcan-x{scale}")
    assert cfg.name == f"realsr-rcan-x{scale}"
    assert cfg.model == ModelConfig(upscale_factor=scale)
    assert (cfg.model.channels, cfg.model.num_rg, cfg.model.num_rcab, cfg.model.reduction) == (64, 10, 20, 16)
    source = cfg.data.train
    assert source.dataset == "ChangyuLiu/RealSRV1" and source.split == "train"
    assert source.expected_count == count and source.same_size
    assert source.revision is not None and len(source.revision) == 40
    assert cfg.data.patch_size == 192 and cfg.data.patch_size % scale == 0
    assert cfg.data.batch_size == 16
    assert cfg.train.epochs == 1000 and cfg.train.ema_decay == 0.99998
    assert (cfg.optimizer.lr, cfg.optimizer.step_size, cfg.optimizer.gamma) == (1e-4, 200, 0.5)
    assert cfg.loss.pixel == 1.0
    (benchmark,) = cfg.evaluation.benchmarks
    assert benchmark.revision is not None and len(benchmark.revision) == 40
    assert benchmark == DatasetSource("ChangyuLiu/RealSRV3", "test", benchmark.revision, degradation="real_capture", expected_count=100)
    assert cfg.evaluation.selection_metric == "psnr" and cfg.evaluation.y_only
    assert load_config(cfg) is cfg


def test_recipe_round_trip(tmp_path: Path, sample_config: Config) -> None:
    """Read all YAML sections, rejecting stale fields and unknown keys.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
    """
    path = Path(tmp_path, "run.yaml")
    data = asdict(sample_config)
    path.write_text(yaml.safe_dump(data))
    assert load_config(path) == sample_config
    for invalid in ({"training": {}}, {"model": {"scale": 4}}, {"data": {}}, {"optimizer": {"milestones": [3, 3]}}, {"evaluation": None}):
        path.write_text(yaml.safe_dump(data | invalid))
        with pytest.raises(ValueError, match="Invalid recipe"):
            load_config(path)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("train", "amp", "no"),
        ("train", "epochs", True),
        ("train", "epochs", 0),
        ("train", "ema_decay", 1.0),
        ("data", "workers", -1),
        ("data", "batch_size", 0),
        ("data", "patch_size", 0),
        ("model", "upscale_factor", 5),
        ("model", "channels", 0),
        ("model", "reduction", 100),
        ("model", "num_rg", 0),
        ("model", "in_channels", 1),
        ("model", "channels", 24),
        ("model", "num_rcab", 0),
        ("model", "initial_weights", " "),
        ("optimizer", "eps", 0),
        ("optimizer", "lr", float("nan")),
        ("optimizer", "betas", (1.0, 0.9)),
        ("optimizer", "step_size", 0),
        ("loss", "pixel", 0),
        ("evaluation", "selection_metric", "unknown"),
        ("evaluation", "y_only", "no"),
        ("evaluation", "benchmarks", ()),
        ("evaluation", "benchmarks", (DatasetSource("x/A"), DatasetSource("a"))),
    ],
)
def test_invalid_recipe(section: str, field: str, value: object) -> None:
    """Reject invalid values before loading weights or data.

    Args:
        section (str): Recipe section to update.
        field (str): Field under validation.
        value (object): Invalid value for the chosen field.
    """
    base = load_config()
    with pytest.raises(ValueError):
        replace(base, **{section: replace(getattr(base, section), **{field: value})})


@pytest.mark.parametrize("scale,patch_size", [(2, 9), (3, 100), (4, 98)])
def test_patch_size_must_be_divisible_by_scale(scale: int, patch_size: int) -> None:
    """Require HR crops whose LR size maps exactly to the target patch.

    Args:
        scale (int): Upscaling factor.
        patch_size (int): HR patch side.
    """
    base = load_config()
    registered = replace(base, model=replace(base.model, upscale_factor=scale), data=replace(base.data, patch_size=patch_size))
    with pytest.raises(ValueError, match="divisible"):
        replace(registered, data=replace(registered.data, train=replace(registered.data.train, same_size=False)))


def test_registered_grid_is_part_of_resume_settings(sample_config: Config) -> None:
    """Reject changes to the input grid while preserving old scaled-pair checkpoint settings.

    Args:
        sample_config (Config): Scaled-pair recipe with a training split and two benchmarks.
    """
    source = sample_config.data.train
    assert "same_size" not in sample_config.build_resume_settings()["data"]["train"]
    updated = replace(sample_config, data=replace(sample_config.data, train=replace(source, same_size=True)))
    assert updated.build_resume_settings()["data"]["train"]["same_size"] is True
    with pytest.raises(ValueError, match="same_size"):
        replace(source, same_size="false")


def test_resume_settings(sample_config: Config) -> None:
    """Allow only operational changes and a new epoch target.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
    """
    cfg = sample_config
    other = replace(
        cfg,
        train=replace(cfg.train, epochs=3, log_interval=4),
        data=replace(cfg.data, workers=1),
        model=replace(cfg.model, initial_weights="x.pt"),
    )
    assert cfg.build_resume_settings() == other.build_resume_settings()
    assert cfg.build_resume_settings() != replace(cfg, optimizer=replace(cfg.optimizer, lr=1e-3)).build_resume_settings()
    assert (
        cfg.build_resume_settings()
        != replace(cfg, evaluation=EvaluationConfig(sample_config.evaluation.benchmarks, y_only=False)).build_resume_settings()
    )
