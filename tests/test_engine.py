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
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml
from conftest import make_image_pair, write_shard

from realsr import Predictor, evaluate, train
from realsr.cli import main
from realsr.config import Config, DatasetSource
from realsr.data.dataset import build_training_data
from realsr.engine.runtime import TrainingContext
from realsr.engine.trainer import Trainer
from realsr.utils.checkpoint import initialize_model, load_model, save_weights
from realsr.utils.image import bgr_to_tensor, tensor_to_bgr

CPU = torch.device("cpu")


@pytest.mark.parametrize("workers", [0, 1])
def test_resume_reproduces_continuous_training(sample_config: Config, tmp_path: Path, workers: int) -> None:
    """Compare all tensors, RNG streams, optimizer state, counters, history and exported weights.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        workers (int): Number of persistent data loader workers.
    """
    cfg = replace(sample_config, data=replace(sample_config.data, workers=workers))
    target = replace(cfg, train=replace(cfg.train, epochs=2))
    full = train(target, device="cpu", output=tmp_path)
    run = train(cfg, device="cpu", output=tmp_path)
    resumed = train(target, device="cpu", resume=Path(run, "last.pt"))
    assert run == resumed != full
    actual = torch.load(Path(run, "last.pt"), weights_only=True)
    expected = torch.load(Path(full, "last.pt"), weights_only=True)
    _assert_identical(actual, expected)
    assert actual["progress"]["updates"] == 2 and len(actual["rows"]) == 2
    assert len(Path(run, "metrics.csv").read_text().splitlines()) == 3
    assert [json.loads(s)["resume_epoch"] for s in Path(run, "history.jsonl").read_text().splitlines()] == [0, 1]
    assert json.loads(Path(run, "environment.json").read_text())["precision"] == "fp32"
    assert list(Path(run, "tensorboard", "train").glob("events.out.tfevents.*"))
    scores = evaluate(target, weights=Path(run, "model.pt"), device="cpu")
    for key, value in scores["mean"].items():
        assert value == actual["rows"][-1][key]
    assert scores["mean"]["psnr"] == (scores["datasets"]["A"]["psnr"] + scores["datasets"]["B"]["psnr"]) / 2
    assert set(actual["states"]) == {"optimizer", "model", "ema", "scheduler", "scaler"}


def test_bad_resume_preserves_output(sample_config: Config, tmp_path: Path) -> None:
    """Reject invalid targets, conflicting options, changed data or broken state before writing anything.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    cfg = sample_config
    run = train(cfg, device="cpu", output=tmp_path)
    path = Path(run, "last.pt")
    target = replace(cfg, train=replace(cfg.train, epochs=2))
    Path(run, "best.pt").unlink()
    Path(run, "metrics.csv").write_bytes(b"unchanged")

    def contents() -> dict[Path, bytes]:
        """Capture every existing artifact.

        Returns:
            dict[Path, bytes]: Existing run files and their bytes.
        """
        return {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}

    before = contents()
    with pytest.raises(ValueError, match="higher"):
        train(cfg, device="cpu", resume=path)
    with pytest.raises(ValueError, match="either"):
        train(target, device="cpu", resume=path, initial_weights=Path(run, "model.pt"))
    with pytest.raises(ValueError, match="configuration"):
        train(replace(target, optimizer=replace(cfg.optimizer, lr=0.003)), device="cpu", resume=path)
    assert contents() == before
    for defect in ("moments", "progress", "scheduler", "ema", "best", "tensor"):
        data = torch.load(path, weights_only=True)
        if defect == "moments":
            data["states"]["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
        elif defect == "progress":
            data["progress"]["step"] = 0
        elif defect == "scheduler":
            data["states"]["scheduler"]["last_epoch"] = 0
        elif defect == "ema":
            data["states"]["ema"]["n_averaged"].zero_()
        elif defect == "tensor":
            data["best"]["psnr"]["parameters"].pop("conv1.bias")
        else:
            data["best"].clear()
        broken = Path(run, f"{defect}.pt")
        torch.save(data, broken)
        with pytest.raises(ValueError):
            train(target, device="cpu", resume=broken)
        broken.unlink()
        assert contents() == before
    write_shard(cfg.evaluation.benchmarks[0].dataset, [make_image_pair(value=80)])
    with pytest.raises(ValueError, match="configuration"):
        train(target, device="cpu", resume=path)
    assert contents() == before


@pytest.mark.parametrize("ema", [None, 0.5])
def test_initial_weights_start_new_run(sample_config: Config, tmp_path: Path, ema: float | None) -> None:
    """Start with fresh counters and export the exact validation network.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        ema (float | None): EMA decay or None to export the current network.
    """
    cfg = replace(sample_config, train=replace(sample_config.train, ema_decay=ema))
    first = train(cfg, device="cpu", output=tmp_path)
    fresh = train(cfg, device="cpu", output=tmp_path, initial_weights=Path(first, "model.pt"))
    assert first != fresh
    last = torch.load(Path(fresh, "last.pt"), weights_only=True)
    assert last["progress"]["updates"] == 1
    exported = load_model(Path(fresh, "model.pt"), CPU)
    state = last["states"]["model"] if ema is None else {k[7:]: v for k, v in last["states"]["ema"].items() if k.startswith("module.")}
    torch.testing.assert_close(exported.state_dict(), state, rtol=0, atol=0)
    with pytest.raises(ValueError, match="standalone"):
        train(cfg, device="cpu", output=tmp_path, initial_weights=Path(first, "last.pt"))


def test_paper_training_and_scaled_evaluation(sample_config: Config, tmp_path: Path) -> None:
    """Train on registered V1 inputs and evaluate the export on both image grids.

    Args:
        sample_config (Config): Small 2× network with two scaled validation datasets.
        tmp_path (Path): Temporary camera archive and run directory.
    """
    root = Path(tmp_path, "RealSR (ICCV2019)")
    rng = np.random.default_rng(13)
    for camera in ("Canon", "Nikon"):
        for split in ("Train", "Test"):
            folder = Path(root, camera, split, "2")
            folder.mkdir(parents=True)
            for suffix in ("LR2", "HR"):
                image = rng.integers(0, 256, (23, 29, 3), dtype=np.uint8)
                assert cv2.imwrite(str(Path(folder, f"{camera}_001_{suffix}.png")), image)

    source = replace(sample_config.data.train, expected_count=2)
    cfg = replace(sample_config, data=replace(sample_config.data, train=source))
    run = train(cfg, train_dataset=root, device="cpu", output=tmp_path)
    metadata = json.loads(Path(run, "data.json").read_text())
    assert metadata["train"]["num_images"] == 2
    assert all("/Train/2/" in name for name in metadata["train"]["sha256"])
    weights = Path(run, "model.pt")
    scaled = evaluate(cfg, weights, "cpu")
    assert set(scaled["datasets"]) == {"A", "B"}
    output = Path(tmp_path, "predictions")
    registered = evaluate(cfg, weights, "cpu", datasets=[str(root)], output=output)
    assert registered["datasets"][root.name]["num_images"] == 2
    assert cv2.imread(str(Path(output, root.name, "Canon_001.png"))).shape == (23, 29, 3)


def test_training_overfits_fixed_patch(sample_config: Config) -> None:
    """Check RGB L1, gradient updates and learning rate decay against one synthetic pair.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
    """
    torch.manual_seed(31)
    trainer = Trainer(sample_config, TrainingContext(CPU))
    loader, _, _ = build_training_data(sample_config, CPU)
    batch = next(iter(loader))
    lr, gt = (batch[k].float() / 255 for k in ("lr", "gt"))
    with torch.no_grad():
        expected = (trainer.model(lr) - gt).abs().mean()
    losses = [trainer.train_batch(lr, gt) for _ in range(13)]
    torch.testing.assert_close(losses[0], expected)
    assert losses[-1] < losses[0] and trainer.progress.updates == 13
    assert trainer.optimizer.param_groups[0]["lr"] == sample_config.optimizer.lr
    trainer.scheduler.step()
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(sample_config.optimizer.lr * sample_config.optimizer.gamma)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cuda_amp_training(sample_config: Config, tmp_path: Path) -> None:
    """Validate fused Adam, scaler and EMA under overflow, then score a CUDA export.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
    """
    device = torch.device("cuda")
    trainer = Trainer(sample_config, TrainingContext(device))
    loader, _, _ = build_training_data(sample_config, device)
    batch = next(iter(loader))
    lr, gt = (batch[k].to(device).float() / 255 for k in ("lr", "gt"))
    for factor in (float("inf"), 1.0, float("inf")):
        with next(trainer.model.parameters()).register_hook(lambda grad, factor=factor: grad * factor):
            trainer.train_batch(lr, gt)
    assert trainer.progress.step == 3
    assert trainer.progress.updates == trainer.ema.n_averaged.item() == 1
    run = train(sample_config, device="cuda", output=tmp_path)
    state = torch.load(Path(run, "last.pt"), weights_only=True)
    assert state["states"]["scaler"]["scale"] > 0 and state["rank_rng"][0]["cuda"] is not None
    assert evaluate(sample_config, weights=Path(run, "model.pt"), device="cuda")["mean"]["psnr"] == pytest.approx(state["rows"][-1]["psnr"], abs=1e-5)


def _distributed_worker(rank: int, cfg: Config, root: Path, device: str) -> None:
    """Run the same resume boundary on both Gloo processes with a local rendezvous.

    Args:
        rank (int): Global process index.
        cfg (Config): One-epoch recipe shared by both workers.
        root (Path): Shared rendezvous and run directory.
        device (str): Device type used by both distributed processes.
    """
    torch.set_num_threads(1)
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=Path(root, "store").as_uri(), rank=rank, world_size=2)
    try:
        run = train(cfg, device=device, output=root)
        train(replace(cfg, train=replace(cfg.train, epochs=2)), device=device, resume=Path(run, "last.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two GPUs"))])
@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_distributed_training_restores_both_ranks(sample_config: Config, tmp_path: Path, device: str) -> None:
    """Exercise distributed training and the empty validation partition on rank one.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        device (str): Device type used by both distributed processes.
    """
    torch.multiprocessing.spawn(_distributed_worker, args=(sample_config, tmp_path, device), nprocs=2)
    (run,) = Path(tmp_path, sample_config.name).iterdir()
    state = torch.load(Path(run, "last.pt"), map_location="cpu", weights_only=True)
    assert len(state["rank_rng"]) == state["settings"]["world_size"] == 2
    assert state["progress"]["updates"] == 2
    with Path(run, "metrics.csv").open() as f:
        assert [(int(r["A/num_images"]), int(r["B/num_images"])) for r in csv.DictReader(f)] == [(1, 2), (1, 2)]
    tolerance = 1e-5 if device == "cuda" else 1e-6
    assert evaluate(sample_config, Path(run, "model.pt"), device)["mean"]["psnr"] == pytest.approx(state["progress"]["psnr"], abs=tolerance)


def _assert_identical(actual: object, expected: object) -> None:
    """Compare every nested value, including RNG metadata, strings and tensor storage.

    Args:
        actual (object): Restored state after resuming from the first epoch.
        expected (object): Reference state after uninterrupted training.
    """
    assert type(actual) is type(expected)
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_identical(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _assert_identical(a, b)
    else:
        assert actual == expected


def test_cli_import_does_not_load_torch() -> None:
    """Basic help and downloads should work without the training stack."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, realsr.cli; assert 'torch' not in sys.modules and 'datasets' not in sys.modules and 'pyarrow' not in sys.modules",
        ],
        check=True,
    )


def test_cli_runs_training_evaluation_and_prediction(tmp_path: Path, sample_config: Config, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise YAML configuration, selected benchmarks and folder prediction.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        capsys (pytest.CaptureFixture[str]): Captured CLI output and diagnostics.
    """
    recipe = Path(tmp_path, "config.yaml")
    recipe.write_text(yaml.safe_dump(asdict(sample_config)))
    main(["train", "--config", str(recipe), "--device", "cpu", "--output", str(tmp_path)])
    run = Path(capsys.readouterr().out.strip().splitlines()[-1])
    dest = Path(tmp_path, "eval")
    arguments = ["--weights", str(Path(run, "model.pt")), "--device", "cpu"]
    main(["evaluate", "--config", str(recipe), "--datasets", "B", "--output", str(dest), *arguments])
    scores = json.loads(capsys.readouterr().out)
    assert list(scores["datasets"]) == ["B"] and scores["datasets"]["B"]["num_images"] == 2
    assert scores["mean"]["psnr"] == scores["datasets"]["B"]["psnr"]
    assert cv2.imread(str(Path(dest, "B", "a.png"))).shape == (32, 40, 3)
    inputs = Path(tmp_path, "input")
    inputs.mkdir()
    for i in range(2):
        assert cv2.imwrite(str(Path(inputs, f"{i}.png")), np.full((13, 18, 3), 128, np.uint8))
    output = Path(tmp_path, "output")
    main(["predict", "--input", str(inputs), "--output", str(output), "--batch-size", "2", *arguments])
    assert cv2.imread(str(Path(output, "0.png"))).shape == (26, 36, 3)
    assert sorted(p.name for p in output.iterdir()) == ["0.png", "1.png"]


def test_cli_selects_versioned_pairs(
    tmp_path: Path, sample_config: Config, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Train on a V2 override and evaluate both image grids from Hub IDs.

    Args:
        tmp_path (Path): Location of mock Hub snapshots and training outputs.
        sample_config (Config): A small recipe for scaled training pairs.
        monkeypatch (pytest.MonkeyPatch): Redirect Hub requests to the mock snapshots.
        capsys (pytest.CaptureFixture[str]): Captured CLI output.
    """
    versions = [f"ChangyuLiu/RealSRV{version}" for version in (1, 2, 3)]
    gt = np.full((16, 20, 3), 130, dtype=np.uint8)
    rows = [make_image_pair(f"{camera}_001.png", value=40, gt_image=gt) for camera in ("Canon", "Nikon")]
    write_shard(tmp_path / versions[1], rows, "train-x2.parquet")
    for dataset in versions:
        write_shard(tmp_path / dataset, [make_image_pair() if dataset == versions[2] else rows[0]], "test-x2.parquet")

    def snapshot(dataset: str, *, repo_type: str, revision: str | None, allow_patterns: list[str]) -> str:
        """Resolve the selected version without inheriting the original revision.

        Args:
            dataset (str): Hub dataset identifier.
            repo_type (str): Hub repository type.
            revision (str | None): Requested snapshot revision, if pinned.
            allow_patterns (list[str]): Shard patterns requested from the Hub.

        Returns:
            str: Path to the selected mock snapshot.
        """
        assert repo_type == "dataset" and dataset in versions and revision is None
        assert allow_patterns[0] in ("data/train-x2.parquet", "data/test-x2.parquet")
        return str(tmp_path / dataset)

    monkeypatch.setattr("realsr.data.dataset.snapshot_download", snapshot)
    recipe = tmp_path / "config.yaml"
    source = replace(sample_config.data.train, dataset=versions[2], revision="pinned")
    recipe.write_text(yaml.safe_dump(asdict(replace(sample_config, data=replace(sample_config.data, train=source)))))
    main(["train", "--config", str(recipe), "--train-dataset", versions[1], "--device", "cpu", "--output", str(tmp_path)])
    run = Path(capsys.readouterr().out.strip().splitlines()[-1])
    metadata = json.loads((run / "data.json").read_text())["train"]
    assert metadata["dataset"] == versions[1] and metadata["num_images"] == 2
    main(["evaluate", "--config", str(recipe), "--datasets", *versions, "--weights", str(run / "model.pt"), "--device", "cpu"])
    scores = json.loads(capsys.readouterr().out)["datasets"]
    assert {name: metrics["num_images"] for name, metrics in scores.items()} == {"RealSRV1": 1, "RealSRV2": 1, "RealSRV3": 1}


def test_tiling_and_mixed_batches(tmp_path: Path, sample_config: Config) -> None:
    """Cover odd sizes, mixed dimensions and overlapping paths.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
    """
    path = Path(tmp_path, "model.pt")
    model = initialize_model(sample_config.model, None)
    save_weights(path, model)
    single = Predictor(path, "cpu", batch_size=3)
    inputs = Path(tmp_path, "lr")
    inputs.mkdir()
    rng = np.random.default_rng(31)
    for i, shape in enumerate([(17, 19), (17, 19), (20, 16)]):
        image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
        assert cv2.imwrite(str(Path(inputs, f"{i}.png")), image)
    single.predict(inputs, Path(tmp_path, "sr"))
    for p in inputs.iterdir():
        np.testing.assert_allclose(cv2.imread(str(Path(tmp_path, "sr", p.name))), single(p), atol=1, rtol=0)
    image = cv2.imread(str(Path(inputs, "0.png")))
    tiled = Predictor(path, "cpu", tile_size=6, tile_overlap=32)
    np.testing.assert_array_equal(tiled(image), single(image))
    tiled = Predictor(path, "cpu", tile_size=6, tile_overlap=0)
    assert tiled(image).shape == (34, 38, 3)
    with pytest.raises(ValueError, match="overwrite"):
        single.predict(inputs, inputs)
    with pytest.raises(ValueError, match="overwrite"):
        single.predict(Path(inputs, "0.png"), path)


def test_validation_and_selected_weights(sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep independent PSNR/SSIM records and select the configured metric.

    Args:
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
        tmp_path (Path): Temporary directory for this experiment.
        monkeypatch (pytest.MonkeyPatch): Scope patches and restore the original behavior after the test.
    """
    cfg = replace(sample_config, train=replace(sample_config.train, epochs=2), evaluation=replace(sample_config.evaluation, selection_metric="ssim"))
    values = iter([(23, 0.94), (20, 0.98)])

    def scores(*args: object, **kwargs: object) -> dict:
        """Decouple metric order from the two training steps.

        Args:
            *args (object): Positional arguments passed by the evaluator.
            **kwargs (object): Keyword arguments passed by the evaluator.

        Returns:
            dict: Metrics for the next validation epoch.
        """
        psnr, ssim = next(values)
        return {"datasets": {}, "mean": {"psnr": psnr, "ssim": ssim}}

    monkeypatch.setattr("realsr.engine.trainer.evaluate_batches", scores)
    run = train(cfg, device="cpu", output=tmp_path)
    assert Path(run, "best.pt").read_bytes() == Path(run, "best_ssim.pt").read_bytes()
    state = torch.load(Path(run, "last.pt"), weights_only=True)
    assert state["progress"]["best_psnr"] == 23 and state["progress"]["best_ssim"] == 0.98
    assert not torch.equal(state["best"]["psnr"]["parameters"]["conv1.weight"], state["best"]["ssim"]["parameters"]["conv1.weight"])


def test_evaluation_saves_model_rgb(tmp_path: Path, sample_config: Config) -> None:
    """Save the exact RGB prediction independently of the ground truth.

    Args:
        tmp_path (Path): Temporary directory for this experiment.
        sample_config (Config): Small model, synthetic training pairs and two local benchmarks.
    """
    path = Path(tmp_path, "model.pt")
    save_weights(path, initialize_model(sample_config.model, None))
    lr = np.full((16, 20, 3), [40, 120, 220], np.uint8)
    gt = np.full((32, 40, 3), [220, 40, 20], np.uint8)
    root = Path(tmp_path, "colored")
    write_shard(root, [make_image_pair(lr_image=lr, gt_image=gt)])
    cfg = replace(sample_config, evaluation=replace(sample_config.evaluation, benchmarks=(DatasetSource(str(root)),)))
    output = Path(tmp_path, "out")
    scores = evaluate(cfg, weights=path, device="cpu", output=output)
    assert list(scores["datasets"]) == ["colored"] and scores["datasets"]["colored"]["num_images"] == 1
    assert all(np.isfinite(value) for key, value in scores["datasets"]["colored"].items() if key != "num_images")
    saved = cv2.imread(str(Path(output, "colored", "a.png")))
    assert saved.shape == (32, 40, 3)
    model = load_model(path, CPU)
    with torch.inference_mode():
        expected = tensor_to_bgr(model(bgr_to_tensor(lr).unsqueeze(0))[0])
    np.testing.assert_array_equal(saved, expected)
