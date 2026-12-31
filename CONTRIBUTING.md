# Development

Use Python 3.13.x and run the commands below from the repository root. The development groups
and CPU and CUDA extras are defined in [pyproject.toml](pyproject.toml).

```bash
python -m pip install --group uv
uv sync --locked --python 3.13 --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy realsr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For CUDA 13.2, replace `--extra cpu` with `--extra cu132`. Use `--no-sync` on subsequent commands
to keep the selected PyTorch build. Run `uv lock` after changing dependencies. To install the
optional Git hooks, run `uv run --no-sync pre-commit install`.

[CI](.github/workflows/ci.yml) runs Ruff, mypy and a package build on Ubuntu. The build job
checks the installed CLI, packaged recipes and checksum manifest outside the checkout.
The test suite runs on Ubuntu and Windows with small networks and synthetic image pairs.
Distributed tests require Gloo. CUDA tests skip on CPU-only hosts.

## Code organization

The [CLI](realsr/cli.py) parses options and calls the public Python API. The [package root](realsr/__init__.py)
imports these names lazily so that help, configuration and downloads work without importing PyTorch.
Import internal symbols directly from the modules that define them.

1. [`train()`](realsr/engine/trainer.py) loads a [recipe](realsr/configs/). Each section validates its
   fields in [config.py](realsr/config.py) before the trainer constructs the network.
2. [`training_context()`](realsr/engine/runtime.py) selects the device, rank and process count.
   [`build_training_data()`](realsr/data/dataset.py) partitions paired images and checks for overlap.
3. `Trainer.fit()` calls `train_epoch()` and `train_batch()` to optimize RGB L1 loss. Validation
   and standalone evaluation share [`evaluate_batches()`](realsr/engine/evaluator.py).
4. [`TrainingRecords.save_artifacts()`](realsr/utils/checkpoint.py) writes the best models and
   metrics after the recovery checkpoint is committed. [Engine tests](tests/test_engine.py)
   compare resumed and uninterrupted training.

| Module | Responsibility |
| --- | --- |
| [data/dataset.py](realsr/data/dataset.py) | Local pairs, Parquet shards, aligned crops and rank partitions |
| [models/networks.py](realsr/models/networks.py) | RCAN, Laplacian pyramid, pixel kernels and reconstruction |
| [metrics/quality.py](realsr/metrics/quality.py) | Per-image PSNR and SSIM and the evaluation result structure |
| [engine/predictor.py](realsr/engine/predictor.py) | Image and folder prediction, batching and tiling |
| [utils/checkpoint.py](realsr/utils/checkpoint.py) | Portable models, legacy state dictionaries and recovery checkpoints |
| [utils/files.py](realsr/utils/files.py) | Atomic writes, release downloads and SHA-256 verification |
| [utils/image.py](realsr/utils/image.py) | OpenCV images, RGB tensors, BT.601 luminance and image writes |

## Naming

- Use `PascalCase` for classes. Give configuration sections the `Config` suffix and datasets the `Dataset` suffix.
- Use `snake_case` for functions and methods. Use `build_*` for construction, `compute_*` for metrics
  and matching `load_*` and `save_*` names for persisted data.
- Name conversions by direction, such as `bgr_to_tensor` and `rgb_to_y`. Prefix private helpers with an underscore.
- Name tests `test_<subject>_<behavior>`. Keep fixtures and test data factories in [conftest.py](tests/conftest.py).

## Code style

Use `import torch`, `torch.Tensor` and `from torch import nn`. Build paths with `Path(root, directory, filename)`.
Use Google-style docstrings for classes, functions, methods and test helpers. Document argument types,
return values, error conditions and tensor shapes where applicable. Keep each line within 150 characters.
Start Python files with the Apache 2.0 header, preserve attribution and omit module docstrings.

Preserve the released state dictionary keys and the interleaved RGB order of the 75 kernel channels.
Add numerical regression tests when changing image conversions, reconstruction or metric calculations.

## Model releases

Keep datasets, training runs and weight files out of Git. Verify the release assets against the packaged
[SHA-256 manifest](realsr/SHA256SUMS). The integration suite checks the public manifest, all three models
and the pinned RealSR V1 training and V3 test shards. It verifies the paired image schema, camera counts
and crop dimensions. The first run downloads about 3.1 GB.

```bash
REALSR_RELEASE_TESTS=1 uv run --no-sync python -m pytest -q tests/test_release.py
```

Run [Pretrained weights and data](.github/workflows/release-tests.yml) for the same checks on GitHub.
Select `compare_pretrained` to include the [center-crop comparison](docs/experiments.md#center-crops).
Run [Benchmark](.github/workflows/benchmark.yml) for full-image scores. Its summary checks all 100
filenames per scale before averaging the per-image results.
