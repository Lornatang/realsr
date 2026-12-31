# Development

Use Python 3.13.x. The project defines runtime extras and development groups in [pyproject.toml](pyproject.toml).
The tracked lockfile includes the CPU and CUDA 13.2 package indexes for uv. Select one extra at a time.

```bash
uv sync --locked --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy realsr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For a CUDA environment, replace `--extra cpu` with `--extra cu132`. For pip with dependency group support,
run `python -m pip install --group dev -e ".[train]"`. Run checks with the active environment's Python.

## Tests

The default tests use synthetic pairs and small networks with no remote downloads. Tests requiring CUDA
or distributed backends skip when those devices or backends are unavailable. The optional integration
suite downloads all three v1.0.0 models and the RealSR V3 test shards, about 970 MB in total
before dataset caching. It checks pretrained outputs against the earlier implementation and reads
Canon and Nikon pairs at each scale.

```bash
REALSR_RELEASE_TESTS=1 uv run --no-sync python -m pytest -q tests/test_release.py
```

CI checks lint, formatting, types, CPU tests on Ubuntu and Windows, and an installed wheel outside
the checkout. The pretrained integration workflow runs on demand. Select `compare_pretrained`
to also run the [300-crop comparison](docs/experiments.md#pretrained-model-comparison).

## Code organization

- Keep CLI parsing in `realsr/cli.py` and public imports in `realsr/__init__.py` lazy. Prediction should
  work without the data or training extras.
- Keep model operations in `models/networks.py`, paired data in `data/dataset.py`, metrics in
  `metrics/quality.py`, and orchestration in `engine/`.
- Use PascalCase classes, snake_case methods and functions, Google-style docstrings and the 150-character
  line length in Ruff. Use `torch.Tensor`, `from torch import nn` and `Path(parent, child)`.
- Preserve the original state dictionary names and the RGB ordering of the 75 kernel channels.
  Add numerical regression coverage when changing reconstruction or metric code.
- Keep data, local runs and weight archives out of Git. Update the packaged checksums only when the
  corresponding public files have been verified.
