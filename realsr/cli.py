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
import argparse
import json
import os
from pathlib import Path

from .config import SUPPORTED_SCALES, TRAIN_DIR
from .utils.files import WEIGHTS, download_weights


def get_opts(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse commands without importing PyTorch or TensorBoard for help.

    Args:
        argv (list[str] | None, optional): Command arguments without the executable. Defaults to the process arguments.

    Returns:
        argparse.Namespace: Parsed options for the selected task.
    """
    parser = argparse.ArgumentParser(prog="realsr", description="Image super-resolution with RealSR-RCAN in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    download.add_argument("model", choices=[*WEIGHTS, "all"], help="Pretrained model name")
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score paired LR and GT images")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="auto", help="auto, cpu or a CUDA device such as cuda:0")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, default=Path("realsr-rcan-x4"), help="Built-in recipe name or YAML path")
    training.add_argument("--output", type=Path, default=TRAIN_DIR, help="Root for new run directories")
    training.add_argument("--train-dataset", help="Override the training dataset root or Hub repository ID")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Continue a run from last.pt")
    start.add_argument("--initial-weights", type=Path, help="Start a new run from pretrained weights")
    for command in (evaluation, prediction):
        command.add_argument("--weights", type=Path, help="Standalone export or original .pth.tar archive")
    evaluation.add_argument("--datasets", nargs="+", help="Benchmark names, Hub IDs or local paired datasets")
    evaluation.add_argument("--output", type=Path, help="Save the predictions used for evaluation")
    prediction.add_argument("--scale", type=int, choices=SUPPORTED_SCALES, help="Model scale (default: infer from weights, or 4)")
    prediction.add_argument("--input", type=Path, required=True, help="Source file or directory")
    prediction.add_argument("--output", type=Path, required=True, help="Destination file or directory")
    prediction.add_argument("--batch-size", type=int, default=1, help="Maximum folder batch size")
    prediction.add_argument("--tile-size", type=int, help="LR tile size")
    prediction.add_argument("--tile-overlap", type=int, help="LR context per edge (default: 32)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch a command with only the dependencies needed for that task.

    Args:
        argv (list[str] | None, optional): Command and options, excluding the program name. Defaults to the process arguments.
    """
    args = get_opts(argv)
    if args.task == "download":
        for model in WEIGHTS if args.model == "all" else [args.model]:
            print(download_weights(model))
    elif args.task == "train":
        from .engine.trainer import train

        run = train(
            args.config,
            device=args.device,
            output=args.output,
            resume=args.resume,
            initial_weights=args.initial_weights,
            train_dataset=args.train_dataset,
        )
        if int(os.environ.get("RANK", "0")) == 0:
            print(run)
    elif args.task == "evaluate":
        from .engine.evaluator import evaluate

        scores = evaluate(
            args.config,
            weights=args.weights,
            device=args.device,
            output=args.output,
            datasets=args.datasets,
        )
        print(json.dumps(scores, indent=2))
    else:
        from .engine.predictor import Predictor

        predictor = Predictor(
            args.weights,
            args.device,
            scale=args.scale,
            batch_size=args.batch_size,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
        )
        predictor.predict(args.input, args.output)
        print(args.output)
