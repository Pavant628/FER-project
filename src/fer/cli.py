"""Command-line entry points for FER data preparation and training."""

from __future__ import annotations

import argparse
import json

from fer.data import prepare_dataset
from fer.train import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="FER-2013 facial-expression recognition pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Validate and split a FER-2013 CSV")
    prepare.add_argument("--csv", required=True, help="Path to the downloaded fer2013.csv")
    prepare.add_argument("--output", default="data/processed", help="Prepared dataset output directory")
    prepare.add_argument("--validation-fraction", type=float, default=0.1)
    prepare.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="Train the CNN and evaluate the held-out test set")
    train.add_argument("--data", default="data/processed", help="Directory created by the prepare command")
    train.add_argument("--artifacts", default="artifacts", help="Directory for model and evaluation outputs")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--model", default="baseline_cnn")
    train.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_dataset(args.csv, args.output, args.validation_fraction, args.seed)
    else:
        result = train_and_evaluate(
            args.data, args.artifacts, args.epochs, args.batch_size, args.model, args.seed
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
