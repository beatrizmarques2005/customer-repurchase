"""Command-line entry point for purchase prediction."""
import argparse
from pathlib import Path

import yaml

from src.client import run_client
from src.predict import run_predict
from src.train import run_train


def main() -> None:
    """Parse the ``train`` / ``predict`` / ``client`` subcommand, load ``config.yaml`` and dispatch."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    train.add_argument("--tune", action="store_true")
    sub.add_parser("predict")
    client = sub.add_parser("client")
    client.add_argument("--input", type=Path)
    client.add_argument("fields", nargs="*", help="key=value purchase fields")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    if args.command == "train":
        run_train(config, root, args.task, args.tune)
    elif args.command == "predict":
        run_predict(config, root)
    else:
        run_client(config, root, args.input, args.fields)


if __name__ == "__main__":
    main()
