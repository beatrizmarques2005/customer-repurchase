"""Command-line entry point for purchase prediction."""
import argparse
from pathlib import Path

import yaml

from src.client import run_client
from src.explain import run_explain
from src.predict import run_predict
from src.train import run_train
from src.compare import run_compare


def main() -> None:
    """Parse the subcommand (train, predict, client, compare, explain) and run it with ``config.yaml``."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    train.add_argument("--tune", action="store_true")
    sub.add_parser("predict")
    explain = sub.add_parser("explain")
    explain.add_argument("--row", type=int, default=0, help="training row explained locally")
    compare = sub.add_parser("compare")
    compare.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    compare.add_argument("--top", type=int, help="models tuned in stage 2 (default: tuning.top_k)")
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
    elif args.command == "explain":
        run_explain(config, root, args.row)
    elif args.command == "compare":
        run_compare(config, root, args.task, args.top)
    else:
        run_client(config, root, args.input, args.fields)


if __name__ == "__main__":
    main()
