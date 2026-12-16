"""Command-line entry point for purchase prediction."""
import argparse
from pathlib import Path

import yaml

import src.cache  # noqa: F401  first: it reads the code version before the other modules are loaded
from src.client import run_client
from src.explain import run_explain
from src.predict import run_predict
from src.train import run_train
from src.compare import run_compare
from src.results import run_history


def main() -> None:
    """Parse the subcommand (train, predict, client, compare, history, explain) and run it with ``config.yaml``."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    train.add_argument("--tune", action="store_true")
    train.add_argument("--name", help="run name (letters, digits, - and _); default: <algorithm>_<date>_<time>")
    train.add_argument("--final", action="store_true",
                       help="also replace the main models used by predict and the app")
    predict = sub.add_parser("predict")
    predict.add_argument("--classifier", help="saved run to classify with (the --name given to train); "
                                              "default: the main model")
    predict.add_argument("--regressor", help="saved run to estimate the spend with; default: the main model")
    explain = sub.add_parser("explain")
    explain.add_argument("--row", type=int, default=0, help="training row explained locally")
    compare = sub.add_parser("compare")
    compare.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    compare.add_argument("--top", type=int, help="models tuned in stage 2 (default: tuning.top_k)")
    sub.add_parser("history", help="rebuild results/<task>_model_comparison.csv from the saved reports")
    client = sub.add_parser("client")
    client.add_argument("--input", type=Path)
    client.add_argument("fields", nargs="*", help="key=value purchase fields")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    if args.command == "train":
        run_train(config, root, args.task, args.tune, args.name, args.final)
    elif args.command == "predict":
        run_predict(config, root, args.classifier, args.regressor)
    elif args.command == "explain":
        run_explain(config, root, args.row)
    elif args.command == "compare":
        run_compare(config, root, args.task, args.top)
    elif args.command == "history":
        run_history(config, root)
    else:
        run_client(config, root, args.input, args.fields)


if __name__ == "__main__":
    main()
