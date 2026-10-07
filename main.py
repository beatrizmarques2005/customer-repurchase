"""Command-line interface for training and purchase scoring."""
import argparse

from src.data import load_config
from src.train import train
from src.predict import predict
from src.client import client


def main():
    parser = argparse.ArgumentParser(description="Customer repurchase prediction")
    parser.add_argument("--config", default="config.yaml", help="YAML configuration")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--task", choices=["classification", "regression", "all"], default="all")
    commands.add_parser("predict")
    customer = commands.add_parser("client")
    customer.add_argument("--input", help="JSON file with one purchase")
    customer.add_argument("pairs", nargs="*", help="purchase fields as key=value")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "train":
        train(config, args.task)
    elif args.command == "predict":
        predict(config)
    else:
        if not args.input and not args.pairs:
            customer.error("Pass --input or at least one key=value pair")
        client(config, args.input, args.pairs)


if __name__ == "__main__":
    main()
