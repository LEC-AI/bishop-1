"""Run a classification or regression example with Bishop."""

import argparse
import os
import sys
from pathlib import Path

from Bishop import create_estimator, lock_process


def gpu_index(value):
    index = value.removeprefix("cuda:")
    if not index.isdecimal():
        raise argparse.ArgumentTypeError("Use a GPU index such as 0 or cuda:0.")
    return int(index)


def build_parser():
    cli = argparse.ArgumentParser(description="Bishop tabular inference")
    commands = cli.add_subparsers(title="commands", required=True)
    parser = commands.add_parser(
        "predict",
        help="Predict classes or regression values for a CSV split.",
        description=__doc__,
    )
    parser.add_argument(
        "--task-type",
        "--task_type",
        required=True,
        type=str.lower,
        choices=["classification", "cls", "regression", "reg"],
        help="Classification (cls) or regression (reg).",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--datasets", action="store_true",
        help="Use the packaged training and query rows for the selected task.",
    )
    inputs.add_argument(
        "--data-dir",
        "--data_dir",
        type=Path,
        help="Directory with train.csv and query.csv (or test.csv).",
    )
    parser.add_argument(
        "--model-path",
        "--model_path",
        type=Path,
        required=True,
        help="Local Bishop-1_cls.safetensors or Bishop-1_reg.safetensors file.",
    )
    parser.add_argument(
        "--inference-config-path",
        "--inference_config_path",
        type=Path,
        help="Override the packaged task-specific JSON configuration.",
    )
    parser.add_argument("--target", help="Training label column (default: last column).")
    parser.add_argument(
        "--device",
        "--gpuid",
        dest="gpuid",
        type=gpu_index,
        metavar="GPU",
        help="A physical GPU index such as cuda:0 or 0. Defaults to CUDA_VISIBLE_DEVICES or 0.",
    )
    parser.add_argument(
        "--output-path",
        "--output_path",
        type=Path,
        help="Save predictions as .csv or raw model output as .npy.",
    )
    parser.add_argument(
        "--autobatch", action=argparse.BooleanOptionalAction, default=False,
        help="Enable operator-level AutoBatch V2 independently of query batching (default off).",
    )
    parser.add_argument(
        "--adaptive-svd", action=argparse.BooleanOptionalAction, default=True,
        help="Select ARPACK or cuML by training matrix size (default on). Disable for ARPACK only.",
    )
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Request deterministic algorithms and disable TF32 and FlashAttention (default off).",
    )
    parser.add_argument(
        "--mix-precision", action=argparse.BooleanOptionalAction, default=True,
        help="Use CUDA autocast with the current PyTorch dtype (default on).",
    )
    parser.set_defaults(run=predict)
    return cli


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.run(args, parser)


def predict(args, parser):
    task = "classification" if args.task_type in ("classification", "cls") else "regression"
    folder = Path(__file__).resolve().parent / "datasets" / task if args.datasets else args.data_dir
    train_path, test_path = folder / "train.csv", folder / "query.csv"
    if not args.datasets and not test_path.exists() and (folder / "test.csv").is_file():
        test_path = folder / "test.csv"
    for path in (train_path, test_path, args.model_path, args.inference_config_path):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path.name}")
    if args.output_path:
        if args.output_path.suffix not in {".csv", ".npy"}:
            parser.error("--output-path must end in .csv or .npy")
        if args.output_path.exists():
            parser.error(f"Output already exists: {args.output_path.name}")

    if args.gpuid is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpuid)
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if args.deterministic:
        lock_process()  # Configure the process before importing numerical libraries.

    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, root_mean_squared_error

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    target = args.target or train.columns[-1]
    if target not in train or len(train.columns) < 2:
        parser.error("Training CSV must contain the target and at least one feature.")
    y_train = train.pop(target)
    y_test = test.pop(target) if target in test else None
    if set(train.columns) != set(test.columns):
        parser.error("Training and query feature names must match.")
    if task == "regression":
        y_train = y_train.astype(float)

    model = create_estimator(
        task, model_path=args.model_path, inference_config_path=args.inference_config_path,
        autobatch=args.autobatch, mix_precision=args.mix_precision,
        adaptive_svd=args.adaptive_svd, deterministic=args.deterministic,
    )
    raw = model.infer(train, y_train, test[train.columns], task_type=task.title())
    if task == "classification":
        predictions = model.label_encoder.inverse_transform(raw.argmax(axis=1))
        names = [f"probability_{label}" for label in model.label_encoder.classes_]
        result = pd.DataFrame(raw, columns=names)
        result.insert(0, "prediction", predictions)
        if y_test is not None:
            print("Accuracy", accuracy_score(y_test, predictions))
    else:
        predictions = raw.reshape(-1)
        result = pd.DataFrame({"prediction": predictions})
        if y_test is not None:
            print("RMSE", root_mean_squared_error(y_test, predictions))

    if args.output_path:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        if args.output_path.suffix == ".npy":
            with args.output_path.open("xb") as stream:
                np.save(stream, raw, allow_pickle=False)
        else:
            result.to_csv(args.output_path, index=False, mode="x")
        print(f"Saved {len(result)} predictions to {args.output_path.name}")
    else:
        print(result.head().to_string(index=False))


if __name__ == "__main__":
    # Keep direct calls to the standalone example compatible with earlier scripts.
    argv = sys.argv[1:]
    main(["predict", *argv] if argv and argv[0].startswith("-") else argv)
