#!/usr/bin/env python3

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def _sniff_delimiter(line: str) -> str:

    for d in [",", ";", "\t"]:
        if d in line:
            return d
    return " "  

def _split(line: str, delim: str):
    if delim == " ":
        return line.split()
    return [p.strip() for p in line.split(delim)]

def _is_numeric(fields) -> bool:
    try:
        [float(f) for f in fields]
        return True
    except (TypeError, ValueError):
        return False

def _load_text(path: Path, delimiter=None) -> tuple:

    raw = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                raw.append(line)
    if not raw:
        raise ValueError(f"'{path}' contains no data lines")

    delim = delimiter if delimiter else _sniff_delimiter(raw[0])
    rows = [_split(line, delim) for line in raw]
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError(
            f"'{path}' has inconsistent column counts (expected {width} columns "
            f"per row). Check the delimiter."
        )

    headers = None
    start = 0
    if not _is_numeric(rows[0]):
        if all(_is_numeric(r) for r in rows[1:]):
            headers = rows[0]
            start = 1
        else:
            raise ValueError(
                f"'{path}' contains non-numeric values. This tool expects a "
                "numeric dataset (features + target)."
            )

    try:
        data = np.array([[float(x) for x in r] for r in rows[start:]], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"could not parse numeric values from '{path}': {exc}") from exc
    return data, headers

def load_dataset(path: str, delimiter=None, no_header=False, array_name=None) -> tuple:

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        if arr.ndim != 2:
            raise ValueError(f"'.npy' must be a 2D array; got shape {arr.shape}")
        return arr.astype(np.float64), None

    if suffix == ".npz":
        with np.load(path) as z:
            if array_name:
                if array_name not in z.files:
                    raise ValueError(f"array {array_name!r} not in .npz (have {list(z.files)})")
                arr = z[array_name]
            else:
                arr = z[z.files[0]]
        if arr.ndim != 2:
            raise ValueError(f"'.npz' array must be 2D; got shape {arr.shape}")
        return arr.astype(np.float64), None

    data, headers = _load_text(path, delimiter)
    if no_header:
        return data, None
    return data, headers

def select_xy(data: np.ndarray, headers, target_arg) -> tuple:

    if data.ndim != 2:
        if data.size == 0:
            raise ValueError("no data rows parsed from the file (empty or header-only?)")
        raise ValueError(f"dataset must be 2D; got shape {data.shape}")
    n_cols = data.shape[1]
    if n_cols < 2:
        raise ValueError("dataset needs at least 2 columns: features + target")

    if target_arg is None:
        idx = n_cols - 1
    else:
        try:
            idx = int(target_arg)
        except ValueError:
            if headers is None:
                raise ValueError(
                    f"cannot resolve target {target_arg!r}: file has no headers, "
                    "use a column index instead (e.g. --target 2 or -1)"
                )
            matches = [i for i, h in enumerate(headers) if h == target_arg]
            if not matches:
                raise ValueError(
                    f"target column {target_arg!r} not found. Columns: {headers}"
                )
            idx = matches[0]
    if idx < 0:
        idx += n_cols
    if not (0 <= idx < n_cols):
        raise ValueError(f"target index {target_arg} out of range (0..{n_cols - 1})")

    X = np.delete(data, idx, axis=1)
    y = data[:, idx]
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("dataset contains NaN/Inf values — clean the data first")
    name = headers[idx] if headers else f"column {idx}"
    return X, y, idx, name

def detect_task(y: np.ndarray) -> tuple:

    rounded = np.round(y)
    is_int = np.allclose(y, rounded) and np.all(rounded >= 0)
    n_unique = len(np.unique(rounded)) if is_int else 0
    if is_int and 0 < n_unique <= 20:
        return "classification", int(n_unique)
    return "regression", None

def zscore(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    return (X - mean) / std

def _write_demo_csv(path: Path, classification: bool, n=1500, n_features=5):
    rng = np.random.RandomState(7)
    X = rng.uniform(-3.0, 3.0, (n, n_features))
    if classification:
        logits = np.sin(X[:, 0]) + np.cos(X[:, 1]) + X[:, 2] * 0.5
        y = (logits > 0.5).astype(int)
    else:
        y = (
            np.sin(X[:, 0]) * np.cos(X[:, 1])
            + 0.5 * np.sin(X[:, 2] + X[:, 3])
            + 0.3 * X[:, 4] ** 2
            + rng.normal(0, 0.1, n)
        )
    cols = [f"feature_{i}" for i in range(n_features)] + ["target"]
    data = np.column_stack([X, y])
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for row in data:
            f.write(",".join(f"{v:.6f}" for v in row) + "\n")

def parse_args():
    parser = argparse.ArgumentParser(
        description="🧬 Evolve a neural network on YOUR dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python3 evolve_dataset.py data.csv
  python3 evolve_dataset.py data.csv --target label --task auto
  python3 evolve_dataset.py data.csv --generations 100 --pop-size 12
  python3 evolve_dataset.py                  # prompts for a path
  python3 evolve_dataset.py --demo           # write + run a demo regression set
  python3 evolve_dataset.py --demo-class     # write + run a demo classification set
        """,
    )
    parser.add_argument("path", nargs="?", default=None,
                        help="dataset path (.csv/.tsv/.txt/.npy/.npz). Omit to be prompted.")
    parser.add_argument("--target", default=None,
                        help="target column: header name or index (default: last column, -1)")
    parser.add_argument("--task", choices=["auto", "regression", "classification"], default="auto")
    parser.add_argument("--delimiter", default=None, help="text delimiter (default: auto-sniffed)")
    parser.add_argument("--no-header", action="store_true",
                        help="treat the first row as data, not a header")
    parser.add_argument("--array", default=None, help="array name to load from a .npz file")
    parser.add_argument("--no-normalize", action="store_true",
                        help="do not z-score the features before training")

    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--mutation-rate", type=float, default=0.3)
    parser.add_argument("--train-epochs", type=int, default=15)
    parser.add_argument("--max-units", type=int, default=256)
    parser.add_argument("--max-layers", type=int, default=6)
    parser.add_argument("--max-minutes", type=int, default=0,
                        help="⛔ safety: hard wall-clock budget in minutes (0 = unlimited)")
    parser.add_argument("--stagnation-limit", type=int, default=None,
                        help="⛔ safety: halt if no fitness improvement for N generations (default: 12)")
    parser.add_argument("--checkpoint-dir", default="evo_checkpoints")
    parser.add_argument("--reset", action="store_true", help="ignore checkpoints, start fresh")
    parser.add_argument("--continue", dest="continue_evo", action="store_true",
                        help="continue evolving from the best saved model")
    parser.add_argument("--demo", action="store_true", help="write a demo regression CSV and run")
    parser.add_argument("--demo-class", action="store_true", help="write a demo classification CSV and run")
    args = parser.parse_args()
    if args.demo and args.demo_class:
        parser.error("choose --demo or --demo-class, not both")
    return args

def main():
    args = parse_args()

    problems = []
    if args.pop_size < 2:
        problems.append("pop-size must be at least 2")
    if args.generations < 1:
        problems.append("generations must be at least 1")
    if args.train_epochs < 1:
        problems.append("train-epochs must be at least 1")
    if not 0.0 <= args.mutation_rate <= 1.0:
        problems.append("mutation-rate must be between 0 and 1")
    if problems:
        for msg in problems:
            print(f"[ERR] {msg}")
        sys.exit(2)

    random.seed(42)
    np.random.seed(42)

    path_str = args.path
    if args.demo or args.demo_class:
        demo = Path("/tmp") / ("evo_demo_class.csv" if args.demo_class else "evo_demo_reg.csv")
        _write_demo_csv(demo, classification=args.demo_class)
        path_str = str(demo)
        print(f"[OK] demo dataset written to {demo}")
    if not path_str:
        try:
            path_str = input("🧬 Dataset path (csv / tsv / txt / npy / npz): ").strip()
        except EOFError:
            sys.exit("no dataset path provided")
        if not path_str:
            sys.exit("no dataset path provided")

    try:
        data, headers = load_dataset(path_str, args.delimiter, args.no_header, args.array)
        X, y, target_idx, target_name = select_xy(data, headers, args.target)
        if len(X) < 10:
            raise ValueError(
                f"dataset has only {len(X)} samples — at least 10 are required "
                "for a train/validation split"
            )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERR] {exc}")
        sys.exit(1)

    if not args.no_normalize:
        X = zscore(X)

    import tensorflow as tf
    import self_evolving_model as sem

    tf.random.set_seed(42)
    sem.configure_genome_pool(args.max_units, args.max_layers)
    if args.stagnation_limit is None:
        args.stagnation_limit = sem.SafetyGates.STAGNATION_LIMIT

    task = args.task
    n_classes = None
    if task == "auto":
        task, n_classes = detect_task(y)
        print(f"[INFO] auto-detected task: {task}" +
              (f" ({n_classes} classes)" if n_classes else ""))

    sem.banner("EVOLVE — TRAINING ON YOUR DATASET")
    print(f"   dataset      : {path_str}")
    print(f"   samples      : {X.shape[0]}")
    print(f"   features     : {X.shape[1]}   (target: {target_name}, column {target_idx})")
    print(f"   task         : {task}" + (f"  • {n_classes} classes" if n_classes else ""))
    print()

    try:
        ckpt = Path(args.checkpoint_dir)
        if args.continue_evo:
            trainer = sem.SelfTrainer(checkpoint_dir=ckpt)
            trainer.continue_evolution(
                generations=args.generations,
                pop_size=args.pop_size,
                X=X, Y=y,
                task_type=task,
                max_minutes=args.max_minutes,
                stagnation_limit=args.stagnation_limit,
            )
        else:
            engine = sem.EvolutionEngine(
                pop_size=args.pop_size,
                generations=args.generations,
                mutation_rate=args.mutation_rate,
                train_epochs=args.train_epochs,
                checkpoint_dir=ckpt,
                task_type=task,
                max_minutes=args.max_minutes,
                stagnation_limit=args.stagnation_limit,
            )
            engine.dataset_label = path_str
            engine.run(X=X, Y=y, reset=args.reset)
    except ValueError as exc:
        print(f"[ERR] {exc}")
        sys.exit(1)

if __name__ == "__main__":
    main()
