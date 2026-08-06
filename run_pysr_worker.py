"""Run one isolated PySR benchmark and emit a unified atomic summary."""

from __future__ import annotations

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
import pandas as pd
import pysr
from pysr import PySRRegressor

from llmsr.baseline_eval import (
    PROBLEMS,
    atomic_json,
    evaluate_frozen_predictor,
    load_split,
    minimum_training_loss_position,
    runtime_manifest,
)


def julia_metadata() -> dict:
    executable = os.environ.get("PYTHON_JULIAPKG_EXE", "julia")
    project = os.environ.get("PYTHON_JULIAPKG_PROJECT")
    try:
        julia = subprocess.run(
            [executable, "--startup-file=no", "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except Exception as exc:
        julia = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        project_argument = [f"--project={project}"] if project else []
        script = 'using Pkg; for d in values(Pkg.dependencies()); d.name == "SymbolicRegression" && println(d.version); end'
        symbolic_regression = subprocess.run(
            [executable, *project_argument, "--startup-file=no", "-e", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    except Exception as exc:
        symbolic_regression = f"unavailable: {type(exc).__name__}: {exc}"
    return {"julia": julia, "symbolic_regression_jl": symbolic_regression}


def write_trajectory(path: Path, elapsed: float, row: pd.Series, configured_evals: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("elapsed_seconds", "configured_max_evals", "complexity", "best_train_mse"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow({
            "elapsed_seconds": elapsed,
            "configured_max_evals": configured_evals,
            "complexity": int(row["complexity"]),
            "best_train_mse": float(row["loss"]),
        })


def make_model(args, equation_file: Path) -> PySRRegressor:
    common = dict(
        niterations=1_000_000,
        populations=15,
        population_size=33,
        max_evals=args.max_evals,
        timeout_in_seconds=args.timeout_seconds,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "cos", "exp", "log"],
        model_selection="accuracy",
        procs=args.cpus,
        random_state=args.seed,
        deterministic=False,
        progress=False,
        verbosity=1,
        equation_file=str(equation_file),
        temp_equation_file=False,
        warm_start=args.resume,
    )
    pickle_file = equation_file.with_suffix(".pkl")
    if args.resume and pickle_file.exists():
        model = PySRRegressor.from_file(str(pickle_file))
        model.set_params(**common)
        return model
    return PySRRegressor(**common)


def run(args) -> dict:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    train_x, train_y, columns = load_split(args.data_root / args.problem / "train.csv")
    model = make_model(args, output / "hall_of_fame.csv")
    started = time.monotonic()
    model.fit(train_x, train_y, variable_names=columns[:-1])
    elapsed = time.monotonic() - started

    # Selection is completed from training losses before any test file is loaded.
    equations = model.equations_.copy()
    equations.to_csv(output / "equations.csv", index=True)
    if equations.empty or not np.isfinite(equations["loss"].to_numpy(dtype=float)).any():
        raise RuntimeError("PySR returned no finite training-loss equation")
    position = minimum_training_loss_position(equations["loss"].to_numpy(dtype=float))
    selected_index = equations.index[position]
    selected = equations.loc[selected_index]
    expression = str(selected.get("equation", selected.get("sympy_format", "")))

    def predict(x):
        return model.predict(x, index=position)

    metrics = evaluate_frozen_predictor(
        predict,
        args.problem,
        args.data_root,
        train_data=(train_x, train_y),
    )
    write_trajectory(output / "trajectory.csv", elapsed, selected, args.max_evals)
    payload = {
        "status": "completed",
        "method": "pysr",
        "problem": args.problem,
        "seed": args.seed,
        "best_expression": expression,
        "complexity": int(selected["complexity"]),
        "selected_equation_index": int(selected_index),
        "selection_rule": "minimum finite PySR training loss",
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "stop_reason": "max_evals_or_timeout_or_internal_early_stop",
        "search": {
            "configured_max_evals": args.max_evals,
            "configured_timeout_seconds": args.timeout_seconds,
            "niterations_safety_ceiling": 1_000_000,
            "populations": 15,
            "population_size": 33,
            "cpus": args.cpus,
            "operators": ["+", "-", "*", "/", "sin", "cos", "exp", "log"],
            "hall_of_fame_size": int(len(equations)),
        },
        "runtime": {
            **runtime_manifest({"numpy": np, "pandas": pd, "pysr": pysr}),
            **julia_metadata(),
        },
    }
    atomic_json(summary_path, payload)
    return payload


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=6000)
    parser.add_argument("--max-evals", type=int, default=800000)
    parser.add_argument("--cpus", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "failed",
            "method": "pysr",
            "problem": args.problem,
            "seed": args.seed,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        atomic_json(args.output_dir / "summary.json", failure)
        raise


if __name__ == "__main__":
    main()
