"""Run one official DSO v3.0.0 (uDSR) benchmark on CPU."""

from __future__ import print_function

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import pandas as pd

from llmsr.baseline_eval import (
    PROBLEMS,
    atomic_json,
    evaluate_frozen_predictor,
    load_split,
    runtime_manifest,
)


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def dso_config(args, train_path, output):
    checkpoint = {
        "save_freq": 5,
        "units": "minutes",
        "save_on_done": True,
    }
    checkpoints = checkpoint_directories(output, args.problem, args.seed)
    if args.resume and checkpoints:
        checkpoint["load_path"] = str(checkpoints[-1])
    return {
        "experiment": {
            "seed": args.seed,
            "logdir": str(output / "raw"),
            "exp_name": "%s_seed_%d" % (args.problem, args.seed),
        },
        "task": {
            "task_type": "regression",
            "dataset": str(train_path),
            "function_set": ["add", "sub", "mul", "div", "sin", "cos", "exp", "log", "poly"],
            "metric": "inv_nrmse",
            "protected": True,
        },
        "training": {
            "n_samples": args.samples,
            "batch_size": 512,
            "epsilon": 0.05,
            "n_cores_batch": args.cpus,
            "verbose": True,
        },
        "policy_optimizer": {
            "learning_rate": 0.0005,
        },
        "gp_meld": {
            "run_gp_meld": True,
            "verbose": False,
            "generations": 20,
            "population_size": 100,
            "p_crossover": 0.5,
            "p_mutate": 0.5,
            "tournament_size": 5,
            "train_n": 50,
            "mutate_tree_max": 3,
            "parallel_eval": True,
            "n_cores": args.cpus,
            "crossover_operator": "cxOnePoint",
            "mutation_operator": "multi_mutate",
        },
        "logging": {
            "save_all_iterations": True,
            "save_pareto_front": True,
            "hof": 100,
        },
        "checkpoint": checkpoint,
    }


def checkpoint_directories(output, problem, seed):
    root = output / "raw" / ("%s_seed_%d" % (problem, seed)) / "checkpoint"
    return sorted(root.glob("checkpoint_*"))


def retain_latest_checkpoint(output, problem, seed):
    checkpoints = checkpoint_directories(output, problem, seed)
    for obsolete in checkpoints[:-1]:
        shutil.rmtree(str(obsolete))


def run(args):
    # Import only inside the CPU-isolated worker so orchestration can still run
    # and report a precise legacy-environment failure.
    from dso import DeepSymbolicOptimizer
    import dso
    import tensorflow as tf

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    train_x, train_y, columns = load_split(args.data_root / args.problem / "train.csv")
    train_path = output / "train_headerless.csv"
    np.savetxt(str(train_path), np.column_stack((train_x, train_y)), delimiter=",")
    config = dso_config(args, train_path, output)
    atomic_json(output / "config.json", config)

    started = time.monotonic()
    optimizer = DeepSymbolicOptimizer(config)
    try:
        result = optimizer.train()
    except BaseException:
        # A controller-only SIGINT leaves the evaluator pool available long
        # enough to create one fresh, resumable official checkpoint.
        try:
            optimizer.save()
            retain_latest_checkpoint(output, args.problem, args.seed)
        except Exception:
            pass
        raise
    elapsed = time.monotonic() - started
    program = result.get("program")
    if program is None:
        raise RuntimeError("DSO returned no best program")

    # DSO's returned program is selected by training reward. Tests load only now.
    def predict(x):
        return program.execute(x)

    metrics = evaluate_frozen_predictor(
        predict,
        args.problem,
        args.data_root,
        train_data=(train_x, train_y),
    )
    expression = str(result.get("expression", getattr(program, "sympy_expr", program)))
    complexity = int(getattr(program, "complexity", len(getattr(program, "tokens", []))))
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("elapsed_seconds", "configured_samples", "complexity", "best_train_mse"))
        writer.writeheader()
        writer.writerow({
            "elapsed_seconds": elapsed,
            "configured_samples": args.samples,
            "complexity": complexity,
            "best_train_mse": metrics["train"]["mse"],
        })
    serializable_result = json_safe({key: value for key, value in result.items() if key != "program"})
    payload = {
        "status": "completed",
        "method": "udsr",
        "problem": args.problem,
        "seed": args.seed,
        "best_expression": expression,
        "traversal": str(result.get("traversal", program)),
        "complexity": complexity,
        "selection_rule": "official DSO best training reward",
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "stop_reason": "sample_budget_completed",
        "search": {
            "configured_samples": args.samples,
            "actual_native_samples": result.get("n_samples"),
            "native_cached_programs": result.get("n_cached"),
            "configured_timeout_seconds": args.timeout_seconds,
            "batch_size": 512,
            "learning_rate": 0.0005,
            "cpus": args.cpus,
            "gp_meld": True,
            "poly_token": True,
        },
        "native_result": serializable_result,
        "runtime": runtime_manifest({"numpy": np, "pandas": pd, "tensorflow": tf, "dso": dso}),
    }
    atomic_json(output / "summary.json", payload)
    retain_latest_checkpoint(output, args.problem, args.seed)
    return payload


def main():
    parser = ArgumentParser()
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=6000)
    parser.add_argument("--samples", type=int, default=800000)
    parser.add_argument("--cpus", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except BaseException as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output_dir / "summary.json", {
            "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            "method": "udsr",
            "problem": args.problem,
            "seed": args.seed,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
