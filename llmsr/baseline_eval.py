"""Shared, Python 3.7-compatible evaluation helpers for SR baselines."""

from __future__ import division

import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp


PROBLEMS = ("oscillator1", "oscillator2", "bactgrow", "stressstrain")
SPLIT_FILES = {
    "train": "train.csv",
    "id": "test_id.csv",
    "ood": "test_ood.csv",
}


def load_split(path):
    """Load a headered benchmark CSV, returning features, target, and labels."""
    frame = pd.read_csv(str(path))
    if frame.shape[1] < 2:
        raise ValueError("Expected at least one feature and one target in %s" % path)
    values = frame.to_numpy(dtype=float)
    return values[:, :-1], values[:, -1].reshape(-1), list(frame.columns)


def prediction_metrics(prediction, target):
    """Calculate MSE/NMSE while rejecting malformed or non-finite output."""
    target = np.asarray(target, dtype=float).reshape(-1)
    prediction = np.asarray(prediction, dtype=float)
    if prediction.ndim == 0:
        prediction = np.full(target.shape, float(prediction), dtype=float)
    prediction = prediction.reshape(-1)
    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction shape %s does not match target shape %s"
            % (prediction.shape, target.shape)
        )
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Prediction contains NaN or infinity")
    mse = float(np.mean(np.square(prediction - target)))
    variance = float(np.var(target))
    return {
        "mse": mse,
        "nmse": mse / variance if variance > 0.0 else None,
        "target_variance": variance,
        "samples": int(target.size),
        "valid": True,
        "error": None,
    }


def minimum_training_loss_position(losses):
    """Return the positional index of the minimum finite training loss."""
    values = np.asarray(losses, dtype=float).reshape(-1)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if finite_positions.size == 0:
        raise ValueError("No finite training loss is available")
    return int(finite_positions[np.argmin(values[finite_positions])])


def compile_symbolic_expression(expression, variable_names):
    """Compile a PySR/SymPy-style expression into a NumPy predictor."""
    symbols = [sp.Symbol(name) for name in variable_names]
    local_dict = {name: symbol for name, symbol in zip(variable_names, symbols)}
    # DSO commonly serializes inputs as X1/X_0 while PySR keeps CSV labels.
    for index, symbol in enumerate(symbols):
        local_dict["X%d" % (index + 1)] = symbol
        local_dict["X_%d" % index] = symbol
        local_dict["x%d" % (index + 1)] = symbol
    local_dict.update({
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "sin": sp.sin,
        "cos": sp.cos,
        "exp": sp.exp,
        "log": sp.log,
    })
    parsed = sp.sympify(expression, locals=local_dict)
    function = sp.lambdify(symbols, parsed, modules="numpy")

    def predict(x):
        x = np.asarray(x, dtype=float)
        return function(*[x[:, index] for index in range(x.shape[1])])

    return parsed, predict


def evaluate_frozen_predictor(predict, problem, data_root, train_data=None):
    """Evaluate an already selected/frozen equation on all benchmark splits."""
    if problem not in PROBLEMS:
        raise ValueError("Unknown problem: %s" % problem)
    problem_root = Path(data_root) / problem
    results = {}
    for split, filename in SPLIT_FILES.items():
        try:
            if split == "train" and train_data is not None:
                x, y = train_data
            else:
                x, y, _ = load_split(problem_root / filename)
            results[split] = prediction_metrics(predict(x), y)
        except Exception as exc:  # Preserve a failed test prediction; never reselect.
            results[split] = {
                "mse": None,
                "nmse": None,
                "target_variance": None,
                "samples": None,
                "valid": False,
                "error": "%s: %s" % (type(exc).__name__, exc),
            }
    return results


def atomic_json(path, payload):
    """Atomically replace a JSON result file on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, str(path))
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def runtime_manifest(extra_packages=None):
    """Return reproducibility metadata without importing optional packages."""
    packages = {}
    for name, module in (extra_packages or {}).items():
        packages[name] = getattr(module, "__version__", "unknown")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
    }
