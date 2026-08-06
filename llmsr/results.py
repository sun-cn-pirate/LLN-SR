"""Post-hoc evaluation and accounting for LLM-SR experiment artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from llmsr import profile


FLASH_PRICES_PER_MILLION_USD = {
    'prompt_cache_hit_tokens': 0.0028,
    'prompt_cache_miss_tokens': 0.14,
    'completion_tokens': 0.28,
}


def load_records(result_dir: str | Path) -> list[dict[str, Any]]:
    return profile.load_records(result_dir)


def best_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [record for record in records if record.get('valid') and record.get('score') is not None]
    if not valid:
        raise ValueError('No valid generated equation was found.')
    return max(valid, key=lambda record: record['score'])


def fit_and_evaluate(function_source: str, problem_name: str, data_root: str | Path) -> dict:
    namespace: dict[str, Any] = {'np': np}
    exec(function_source, namespace)
    equation = namespace['equation']
    data_root = Path(data_root) / problem_name

    train_x, train_y = _load_split(data_root / 'train.csv')

    def predict(x: np.ndarray, params: np.ndarray) -> np.ndarray:
        columns = [x[:, index] for index in range(x.shape[1])]
        prediction = np.asarray(equation(*columns, params), dtype=float)
        if prediction.ndim == 0:
            prediction = np.full(train_y.shape, float(prediction))
        return prediction.reshape(-1)

    def loss(params: np.ndarray) -> float:
        prediction = predict(train_x, params)
        if prediction.shape != train_y.shape or not np.all(np.isfinite(prediction)):
            return float('inf')
        return float(np.mean((prediction - train_y) ** 2))

    optimized = minimize(loss, np.ones(10), method='BFGS')
    params = optimized.x
    metrics = {}
    for split, filename in (
        ('train', 'train.csv'), ('id', 'test_id.csv'), ('ood', 'test_ood.csv')
    ):
        x, y = _load_split(data_root / filename)
        prediction = np.asarray(
            equation(*[x[:, index] for index in range(x.shape[1])], params),
            dtype=float,
        )
        if prediction.ndim == 0:
            prediction = np.full(y.shape, float(prediction))
        prediction = prediction.reshape(-1)
        mse = float(np.mean((prediction - y) ** 2))
        variance = float(np.var(y))
        metrics[split] = {
            'mse': mse,
            'nmse': mse / variance if variance > 0 else None,
            'samples': int(len(y)),
        }
    return {
        'optimized_params': params.tolist(),
        'optimizer_success': bool(optimized.success),
        'optimizer_message': str(optimized.message),
        'metrics': metrics,
    }


def usage_and_cost(records: list[dict[str, Any]]) -> dict:
    totals = {
        'prompt_tokens': 0,
        'prompt_cache_hit_tokens': 0,
        'prompt_cache_miss_tokens': 0,
        'completion_tokens': 0,
        'total_tokens': 0,
        'api_request_count': 0,
    }
    for record in records:
        usage = record.get('usage') or {}
        for field in totals:
            if field == 'api_request_count':
                totals[field] += int(record.get(field, 1) or 1)
            else:
                totals[field] += int(usage.get(field, 0) or 0)

    cache_accounted = (
        totals['prompt_cache_hit_tokens'] + totals['prompt_cache_miss_tokens']
    )
    if cache_accounted == 0:
        totals['prompt_cache_miss_tokens'] = totals['prompt_tokens']
    cost = sum(
        totals[field] * price / 1_000_000
        for field, price in FLASH_PRICES_PER_MILLION_USD.items()
    )
    return {**totals, 'estimated_cost_usd': cost}


def trajectory(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_mse = float('inf')
    by_round: dict[int, list[dict]] = {}
    for record in records:
        if record.get('round', 0) <= 0:
            continue
        by_round.setdefault(int(record['round']), []).append(record)
    output = []
    valid_total = 0
    sample_total = 0
    for round_number in sorted(by_round):
        current = by_round[round_number]
        sample_total += len(current)
        valid_scores = [r['score'] for r in current if r.get('valid') and r.get('score') is not None]
        valid_total += len(valid_scores)
        if valid_scores:
            best_mse = min(best_mse, -max(valid_scores))
        output.append({
            'round': round_number,
            'candidates': sample_total,
            'valid_candidates': valid_total,
            'valid_ratio': valid_total / sample_total,
            'best_train_mse': best_mse if np.isfinite(best_mse) else None,
        })
    return output


def write_trajectory(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys()), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _load_split(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(path).to_numpy(dtype=float)
    return data[:, :-1], data[:, -1].reshape(-1)
