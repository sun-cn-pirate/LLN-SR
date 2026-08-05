"""Atomic checkpoint persistence for long LLM-SR searches."""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
import pickle
from typing import Any


@dataclasses.dataclass
class SearchState:
    problem_name: str
    config_fingerprint: dict[str, Any]
    completed_rounds: int = 0
    sample_count: int = 0
    valid_count: int = 0
    best_score: float = -float('inf')
    best_mse_by_round: dict[int, float] = dataclasses.field(default_factory=dict)
    elapsed_seconds: float = 0.0
    extended: bool = False
    extension_reason: str | None = None
    finished: bool = False
    stop_reason: str | None = None


def save_checkpoint(
        directory: str | Path,
        state: SearchState,
        database: Any,
        numpy_random_state: tuple,
        milestone: bool = False,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        'state': state,
        'database': database,
        'numpy_random_state': numpy_random_state,
    }
    latest = directory / 'latest.pkl'
    temporary = latest.with_suffix('.pkl.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, latest)

    if milestone:
        milestone_path = directory / f'round_{state.completed_rounds:04d}.pkl'
        if not milestone_path.exists():
            with latest.open('rb') as source, milestone_path.open('wb') as target:
                target.write(source.read())

    _save_public_state(directory / 'state.json', state)


def load_checkpoint(directory: str | Path) -> tuple[SearchState, Any, tuple] | None:
    path = Path(directory) / 'latest.pkl'
    if not path.exists():
        return None
    with path.open('rb') as handle:
        payload = pickle.load(handle)
    return payload['state'], payload['database'], payload['numpy_random_state']


def save_pending_batch(
        directory: str | Path,
        round_number: int,
        prompt: Any,
        samples: Any,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'pending_batch.pkl'
    temporary = path.with_suffix('.pkl.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(
            {'round_number': round_number, 'prompt': prompt, 'samples': samples},
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_pending_batch(directory: str | Path) -> dict[str, Any] | None:
    path = Path(directory) / 'pending_batch.pkl'
    if not path.exists():
        return None
    with path.open('rb') as handle:
        return pickle.load(handle)


def clear_pending_batch(directory: str | Path) -> None:
    path = Path(directory) / 'pending_batch.pkl'
    if path.exists():
        path.unlink()


def _save_public_state(path: Path, state: SearchState) -> None:
    content = dataclasses.asdict(state)
    content['best_mse_by_round'] = {
        str(key): value if math.isfinite(value) else None
        for key, value in state.best_mse_by_round.items()
    }
    if not math.isfinite(content['best_score']):
        content['best_score'] = None
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
