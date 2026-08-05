"""JSON profiler for reproducible LLM-SR experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from llmsr import code_manipulation


class Profiler:
    """Persist every evaluated candidate as one atomic JSON artifact."""

    def __init__(
            self,
            log_dir: str | None = None,
            pkl_dir: str | None = None,
            max_log_nums: int | None = None,
    ) -> None:
        del pkl_dir
        self._log_dir = Path(log_dir) if log_dir else None
        self._json_dir = self._log_dir / 'samples' if self._log_dir else None
        if self._json_dir:
            self._json_dir.mkdir(parents=True, exist_ok=True)
        self._max_log_nums = max_log_nums
        self._num_samples = 0
        self._cur_best_program_score = -float('inf')
        self._cur_best_program_str: str | None = None

    @property
    def best_score(self) -> float:
        return self._cur_best_program_score

    @property
    def best_program(self) -> str | None:
        return self._cur_best_program_str

    def register_function(
            self,
            program: code_manipulation.Function,
            metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._max_log_nums is not None and self._num_samples >= self._max_log_nums:
            return
        self._num_samples += 1
        function_str = str(program).strip('\n')
        score = program.score
        if score is not None and score > self._cur_best_program_score:
            self._cur_best_program_score = score
            self._cur_best_program_str = function_str
        self._write_json(program, function_str, metadata or {})

    def _write_json(
            self,
            program: code_manipulation.Function,
            function_str: str,
            metadata: dict[str, Any],
    ) -> None:
        if self._json_dir is None:
            return
        sample_order = program.global_sample_nums
        sample_order = int(sample_order) if sample_order is not None else 0
        content = {
            'sample_order': sample_order,
            'round': metadata.get('round_number', 0),
            'island_id': metadata.get('island_id_generated'),
            'function': function_str,
            'raw_response': metadata.get('raw_response'),
            'score': program.score,
            'valid': program.score is not None,
            'error_reason': metadata.get('error_reason'),
            'sample_time_seconds': program.sample_time,
            'evaluate_time_seconds': program.evaluate_time,
            'usage': metadata.get('usage', {}),
        }
        path = self._json_dir / f'sample_{sample_order:06d}.json'
        temporary = path.with_suffix('.json.tmp')
        with temporary.open('w', encoding='utf-8') as handle:
            json.dump(content, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)


def read_round_records(log_dir: str | Path, round_number: int) -> list[dict[str, Any]]:
    """Read all atomically completed candidate records for one round."""
    sample_dir = Path(log_dir) / 'samples'
    records: list[dict[str, Any]] = []
    for path in sorted(sample_dir.glob('sample_*.json')):
        with path.open(encoding='utf-8') as handle:
            record = json.load(handle)
        if record.get('round') == round_number:
            records.append(record)
    return records


def read_sample_records(
        log_dir: str | Path,
        first_sample: int,
        last_sample: int,
) -> list[dict[str, Any]]:
    sample_dir = Path(log_dir) / 'samples'
    records: list[dict[str, Any]] = []
    for sample_order in range(first_sample, last_sample + 1):
        path = sample_dir / f'sample_{sample_order:06d}.json'
        with path.open(encoding='utf-8') as handle:
            records.append(json.load(handle))
    return records
