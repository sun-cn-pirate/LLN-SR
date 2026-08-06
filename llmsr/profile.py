"""JSON profiler for reproducible LLM-SR experiments."""

from __future__ import annotations

import json
import gzip
import os
from pathlib import Path
from typing import Any

from llmsr import code_manipulation


class Profiler:
    """Persist evaluated candidates in small atomic compressed shards."""

    _SHARD_SIZE = 100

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
            'finish_reason': metadata.get('finish_reason'),
            'system_fingerprint': metadata.get('system_fingerprint'),
            'format_status': metadata.get('format_status', 'unchecked'),
            'attempts': metadata.get('attempts', ()),
            'api_request_count': metadata.get('api_request_count', 1),
        }
        shard_start = (sample_order // self._SHARD_SIZE) * self._SHARD_SIZE
        shard_end = shard_start + self._SHARD_SIZE - 1
        path = self._json_dir / f'shard_{shard_start:06d}_{shard_end:06d}.json.gz'
        records = {record['sample_order']: record for record in _read_shard(path)}
        records[sample_order] = content
        temporary = path.with_suffix('.json.gz.tmp')
        with temporary.open('wb') as raw_handle:
            with gzip.GzipFile(fileobj=raw_handle, mode='wb', mtime=0) as zipped:
                zipped.write(json.dumps(
                    [records[key] for key in sorted(records)],
                    ensure_ascii=False,
                    separators=(',', ':'),
                ).encode('utf-8'))
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        os.replace(temporary, path)


def _read_shard(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def load_records(log_dir: str | Path) -> list[dict[str, Any]]:
    """Load either legacy one-file records or compact v2 shards."""
    sample_dir = Path(log_dir) / 'samples'
    records: dict[int, dict[str, Any]] = {}
    for path in sorted(sample_dir.glob('sample_*.json')):
        with path.open(encoding='utf-8') as handle:
            record = json.load(handle)
        records[int(record['sample_order'])] = record
    for path in sorted(sample_dir.glob('shard_*.json.gz')):
        for record in _read_shard(path):
            records[int(record['sample_order'])] = record
    return [records[key] for key in sorted(records)]


def read_round_records(log_dir: str | Path, round_number: int) -> list[dict[str, Any]]:
    """Read all atomically completed candidate records for one round."""
    return [
        record for record in load_records(log_dir)
        if record.get('round') == round_number
    ]


def read_sample_records(
        log_dir: str | Path,
        first_sample: int,
        last_sample: int,
) -> list[dict[str, Any]]:
    wanted = set(range(first_sample, last_sample + 1))
    records = [
        record for record in load_records(log_dir)
        if int(record['sample_order']) in wanted
    ]
    if len(records) != len(wanted):
        found = {int(record['sample_order']) for record in records}
        raise FileNotFoundError(f'Missing sample records: {sorted(wanted - found)}')
    return records
