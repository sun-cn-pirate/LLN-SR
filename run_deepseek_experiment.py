"""Run four DeepSeek LLM-SR benchmarks with a counted smoke stage."""

from __future__ import annotations

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


PROBLEMS = ('oscillator1', 'oscillator2', 'bactgrow', 'stressstrain')
GLOBAL_FAILURE_CODES = {41, 42}


def atomic_json(path: Path, content: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_key(path: Path) -> str:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f'{path} must not be accessible by group or others.')
    value = path.read_text(encoding='utf-8').strip()
    if not value:
        raise ValueError(f'{path} is empty.')
    return value


def command(
        problem: str,
        root: Path,
        stop_after_round: int | None,
        max_rounds: int,
) -> list[str]:
    result_dir = root / problem
    args = [
        sys.executable, 'main.py', '--use-api',
        '--api-model', 'deepseek-v4-flash',
        '--api-base-url', 'https://api.deepseek.com',
        '--api-key-env', 'DEEPSEEK_API_KEY',
        '--api-disable-thinking',
        '--api-temperature', '0.8',
        '--api-max-tokens', '512',
        '--api-parallel-requests', '4',
        '--api-timeout-seconds', '120',
        '--api-max-retries', '5',
        '--samples-per-prompt', '4',
        '--base-rounds', '250',
        '--max-rounds', str(max_rounds),
        '--checkpoint-interval', '25',
        '--improvement-threshold', '0.01',
        '--min-valid-ratio', '0.20',
        '--evaluate-timeout-seconds', '30',
        '--base-timeout-hours', '8',
        '--max-timeout-hours', '14',
        '--resume',
        '--force-max-rounds',
        '--problem-name', problem,
        '--spec-path', f'specs/specification_{problem}_numpy.txt',
        '--log-path', str(result_dir),
        '--seed', '1',
    ]
    if stop_after_round is not None:
        args.extend(['--stop-after-round', str(stop_after_round)])
    return args


def run_stage(
        root: Path,
        environment: dict,
        stop_after_round: int | None,
        max_rounds: int,
) -> dict[str, int]:
    processes = {}
    handles = {}
    try:
        for problem in PROBLEMS:
            directory = root / problem
            directory.mkdir(parents=True, exist_ok=True)
            handle = (directory / 'process.log').open('a', encoding='utf-8')
            handles[problem] = handle
            processes[problem] = subprocess.Popen(
                command(problem, root, stop_after_round, max_rounds),
                cwd=Path(__file__).resolve().parent,
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )

        exit_codes = {}
        while processes:
            for problem, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                exit_codes[problem] = code
                del processes[problem]
                if code in GLOBAL_FAILURE_CODES:
                    for remaining in processes.values():
                        remaining.terminate()
                    for other_problem, remaining in processes.items():
                        exit_codes[other_problem] = remaining.wait(timeout=30)
                    processes.clear()
                    break
            if processes:
                time.sleep(2)
        return exit_codes
    finally:
        for handle in handles.values():
            handle.close()


def validate_smoke(root: Path, exit_codes: dict[str, int]) -> None:
    failures = {problem: code for problem, code in exit_codes.items() if code != 0}
    if failures:
        raise RuntimeError(f'Smoke stage failed: {failures}')
    for problem in PROBLEMS:
        paths = list((root / problem / 'samples').glob('sample_*.json'))
        generated = [path for path in paths if path.name != 'sample_000000.json']
        if len(generated) != 4:
            raise RuntimeError(
                f'{problem} smoke stage produced {len(generated)} candidates, expected 4.'
            )


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--key-file', type=Path, default=Path('/root/.config/llm-sr/deepseek_api_key'))
    parser.add_argument('--results-root', type=Path, default=Path('results/deepseek-v4-flash'))
    parser.add_argument('--max-rounds', type=int, default=1000)
    args = parser.parse_args()
    if args.max_rounds < 250:
        parser.error('--max-rounds must be at least the 250-round base stage')
    args.results_root.mkdir(parents=True, exist_ok=True)
    key = load_key(args.key_file)
    environment = os.environ.copy()
    environment['DEEPSEEK_API_KEY'] = key
    manifest_path = args.results_root / 'run_manifest.json'
    previous_manifest = {}
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    extension_run = {
        'started_at_epoch': time.time(),
        'target_max_rounds': args.max_rounds,
    }
    manifest = {
        **previous_manifest,
        'model': 'deepseek-v4-flash',
        'base_rounds': 250,
        'max_rounds': args.max_rounds,
        'samples_per_prompt': 4,
        'problems': list(PROBLEMS),
        'manifest_created_at_epoch': previous_manifest.get(
            'manifest_created_at_epoch', time.time()),
        'extension_runs': [
            *(previous_manifest.get('extension_runs') or []),
            extension_run,
        ],
        'remote_push_performed': False,
    }
    atomic_json(manifest_path, manifest)

    existing_states = [
        args.results_root / problem / 'checkpoints' / 'state.json'
        for problem in PROBLEMS
    ]
    if not all(path.exists() for path in existing_states):
        smoke_codes = run_stage(
            args.results_root, environment, stop_after_round=1,
            max_rounds=args.max_rounds)
        validate_smoke(args.results_root, smoke_codes)
    full_codes = run_stage(
        args.results_root, environment, stop_after_round=None,
        max_rounds=args.max_rounds)
    manifest['manifest_finalized_at_epoch'] = time.time()
    manifest['exit_codes'] = full_codes
    extension_run['finalized_at_epoch'] = manifest['manifest_finalized_at_epoch']
    extension_run['exit_codes'] = full_codes
    manifest['active_elapsed_seconds_by_problem'] = {
        problem: json.loads(
            (args.results_root / problem / 'final_state.json').read_text(encoding='utf-8')
        )['elapsed_seconds']
        for problem in PROBLEMS
    }
    atomic_json(manifest_path, manifest)
    del environment['DEEPSEEK_API_KEY']
    key = ''
    failures = {problem: code for problem, code in full_codes.items() if code != 0}
    if failures:
        raise SystemExit(f'One or more benchmarks failed: {failures}')

    subprocess.run(
        [sys.executable, 'summarize_results.py', '--results-root', str(args.results_root)],
        check=True,
        cwd=Path(__file__).resolve().parent,
    )


if __name__ == '__main__':
    main()
