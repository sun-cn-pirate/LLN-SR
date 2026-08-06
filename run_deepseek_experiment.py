"""Run prompt-adapted DeepSeek LLM-SR benchmarks with gated smoke tests."""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction
from collections import deque
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from llmsr import results


DEFAULT_PROBLEMS = ('oscillator1', 'oscillator2', 'bactgrow', 'stressstrain')
GLOBAL_FAILURE_CODES = {41, 42}
THREAD_LIMIT_ENV = {
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
}


def atomic_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def parse_csv(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(',') if item.strip())
    if not parsed:
        raise ValueError('At least one comma-separated value is required.')
    return parsed


def result_dir(root: Path, problem: str, seed: int) -> Path:
    return root / problem / f'seed_{seed}'


def command(
        problem: str,
        root: Path,
        stop_after_round: int | None,
        max_rounds: int,
        seed: int = 1,
        prompt_profile: str = 'deepseek-compact-v2',
        api_max_tokens: int = 1024,
        format_retries: int = 1,
) -> list[str]:
    args = [
        sys.executable, 'main.py', '--use-api',
        '--api-model', 'deepseek-v4-flash',
        '--api-base-url', 'https://api.deepseek.com',
        '--api-key-env', 'DEEPSEEK_API_KEY',
        '--api-disable-thinking',
        '--api-temperature', '0.8',
        '--api-max-tokens', str(api_max_tokens),
        '--api-parallel-requests', '4',
        '--api-timeout-seconds', '120',
        '--api-max-retries', '5',
        '--prompt-profile', prompt_profile,
        '--format-retries', str(format_retries),
        '--num-evaluators', '4',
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
        '--log-path', str(result_dir(root, problem, seed)),
        '--seed', str(seed),
    ]
    if stop_after_round is not None:
        args.extend(['--stop-after-round', str(stop_after_round)])
    return args


def run_stage(
        root: Path,
        environment: dict,
        stop_after_round: int | None,
        max_rounds: int,
        problems: tuple[str, ...],
        seeds: tuple[int, ...],
        prompt_profile: str,
        api_max_tokens: int,
        format_retries: int,
        max_parallel_jobs: int,
) -> dict[str, int]:
    pending = deque((problem, seed) for problem in problems for seed in seeds)
    processes: dict[str, subprocess.Popen] = {}
    handles = {}
    exit_codes: dict[str, int] = {}
    try:
        while pending or processes:
            while pending and len(processes) < max_parallel_jobs:
                problem, seed = pending.popleft()
                label = f'{problem}/seed_{seed}'
                directory = result_dir(root, problem, seed)
                directory.mkdir(parents=True, exist_ok=True)
                handle = (directory / 'process.log').open('a', encoding='utf-8')
                handles[label] = handle
                processes[label] = subprocess.Popen(
                    command(
                        problem, root, stop_after_round, max_rounds, seed,
                        prompt_profile, api_max_tokens, format_retries),
                    cwd=Path(__file__).resolve().parent,
                    env=environment,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            for label, process in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                exit_codes[label] = code
                handles[label].close()
                del handles[label]
                del processes[label]
                if code in GLOBAL_FAILURE_CODES:
                    pending.clear()
                    for other_label, remaining in list(processes.items()):
                        remaining.terminate()
                        exit_codes[other_label] = remaining.wait(timeout=30)
                        handles[other_label].close()
                    processes.clear()
                    handles.clear()
                    break
            if processes:
                time.sleep(1)
        return exit_codes
    finally:
        for handle in handles.values():
            handle.close()


def smoke_metrics(directory: Path) -> dict:
    records = [record for record in results.load_records(directory) if record.get('round', 0) > 0]
    if not records:
        raise RuntimeError(f'No smoke records found in {directory}.')
    final_truncated = sum(record.get('finish_reason') == 'length' for record in records)
    initial_truncated = sum(
        bool(record.get('attempts')) and record['attempts'][0].get('finish_reason') == 'length'
        for record in records
    )
    format_complete = sum(record.get('format_status') == 'complete' for record in records)
    valid = sum(bool(record.get('valid')) for record in records)
    repaired = sum(int(record.get('api_request_count', 1)) > 1 for record in records)
    return {
        'candidates': len(records),
        'initial_truncation_rate': initial_truncated / len(records),
        'final_truncation_rate': final_truncated / len(records),
        'format_complete_rate': format_complete / len(records),
        'valid_rate': valid / len(records),
        'repair_rate': repaired / len(records),
    }


def validate_smoke(root: Path, problems: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    metrics = {
        f'{problem}/seed_{seed}': smoke_metrics(result_dir(root, problem, seed))
        for problem in problems for seed in seeds
    }
    macro_valid = sum(item['valid_rate'] for item in metrics.values()) / len(metrics)
    failures = {}
    for label, item in metrics.items():
        reasons = []
        if item['final_truncation_rate'] > 0.05:
            reasons.append('final_truncation_rate > 5%')
        if item['format_complete_rate'] < 0.95:
            reasons.append('format_complete_rate < 95%')
        if item['valid_rate'] < 0.50:
            reasons.append('valid_rate < 50%')
        if reasons:
            failures[label] = reasons
    if macro_valid < 0.60:
        failures['macro'] = ['valid_rate < 60%']
    return {
        'passed': not failures,
        'metrics': metrics,
        'macro_valid_rate': macro_valid,
        'failures': failures,
    }


def stage_or_raise(**kwargs) -> dict[str, int]:
    codes = run_stage(**kwargs)
    failures = {label: code for label, code in codes.items() if code != 0}
    if failures:
        raise RuntimeError(f'LLM-SR stage failed: {failures}')
    return codes


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument('--key-file', type=Path, default=Path('/root/.config/llm-sr/deepseek_api_key'))
    parser.add_argument('--results-root', type=Path, default=Path('results/deepseek-v4-flash-prompt-v2'))
    parser.add_argument('--problems', default=','.join(DEFAULT_PROBLEMS))
    parser.add_argument('--seeds', default='1')
    parser.add_argument('--max-rounds', type=int, default=2500)
    parser.add_argument('--smoke-rounds', type=int, default=100)
    parser.add_argument('--prompt-profile', default='deepseek-compact-v2')
    parser.add_argument('--api-max-tokens', type=int, default=1024)
    parser.add_argument('--format-retries', type=int, default=1)
    parser.add_argument('--max-parallel-jobs', type=int, default=3)
    parser.add_argument('--resume', action=BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.max_rounds < 250:
        parser.error('--max-rounds must be at least 250')
    problems = parse_csv(args.problems)
    unknown = set(problems) - set(DEFAULT_PROBLEMS)
    if unknown:
        parser.error(f'Unsupported prompt-v2 problems: {sorted(unknown)}')
    seeds = tuple(int(seed) for seed in parse_csv(args.seeds))

    key = load_key(args.key_file)
    environment = os.environ.copy()
    environment.update(THREAD_LIMIT_ENV)
    environment['DEEPSEEK_API_KEY'] = key
    args.results_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results_root / 'run_manifest.json'
    manifest = {
        'model': 'deepseek-v4-flash',
        'prompt_profile': args.prompt_profile,
        'api_max_tokens': args.api_max_tokens,
        'format_retries': args.format_retries,
        'problems': list(problems),
        'seeds': list(seeds),
        'max_rounds': args.max_rounds,
        'samples_per_prompt': 4,
        'started_at_epoch': time.time(),
        'remote_push_performed': False,
    }
    atomic_json(manifest_path, manifest)

    common = dict(
        root=args.results_root,
        environment=environment,
        max_rounds=args.max_rounds,
        problems=problems,
        seeds=seeds,
        prompt_profile=args.prompt_profile,
        api_max_tokens=args.api_max_tokens,
        format_retries=args.format_retries,
        max_parallel_jobs=args.max_parallel_jobs,
    )
    smoke_path = args.results_root / 'smoke_validation.json'
    if smoke_path.exists():
        smoke = json.loads(smoke_path.read_text(encoding='utf-8'))
    else:
        stage_or_raise(**common, stop_after_round=args.smoke_rounds)
        smoke = validate_smoke(args.results_root, problems, seeds)
        atomic_json(smoke_path, smoke)

    if not smoke['passed']:
        only_length_failure = all(
            all(reason == 'final_truncation_rate > 5%' for reason in reasons)
            for label, reasons in smoke['failures'].items() if label != 'macro'
        ) and 'macro' not in smoke['failures']
        if args.api_max_tokens == 1024 and only_length_failure:
            archive = args.results_root.with_name(args.results_root.name + '-failed-1024')
            if archive.exists():
                raise RuntimeError(f'Fallback archive already exists: {archive}')
            args.results_root.rename(archive)
            fallback = [
                *sys.argv[1:], '--api-max-tokens', '1536',
                '--results-root', str(args.results_root),
            ]
            os.execv(sys.executable, [sys.executable, __file__, *fallback])
        raise RuntimeError(f'Smoke thresholds failed: {smoke["failures"]}')

    full_codes = stage_or_raise(**common, stop_after_round=None)
    manifest['finished_at_epoch'] = time.time()
    manifest['exit_codes'] = full_codes
    manifest['smoke_validation'] = smoke
    atomic_json(manifest_path, manifest)
    del environment['DEEPSEEK_API_KEY']
    key = ''

    subprocess.run([
        sys.executable, 'summarize_prompt_v2.py',
        '--results-root', str(args.results_root),
        '--problems', ','.join(problems),
        '--seeds', ','.join(str(seed) for seed in seeds),
    ], check=True, cwd=Path(__file__).resolve().parent)


if __name__ == '__main__':
    main()
