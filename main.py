"""Command-line entry point for LLM-SR searches."""

from __future__ import annotations

from argparse import ArgumentParser, BooleanOptionalAction
import dataclasses
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from llmsr import config as config_lib
from llmsr import evaluator
from llmsr import pipeline
from llmsr import sampler


def build_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument('--use-api', action='store_true')
    parser.add_argument('--api-model', default='deepseek-v4-flash')
    parser.add_argument('--api-base-url', default='https://api.deepseek.com')
    parser.add_argument('--api-key-env', default='DEEPSEEK_API_KEY')
    parser.add_argument('--api-temperature', type=float, default=0.8)
    parser.add_argument('--api-max-tokens', type=int, default=512)
    parser.add_argument('--api-timeout-seconds', type=int, default=120)
    parser.add_argument('--api-max-retries', type=int, default=5)
    parser.add_argument('--api-parallel-requests', type=int, default=4)
    parser.add_argument('--api-disable-thinking', action=BooleanOptionalAction, default=True)
    parser.add_argument('--prompt-profile', default='legacy')
    parser.add_argument('--format-retries', type=int, default=0)
    parser.add_argument('--num-evaluators', type=int, default=1)
    parser.add_argument('--samples-per-prompt', type=int, default=4)
    parser.add_argument('--base-rounds', type=int, default=250)
    parser.add_argument('--max-rounds', type=int, default=1000)
    parser.add_argument('--checkpoint-interval', type=int, default=25)
    parser.add_argument('--improvement-threshold', type=float, default=0.01)
    parser.add_argument('--min-valid-ratio', type=float, default=0.20)
    parser.add_argument('--evaluate-timeout-seconds', type=int, default=30)
    parser.add_argument('--base-timeout-hours', type=float, default=8.0)
    parser.add_argument('--max-timeout-hours', type=float, default=14.0)
    parser.add_argument('--resume', action=BooleanOptionalAction, default=True)
    parser.add_argument('--stop-after-round', type=int)
    parser.add_argument('--force-max-rounds', action='store_true')
    parser.add_argument('--spec-path', required=True)
    parser.add_argument('--log-path', required=True)
    parser.add_argument('--problem-name', required=True)
    parser.add_argument('--seed', type=int, default=1)
    return parser


def _atomic_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def run(args) -> dict:
    if args.use_api and not os.environ.get(args.api_key_env):
        raise sampler.APIRequestError(
            f"API key environment variable {args.api_key_env!r} is not set."
        )
    np.random.seed(args.seed)
    spec_path = Path(args.spec_path)
    log_path = Path(args.log_path)
    specification = spec_path.read_text(encoding='utf-8')

    data = pd.read_csv(Path('data') / args.problem_name / 'train.csv').to_numpy()
    inputs = data[:, :-1]
    outputs = data[:, -1].reshape(-1)
    if 'torch' in spec_path.name:
        import torch
        inputs = torch.tensor(inputs)
        outputs = torch.tensor(outputs)
    dataset = {'data': {'inputs': inputs, 'outputs': outputs}}

    config = config_lib.Config(
        experience_buffer=config_lib.ExperienceBufferConfig(
            strip_non_executable_prompt_text=(
                args.prompt_profile == 'deepseek-compact-v2'),
        ),
        num_evaluators=args.num_evaluators,
        samples_per_prompt=args.samples_per_prompt,
        evaluate_timeout_seconds=args.evaluate_timeout_seconds,
        use_api=args.use_api,
        api_model=args.api_model,
        api_base_url=args.api_base_url,
        api_key_env=args.api_key_env,
        api_temperature=args.api_temperature,
        api_max_tokens=args.api_max_tokens,
        api_timeout_seconds=args.api_timeout_seconds,
        api_max_retries=args.api_max_retries,
        api_parallel_requests=args.api_parallel_requests,
        api_disable_thinking=args.api_disable_thinking,
        api_prompt_profile=args.prompt_profile,
        api_format_retries=args.format_retries,
    )
    public_config = vars(args).copy()
    _atomic_json(log_path / 'run_config.json', public_config)

    result = pipeline.main(
        specification=specification,
        inputs=dataset,
        config=config,
        max_sample_nums=args.max_rounds * args.samples_per_prompt,
        class_config=config_lib.ClassConfig(
            llm_class=sampler.LocalLLM,
            sandbox_class=evaluator.LocalSandbox,
        ),
        problem_name=args.problem_name,
        log_dir=str(log_path),
        base_rounds=args.base_rounds,
        max_rounds=args.max_rounds,
        checkpoint_interval=args.checkpoint_interval,
        improvement_threshold=args.improvement_threshold,
        min_valid_ratio=args.min_valid_ratio,
        base_timeout_seconds=args.base_timeout_hours * 60 * 60,
        max_timeout_seconds=args.max_timeout_hours * 60 * 60,
        resume=args.resume,
        stop_after_round=args.stop_after_round,
        force_max_rounds=args.force_max_rounds,
    )
    _atomic_json(log_path / 'final_state.json', result)
    return result


if __name__ == '__main__':
    parsed = build_parser().parse_args()
    try:
        run(parsed)
    except sampler.APIRequestError as exc:
        print(f'API error: {exc}', file=sys.stderr)
        if exc.status_code == 401:
            raise SystemExit(41)
        if exc.status_code == 402:
            raise SystemExit(42)
        raise SystemExit(40)
