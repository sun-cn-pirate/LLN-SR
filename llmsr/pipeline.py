"""Checkpointed LLM-SR search pipeline."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any, Sequence, Tuple

import numpy as np

from llmsr import buffer
from llmsr import checkpoint
from llmsr import code_manipulation
from llmsr import config as config_lib
from llmsr import evaluator
from llmsr import profile
from llmsr import sampler


def _extract_function_names(specification: str) -> Tuple[str, str]:
    run_functions = list(code_manipulation.yield_decorated(specification, 'evaluate', 'run'))
    if len(run_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@evaluate.run`.')
    evolve_functions = list(code_manipulation.yield_decorated(specification, 'equation', 'evolve'))
    if len(evolve_functions) != 1:
        raise ValueError('Expected 1 function decorated with `@equation.evolve`.')
    return evolve_functions[0], run_functions[0]


def _fingerprint(config: config_lib.Config, base_rounds: int, max_rounds: int) -> dict:
    return {
        'model': config.api_model,
        'base_url': config.api_base_url,
        'samples_per_prompt': config.samples_per_prompt,
        'base_rounds': base_rounds,
        'max_rounds': max_rounds,
        'temperature': config.api_temperature,
        'max_tokens': config.api_max_tokens,
        'prompt_profile': config.api_prompt_profile,
        'format_retries': config.api_format_retries,
        'num_evaluators': config.num_evaluators,
    }


def _check_resume_compatibility(
        state: checkpoint.SearchState,
        problem_name: str,
        fingerprint: dict,
) -> None:
    if state.problem_name != problem_name:
        raise ValueError(
            f'Checkpoint is for {state.problem_name!r}, not {problem_name!r}.'
        )
    previous = dict(state.config_fingerprint)
    requested = dict(fingerprint)
    previous_max = int(previous.pop('max_rounds'))
    requested_max = int(requested.pop('max_rounds'))
    if previous != requested:
        raise ValueError('Checkpoint configuration does not match this run.')
    if requested_max < previous_max:
        raise ValueError('Checkpoint maximum rounds may only be increased.')
    state.config_fingerprint = fingerprint


def main(
        specification: str,
        inputs: Sequence[Any],
        config: config_lib.Config,
        max_sample_nums: int | None,
        class_config: config_lib.ClassConfig,
        **kwargs,
) -> dict[str, Any]:
    """Run an exact-round, resumable, adaptively extended LLM-SR search."""
    del max_sample_nums  # Rounds are the authoritative budget in this implementation.
    problem_name = kwargs.get('problem_name', 'unknown')
    log_dir = Path(kwargs['log_dir'])
    checkpoint_dir = log_dir / 'checkpoints'
    base_rounds = int(kwargs.get('base_rounds', 250))
    max_rounds = int(kwargs.get('max_rounds', 500))
    checkpoint_interval = int(kwargs.get('checkpoint_interval', 25))
    improvement_threshold = float(kwargs.get('improvement_threshold', 0.01))
    min_valid_ratio = float(kwargs.get('min_valid_ratio', 0.20))
    base_timeout = float(kwargs.get('base_timeout_seconds', 8 * 60 * 60))
    max_timeout = float(kwargs.get('max_timeout_seconds', 14 * 60 * 60))
    resume = bool(kwargs.get('resume', True))
    stop_after_round = kwargs.get('stop_after_round')
    force_max_rounds = bool(kwargs.get('force_max_rounds', False))

    function_to_evolve, function_to_run = _extract_function_names(specification)
    template = code_manipulation.text_to_program(specification)
    fingerprint = _fingerprint(config, base_rounds, max_rounds)
    loaded = checkpoint.load_checkpoint(checkpoint_dir) if resume else None

    if loaded is None:
        database = buffer.ExperienceBuffer(
            config.experience_buffer, template, function_to_evolve)
        state = checkpoint.SearchState(problem_name, fingerprint)
    else:
        state, database, numpy_state = loaded
        _check_resume_compatibility(state, problem_name, fingerprint)
        np.random.set_state(numpy_state)
        if state.finished and force_max_rounds and state.completed_rounds < max_rounds:
            state.finished = False
            state.extended = True
            state.stop_reason = None
            state.extension_reason = 'extended: forced_max_rounds_by_user'
        elif state.finished:
            return dataclasses.asdict(state)

    profiler = profile.Profiler(str(log_dir))
    evaluators = [
        evaluator.Evaluator(
            database,
            template,
            function_to_evolve,
            function_to_run,
            inputs,
            timeout_seconds=config.evaluate_timeout_seconds,
            sandbox_class=class_config.sandbox_class,
        )
        for _ in range(config.num_evaluators)
    ]
    search_sampler = sampler.Sampler(
        database,
        evaluators,
        config.samples_per_prompt,
        config=config,
        max_sample_nums=max_rounds * config.samples_per_prompt,
        llm_class=class_config.llm_class,
    )
    search_sampler.set_global_sample_nums(state.sample_count)

    if loaded is None:
        initial = template.get_function(function_to_evolve).body
        evaluators[0].analyse(
            initial,
            island_id=None,
            version_generated=None,
            profiler=profiler,
            global_sample_nums=0,
            sample_time=0.0,
            round_number=0,
            island_id_generated=None,
            raw_response=None,
            usage={},
        )

    run_started = time.monotonic()
    elapsed_before_run = state.elapsed_seconds
    target_rounds = max_rounds if state.extended else base_rounds
    active_target = min(target_rounds, int(stop_after_round)) if stop_after_round else target_rounds
    state.stop_reason = None
    while state.completed_rounds < active_target:
        timeout_limit = max_timeout if state.extended else base_timeout
        current_elapsed = elapsed_before_run + (time.monotonic() - run_started)
        if current_elapsed >= timeout_limit:
            state.stop_reason = 'wall_clock_timeout'
            break

        round_number = state.completed_rounds + 1
        previous_sample_count = state.sample_count
        pending = checkpoint.load_pending_batch(checkpoint_dir)
        if pending and pending['round_number'] <= state.completed_rounds:
            checkpoint.clear_pending_batch(checkpoint_dir)
            pending = None
        if pending is None:
            prompt, samples = search_sampler.draw_round()
            checkpoint.save_pending_batch(
                checkpoint_dir, round_number, prompt, samples)
        else:
            if pending['round_number'] != round_number:
                raise ValueError(
                    f"Pending batch is round {pending['round_number']}, expected {round_number}."
                )
            prompt, samples = pending['prompt'], pending['samples']
        search_sampler.evaluate_samples(
            prompt, samples, round_number, profiler=profiler)
        state.completed_rounds = round_number
        state.sample_count = search_sampler._get_global_sample_nums()

        round_records = profile.read_sample_records(
            log_dir, previous_sample_count + 1, state.sample_count)
        state.valid_count += sum(record['valid'] for record in round_records)
        valid_scores = [record['score'] for record in round_records if record['valid']]
        if valid_scores:
            state.best_score = max(state.best_score, max(valid_scores))
        state.best_mse_by_round[round_number] = (
            -state.best_score if np.isfinite(state.best_score) else float('inf')
        )
        state.elapsed_seconds = current_elapsed

        milestone = round_number % checkpoint_interval == 0
        checkpoint.save_checkpoint(
            checkpoint_dir, state, database, np.random.get_state(), milestone=milestone)
        checkpoint.clear_pending_batch(checkpoint_dir)

        if round_number == base_rounds:
            earlier_round = max(1, base_rounds - 50)
            old_mse = state.best_mse_by_round[earlier_round]
            new_mse = state.best_mse_by_round[base_rounds]
            relative_improvement = (old_mse - new_mse) / max(abs(old_mse), 1e-12)
            valid_ratio = state.valid_count / max(state.sample_count, 1)
            if force_max_rounds:
                state.extended = True
                state.extension_reason = 'extended: forced_max_rounds_by_user'
                target_rounds = max_rounds
                active_target = (
                    min(target_rounds, int(stop_after_round))
                    if stop_after_round else target_rounds
                )
            elif valid_ratio < min_valid_ratio:
                state.extension_reason = (
                    f'not_extended: valid_ratio={valid_ratio:.6f} < {min_valid_ratio:.6f}'
                )
            elif relative_improvement >= improvement_threshold:
                state.extended = True
                state.extension_reason = (
                    f'extended: relative_improvement={relative_improvement:.6f} '
                    f'>= {improvement_threshold:.6f}'
                )
                target_rounds = max_rounds
                active_target = (
                    min(target_rounds, int(stop_after_round))
                    if stop_after_round else target_rounds
                )
            else:
                state.extension_reason = (
                    f'not_extended: relative_improvement={relative_improvement:.6f} '
                    f'< {improvement_threshold:.6f}'
                )
            checkpoint.save_checkpoint(
                checkpoint_dir, state, database, np.random.get_state(), milestone=True)

    state.elapsed_seconds = elapsed_before_run + (time.monotonic() - run_started)
    if state.completed_rounds >= target_rounds:
        state.finished = True
        state.stop_reason = 'completed'
    elif stop_after_round and state.completed_rounds >= int(stop_after_round):
        state.stop_reason = 'stage_complete'
    checkpoint.save_checkpoint(
        checkpoint_dir, state, database, np.random.get_state(), milestone=True)
    return dataclasses.asdict(state)
