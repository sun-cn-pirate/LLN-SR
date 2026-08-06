from __future__ import annotations

import numpy as np

from llmsr import checkpoint
from llmsr import config
from llmsr import evaluator
from llmsr import pipeline
from llmsr import sampler


SPECIFICATION = '''
import numpy as np

@evaluate.run
def evaluate(data: dict) -> float:
    inputs, outputs = data['inputs'], data['outputs']
    prediction = equation(inputs[:, 0], np.ones(10))
    return -float(np.mean((prediction - outputs) ** 2))

@equation.evolve
def equation(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    return x * 0.0
'''


class FakeLLM(sampler.LLM):
    draw_calls = 0

    def draw_samples(self, prompt, runtime_config):
        del prompt, runtime_config
        type(self).draw_calls += 1
        return [
            sampler.LLMSample(
                code='    return x\n',
                raw_response='    return x\n',
                usage={'prompt_tokens': 5, 'completion_tokens': 2},
                request_time=0.01,
            )
            for _ in range(self._samples_per_prompt)
        ]


def test_checkpoint_resume_and_adaptive_extension(tmp_path):
    FakeLLM.draw_calls = 0
    runtime_config = config.Config(
        samples_per_prompt=4, evaluate_timeout_seconds=5, num_evaluators=4)
    classes = config.ClassConfig(llm_class=FakeLLM, sandbox_class=evaluator.LocalSandbox)
    dataset = {'data': {'inputs': __import__('numpy').arange(6.0).reshape(-1, 1),
                        'outputs': __import__('numpy').arange(6.0)}}
    common = dict(
        specification=SPECIFICATION,
        inputs=dataset,
        config=runtime_config,
        max_sample_nums=20,
        class_config=classes,
        problem_name='synthetic',
        log_dir=str(tmp_path),
        base_rounds=3,
        max_rounds=5,
        checkpoint_interval=1,
        improvement_threshold=0.0,
        min_valid_ratio=0.2,
        base_timeout_seconds=60,
        max_timeout_seconds=60,
        resume=True,
    )

    staged = pipeline.main(**common, stop_after_round=1)
    assert staged['completed_rounds'] == 1
    assert staged['sample_count'] == 4
    assert staged['stop_reason'] == 'stage_complete'

    loaded = checkpoint.load_checkpoint(tmp_path / 'checkpoints')
    _, database, _ = loaded
    pending_prompt = database.get_prompt()
    pending_samples = FakeLLM(4).draw_samples('', runtime_config)
    checkpoint.save_pending_batch(
        tmp_path / 'checkpoints', 2, pending_prompt, pending_samples)

    completed = pipeline.main(**common)
    assert completed['completed_rounds'] == 5
    assert completed['sample_count'] == 20
    assert completed['valid_count'] == 20
    assert completed['extended'] is True
    assert completed['finished'] is True
    # Round 2 reused a persisted model response instead of drawing again.
    assert FakeLLM.draw_calls == 5
    records = __import__('llmsr.profile', fromlist=['load_records']).load_records(tmp_path)
    assert len(records) == 21
    assert [record['sample_order'] for record in records] == list(range(21))
    assert len(list((tmp_path / 'samples').glob('shard_*.json.gz'))) == 1
    assert (tmp_path / 'checkpoints' / 'round_0005.pkl').exists()


def test_force_max_rounds_resumes_a_finished_base_run(tmp_path):
    FakeLLM.draw_calls = 0
    runtime_config = config.Config(samples_per_prompt=4, evaluate_timeout_seconds=5)
    classes = config.ClassConfig(llm_class=FakeLLM, sandbox_class=evaluator.LocalSandbox)
    dataset = {'data': {'inputs': np.arange(4.0).reshape(-1, 1),
                        'outputs': np.arange(4.0)}}
    common = dict(
        specification=SPECIFICATION, inputs=dataset, config=runtime_config,
        max_sample_nums=12, class_config=classes, problem_name='forced',
        log_dir=str(tmp_path), base_rounds=2, max_rounds=3,
        checkpoint_interval=1, improvement_threshold=1.0, min_valid_ratio=0.2,
        base_timeout_seconds=60, max_timeout_seconds=60, resume=True,
    )
    base = pipeline.main(**common)
    assert base['completed_rounds'] == 2
    assert base['finished'] is True
    forced = pipeline.main(**common, force_max_rounds=True)
    assert forced['completed_rounds'] == 3
    assert forced['sample_count'] == 12
    assert forced['extension_reason'] == 'extended: forced_max_rounds_by_user'

    expanded = dict(common)
    expanded['max_rounds'] = 4
    expanded['max_sample_nums'] = 16
    expanded_run = pipeline.main(**expanded, force_max_rounds=True)
    assert expanded_run['completed_rounds'] == 4
    assert expanded_run['sample_count'] == 16
