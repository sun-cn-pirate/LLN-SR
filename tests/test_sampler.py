from __future__ import annotations

import threading

import pytest

from llmsr import config
from llmsr import sampler


class FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f'status={self.status_code}')

    def json(self):
        return self._payload


def api_config(**overrides):
    values = dict(
        use_api=True,
        api_model='deepseek-v4-flash',
        api_base_url='https://example.test',
        api_key_env='TEST_DEEPSEEK_KEY',
        api_max_retries=3,
        api_parallel_requests=4,
        api_disable_thinking=True,
    )
    values.update(overrides)
    return config.Config(**values)


def test_deepseek_parallel_samples_include_usage(monkeypatch):
    monkeypatch.setenv('TEST_DEEPSEEK_KEY', 'test-only-secret')
    calls = []
    lock = threading.Lock()

    def post(url, json, headers, timeout):
        with lock:
            calls.append((url, json, headers, timeout))
        return FakeResponse(200, {
            'choices': [{
                'message': {'content': 'def equation(x, params):\n    return x'},
                'finish_reason': 'stop',
            }],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2},
            'system_fingerprint': 'test-fingerprint',
        })

    monkeypatch.setattr(sampler.requests, 'post', post)
    samples = sampler.LocalLLM(4).draw_samples('prompt', api_config())
    assert len(samples) == 4
    assert len(calls) == 4
    assert all(sample.code.strip() == 'return x' for sample in samples)
    assert all(sample.usage['prompt_tokens'] == 10 for sample in samples)
    assert all(call[1]['thinking'] == {'type': 'disabled'} for call in calls)


def test_compact_prompt_retries_truncated_body_and_aggregates_usage(monkeypatch):
    monkeypatch.setenv('TEST_DEEPSEEK_KEY', 'test-only-secret')
    calls = []

    def post(url, json, headers, timeout):
        del url, headers, timeout
        calls.append(json)
        if len(calls) == 1:
            return FakeResponse(200, {
                'choices': [{
                    'message': {'content': '```python\ndef equation(x, params):\n    value = params[0] * x'},
                    'finish_reason': 'length',
                }],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 8},
            })
        return FakeResponse(200, {
            'choices': [{
                'message': {'content': '    return params[0] * x'},
                'finish_reason': 'stop',
            }],
            'usage': {'prompt_tokens': 12, 'completion_tokens': 4},
            'system_fingerprint': 'fp-v2',
        })

    monkeypatch.setattr(sampler.requests, 'post', post)
    sample = sampler.LocalLLM(1).draw_samples(
        'def equation(x, params):\n',
        api_config(
            api_parallel_requests=1,
            api_prompt_profile='deepseek-compact-v2',
            api_format_retries=1,
            api_max_tokens=1024,
        ),
    )[0]
    assert sample.code == '    return params[0] * x\n'
    assert sample.format_status == 'complete'
    assert sample.finish_reason == 'stop'
    assert sample.system_fingerprint == 'fp-v2'
    assert len(sample.attempts) == 2
    assert sample.usage['prompt_tokens'] == 22
    assert sample.usage['completion_tokens'] == 12
    assert calls[0]['messages'][0]['role'] == 'system'
    assert calls[1]['messages'][-1]['role'] == 'user'


def test_compact_body_normalization_and_validation():
    body = sampler._normalize_body(
        'Explanation first\n```python\ndef equation(x, params):\n'
        '    value = params[0] * x\n    return value\n```')
    assert body == '    value = params[0] * x\n    return value\n'
    assert sampler._validate_body(body) is None
    assert sampler._validate_body('    value = 1\n') == 'missing_return'
    direct_body = sampler._normalize_body(
        '    value = params[0] * x\n    return value')
    assert direct_body == '    value = params[0] * x\n    return value\n'
    assert sampler._validate_body(direct_body) is None


def test_auth_error_is_not_retried(monkeypatch):
    monkeypatch.setenv('TEST_DEEPSEEK_KEY', 'test-only-secret')
    calls = 0

    def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse(401, {})

    monkeypatch.setattr(sampler.requests, 'post', post)
    with pytest.raises(sampler.APIRequestError) as caught:
        sampler.LocalLLM(1).draw_samples('prompt', api_config(api_parallel_requests=1))
    assert caught.value.status_code == 401
    assert calls == 1


def test_server_error_has_bounded_retries(monkeypatch):
    monkeypatch.setenv('TEST_DEEPSEEK_KEY', 'test-only-secret')
    monkeypatch.setattr(sampler.time, 'sleep', lambda _: None)
    calls = 0

    def post(*args, **kwargs):
        nonlocal calls
        calls += 1
        return FakeResponse(500, {})

    monkeypatch.setattr(sampler.requests, 'post', post)
    with pytest.raises(sampler.APIRequestError):
        sampler.LocalLLM(1).draw_samples('prompt', api_config(api_parallel_requests=1))
    assert calls == 3
