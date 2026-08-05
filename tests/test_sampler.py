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
            'choices': [{'message': {'content': 'def equation(x, params):\n    return x'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2},
        })

    monkeypatch.setattr(sampler.requests, 'post', post)
    samples = sampler.LocalLLM(4).draw_samples('prompt', api_config())
    assert len(samples) == 4
    assert len(calls) == 4
    assert all(sample.code.strip() == 'return x' for sample in samples)
    assert all(sample.usage['prompt_tokens'] == 10 for sample in samples)
    assert all(call[1]['thinking'] == {'type': 'disabled'} for call in calls)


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
