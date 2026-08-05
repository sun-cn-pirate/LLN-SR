# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

""" Class for sampling new program skeletons. """
from __future__ import annotations
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import dataclasses

from typing import Collection, Sequence, Type
import numpy as np
import time

from llmsr import evaluator
from llmsr import buffer
from llmsr import config as config_lib
import requests
import json
import os



@dataclasses.dataclass(frozen=True)
class LLMSample:
    """One model response and the accounting metadata returned with it."""

    code: str
    raw_response: str
    usage: dict
    request_time: float


class APIRequestError(RuntimeError):
    """A bounded API failure with an optional HTTP status code."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class LLM(ABC):
    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt

    def _draw_sample(self, prompt: str) -> str:
        """ Return a predicted continuation of `prompt`."""
        raise NotImplementedError('Must provide a language model.')

    @abstractmethod
    def draw_samples(
            self, prompt: str, config: config_lib.Config) -> Collection[LLMSample]:
        """ Return multiple predicted continuations of `prompt`. """
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]



class Sampler:
    """ Node that samples program skeleton continuations and sends them for analysis. """
    def __init__(
            self,
            database: buffer.ExperienceBuffer,
            evaluators: Sequence[evaluator.Evaluator],
            samples_per_prompt: int,
            config: config_lib.Config,
            max_sample_nums: int | None = None,
            llm_class: Type[LLM] = LLM,
    ):
        self._samples_per_prompt = samples_per_prompt
        self._database = database
        self._evaluators = evaluators
        self._llm = llm_class(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        self.config = config
        self._sample_count = 0

    
    def draw_round(self) -> tuple[buffer.Prompt, list[LLMSample]]:
        """Generate exactly one prompt batch without evaluating it."""
        prompt = self._database.get_prompt()
        samples = list(self._llm.draw_samples(prompt.code, self.config))
        return prompt, samples

    def evaluate_samples(
            self,
            prompt: buffer.Prompt,
            samples: Sequence[LLMSample],
            round_number: int,
            **kwargs,
    ) -> None:
        """Evaluate a previously generated batch (including a resumed batch)."""
        for sample in samples:
            if self._max_sample_nums is not None and self._sample_count >= self._max_sample_nums:
                break
            self._sample_count += 1
            chosen_evaluator: evaluator.Evaluator = np.random.choice(self._evaluators)
            chosen_evaluator.analyse(
                sample.code,
                prompt.island_id,
                prompt.version_generated,
                **kwargs,
                global_sample_nums=self._sample_count,
                sample_time=sample.request_time,
                round_number=round_number,
                island_id_generated=prompt.island_id,
                raw_response=sample.raw_response,
                usage=sample.usage,
            )

    def sample_round(self, round_number: int, **kwargs) -> list[LLMSample]:
        """Generate and evaluate exactly one prompt batch."""
        prompt, samples = self.draw_round()
        self.evaluate_samples(prompt, samples, round_number, **kwargs)
        return samples

    def _get_global_sample_nums(self) -> int:
        return self._sample_count

    def set_global_sample_nums(self, num):
        self._sample_count = num

    def _global_sample_nums_plus_one(self):
        self._sample_count += 1






def _extract_body(sample: str, config: config_lib.Config) -> str:
    """
    Extract the function body from a response sample, removing any preceding descriptions
    and the function signature. Preserves indentation.
    ------------------------------------------------------------------------------------------------------------------
    Input example:
    ```
    This is a description...
    def function_name(...):
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    Output example:
    ```
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    If no function definition is found, returns the original sample.
    """
    lines = sample.splitlines()
    func_body_lineno = 0
    find_def_declaration = False
    
    for lineno, line in enumerate(lines):
        # find the first 'def' program statement in the response
        if line[:3] == 'def':
            func_body_lineno = lineno
            find_def_declaration = True
            break
    
    if find_def_declaration:
        # for gpt APIs
        if config.use_api:
            code = ''
            for line in lines[func_body_lineno + 1:]:
                code += line + '\n'
        
        # for mixtral
        else:
            code = ''
            indent = '    '
            for line in lines[func_body_lineno + 1:]:
                if line[:4] != indent:
                    line = indent + line
                code += line + '\n'
        
        return code
    
    return sample



class LocalLLM(LLM):
    def __init__(self, samples_per_prompt: int, batch_inference: bool = True, trim=True) -> None:
        """
        Args:
            batch_inference: Use batch inference when sample equation program skeletons. The batch size equals to the samples_per_prompt.
        """
        super().__init__(samples_per_prompt)

        url = "http://127.0.0.1:5000/completions"
        instruction_prompt = ("You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. \
                             Complete the 'equation' function below, considering the physical meaning and relationships of inputs.\n\n")
        self._batch_inference = batch_inference
        self._url = url
        self._instruction_prompt = instruction_prompt
        self._trim = trim


    def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[LLMSample]:
        """Returns multiple equation program skeleton hypotheses for the given `prompt`."""
        if config.use_api:
            return self._draw_samples_api(prompt, config)
        else:
            return self._draw_samples_local(prompt, config)


    def _draw_samples_local(self, prompt: str, config: config_lib.Config) -> Collection[LLMSample]:
        # instruction
        prompt = '\n'.join([self._instruction_prompt, prompt])
        while True:
            try:
                all_samples = []
                # response from llm server
                if self._batch_inference:
                    response = self._do_request(prompt)
                    for res in response:
                        all_samples.append(res)
                else:
                    for _ in range(self._samples_per_prompt):
                        response = self._do_request(prompt)
                        all_samples.append(response)

                # trim equation program skeleton body from samples
                return [
                    LLMSample(
                        code=_extract_body(sample, config) if self._trim else sample,
                        raw_response=sample,
                        usage={},
                        request_time=0.0,
                    )
                    for sample in all_samples
                ]
            except Exception:
                continue


    def _draw_samples_api(self, prompt: str, config: config_lib.Config) -> Collection[LLMSample]:
        prompt = '\n'.join([self._instruction_prompt, prompt])

        api_key = os.environ.get(config.api_key_env)
        if not api_key:
            raise APIRequestError(
                f"API key environment variable {config.api_key_env!r} is not set."
            )

        def request_one(_: int) -> LLMSample:
            payload = {
                "max_tokens": config.api_max_tokens,
                "model": config.api_model,
                "temperature": config.api_temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if config.api_disable_thinking:
                payload["thinking"] = {"type": "disabled"}
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            endpoint = f"{config.api_base_url.rstrip('/')}/chat/completions"
            last_error: Exception | None = None
            last_status: int | None = None
            for attempt in range(config.api_max_retries):
                started = time.monotonic()
                try:
                    response = requests.post(
                        endpoint,
                        json=payload,
                        headers=headers,
                        timeout=config.api_timeout_seconds,
                    )
                    last_status = response.status_code
                    if response.status_code in (401, 402):
                        raise APIRequestError(
                            f"DeepSeek API rejected the request ({response.status_code}).",
                            response.status_code,
                        )
                    response.raise_for_status()
                    data = response.json()
                    raw_response = data["choices"][0]["message"]["content"]
                    return LLMSample(
                        code=_extract_body(raw_response, config) if self._trim else raw_response,
                        raw_response=raw_response,
                        usage=data.get("usage", {}),
                        request_time=time.monotonic() - started,
                    )
                except APIRequestError:
                    raise
                except (requests.RequestException, KeyError, ValueError) as exc:
                    last_error = exc
                    if attempt + 1 < config.api_max_retries:
                        time.sleep(min(2 ** attempt, 10))
            raise APIRequestError(
                f"API request failed after {config.api_max_retries} attempts",
                last_status,
            ) from last_error

        workers = max(1, min(config.api_parallel_requests, self._samples_per_prompt))
        if workers == 1:
            return [request_one(i) for i in range(self._samples_per_prompt)]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(request_one, range(self._samples_per_prompt)))
    
    
    def _do_request(self, content: str) -> str:
        content = content.strip('\n').strip()
        # repeat the prompt for batch inference
        repeat_prompt: int = self._samples_per_prompt if self._batch_inference else 1
        
        data = {
            'prompt': content,
            'repeat_prompt': repeat_prompt,
            'params': {
                'do_sample': True,
                'temperature': None,
                'top_k': None,
                'top_p': None,
                'add_special_tokens': False,
                'skip_special_tokens': True,
            }
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(self._url, data=json.dumps(data), headers=headers)
        
        if response.status_code == 200: #Server status code 200 indicates successful HTTP request! 
            response = response.json()["content"]
            
            return response if self._batch_inference else response[0]
