"""Timed OpenAI-compatible requests; no hidden retries or history truncation."""
import copy
import json
import os
import time

import httpx
from openai import OpenAI


class ModelError(RuntimeError):
    pass


class ContextLimit(ModelError):
    pass


class ModelClient:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.base = endpoint['base_url'].rstrip('/').removesuffix('/v1')
        self.http = httpx.Client(timeout=endpoint.get('timeout_s', 600))
        key = os.environ.get(endpoint.get('api_key_env') or '', 'none')
        self.client = OpenAI(base_url=endpoint['base_url'], api_key=key,
                             timeout=endpoint.get('timeout_s', 600), max_retries=0)

    def count(self, messages, tools=None, tool_choice=None):
        payload = {'messages': messages, 'add_generation_prompt': True}
        if tools:
            payload['tools'] = tools
        if tool_choice is not None:
            payload['tool_choice'] = tool_choice
        r = self.http.post(self.base + '/apply-template', json=payload)
        r.raise_for_status()
        t = self.http.post(self.base + '/tokenize', json={
            'content': r.json()['prompt'], 'add_special': False, 'parse_special': True})
        t.raise_for_status()
        return len(t.json()['tokens'])

    def complete(self, messages, cfg, tools=None, tool_choice=None, response_format=None):
        request = {'model': self.endpoint['model'], 'messages': copy.deepcopy(messages),
                   'temperature': cfg['temperature'], 'max_tokens': cfg['max_output_tokens']}
        if tools:
            request.update(tools=copy.deepcopy(tools), parallel_tool_calls=False)
        if tool_choice is not None:
            request['tool_choice'] = tool_choice
        if response_format is not None:
            request['response_format'] = response_format
        counted = self.count(messages, tools, tool_choice)
        reserve = cfg['max_output_tokens'] if cfg.get('reserve_output_tokens', True) else 0
        if counted + reserve > cfg['context_tokens']:
            raise ContextLimit(f'{counted} input + {reserve} reserved > {cfg["context_tokens"]} context')
        t0 = time.perf_counter()
        try:
            result = self.client.chat.completions.create(**request)
        except Exception as exc:
            raise ModelError(f'{type(exc).__name__}: {exc}') from exc
        elapsed = time.perf_counter() - t0
        msg = result.choices[0].message.model_dump(exclude_none=True)
        # Keep only valid assistant message keys when adding it to the next request.
        assistant = {k: v for k, v in msg.items() if k in ('role', 'content', 'tool_calls')}
        assistant.setdefault('role', 'assistant')
        return {'request': request, 'response': result.model_dump(), 'assistant': assistant,
                'counted_input_tokens': counted, 'input_tokens': result.usage.prompt_tokens,
                'output_tokens': result.usage.completion_tokens, 'time_s': elapsed,
                'finish_reason': result.choices[0].finish_reason}

    def passport(self):
        r = self.http.get(self.base + '/props')
        r.raise_for_status()
        return {'props': r.json(), 'model': self.endpoint['model'], 'endpoint': self.endpoint['base_url']}

    def close(self):
        self.client.close()
        self.http.close()
