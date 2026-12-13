"""Meaningful safety/protocol checks using scripted responses, never a real model."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import BaseModel

from lr4.agent import WorkspaceAgent, parse_plan
from lr4.io import ContextLimit


class EchoArgs(BaseModel):
    value: str


class Runtime:
    functions = {'echo': SimpleNamespace(name='echo', description='Store and return text', parameters=EchoArgs)}

    def run_function(self, env, name, args):
        if name != 'echo':
            return None, 'UnknownFunction: ' + name
        try:
            v = EchoArgs(**args).value
        except Exception as exc:
            return None, str(exc)
        env.append(v)
        return v, None


class ScriptedClient:
    def __init__(self, messages):
        self.messages = iter(messages)

    def complete(self, chat, cfg, tools=None, choice=None, schema=None):
        msg = next(self.messages)
        if isinstance(msg, Exception):
            raise msg
        return {'assistant': msg, 'input_tokens': len(str(chat)), 'output_tokens': 3,
                'counted_input_tokens': len(str(chat)), 'time_s': 0.0,
                'finish_reason': 'stop', 'response': {'message': msg}}


def call(name='echo', args=None, ident='c1'):
    return {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': ident, 'type': 'function', 'function': {'name': name,
          'arguments': json.dumps({'value': 'ok'} if args is None else args)}}]}


def answer(s='Done'):
    return {'role': 'assistant', 'content': s}


def cfg():
    return yaml.safe_load(Path('configs/experiment.yaml').read_text(encoding='utf-8'))


def execute(responses, mode='react', config=None):
    a = WorkspaceAgent(ScriptedClient(responses), config or cfg(), mode)
    env = []
    result = a.query('Please echo ok', Runtime(), env)
    return a, env, result


def test_unknown_tool_is_error_and_episode_can_continue():
    a, env, r = execute([call('absent'), call(ident='c2'), answer()])
    assert env == ['ok'] and a.tool_calls == 2 and a.stop_reason == 'answered'
    assert 'UnknownFunction' in next(x for x in a.trace if x['kind'] == 'tool')['error']
    assert r[3][-1]['role'] == 'assistant' and r[3][-1]['content']


def test_missing_argument_is_reported_then_corrected():
    a, env, _ = execute([call(args={}), call(ident='c2'), answer()])
    ts = [x for x in a.trace if x['kind'] == 'tool']
    assert ts[0]['error'] and ts[1]['error'] is None and env == ['ok']


def test_endless_tools_stop_at_fifteen_and_have_final_text():
    a, env, r = execute([call(ident=str(i)) for i in range(20)])
    assert a.stop_reason == 'max_tools' and len(env) == 15 and a.model_calls == 15
    assert r[3][-1]['role'] == 'assistant' and r[3][-1]['content']


def test_model_limit_is_independent_of_tool_limit():
    c = cfg(); c['max_model_calls'] = 2
    a, env, r = execute([call(ident='1'), call(ident='2')], config=c)
    assert a.stop_reason == 'max_calls' and len(env) == 2 and a.model_calls == 2


def test_fixed_plan_denies_different_tool_without_changing_env():
    plan = answer(json.dumps({'steps': [{'tool': 'echo', 'purpose': 'Read'}]}))
    a, env, _ = execute([plan, call('other'), answer()], 'plan')
    assert env == [] and 'PermissionDenied' in next(x for x in a.trace if x['kind'] == 'tool')['error']
    assert a.model_calls == 3


def test_plan_executes_once_per_step_and_uses_results_in_answer_request():
    plan = answer(json.dumps({'steps': [{'tool': 'echo', 'purpose': 'Echo'}]}))
    a, env, _ = execute([plan, call(), answer('ok')], 'plan')
    assert env == ['ok'] and a.plan[0]['tool'] == 'echo'
    last = [x for x in a.trace if x['kind'] == 'model'][-1]
    assert any(m['role'] == 'tool' and m['content'] == 'ok' for m in last['messages'])


@pytest.mark.parametrize('raw', ['no json', '{"steps":[]}', '{"steps":[{"tool":"other","purpose":"x"}]}',
    json.dumps({'steps': [{'tool': 'echo', 'purpose': 'x'}] * 9})])
def test_invalid_plan_does_not_execute(raw):
    a, env, r = execute([answer(raw)], 'plan')
    assert a.stop_reason == 'plan_invalid' and not env and a.tool_calls == 0
    assert r[3][-1]['content']


def test_context_limit_is_not_a_completion_or_a_silent_truncation():
    a, env, _ = execute([ContextLimit('context exceeded')])
    assert a.stop_reason == 'context_limit' and a.model_calls == 0 and not env
    assert a.trace[0]['messages'][1]['content'] == 'Please echo ok'


def test_no_hidden_episode_retry():
    a, _, _ = execute([answer()])
    with pytest.raises(RuntimeError, match='Hidden episode retry'):
        a.query('Please echo ok', Runtime(), [])
