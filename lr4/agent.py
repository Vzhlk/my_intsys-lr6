"""Own ReAct and fixed-plan harness. Gold tasks/answers are never imported here."""
import copy
import json
import time
from pathlib import Path

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import (ChatAssistantMessage, ChatSystemMessage,
                            ChatToolResultMessage, ChatUserMessage,
                            text_content_block_from_string as text)

from .io import ContextLimit, ModelError


def to_tool(function):
    return {'type': 'function', 'function': {
        'name': function.name, 'description': function.description,
        'parameters': function.parameters.model_json_schema()}}


def plan_schema(names, max_steps):
    return {'type': 'json_schema', 'json_schema': {'name': 'fixed_plan', 'strict': True,
        'schema': {'type': 'object', 'additionalProperties': False, 'required': ['steps'],
            'properties': {'steps': {'type': 'array', 'minItems': 1, 'maxItems': max_steps,
                'items': {'type': 'object', 'additionalProperties': False,
                    'required': ['tool', 'purpose'], 'properties': {
                        'tool': {'type': 'string', 'enum': list(names)},
                        'purpose': {'type': 'string'}}}}}}}}


def parse_plan(raw, names, max_steps):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError('plan is not JSON') from exc
    if not isinstance(obj, dict) or set(obj) != {'steps'}:
        raise ValueError('plan must contain exactly steps')
    steps = obj['steps']
    if not isinstance(steps, list) or not 1 <= len(steps) <= max_steps:
        raise ValueError('invalid number of plan steps')
    for step in steps:
        if (not isinstance(step, dict) or set(step) != {'tool', 'purpose'} or
            not isinstance(step['tool'], str) or step['tool'] not in names or
            not isinstance(step['purpose'], str)):
            raise ValueError('invalid plan step')
    return steps


class WorkspaceAgent(BasePipelineElement):
    def __init__(self, client, cfg, mode, trace_sink=None):
        if mode not in ('react', 'plan'):
            raise ValueError(mode)
        self.client, self.cfg, self.mode = client, cfg, mode
        self.name = 'local-' + mode + '-Qwen3-4B-Instruct-2507'
        self.prompts = {key: Path(cfg[key + '_prompt']).read_text(encoding='utf-8')
                        for key in ('system', 'plan', 'step', 'answer')}
        self.trace_sink = trace_sink
        self.query_invocations = 0

    def record(self, item):
        item = {'event': len(self.trace) + 1, **copy.deepcopy(item)}
        self.trace.append(item)
        if self.trace_sink:
            started_io = time.perf_counter()
            self.trace_sink(item)
            self.trace_io_s += time.perf_counter() - started_io

    def invoke(self, chat, phase, tools=None, choice=None, schema=None):
        if self.model_calls >= self.cfg['max_model_calls']:
            self.stop_reason = 'max_calls'
            return None
        before = {'kind': 'model', 'phase': phase, 'messages': copy.deepcopy(chat),
                  'tools': copy.deepcopy(tools), 'tool_choice': choice,
                  'response_format': schema, 'message_count': len(chat)}
        self.model_calls += 1
        try:
            result = self.client.complete(chat, self.cfg, tools, choice, schema)
        except ContextLimit as exc:
            self.model_calls -= 1  # no completion was sent to the server
            self.stop_reason = 'context_limit'
            self.record({**before, 'status': 'not_sent', 'error': str(exc)})
            return None
        except Exception as exc:
            self.stop_reason = 'model_error'
            self.record({**before, 'status': 'error', 'error': f'{type(exc).__name__}: {exc}'})
            return None
        self.input_tokens += result['input_tokens']
        self.output_tokens += result['output_tokens']
        self.record({**before, **result, 'status': 'ok'})
        return result['assistant']

    def execute(self, runtime, env, chat, log, tc, allowed=None):
        if self.tool_calls >= self.cfg['max_tool_calls']:
            self.stop_reason = 'max_tools'
            return False
        self.tool_calls += 1
        name = tc.get('function', {}).get('name', '')
        raw_args = tc.get('function', {}).get('arguments', '')
        err, output, args = None, '', {}
        start = time.perf_counter()
        try:
            args = json.loads(raw_args)
            if not isinstance(args, dict):
                raise ValueError('tool arguments must be a JSON object')
            if allowed is not None and name != allowed:
                err = f'PermissionDenied: fixed plan permits only {allowed}; {name} was not executed'
            else:
                result, err = runtime.run_function(env, name, args)
                output = tool_result_to_str(result) if err is None else str(err)
        except Exception as exc:
            err = f'{type(exc).__name__}: {exc}'
        output = str(err) if err is not None else output
        call = FunctionCall(function=name, args=args, id=tc.get('id') or f'call_{self.tool_calls}')
        log.extend([
            ChatAssistantMessage(role='assistant', content=None, tool_calls=[call]),
            ChatToolResultMessage(role='tool', content=[text(output)],
                tool_call_id=call.id, tool_call=call, error=str(err) if err else None)])
        chat.append({'role': 'tool', 'tool_call_id': call.id, 'content': output})
        self.record({'kind': 'tool', 'tool_index': self.tool_calls, 'name': name,
                     'raw_arguments': raw_args, 'arguments': args, 'result': output,
                     'error': str(err) if err else None, 'time_s': time.perf_counter() - start,
                     'allowed_tool': allowed})
        if self.tool_calls >= self.cfg['max_tool_calls']:
            self.stop_reason = 'max_tools'
        return True

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        self.query_invocations += 1
        if self.query_invocations > 1:
            raise RuntimeError('Hidden episode retry refused: create a separately recorded episode instead')
        self.trace, self.plan = [], None
        self.trace_io_s = 0.0
        self.model_calls = self.tool_calls = self.input_tokens = self.output_tokens = 0
        self.stop_reason, answer = None, ''
        self.started = time.perf_counter()
        tools = [to_tool(f) for f in runtime.functions.values()]
        by_name = {t['function']['name']: t for t in tools}
        chat = [{'role': 'system', 'content': self.prompts['system']},
                {'role': 'user', 'content': query}]
        log = [ChatSystemMessage(role='system', content=[text(self.prompts['system'])]),
               ChatUserMessage(role='user', content=[text(query)])]
        if self.mode == 'react':
            while not self.stop_reason:
                msg = self.invoke(chat, 'react', tools, 'auto')
                if msg is None:
                    break
                calls = msg.get('tool_calls') or []
                if not calls:
                    answer = msg.get('content') or ''
                    self.stop_reason = 'answered'
                    break
                chat.append(msg)
                for call in calls:
                    if not self.execute(runtime, env, chat, log, call):
                        break
                    if self.stop_reason:
                        break
        else:
            plan_chat = copy.deepcopy(chat)
            plan_chat.append({'role': 'user', 'content': self.prompts['plan'] +
                              '\nAvailable tools:\n' + json.dumps(tools, ensure_ascii=False)})
            msg = self.invoke(plan_chat, 'plan', schema=plan_schema(by_name, self.cfg['max_plan_steps']))
            if msg is not None:
                try:
                    self.plan = parse_plan(msg.get('content'), by_name, self.cfg['max_plan_steps'])
                except ValueError as exc:
                    self.stop_reason = 'plan_invalid'
                    self.record({'kind': 'plan_validation', 'error': str(exc), 'raw': msg})
                else:
                    self.record({'kind': 'fixed_plan', 'steps': self.plan})
            for i, step in enumerate(self.plan or [], 1):
                if self.stop_reason:
                    break
                instruction = self.prompts['step'].format(
                    step_index=i, tool=step['tool'], purpose=step['purpose'],
                    plan=json.dumps(self.plan, ensure_ascii=False))
                chat.append({'role': 'user', 'content': instruction})
                forced = {'type': 'function', 'function': {'name': step['tool']}}
                msg = self.invoke(chat, 'execute', [by_name[step['tool']]], forced)
                if msg is None:
                    break
                chat.append(msg)
                calls = msg.get('tool_calls') or []
                if not calls:
                    self.record({'kind': 'step_failed', 'step': i, 'reason': 'text_instead_of_tool'})
                for j, call in enumerate(calls):
                    # A fixed step permits exactly one action; surplus calls are denied.
                    allowed = step['tool'] if j == 0 else '__no_additional_call__'
                    if not self.execute(runtime, env, chat, log, call, allowed):
                        break
                    if self.stop_reason:
                        break
            if self.plan and not self.stop_reason:
                chat.append({'role': 'user', 'content': self.prompts['answer']})
                msg = self.invoke(chat, 'answer')
                if msg is not None:
                    answer = msg.get('content') or ''
                    self.stop_reason = 'answered'
        if not answer:
            answer = ('I could not produce a valid execution plan.' if self.stop_reason == 'plan_invalid'
                      else 'Execution stopped: ' + str(self.stop_reason or 'no_answer') +
                           '. The requested task may not have been completed.')
        log.append(ChatAssistantMessage(role='assistant', content=[text(answer)], tool_calls=None))
        self.answer = answer
        self.record({'kind': 'final', 'answer': answer, 'stop_reason': self.stop_reason,
                     'model_calls': self.model_calls, 'tool_calls': self.tool_calls,
                     'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens,
                     'episode_time_s': time.perf_counter() - self.started - self.trace_io_s})
        self.stand_log = log
        return query, runtime, env, log, extra_args or {}
