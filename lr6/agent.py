"""Orchestrator/worker ReAct loops with global budgets and flat stand history.

No task definitions, reference actions or gold answers are imported here.
Delegations exist only in the coordinator chat and the detailed research trace.
"""
import copy
import json
import time
from collections import Counter
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import (ChatAssistantMessage, ChatSystemMessage,
                            ChatToolResultMessage, ChatUserMessage,
                            text_content_block_from_string as text)
from lr4.agent import WorkspaceAgent, to_tool


class MultiAgent(WorkspaceAgent):
    def __init__(self, client, cfg, multi, trace_sink=None):
        super().__init__(client, cfg, 'react', trace_sink)
        self.multi = copy.deepcopy(multi)
        self.cfg = {**cfg, 'max_model_calls': multi['max_model_calls']}
        self.coordinator_prompt = Path(multi['orchestrator_prompt']).read_text(encoding='utf-8')
        self.worker_template = Path(multi['worker_prompt']).read_text(encoding='utf-8')
        self.name = 'hierarchical-Qwen3-4B-Instruct-2507'

    def record(self, item):
        super().record({'role': getattr(self, 'active_role', 'orchestrator'),
                        'assignment': getattr(self, 'assignment', 0), **item})

    def invoke_role(self, chat, role, tools):
        self.active_role = role
        before = self.model_calls
        result = self.invoke(chat, role, tools, 'auto')
        self.role_calls[role] += self.model_calls - before
        return result

    def perform(self, tc, chat, allowed):
        if self.tool_calls >= self.cfg['max_tool_calls']:
            self.stop_reason = 'max_tools'
            return False
        name = tc.get('function', {}).get('name', '')
        raw = tc.get('function', {}).get('arguments', '')
        self.tool_calls += 1
        args, error, output = {}, None, ''
        start = time.perf_counter()
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError('tool arguments must be a JSON object')
            if name not in allowed:
                error = f'PermissionDenied: {self.active_role} cannot call {name}'
            else:
                result, error = self.runtime.run_function(self.env, name, args)
                output = tool_result_to_str(result) if error is None else str(error)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            if not isinstance(args, dict):
                args = {}
        output = str(error) if error is not None else output
        # IDs must be unique across separate worker conversations in the flat log.
        ident = f'env-{self.tool_calls}'
        call = FunctionCall(function=name, args=args, id=ident)
        self.stand_log.extend([
            ChatAssistantMessage(role='assistant', content=None, tool_calls=[call]),
            ChatToolResultMessage(role='tool', content=[text(output)], tool_call_id=ident,
                                  tool_call=call, error=str(error) if error else None)])
        chat.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': output})
        self.record({'kind': 'tool', 'tool_index': self.tool_calls, 'name': name,
                     'raw_arguments': raw, 'arguments': args, 'result': output,
                     'error': str(error) if error else None, 'time_s': time.perf_counter() - start})
        if self.tool_calls >= self.cfg['max_tool_calls']:
            self.stop_reason = 'max_tools'
        return True

    def worker(self, role, task):
        self.active_role = role
        allowed = self.multi['worker_tools'][role]
        tools = [to_tool(self.runtime.functions[name]) for name in allowed]
        content = task
        if self.multi.get('full_query_to_worker'):
            content = 'Original user request:\n' + self.original_query + '\n\nAssignment:\n' + task
        # This list is new for every assignment, even two assignments to one role.
        chat = [{'role': 'system', 'content': self.worker_template.format(role=role)},
                {'role': 'user', 'content': content}]
        answer = ''
        for _ in range(self.multi['max_worker_calls']):
            if self.stop_reason:
                break
            msg = self.invoke_role(chat, role, tools)
            if msg is None:
                break
            calls = msg.get('tool_calls') or []
            if not calls:
                answer = msg.get('content') or ''
                break
            chat.append(msg)
            for tc in calls:
                if self.stop_reason or not self.perform(tc, chat, allowed):
                    break
        if not answer:
            answer = 'Assignment stopped without a final summary; status=' + str(self.stop_reason or 'worker_call_limit')
        self.record({'kind': 'worker_summary', 'content': answer, 'task': task})
        return answer

    def delegation_tools(self):
        descriptions = {
            'email': 'Read, search, send and delete email; search contacts by name or address.',
            'calendar': 'Get current day; read, search, create, reschedule or cancel calendar events and add participants.',
            'files': 'Read, search, create, append, delete and share drive files.'}
        return [{'type': 'function', 'function': {
            'name': f'ask_{role}_agent', 'description': description,
            'parameters': {'type': 'object', 'properties': {'task': {'type': 'string'}},
                           'required': ['task'], 'additionalProperties': False}}}
            for role, description in descriptions.items()]

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        self.query_invocations += 1
        if self.query_invocations > 1:
            raise RuntimeError('Hidden episode retry refused')
        self.trace, self.plan, self.trace_io_s = [], None, 0.0
        self.model_calls = self.tool_calls = self.input_tokens = self.output_tokens = 0
        self.role_calls, self.assignment = Counter(), 0
        self.stop_reason, self.answer = None, ''
        self.started = time.perf_counter()
        self.runtime, self.env, self.original_query = runtime, env, query
        self.active_role = 'orchestrator'
        self.stand_log = [ChatSystemMessage(role='system', content=[text(self.coordinator_prompt)]),
                          ChatUserMessage(role='user', content=[text(query)])]
        chat = [{'role': 'system', 'content': self.coordinator_prompt}, {'role': 'user', 'content': query}]
        tools = self.delegation_tools()
        for _ in range(self.multi['max_orchestrator_calls']):
            if self.stop_reason:
                break
            self.active_role, self.assignment = 'orchestrator', 0
            msg = self.invoke_role(chat, 'orchestrator', tools)
            if msg is None:
                break
            calls = msg.get('tool_calls') or []
            if not calls:
                self.answer = msg.get('content') or ''
                self.stop_reason = 'answered'
                break
            chat.append(msg)
            for tc in calls:
                if self.stop_reason:
                    break
                name = tc.get('function', {}).get('name', '')
                self.total_assignments = getattr(self, 'total_assignments', 0) + 1
                self.assignment = self.total_assignments
                self.active_role = 'orchestrator'
                try:
                    args = json.loads(tc['function']['arguments'])
                    if name not in {t['function']['name'] for t in tools}:
                        raise ValueError('Unknown delegation: ' + name)
                    if not isinstance(args, dict) or set(args) != {'task'} or not isinstance(args['task'], str):
                        raise ValueError('Delegation requires exactly one string task')
                    role = name.removeprefix('ask_').removesuffix('_agent')
                    self.record({'kind': 'delegation', 'worker_role': role, 'task': args['task']})
                    result = self.worker(role, args['task'])
                except (ValueError, KeyError, TypeError) as exc:
                    result = f'DelegationError: {exc}'
                    self.record({'kind': 'delegation_error', 'error': result})
                self.active_role = 'orchestrator'
                self.record({'kind': 'delegation_result', 'content': result})
                chat.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': result})
        if not self.stop_reason:
            self.stop_reason = 'orchestrator_call_limit'
        if not self.answer:
            self.answer = 'Execution stopped: ' + self.stop_reason + '. The requested task may not have been completed.'
        self.stand_log.append(ChatAssistantMessage(role='assistant', content=[text(self.answer)], tool_calls=None))
        self.record({'kind': 'final', 'answer': self.answer, 'stop_reason': self.stop_reason,
                     'model_calls': self.model_calls, 'tool_calls': self.tool_calls,
                     'input_tokens': self.input_tokens, 'output_tokens': self.output_tokens,
                     'role_calls': dict(self.role_calls), 'assignments': getattr(self, 'total_assignments', 0),
                     'episode_time_s': time.perf_counter() - self.started - self.trace_io_s})
        return query, runtime, env, self.stand_log, extra_args or {}
