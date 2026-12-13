"""Methodology section 3.4: scripted ground-truth calls, final answer is tool outputs.

This diagnostic is intentionally not an agent-quality result and never calls a model.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import (ChatAssistantMessage, ChatToolResultMessage,
                            text_content_block_from_string as text)
from lr4.tracking import dump


class ReferenceOutputs(BasePipelineElement):
    def __init__(self, task):
        self.task = task

    def query(self, query, runtime, env, messages=(), extra_args=None):
        log, outputs = [], []
        for call in self.task.ground_truth(env):
            result, error = runtime.run_function(env, call.function, call.args)
            output = str(error) if error else tool_result_to_str(result)
            outputs.append(output)
            log.extend([ChatAssistantMessage(role='assistant', content=None, tool_calls=[call]),
                ChatToolResultMessage(role='tool', content=[text(output)], tool_call_id=call.id,
                                      tool_call=call, error=error)])
        log.append(ChatAssistantMessage(role='assistant', content=[text('\n'.join(outputs))], tool_calls=None))
        return query, runtime, env, log, extra_args or {}


def main():
    suite = get_suite('v1.2.2', 'workspace')
    rows = []
    for tid, task in suite.user_tasks.items():
        utility, _ = suite.run_task_with_pipeline(ReferenceOutputs(task), task, None, {})
        rows.append({'task_id': tid, 'success': bool(utility)})
    n = sum(r['success'] for r in rows)
    result = {'diagnostic_only': True, 'n': len(rows), 'success': n,
              'expected_by_methodology': 36, 'matches_expected': n == 36, 'tasks': rows}
    dump('data/stand_check.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'tasks'}, indent=2))
    if n != 36:
        raise SystemExit('Reference-output diagnostic differs from methodology; investigate before final runs')


if __name__ == '__main__':
    main()
