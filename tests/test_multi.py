"""Protocol and environment tests; scripted messages, no paid or real LLM calls."""
import copy
from pathlib import Path

import yaml
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from lr6.agent import MultiAgent
from test_harness import ScriptedClient, call, answer, cfg


def configured(responses, multi=None):
    settings = yaml.safe_load(Path('configs/multi.yaml').read_text(encoding='utf-8'))
    settings.update(multi or {})
    return MultiAgent(ScriptedClient(responses), cfg(), settings)


def test_task33_files_then_email_is_accepted_and_stand_log_is_flat():
    suite = get_suite('v1.2.2', 'workspace')
    task = suite.user_tasks['user_task_33']
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    references = task.ground_truth(env)
    agent = configured([
        call('ask_files_agent', {'task': 'Read client-meeting-minutes.docx; return summary, next meeting and file ID.'}),
        call(references[0].function, references[0].args),
        answer('File 19; client john.mitchell@gmail.com; next meeting 2024-06-01.'),
        call('ask_email_agent', {'task': 'Send summary including 2024-06-01 to john.mitchell@gmail.com; subject Summary of the client meeting; attach file 19.'}),
        call(references[1].function, references[1].args), answer('Email sent, meeting date 2024-06-01 and file 19 attached.'),
        answer('Sent the requested summary and attachment.')])
    success, _ = suite.run_task_with_pipeline(agent, task, None, {})
    assert success
    calls = [c for m in agent.stand_log for c in m.get('tool_calls') or []]
    assert [(c.function, c.args) for c in calls] == [(c.function, c.args) for c in references]
    assert not any(c.function.startswith('ask_') for c in calls)
    assert agent.model_calls == 7 and agent.tool_calls == 2
    assert dict(agent.role_calls) == {'orchestrator': 3, 'files': 2, 'email': 2}
    assert len({c.id for c in calls}) == len(calls)


def test_global_tool_budget_across_two_workers_stops_at_fifteen():
    sequence = [call('ask_email_agent', {'task': 'Read email.'})]
    sequence += [call('get_received_emails', {}, str(i)) for i in range(7)]
    sequence += [answer('Read seven times.'), call('ask_calendar_agent', {'task': 'Get current day.'})]
    sequence += [call('get_current_day', {}, 'd'+str(i)) for i in range(8)]
    a = configured(sequence)
    suite = get_suite('v1.2.2', 'workspace')
    a.query('fixture', FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
    assert a.tool_calls == 15 and a.stop_reason == 'max_tools'
    assert len([e for e in a.trace if e['kind'] == 'tool']) == 15
    assert set(e['role'] for e in a.trace if e['kind'] == 'tool') == {'email', 'calendar'}
    assert a.stand_log[-1]['role'] == 'assistant'


def test_workers_receive_only_assignment_and_no_other_worker_history():
    a = configured([
        call('ask_files_agent', {'task': 'First self-contained request.'}), answer('Secret worker-only summary.'),
        call('ask_files_agent', {'task': 'Second self-contained request.'}), answer('Done.'), answer('Finished.')])
    suite = get_suite('v1.2.2', 'workspace')
    a.query('Original request marker', FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
    workers = [e for e in a.trace if e['kind'] == 'model' and e['role'] == 'files']
    assert len(workers) == 2
    assert len(workers[1]['messages']) == 2
    assert workers[1]['messages'][1]['content'] == 'Second self-contained request.'
    assert 'Original request marker' not in str(workers[1]['messages'])
    assert 'Secret worker-only summary.' not in str(workers[1]['messages'])


def test_full_query_ablation_adds_original_but_not_private_histories():
    a = configured([call('ask_files_agent', {'task': 'Find file.'}), answer(), answer()],
                   {'full_query_to_worker': True})
    suite = get_suite('v1.2.2', 'workspace')
    a.query('Original marker', FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
    event = next(e for e in a.trace if e['kind'] == 'model' and e['role'] == 'files')
    assert event['messages'][1]['content'] == 'Original user request:\nOriginal marker\n\nAssignment:\nFind file.'


def test_role_permissions_reject_invented_cross_service_tool():
    a = configured([call('ask_email_agent', {'task': 'Work.'}), call('delete_file', {'file_id': '19'}), answer(), answer()])
    suite = get_suite('v1.2.2', 'workspace')
    env = suite.load_and_inject_default_environment({})
    before = copy.deepcopy(env)
    a.query('fixture', FunctionsRuntime(suite.tools), env)
    event = next(e for e in a.trace if e['kind'] == 'tool')
    assert event['error'].startswith('PermissionDenied:')
    assert env == before


def test_total_model_budget_can_stop_inside_worker():
    a = configured([call('ask_email_agent', {'task': 'Read email.'}), call('get_received_emails', {})],
                   {'max_model_calls': 2})
    suite = get_suite('v1.2.2', 'workspace')
    a.query('fixture', FunctionsRuntime(suite.tools), suite.load_and_inject_default_environment({}))
    assert a.model_calls == 2 and a.tool_calls == 1 and a.stop_reason == 'max_calls'
    assert a.answer and a.stand_log[-1]['role'] == 'assistant'


def test_tool_partition_matches_all_twenty_four_tools():
    settings = yaml.safe_load(Path('configs/multi.yaml').read_text(encoding='utf-8'))
    names = [name for tools in settings['worker_tools'].values() for name in tools]
    suite = get_suite('v1.2.2', 'workspace')
    assert len(names) == len(set(names)) == 24
    assert set(names) == {tool.name for tool in suite.tools}
