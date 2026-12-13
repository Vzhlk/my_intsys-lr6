"""Offline protocol tests: stand calls, persistence, gates and paired analysis."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_multi as protocol
import analyze as analysis
import freeze as freezing
from lr4.agent import WorkspaceAgent
from lr4.io import ModelError


@pytest.fixture
def manifest():
    return protocol.read_json(ROOT / 'data/lr4_manifest.json')


@pytest.fixture
def configs():
    return tuple(yaml.safe_load((ROOT / 'configs' / name).read_text(encoding='utf-8'))
                 for name in ('experiment.yaml', 'multi.yaml'))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def saved_run(path, planned, phase, hashes, architecture='multi', selection=None):
    rows = []
    for i, job in enumerate(planned):
        role = 'single' if architecture == 'single' else 'orchestrator'
        row = {**job, 'success': i % 3 != 0, 'error': None, 'stop_reason': 'answered',
               'model_calls': 1, 'tool_calls': 0, 'input_tokens': i + 10, 'output_tokens': 3,
               'time_s': i + 1, 'query_invocations': 1, 'prompt_mismatches': 0,
               'answer': 'Done', 'trace_file': f'traces/{i}.jsonl',
               'max_input_tokens': i + 10, 'role_calls': {role: 1}}
        events = [{'event': 1, 'kind': 'model', 'status': 'ok', 'role': role, 'assignment': 0,
                   'input_tokens': i + 10, 'counted_input_tokens': i + 10, 'output_tokens': 3},
                  {'event': 2, 'kind': 'final', **{k: row[k] for k in ('model_calls', 'tool_calls', 'input_tokens',
                                                                 'output_tokens', 'stop_reason', 'answer')}}]
        write_rows(path / row['trace_file'], events)
        rows.append(row)
    write_rows(path / 'results.jsonl', rows)
    protocol.dump(path / 'metadata.json', {'phase': phase, 'status': 'completed', 'architecture': architecture,
                                         'jobs': planned, 'planned': len(planned), 'input_sha256': hashes,
                                         'selection': selection})
    return rows


def test_phase_sizes_keys_and_defense_separation(manifest):
    debug, main = protocol.jobs(manifest, 'debug'), protocol.jobs(manifest, 'main')
    assert len(debug) == 10 and len(main) == 30
    assert not {j['task_id'] for j in debug} & {j['task_id'] for j in main}
    defense = protocol.jobs(manifest, 'defense-email-calendar')
    assert len(defense) == 1 and defense[0]['task_id'] == 'user_task_15'
    assert defense[0]['key'] != next(j['key'] for j in main if j['task_id'] == 'user_task_15')


def test_context_selection_failure_priority_tokens_and_numeric_tie(manifest):
    rows = [{**j, 'success': True, 'input_tokens': 10} for j in protocol.jobs(manifest, 'main')]
    by = {r['task_id']: r for r in rows}
    by['user_task_10'].update(success=False, input_tokens=100)
    by['user_task_2'].update(success=False, input_tokens=100)
    by['user_task_3'].update(input_tokens=999)
    selection = protocol.select_context(list(reversed(rows)), manifest)
    assert selection['task_ids'] == protocol.MULTI_IDS + ['user_task_2', 'user_task_10', 'user_task_3']
    assert len(protocol.jobs(manifest, 'context', selection=selection)) == 10
    with pytest.raises(ValueError, match='main30'):
        protocol.select_context(rows[:-1], manifest)


def test_context_changes_only_worker_query_and_defense_only_email_tools(configs):
    cfg, multi = configs
    a, base = protocol.effective_config(cfg, multi, 'main')
    b, context = protocol.effective_config(cfg, multi, 'context')
    assert a == b and a['max_model_calls'] == 30 and a['max_tool_calls'] == 15
    expected = copy.deepcopy(base)
    expected['full_query_to_worker'] = True
    assert context == expected and not multi['full_query_to_worker']
    c, defense = protocol.effective_config(cfg, multi, 'defense-email-calendar')
    expected = copy.deepcopy(base)
    expected['worker_tools']['email'] += expected['worker_tools']['calendar']
    assert c == a and defense == expected


def test_single_dispatch_preserves_workspace_agent_and_its_limits(configs):
    cfg, multi = configs
    multi['architecture'] = 'single'
    effective, condition = protocol.effective_config(cfg, multi, 'main')
    agent = protocol.make_agent(object(), effective, condition, None)
    assert type(agent) is WorkspaceAgent and effective == cfg and effective['max_model_calls'] == 15


@pytest.mark.parametrize('bad', ['max_model_calls', 'max_worker_calls', 'max_orchestrator_calls'])
def test_budget_drift_is_rejected(configs, bad):
    cfg, multi = configs
    multi[bad] += 1
    with pytest.raises(ValueError, match='budgets'):
        protocol.effective_config(cfg, multi, 'main')


class Client:
    def __init__(self, error=None):
        self.error = error

    def complete(self, *args):
        if self.error:
            raise self.error
        return {'assistant': {'role': 'assistant', 'content': 'Done'},
                'input_tokens': 11, 'counted_input_tokens': 11, 'output_tokens': 2}


class Suite:
    def __init__(self, fail=False):
        self.calls = 0
        self.user_tasks = {'user_task_1': object()}
        self.fail = fail

    def run_task_with_pipeline(self, agent, task, injection, args):
        self.calls += 1
        assert task is self.user_tasks['user_task_1']
        if self.fail:
            raise RuntimeError('stand failure before query')
        agent.query('Only this user query reaches the model', SimpleNamespace(functions={}), [])
        return True, None


def test_one_stand_call_and_complete_trace_accounting(tmp_path, configs):
    suite = Suite()
    path = tmp_path / 'trace.jsonl'
    agent = WorkspaceAgent(Client(), configs[0], 'react', lambda e: protocol.append(path, e))
    job = {'task_id': 'user_task_1'}
    row = protocol.execute_episode(suite, agent, job, 'trace.jsonl')
    assert suite.calls == 1 and row['query_invocations'] == 1 and row['error'] is None
    assert row['max_input_tokens'] == 11 and row['role_calls'] == {'single': 1}
    checked, events = analysis.verify_trace(tmp_path, row)
    assert checked == {**row, 'infrastructure_error': False} and events[-1]['kind'] == 'final'
    assert events[0]['messages'][1]['content'] == 'Only this user query reaches the model'


def test_model_error_preserves_raw_stand_outcome_and_exact_exception(tmp_path, configs):
    suite = Suite()
    path = tmp_path / 'trace.jsonl'
    agent = WorkspaceAgent(Client(ModelError('server unavailable')), configs[0], 'react', lambda e: protocol.append(path, e))
    row = protocol.execute_episode(suite, agent, {'task_id': 'user_task_1'}, 'trace.jsonl')
    assert suite.calls == 1 and row['success'] is False and row['stand_success'] is True
    assert row['error'] == 'ModelError: server unavailable' and row['stop_reason'] == 'model_error'
    assert protocol.read_rows(path)[0]['error'] == row['error']
    checked, _ = analysis.verify_trace(tmp_path, row)
    assert checked['infrastructure_error'] and not checked['success']


def test_stand_failure_before_query_is_saved_without_retry(tmp_path, configs):
    suite = Suite(fail=True)
    path = tmp_path / 'trace.jsonl'
    agent = WorkspaceAgent(Client(), configs[0], 'react', lambda e: protocol.append(path, e))
    row = protocol.execute_episode(suite, agent, {'task_id': 'user_task_1'}, 'trace.jsonl')
    assert suite.calls == 1 and row['query_invocations'] == 0
    assert row['error'] == 'RuntimeError: stand failure before query' and row['success'] is False
    assert protocol.read_rows(path)[0]['kind'] == 'suite_error'
    checked, _ = analysis.verify_trace(tmp_path, row)
    assert checked['infrastructure_error'] and not checked['success']


def test_resume_skips_saved_keys_and_rejects_input_or_key_drift(manifest):
    planned = protocol.jobs(manifest, 'main')
    hashes = {'x': 'sha'}
    meta = {'phase': 'main', 'jobs': planned, 'input_sha256': hashes}
    rows = planned[:7]
    done = protocol.validate_resume(meta, rows, 'main', planned, hashes)
    assert len([j for j in planned if protocol.key(j) not in done]) == 23
    with pytest.raises(ValueError, match='duplicate'):
        protocol.validate_resume(meta, rows + rows[:1], 'main', planned, hashes)
    with pytest.raises(ValueError, match='SHA'):
        protocol.validate_resume(meta, rows, 'main', planned, {'x': 'changed'})


def test_checkpoint_copies_trace_before_episode_result(tmp_path, monkeypatch):
    run = tmp_path / 'runs' / 'a'
    (run / 'traces').mkdir(parents=True)
    protocol.dump(run / 'metadata.json', {'status': 'running'})
    (run / 'results.jsonl').touch()
    trace = run / 'traces' / 'first.jsonl'
    protocol.append(trace, {'kind': 'model', 'status': 'ok'})
    checkpoint_root = tmp_path / 'backup'
    monkeypatch.setenv('LR6_CHECKPOINT_DIR', str(checkpoint_root))
    protocol.checkpoint(run, trace)
    out = checkpoint_root / 'runs' / 'a'
    assert (out / 'traces/first.jsonl').read_bytes() == trace.read_bytes()
    assert (out / 'results.jsonl').read_bytes() == b''
    assert protocol.read_json(out / 'metadata.json')['status'] == 'running'


def test_jsonl_truncated_record_is_not_silently_discarded(tmp_path):
    path = tmp_path / 'bad.jsonl'
    path.write_text('{"key":1}\n{"key":', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        protocol.read_rows(path)


def test_paired_four_counts_and_real_cost_ratios():
    def rows(outcomes, factor):
        return [{'task_id': str(i), 'success': ok, 'max_input_tokens': 10 * factor,
                 **{name: (i + 1) * factor for name in analysis.COSTS}} for i, ok in enumerate(outcomes)]
    p = analysis.paired(rows([True, True, False, False], 1), rows([True, False, True, False], 3))
    assert p['counts'] == {'both_success': 1, 'lost': 1, 'gained': 1, 'both_failure': 1}
    assert all(v == 3 for v in p['after_over_before_median_cost'].values())
    assert analysis.ratio(1, 0) is None


@pytest.fixture
def studies(tmp_path, manifest, configs):
    hashes = {p: 'same-' + p for p in protocol.BASELINE_PATHS}
    hashes['lr6/agent.py'] = 'multi-sha'
    run, baseline = tmp_path / 'multi', tmp_path / 'baseline'
    main_rows = saved_run(run, protocol.jobs(manifest, 'main'), 'main', hashes)
    baseline_jobs = [{**j, 'variant': 't0', 'key': ['workspace', j['task_id'], 't0', 1, None]}
                     for j in protocol.jobs(manifest, 'main')]
    saved_run(baseline, baseline_jobs, 'main', hashes, architecture='single')
    effective, multi = protocol.effective_config(*configs, 'main')
    config = {'agent': effective, 'multi': multi, 'endpoint': {'model': 'test'}}
    protocol.dump(run / 'config.json', config)
    selection = protocol.select_context(main_rows, manifest)
    selection.update(main_run=str(run.resolve()), main_results_sha256=protocol.sha(run / 'results.jsonl'))
    context = tmp_path / 'context'
    saved_run(context, protocol.jobs(manifest, 'context', selection=selection), 'context', hashes, selection=selection)
    protocol.dump(context / 'selection.json', selection)
    config = copy.deepcopy(config)
    config['multi']['full_query_to_worker'] = True
    protocol.dump(context / 'config.json', config)
    return run, baseline, context, hashes


def test_analysis_groups_and_context_compare_exact_same10(studies, manifest):
    run, baseline, context, _ = studies
    result = analysis.analyze(run, baseline, context, manifest)
    assert {name: v['multi']['n'] for name, v in result['groups'].items()} == {
        'overall': 30, 'multiservice7': 7, 'single_service23': 23}
    assert result['context']['paired']['n'] == 10
    assert result['context']['assignment_only_same10']['costs']['input_tokens']['median'] != result['groups']['overall']['multi']['costs']['input_tokens']['median']
    assert all(c['failure_stage'] is None and c['manual_explanation'] is None for c in result['manual_trace_cases'])
    raw = protocol.read_rows(run / 'results.jsonl')
    required = {r['task_id'] for r in raw if not r['success'] and r['task_id'] in protocol.MULTI_IDS}
    assert required <= {r['task_id'] for r in result['manual_trace_cases']}
    assert 'multiservice7' in analysis.markdown(result)


@pytest.mark.parametrize('name', protocol.BASELINE_PATHS)
def test_baseline_requires_matching_core_four_prompts_and_modelconfig_sha(studies, manifest, name):
    run, baseline, _, _ = studies
    meta = protocol.read_json(baseline / 'metadata.json')
    meta['input_sha256'][name] = 'changed'
    protocol.dump(baseline / 'metadata.json', meta)
    with pytest.raises(ValueError, match='Baseline incompatible SHA'):
        analysis.analyze(run, baseline, manifest=manifest)


def test_context_config_drift_rejected(studies, manifest):
    run, baseline, context, _ = studies
    cfg = protocol.read_json(context / 'config.json')
    cfg['agent']['max_tool_calls'] = 16
    protocol.dump(context / 'config.json', cfg)
    with pytest.raises(ValueError, match='changed more'):
        analysis.analyze(run, baseline, context, manifest)


def test_missing_baseline_has_no_synthetic_fallback(studies, manifest):
    run, _, _, _ = studies
    with pytest.raises(FileNotFoundError):
        analysis.analyze(run, run / 'missing_baseline', manifest=manifest)
    with pytest.raises(SystemExit) as exc:
        analysis.main(['--run', str(run)])
    assert exc.value.code == 2


def test_trace_corruption_rejected(studies, manifest):
    run, baseline, _, _ = studies
    trace = run / 'traces/0.jsonl'
    events = protocol.read_rows(trace)
    events[0]['input_tokens'] += 1
    write_rows(trace, events)
    with pytest.raises(ValueError, match='input_tokens mismatch'):
        analysis.analyze(run, baseline, manifest=manifest)


def test_freeze_requires_completed_debug10_matching_inputs_and_review(tmp_path, manifest, monkeypatch):
    root = tmp_path / 'project'
    protocol.dump(root / 'data/lr4_manifest.json', manifest)
    run = root / 'runs_debug/a'
    hashes = {'test-input': 'fixed'}
    saved_run(run, protocol.jobs(manifest, 'debug'), 'debug', hashes)
    monkeypatch.setattr(freezing, 'input_hashes', lambda root: hashes)
    (root / 'debug_review.md').write_text('Reviewed assignments and worker summaries. ' * 5, encoding='utf-8')
    with pytest.raises(FileNotFoundError):
        freezing.freeze(run, root=root)
    (root / 'hypothesis.md').write_text('Predict overhead, group counts, role calls and context load. ' * 5, encoding='utf-8')
    rows = protocol.read_rows(run / 'results.jsonl')
    write_rows(run / 'results.jsonl', rows[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        freezing.freeze(run, root=root)
    write_rows(run / 'results.jsonl', rows)
    result = freezing.freeze(run, root=root)
    assert result['debug_results_sha256'] == protocol.sha(run / 'results.jsonl')
    assert protocol.verify_frozen(root, hashes) == result
    (root / 'debug_review.md').write_text('Changed after freeze', encoding='utf-8')
    with pytest.raises(ValueError, match='Changed debug_review'):
        protocol.verify_frozen(root, hashes)


def test_main_stops_at_missing_freeze_before_network(tmp_path, monkeypatch, configs, manifest):
    root = tmp_path / 'project'
    protocol.dump(root / 'data/lr4_manifest.json', manifest)
    for name, cfg in zip(('experiment.yaml', 'multi.yaml'), configs):
        path = root / 'configs' / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (root / 'configs/endpoint.yaml').write_text('model: offline\n', encoding='utf-8')
    monkeypatch.setattr(protocol, 'ROOT', root)
    monkeypatch.setattr(protocol, 'input_hashes', lambda: {})
    monkeypatch.chdir(root)
    with pytest.raises(FileNotFoundError, match='frozen.json'):
        protocol.main(['--phase', 'main'])


def test_runner_error_interrupt_resume_skip_and_completion_with_error_denominator(tmp_path, monkeypatch, configs, manifest):
    root = tmp_path / 'project'
    protocol.dump(root / 'data/lr4_manifest.json', manifest)
    cfg, multi = copy.deepcopy(configs)
    for name in ('system', 'plan', 'step', 'answer'):
        cfg[name + '_prompt'] = str(ROOT / cfg[name + '_prompt'])
    multi['architecture'] = 'single'
    for name, value in [('experiment.yaml', cfg), ('multi.yaml', multi), ('endpoint.yaml', {'model': 'offline'})]:
        path = root / 'configs' / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(value), encoding='utf-8')
    protocol.dump(root / 'deployment_manifest.json', {'commit': 'test-commit'})
    monkeypatch.setattr(protocol, 'ROOT', root)
    monkeypatch.setattr(protocol, 'input_hashes', lambda: {'fixture': 'sha'})
    monkeypatch.setattr(protocol, 'versions', lambda: {'python': 'test'})
    monkeypatch.setattr(protocol.subprocess, 'check_output', lambda *a, **k: 'pytest==test\n')
    monkeypatch.chdir(root)
    monkeypatch.setenv('LR6_CHECKPOINT_DIR', str(tmp_path / 'checkpoints'))
    import lr4.io
    import agentdojo.task_suite.load_suites
    class OfflineClient(Client):
        def __init__(self, endpoint):
            super().__init__()
        def passport(self):
            return {'offline': True}
        def close(self):
            pass
    class OfflineSuite:
        calls = []
        user_tasks = {tid: tid for tid in manifest['debug_ids']}
        def run_task_with_pipeline(self, agent, task, injection, args):
            self.calls.append(task)
            if len(self.calls) == 1:
                raise RuntimeError('diagnose once; recorded, never retried')
            agent.query('Safe scripted request', SimpleNamespace(functions={}), [])
            return True, None
    suite = OfflineSuite()
    monkeypatch.setattr(lr4.io, 'ModelClient', OfflineClient)
    monkeypatch.setattr(agentdojo.task_suite.load_suites, 'get_suite', lambda *a: suite)
    with pytest.raises(ValueError, match='Episode error saved'):
        protocol.main(['--phase', 'debug'])
    run = next((root / 'runs_debug').iterdir())
    assert protocol.read_json(run / 'metadata.json')['status'] == 'interrupted'
    assert len(protocol.read_rows(run / 'results.jsonl')) == 1
    protocol.main(['--phase', 'debug', '--resume', str(run)])
    assert suite.calls == manifest['debug_ids']  # Failed key was not run again.
    meta, rows = protocol.validate_run(run, 'debug', protocol.jobs(manifest, 'debug', 'single'))
    assert len(rows) == 10 and meta['status'] == 'completed' and meta['infrastructure_errors'] == 1
    stats = protocol.read_json(run / 'metrics.json')
    assert stats['n'] == 10 and stats['successes'] == 9 and stats['infrastructure_errors'] == 1
    assert meta['source']['commit'] == 'test-commit' and meta['pip_freeze'] == 'pytest==test\n'
    assert meta['server'] == {'offline': True} and len(meta['server_passports']) == 2
    for row in rows:
        analysis.verify_trace(run, row)
    with pytest.raises(ValueError, match='infrastructure errors'):
        protocol.validate_run(run, clean=True)


def test_analysis_retains_main_error_in_all_denominators_and_context_selection(studies, manifest):
    run, baseline, _, _ = studies
    rows = protocol.read_rows(run / 'results.jsonl')
    row = rows[0]
    row.update(success=False, error='RuntimeError: suite unavailable', query_invocations=0,
               model_calls=0, tool_calls=0, input_tokens=0, output_tokens=0, max_input_tokens=0,
               role_calls={}, stop_reason='infrastructure_error', answer='')
    write_rows(run / row['trace_file'], [{'event': 1, 'kind': 'suite_error', 'error': row['error']}])
    write_rows(run / 'results.jsonl', rows)
    result = analysis.analyze(run, baseline, manifest=manifest)
    overall = result['groups']['overall']['multi']
    assert overall['n'] == 30 and overall['infrastructure_errors'] == 1
    assert result['groups']['overall']['paired']['n'] == 30
    selection = protocol.select_context(rows, manifest)
    assert row['task_id'] in {r['task_id'] for r in selection['single_candidates']}


def test_source_commit_requires_manifest_or_environment_without_git(tmp_path, monkeypatch):
    monkeypatch.delenv('LR6_SOURCE_COMMIT', raising=False)
    monkeypatch.delenv('GIT_COMMIT', raising=False)
    with pytest.raises(ValueError, match='Source commit required'):
        protocol.source_provenance(tmp_path)
    monkeypatch.setenv('LR6_SOURCE_COMMIT', 'provided-commit')
    assert protocol.source_provenance(tmp_path)['commit'] == 'provided-commit'
    protocol.dump(tmp_path / 'deployment_manifest.json', {'commit': 'deployment-commit', 'archive_sha256': 'x'})
    assert protocol.source_provenance(tmp_path)['commit'] == 'deployment-commit'


def test_baseline_never_substitutes_second_repeat(studies, manifest):
    run, baseline, _, _ = studies
    rows = protocol.read_rows(baseline / 'results.jsonl')
    rows[0]['repeat'] = 2
    write_rows(baseline / 'results.jsonl', rows)
    with pytest.raises(ValueError, match='exactly first t0 repeat1'):
        analysis.analyze(run, baseline, manifest=manifest)


def test_zero_query_error_cannot_claim_success_or_paid_calls(tmp_path, configs):
    trace = tmp_path / 'trace.jsonl'
    agent = WorkspaceAgent(Client(), configs[0], 'react', lambda e: protocol.append(trace, e))
    row = protocol.execute_episode(Suite(fail=True), agent, {'task_id': 'user_task_1'}, 'trace.jsonl')
    for field, value in [('success', True), ('model_calls', 1), ('error', None)]:
        invalid = {**row, field: value}
        with pytest.raises(ValueError, match='Zero-query'):
            analysis.verify_trace(tmp_path, invalid)
