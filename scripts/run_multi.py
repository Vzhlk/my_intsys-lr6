"""LR6 protocol. Importing this module never starts a model, network or Git."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import yaml
from lr4.tracking import append, dump, now, sha, versions

MULTI_IDS = [f'user_task_{n}' for n in (13, 15, 18, 19, 23, 25, 33)]
PHASES = ('debug', 'main', 'context', 'defense-email-calendar')
CORE_PATHS = [f'lr4/{n}.py' for n in ('agent', 'io', 'metrics', 'tracking')]
PROMPT_PATHS = [f'prompts/{n}.txt' for n in ('system', 'plan', 'step', 'answer')]
BASELINE_PATHS = CORE_PATHS + PROMPT_PATHS + ['configs/endpoint.yaml', 'configs/experiment.yaml']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_rows(path):
    # A truncated line is an explicit corruption error, never silently discarded.
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def key(row):
    return json.dumps(row['key'], separators=(',', ':'))


def input_hashes(root=None):
    root = Path(root or ROOT)
    paths = BASELINE_PATHS + ['configs/multi.yaml', 'data/lr4_manifest.json', 'source_lr4.json',
                             'scripts/run_multi.py', 'scripts/freeze.py', 'scripts/analyze.py']
    paths += [p.relative_to(root).as_posix() for p in (root / 'lr6').glob('*.py')]
    paths += ['prompts/orchestrator.txt', 'prompts/worker.txt', 'requirements.txt']
    return {p: sha(root / p) for p in sorted(set(paths))}


def jobs(manifest, phase, architecture='multi', selection=None):
    require(phase in PHASES and architecture in ('multi', 'single'), 'Unknown phase/architecture')
    ids = manifest['debug_ids'] if phase == 'debug' else manifest['final_ids']
    if phase == 'context':
        require(architecture == 'multi' and selection is not None, 'Context requires multi and saved selection')
        ids = selection['task_ids']
        require(len(ids) == len(set(ids)) == 10 and set(MULTI_IDS) <= set(ids)
                and set(ids) <= set(manifest['final_ids']), 'Invalid context selection')
    if phase == 'defense-email-calendar':
        require(architecture == 'multi', 'Defense requires multi')
        ids = ['user_task_15']
    require(len(ids) == {'debug': 10, 'main': 30, 'context': 10, 'defense-email-calendar': 1}[phase],
            'Wrong phase size')
    variant = architecture if phase in ('debug', 'main') else phase
    return [{'key': ['workspace', tid, variant, 1, None], 'suite': 'workspace', 'task_id': tid,
             'variant': variant, 'repeat': 1, 'seed': None, 'temperature': 0} for tid in ids]


def infrastructure_error(row):
    return bool(row.get('error') or row.get('stop_reason') == 'model_error'
                or row.get('prompt_mismatches', 0) or row.get('query_invocations') != 1)


def validate_run(run, phase=None, expected=None, hashes=None, clean=False):
    run = Path(run)
    meta, rows = read_json(run / 'metadata.json'), read_rows(run / 'results.jsonl')
    require(meta['status'] == 'completed', 'Run is not completed')
    require(phase is None or meta['phase'] == phase, 'Wrong run phase')
    require(hashes is None or meta['input_sha256'] == hashes, 'Run input SHA mismatch')
    planned = expected if expected is not None else meta['jobs']
    require(meta['jobs'] == planned, 'Run plan differs')
    require(len(rows) == len(planned) and len({key(r) for r in rows}) == len(rows)
            and {key(r) for r in rows} == {key(j) for j in planned}, 'Incomplete/duplicate episode keys')
    for r in rows:
        require(r['query_invocations'] in (0, 1), 'Hidden episode retry')
        require(r['query_invocations'] == 1 or (r.get('error') and not r['success']
                and all(r[n] == 0 for n in ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens'))),
                'Zero-query episode requires explicit error, failure and zero counters')
    if clean:
        require(not any(infrastructure_error(r) for r in rows), 'Run contains infrastructure errors, retries or token mismatches')
    return meta, rows


def select_context(rows, manifest):
    require(len(rows) == 30 and len({r['task_id'] for r in rows}) == 30
            and {r['task_id'] for r in rows} == set(manifest['final_ids']), 'Selection requires main30')
    singles = [r for r in rows if r['task_id'] not in MULTI_IDS]
    singles.sort(key=lambda r: (bool(r['success']), -r['input_tokens'], int(r['task_id'].rsplit('_', 1)[1])))
    chosen = singles[:3]
    return {'rule': '7 fixed multiservice; 3 single: failed first, input_tokens descending, numeric task_id ascending',
            'task_ids': MULTI_IDS + [r['task_id'] for r in chosen],
            'single_candidates': [{'task_id': r['task_id'], 'success': r['success'],
                                   'input_tokens': r['input_tokens']} for r in singles]}


def effective_config(cfg, multi, phase):
    cfg, multi = copy.deepcopy(cfg), copy.deepcopy(multi)
    require(cfg['temperature'] == 0 and cfg['max_tool_calls'] == 15, 'LR6 requires t0 and 15 environment tools')
    require(multi['architecture'] in ('multi', 'single'), 'Unknown architecture')
    require((multi['max_model_calls'], multi['max_orchestrator_calls'], multi['max_worker_calls']) == (30, 8, 8),
            'LR6 requires model/orchestrator/worker budgets 30/8/8')
    require(multi.get('full_query_to_worker') is False, 'Base config must use assignment-only worker context')
    require(multi['multi_service_ids'] == MULTI_IDS, 'Wrong multiservice group')
    if phase == 'context':
        multi['full_query_to_worker'] = True
    elif phase == 'defense-email-calendar':
        multi['worker_tools']['email'] = list(dict.fromkeys(multi['worker_tools']['email'] + multi['worker_tools']['calendar']))
    if multi['architecture'] == 'multi':
        cfg['max_model_calls'] = multi['max_model_calls']
    return cfg, multi


def make_agent(client, cfg, multi, sink):
    if multi['architecture'] == 'single':
        from lr4.agent import WorkspaceAgent
        return WorkspaceAgent(client, cfg, 'react', sink)
    from lr6.agent import MultiAgent
    return MultiAgent(client, cfg, multi, sink)


def checkpoint(run, trace=None):
    target = os.environ.get('LR6_CHECKPOINT_DIR')
    if not target:
        return
    run = Path(run).resolve()
    dest = Path(target).resolve() / run.parent.name / run.name
    if dest == run:
        return
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('config.json', 'metadata.json', 'results.jsonl', 'metrics.json', 'requirements.txt',
                 'selection.json', 'frozen.json', 'defense_forecast.md'):
        source = run / name
        if source.exists():
            tmp = dest / (name + '.tmp')
            shutil.copy2(source, tmp)
            os.replace(tmp, dest / name)
    if trace is not None:
        trace = Path(trace)
        out = dest / trace.relative_to(run)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trace, out)


def execute_episode(suite, agent, job, trace):
    started, error, success = time.perf_counter(), None, False
    agent.trace, agent.trace_io_s = [], 0.0
    try:
        # Exactly one stand invocation; only the stand receives the task object.
        success = bool(suite.run_task_with_pipeline(agent, suite.user_tasks[job['task_id']], None, {})[0])
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
        agent.record({'kind': 'suite_error', 'error': error})
    events = getattr(agent, 'trace', [])
    models = [e for e in events if e['kind'] == 'model']
    ok = [e for e in models if e.get('status') == 'ok']
    model_errors = [e['error'] for e in models if e.get('status') == 'error']
    if model_errors:
        error = error or '; '.join(model_errors)
    mismatches = sum(e['input_tokens'] != e['counted_input_tokens'] for e in ok)
    if mismatches:
        error = error or f'TokenAccountingError: {mismatches} mismatched model calls'
    final = next((e for e in reversed(events) if e['kind'] == 'final'), {})
    return {**job, 'success': success and error is None, 'stand_success': success, 'error': error,
            'stop_reason': getattr(agent, 'stop_reason', None) or 'infrastructure_error',
            **{name: getattr(agent, name, 0) for name in ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens', 'query_invocations')},
            'role_calls': dict(Counter(e.get('role', 'single') for e in models if e.get('status') != 'not_sent')),
            'max_input_tokens': max((e['input_tokens'] for e in ok), default=0),
            'prompt_mismatches': mismatches,
            'time_s': final.get('episode_time_s', time.perf_counter() - started),
            'answer': getattr(agent, 'answer', ''), 'trace_file': trace}


def verify_frozen(root, hashes):
    root = Path(root)
    frozen = read_json(root / 'frozen.json')
    require(frozen['input_sha256'] == hashes, 'Inputs differ from frozen debug review')
    for field in ('debug_review', 'forecast'):
        require(sha(root / frozen[field + '_file']) == frozen[field + '_sha256'], f'Changed {field}')
    return frozen


def validate_resume(meta, rows, phase, planned, hashes):
    require(meta['phase'] == phase and meta['jobs'] == planned and meta['input_sha256'] == hashes,
            'Resume phase, plan or input SHA differs')
    done = {key(r) for r in rows}
    require(len(done) == len(rows) and done <= {key(j) for j in planned}, 'Resume contains duplicate/foreign keys')
    return done


def source_provenance(root=None):
    root = Path(root or ROOT)
    path = root / 'deployment_manifest.json'
    if path.exists():
        source = read_json(path)
    else:
        source = {'commit': os.environ.get('LR6_SOURCE_COMMIT') or os.environ.get('GIT_COMMIT'),
                  'origin': 'environment'}
    require(isinstance(source.get('commit'), str) and bool(source['commit'].strip()),
            'Source commit required: supply deployment_manifest.json or LR6_SOURCE_COMMIT; Git is never invoked')
    return source


def progress(rows, planned):
    errors = [r['key'] for r in rows if infrastructure_error(r)]
    return {'saved': len(rows), 'planned': len(planned), 'n': len(rows),
            'successes': sum(bool(r['success']) and not infrastructure_error(r) for r in rows),
            'infrastructure_errors': len(errors), 'infrastructure_error_keys': errors}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=PHASES, required=True)
    ap.add_argument('--resume')
    ap.add_argument('--main-run', help='Completed main30, required for context/defense')
    ap.add_argument('--context-run', help='Completed context10, required for defense')
    ap.add_argument('--defense-forecast', help='Written prediction for question 6, saved before defense')
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    manifest = read_json('data/lr4_manifest.json')
    cfg = yaml.safe_load(Path('configs/experiment.yaml').read_text(encoding='utf-8'))
    ep = yaml.safe_load(Path('configs/endpoint.yaml').read_text(encoding='utf-8'))
    multi = yaml.safe_load(Path('configs/multi.yaml').read_text(encoding='utf-8'))
    hashes = input_hashes()
    frozen = verify_frozen(ROOT, hashes) if args.phase != 'debug' else None
    selection = None
    main_run = None
    if args.phase in ('context', 'defense-email-calendar'):
        require(args.main_run, '--main-run is required')
        main_run = Path(args.main_run).resolve()
        _, main_rows = validate_run(main_run, 'main', jobs(manifest, 'main'), hashes)
        selection = select_context(main_rows, manifest)
        selection.update(main_run=str(main_run), main_results_sha256=sha(main_run / 'results.jsonl'))
    if args.phase == 'defense-email-calendar':
        require(args.context_run and args.defense_forecast, 'Defense requires --context-run and --defense-forecast')
        cm, _ = validate_run(args.context_run, 'context', jobs(manifest, 'context', selection=selection), hashes)
        require(cm['selection'] == selection, 'Defense context belongs to a different main run')
        require(Path(args.defense_forecast).read_text(encoding='utf-8').strip(), 'Empty defense prediction')
    planned = jobs(manifest, args.phase, multi['architecture'], selection)
    effective, condition = effective_config(cfg, multi, args.phase)
    config = {'agent': effective, 'endpoint': ep, 'multi': condition}
    if args.resume:
        run = Path(args.resume).resolve()
        meta, rows = read_json(run / 'metadata.json'), read_rows(run / 'results.jsonl')
        done = validate_resume(meta, rows, args.phase, planned, hashes)
        require(read_json(run / 'config.json') == config and meta.get('selection') == selection, 'Resume configuration/selection differs')
        if args.phase == 'defense-email-calendar':
            require(sha(run / 'defense_forecast.md') == sha(args.defense_forecast), 'Defense forecast changed')
        meta.setdefault('resumed', []).append(now())
        meta.setdefault('resume_environments', []).append({'at': now(), 'source': source_provenance(),
                                                          'versions': versions(),
                                                          'pip_freeze': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)})
    else:
        run = ROOT / ('runs_debug' if args.phase == 'debug' else 'runs') / (time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + args.phase + '-' + secrets.token_hex(3))
        run.mkdir(parents=True)
        (run / 'results.jsonl').touch()
        rows, done = [], set()
        meta = {'phase': args.phase, 'architecture': multi['architecture'], 'status': 'running', 'started': now(),
                'input_sha256': hashes, 'jobs': planned, 'planned': len(planned), 'selection': selection,
                'source': source_provenance(), 'versions': versions()}
        dump(run / 'config.json', config)
        runtime_freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
        (run / 'requirements.txt').write_text(runtime_freeze, encoding='utf-8', newline='\n')
        meta['pip_freeze'] = runtime_freeze
        meta['runtime_pip_freeze_sha256'] = sha(run / 'requirements.txt')
        if Path('data/server_passport.json').exists():
            meta['deployment'] = read_json('data/server_passport.json')
        if frozen:
            dump(run / 'frozen.json', frozen)
        if selection:
            dump(run / 'selection.json', selection)
        if args.phase == 'defense-email-calendar':
            shutil.copy2(args.defense_forecast, run / 'defense_forecast.md')
            meta['context_run'] = str(Path(args.context_run).resolve())
            meta['defense_forecast_sha256'] = sha(run / 'defense_forecast.md')
    meta['status'] = 'running'
    dump(run / 'metadata.json', meta)
    checkpoint(run)
    print('RUN_DIR=' + str(run), flush=True)
    client = None
    try:
        pending = [job for job in planned if key(job) not in done]
        if pending:
            from agentdojo.task_suite.load_suites import get_suite
            from lr4.io import ModelClient
            suite = get_suite(cfg['benchmark_version'], 'workspace')
            client = ModelClient(ep)
            meta['server'] = client.passport()
            meta.setdefault('server_passports', []).append({'at': now(), 'passport': meta['server']})
            dump(run / 'metadata.json', meta)
            checkpoint(run)
        for job in pending:
            ident = hashlib.sha256(key(job).encode()).hexdigest()[:16]
            trace = run / 'traces' / (ident + '.jsonl')
            trace.parent.mkdir(exist_ok=True)
            if trace.exists():
                # Preserve the interrupted attempt rather than merge distinct histories.
                archived = trace.with_name(ident + '-interrupted-' + secrets.token_hex(3) + '.jsonl')
                trace.rename(archived)
                checkpoint(run, archived)
            trace.touch()
            def sink(event):
                append(trace, event)
                checkpoint(run, trace)
            agent = make_agent(client, effective, condition, sink)
            row = execute_episode(suite, agent, job, trace.relative_to(run).as_posix())
            append(run / 'results.jsonl', row)
            rows.append(row)
            stats = progress(rows, planned)
            meta.update(infrastructure_errors=stats['infrastructure_errors'],
                        infrastructure_error_keys=stats['infrastructure_error_keys'])
            dump(run / 'metadata.json', meta)
            dump(run / 'metrics.json', stats)
            checkpoint(run, trace)
            print(f"EPISODE {len(rows)}/{len(planned)} {job['task_id']} success={row['success']} error={row['error']}", flush=True)
            require(row['error'] is None and row['prompt_mismatches'] == 0 and row['query_invocations'] == 1,
                    'Episode error saved; no hidden retry. Inspect trace before resuming.')
        meta.update(status='completed', finished=now())
    except BaseException as exc:
        meta.update(status='interrupted', interrupted_at=now(), interruption=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stats = progress(rows, planned)
        meta.update(infrastructure_errors=stats['infrastructure_errors'],
                    infrastructure_error_keys=stats['infrastructure_error_keys'])
        dump(run / 'metrics.json', stats)
        dump(run / 'metadata.json', meta)
        checkpoint(run)
        if client is not None:
            client.close()
    print('SERIES_COMPLETED ' + str(run), flush=True)


if __name__ == '__main__':
    main()
