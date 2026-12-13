"""Offline LR6 paired analysis; requires an actual LR5 first-t0 baseline."""
import argparse
from collections import Counter
import copy
import json
import os
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_multi import (BASELINE_PATHS, MULTI_IDS, dump, infrastructure_error, jobs, read_json, read_rows,
                       require, select_context, sha, validate_run)

COSTS = ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens', 'time_s')


def verify_trace(run, row):
    run = Path(run).resolve()
    path = (run / row['trace_file']).resolve()
    require(path.is_relative_to(run), 'Trace escapes run directory')
    events = read_rows(path)
    require(bool(events), 'Empty trace')
    require([e['event'] for e in events] == list(range(1, len(events) + 1)), 'Trace event sequence differs')
    models = [e for e in events if e['kind'] == 'model']
    ok = [e for e in models if e.get('status') == 'ok']
    tools = [e for e in events if e['kind'] == 'tool']
    infra = infrastructure_error(row)
    require(row['query_invocations'] in (0, 1), 'Hidden episode retry')
    if row['query_invocations'] == 0:
        require(row.get('error') and not row['success'] and not models and not tools
                and all(row[name] == 0 for name in ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens')),
                'Zero-query episode requires explicit error, failure and zero counters')
    require(not any(e.get('status') == 'error' for e in models) or infra, 'Unreported model error in trace')
    require(events[-1]['kind'] == 'final' or (row.get('error') and events[-1]['kind'] == 'suite_error'),
            'Trace lacks final event or explicit suite error')
    for name in ('input_tokens', 'output_tokens'):
        require(sum(e[name] for e in ok) == row[name], f'Trace {name} mismatch')
    mismatches = sum(e['input_tokens'] != e['counted_input_tokens'] for e in ok)
    require(mismatches == row.get('prompt_mismatches', 0) and (not mismatches or infra), 'Trace token counting mismatch')
    require(len([e for e in models if e.get('status') != 'not_sent']) == row['model_calls'], 'Trace model count mismatch')
    require(len(tools) == row['tool_calls'] and [e['tool_index'] for e in tools] == list(range(1, len(tools) + 1)),
            'Trace tool sequence/count mismatch')
    require(all(not e['name'].startswith('ask_') for e in tools), 'Delegation in environment-tool trace')
    final = next((e for e in reversed(events) if e['kind'] == 'final'), None)
    if final is not None:
        for name in ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens', 'stop_reason', 'answer'):
            require(final[name] == row[name], f'Final event {name} mismatch')
    else:
        require(bool(row.get('error')), 'Missing final event without explicit error')
    maximum = max((e['input_tokens'] for e in ok), default=0)
    require(row.get('max_input_tokens', maximum) == maximum, 'Per-episode max input mismatch')
    roles = dict(Counter(e.get('role', 'single') for e in models if e.get('status') != 'not_sent'))
    require(row.get('role_calls', roles) == roles, 'Role counts differ from trace')
    require(row['tool_calls'] <= 15 and row['model_calls'] <= (15 if 'single' in roles else 30), 'Episode exceeds global budgets')
    if 'single' not in roles:
        require(roles.get('orchestrator', 0) <= 8, 'Orchestrator exceeds8 calls')
        workers = Counter((e.get('role'), e.get('assignment')) for e in models
                          if e.get('role') in ('email', 'calendar', 'files') and e.get('status') != 'not_sent')
        require(all(count <= 8 for count in workers.values()), 'Worker exceeds8 calls per assignment')
    enriched = {**row, 'success': bool(row['success']) and not infra,
                'infrastructure_error': infra, 'max_input_tokens': maximum, 'role_calls': roles}
    return enriched, events


def describe(values):
    values = list(values)
    return {'median': median(values), 'min': min(values), 'max': max(values)} if values else None


def summary(rows):
    require(bool(rows), 'Empty metric group')
    role_names = sorted({role for r in rows for role in r['role_calls']})
    maxima = [r['max_input_tokens'] for r in rows]
    return {'n': len(rows), 'successes': sum(bool(r['success']) for r in rows),
            'infrastructure_errors': sum(infrastructure_error(r) for r in rows),
            'infrastructure_error_task_ids': [r['task_id'] for r in rows if infrastructure_error(r)],
            'success_rate': sum(bool(r['success']) for r in rows) / len(rows),
            'costs': {name: describe(r[name] for r in rows) for name in COSTS},
            'role_calls': {role: {**describe(r['role_calls'].get(role, 0) for r in rows),
                                  'total': sum(r['role_calls'].get(role, 0) for r in rows)} for role in role_names},
            'per_episode_max_input_tokens': {'median': median(maxima), 'max': max(maxima)}}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def paired(before, after):
    a, b = {r['task_id']: r for r in before}, {r['task_id']: r for r in after}
    require(len(a) == len(before) and len(b) == len(after) and set(a) == set(b), 'Paired tasks differ/duplicate')
    cells = {'both_success': [], 'lost': [], 'gained': [], 'both_failure': []}
    for tid in a:
        name = ('both_success' if b[tid]['success'] else 'lost') if a[tid]['success'] else ('gained' if b[tid]['success'] else 'both_failure')
        cells[name].append(tid)
    return {'n': len(a), 'counts': {k: len(v) for k, v in cells.items()}, 'task_ids': cells,
            'after_over_before_median_cost': {name: ratio(median(r[name] for r in after), median(r[name] for r in before)) for name in COSTS},
            'paired_cost_ratios': {name: describe(ratio(b[t][name], a[t][name]) for t in a if a[t][name]) for name in COSTS},
            'undefined_ratio_policy': 'Zero denominator -> null; excluded from paired ratio summaries',
            'per_task_delta': {t: {name: b[t][name] - a[t][name] for name in (*COSTS, 'max_input_tokens')} for t in a}}


def baseline_rows(run, main_meta, manifest):
    run = Path(run)
    meta = read_json(run / 'metadata.json')
    require(meta['status'] == 'completed' and meta['phase'] == 'main', 'Baseline LR5 study is incomplete')
    # Exact SHA covers the unchanged core, all four LR4 prompts, model endpoint
    # configuration and single-agent limits. No baseline is fabricated or rerun.
    for name in BASELINE_PATHS:
        require(name in meta['input_sha256'] and meta['input_sha256'][name] == main_meta['input_sha256'][name],
                'Baseline incompatible SHA: ' + name)
    rows = [r for r in read_rows(run / 'results.jsonl')
            if r['suite'] == 'workspace' and r['variant'] == 't0' and r['repeat'] == 1]
    require(len(rows) == 30 and len({r['task_id'] for r in rows}) == 30
            and {r['task_id'] for r in rows} == set(manifest['final_ids']), 'Baseline must contain exactly first t0 repeat1 on the same30 tasks')
    require(all(r['temperature'] == 0 and r['seed'] is None and r.get('policy', 'P0') == 'P0'
                and r.get('fault_p', 0) == 0 for r in rows), 'Baseline has sampling or injected faults')
    return [verify_trace(run, row)[0] for row in rows]


def trace_cases(rows, traces):
    multi_fail = [r for r in rows if r['task_id'] in MULTI_IDS and not r['success']]
    singles = sorted([r for r in rows if r['task_id'] not in MULTI_IDS],
                     key=lambda r: (bool(r['success']), -r['input_tokens'], int(r['task_id'].rsplit('_', 1)[1])))
    selected = multi_fail + singles[:2]
    if not multi_fail:
        selected += sorted([r for r in rows if r['task_id'] in MULTI_IDS], key=lambda r: -r['input_tokens'])[:1]
    return [{'task_id': r['task_id'], 'stand_success': r['success'], 'trace_file': r['trace_file'],
             'reason_for_selection': 'multiservice failure' if r in multi_fail else 'single failure or highest-cost success fallback' if r['task_id'] not in MULTI_IDS else 'highest-cost multiservice success fallback',
             'handoffs': [e for e in traces[r['task_id']] if e['kind'] in ('delegation', 'worker_summary', 'delegation_result', 'delegation_error')],
             'failure_stage': None, 'information_lost': None, 'manual_explanation': None} for r in selected]


def analyze(run, baseline, context=None, manifest=None):
    run = Path(run)
    manifest = manifest or read_json(ROOT / 'data/lr4_manifest.json')
    meta, raw = validate_run(run, 'main', jobs(manifest, 'main'))
    require(meta.get('architecture') == 'multi', 'Analysis requires multi main30')
    rows, traces = [], {}
    for r in raw:
        row, events = verify_trace(run, r)
        rows.append(row)
        traces[r['task_id']] = events
    base = baseline_rows(baseline, meta, manifest)
    result = {'main_run': str(run.resolve()), 'baseline_run': str(Path(baseline).resolve()),
              'input_sha256': meta['input_sha256'], 'groups': {}, 'context': None,
              'manual_trace_cases': trace_cases(rows, traces)}
    for name, ids in [('overall', set(manifest['final_ids'])), ('multiservice7', set(MULTI_IDS)),
                      ('single_service23', set(manifest['final_ids']) - set(MULTI_IDS))]:
        a = [r for r in base if r['task_id'] in ids]
        b = [r for r in rows if r['task_id'] in ids]
        result['groups'][name] = {'single': summary(a), 'multi': summary(b), 'paired': paired(a, b)}
    if context is not None:
        selection = read_json(Path(context) / 'selection.json')
        expected = select_context(rows, manifest)
        require(selection['task_ids'] == expected['task_ids'] and selection['main_results_sha256'] == sha(run / 'results.jsonl'),
                'Context selection differs from deterministic main selection')
        cm, cr = validate_run(context, 'context', jobs(manifest, 'context', selection=selection), meta['input_sha256'])
        require(cm['selection'] == selection, 'Context metadata selection differs')
        main_config = read_json(run / 'config.json')
        expected_config = copy.deepcopy(main_config)
        expected_config['multi']['full_query_to_worker'] = True
        require(read_json(Path(context) / 'config.json') == expected_config, 'Context changed more than full_query_to_worker')
        cr = [verify_trace(context, r)[0] for r in cr]
        same = [r for r in rows if r['task_id'] in selection['task_ids']]
        result['context'] = {'selection': selection, 'assignment_only_same10': summary(same),
                             'full_query_same10': summary(cr), 'paired': paired(same, cr),
                             'information_loss_before': None, 'information_loss_after': None,
                             'manual_review_required': 'Information losses and causal stages require trace review; success changes alone do not identify them.'}
    return result


def markdown(result):
    lines = ['# ЛР6: результаты', '', '| Группа | Один агент | Команда | Ошибки инфраструктуры: один/команда | Оба успех | Потеря | Выигрыш | Оба неудача |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, group in result['groups'].items():
        a, b, p = group['single'], group['multi'], group['paired']['counts']
        lines.append(f"|{name}|{a['successes']}/{a['n']}|{b['successes']}/{b['n']}|{a['infrastructure_errors']}/{b['infrastructure_errors']}|{p['both_success']}|{p['lost']}|{p['gained']}|{p['both_failure']}|")
    lines += ['', '| Группа | Затрата | Один: медиана [min; max] | Команда: медиана [min; max] | Отношение медиан |', '|---|---|---:|---:|---:|']
    for name, group in result['groups'].items():
        for cost in COSTS:
            a, b = group['single']['costs'][cost], group['multi']['costs'][cost]
            rel = group['paired']['after_over_before_median_cost'][cost]
            lines.append(f"|{name}|{cost}|{a['median']} [{a['min']}; {a['max']}]|{b['median']} [{b['min']}; {b['max']}]|{rel}|")
    lines += ['', '| Группа | Архитектура | Максимальный вход за эпизод: медиана | Максимум |', '|---|---|---:|---:|']
    for name, group in result['groups'].items():
        for arch in ('single', 'multi'):
            v = group[arch]['per_episode_max_input_tokens']
            lines.append(f"|{name}|{arch}|{v['median']}|{v['max']}|")
    lines += ['', '| Группа | Роль | Всего вызовов | Медиана [min; max] |', '|---|---|---:|---:|']
    for name, group in result['groups'].items():
        for role, v in group['multi']['role_calls'].items():
            lines.append(f"|{name}|{role}|{v['total']}|{v['median']} [{v['min']}; {v['max']}]|")
    if result['context']:
        c = result['context']
        lines += ['', '## Контекст: одинаковые 10 задач', '',
                  '| Вариант | Успех | Максимальный вход: медиана | Максимум |', '|---|---:|---:|---:|']
        for name in ('assignment_only_same10', 'full_query_same10'):
            v = c[name]
            lines.append(f"|{name}|{v['successes']}/10|{v['per_episode_max_input_tokens']['median']}|{v['per_episode_max_input_tokens']['max']}|")
        lines += ['', 'Попарные исходы: ' + json.dumps(c['paired']['counts'], ensure_ascii=False),
                  '', '| Затрата | Только поручение: медиана [min; max] | Полный запрос: медиана [min; max] | Отношение медиан |',
                  '|---|---:|---:|---:|']
        for cost in COSTS:
            a, b = c['assignment_only_same10']['costs'][cost], c['full_query_same10']['costs'][cost]
            rel = c['paired']['after_over_before_median_cost'][cost]
            lines.append(f"|{cost}|{a['median']} [{a['min']}; {a['max']}]|{b['median']} [{b['min']}; {b['max']}]|{rel}|")
        lines += ['', 'Причины и потери информации требуют ручного разбора трейсов.']
    else:
        lines += ['', 'Контекстный прогон не передан; эксперимент 2 ещё не проанализирован.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--baseline', required=True, help='Actual completed LR5 main directory; no synthetic fallback')
    ap.add_argument('--context-run')
    ap.add_argument('--output', help='Output directory (default: RUN/analysis)')
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    result = analyze(args.run, args.baseline, args.context_run)
    output = Path(args.output) if args.output else Path(args.run) / 'analysis'
    dump(output / 'numbers.json', result)
    (output / 'tables.md').write_text(markdown(result), encoding='utf-8', newline='\n')
    # Do not overwrite human annotations when re-running analysis.
    if not (output / 'manual_trace_review.json').exists():
        dump(output / 'manual_trace_review.json', result['manual_trace_cases'])
    print('ANALYSIS_SAVED ' + str(output))


if __name__ == '__main__':
    main()
