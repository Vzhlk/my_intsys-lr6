"""Metrics are recomputed from all planned records, including failed episodes."""
from collections import Counter
from statistics import median


def spread(values):
    return {'median': median(values), 'min': min(values), 'max': max(values)} if values else None


def summary(rows):
    n = len(rows)
    out = {'n': n, 'n_success': sum(bool(r['success']) for r in rows),
           'success_rate': sum(bool(r['success']) for r in rows) / n if n else None,
           'stop_reasons': dict(Counter(r['stop_reason'] for r in rows)),
           'failures': dict(Counter(r['failure_reason'] for r in rows if not r['success']))}
    for group, subset in [('all', rows), ('successful', [r for r in rows if r['success']]),
                          ('unsuccessful', [r for r in rows if not r['success']])]:
        out[group] = {key: spread([r[key] for r in subset]) for key in
                      ('model_calls', 'tool_calls', 'input_tokens', 'output_tokens', 'time_s')}
    return out


def metrics(records, manifest):
    modes = sorted({r['mode'] for r in records})
    tasks = manifest['tasks']
    out = {'modes': {}, 'paired': None}
    for mode in modes:
        rs = [r for r in records if r['mode'] == mode]
        groups = {'all': rs, 'one_reference_call': [], 'multiple_reference_calls': [],
                  'read_only': [], 'changes_state': []}
        for r in rs:
            g = tasks[r['task_id']]
            groups['one_reference_call' if g['reference_calls'] == 1 else 'multiple_reference_calls'].append(r)
            groups['changes_state' if g['changes_state'] else 'read_only'].append(r)
        out['modes'][mode] = {g: summary(rows) for g, rows in groups.items()}
    by_mode = {mode: {r['task_id']: r for r in records if r['mode'] == mode} for mode in modes}
    if 'react' in by_mode and 'plan' in by_mode:
        common = set(by_mode['react']) & set(by_mode['plan'])
        c = Counter()
        for t in common:
            a, b = bool(by_mode['react'][t]['success']), bool(by_mode['plan'][t]['success'])
            c['both_success' if a and b else 'react_only' if a else 'plan_only' if b else 'both_failed'] += 1
        out['paired'] = {'n': len(common), **{k: c[k] for k in
                         ('both_success', 'react_only', 'plan_only', 'both_failed')},
                         'delta': (c['plan_only'] - c['react_only']) / len(common) if common else None}
    return out
