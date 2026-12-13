"""Register a completed saved LR6 phase in MLflow, without model requests.

This derived tracking step does not modify frozen experimental code or results.
It is safe to invoke after resume: a matching result SHA in the same store is
logged once. A new runtime/store can reconstruct tracking from saved episodes.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_multi import dump, key, read_json, read_rows, require, sha
from analyze import summary, verify_trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
    run = Path(args.run).resolve()
    meta = read_json(run / 'metadata.json')
    rows = read_rows(run / 'results.jsonl')
    require(meta['status'] == 'completed', 'Tracking requires a completed phase')
    require(meta['phase'] in ('debug', 'main', 'context', 'defense-email-calendar'), 'Unknown phase')
    require(len(rows) == meta['planned'] == len(meta['jobs']), 'Incomplete phase')
    require(len({key(row) for row in rows}) == len(rows)
            and {key(row) for row in rows} == {key(job) for job in meta['jobs']}, 'Different or repeated episode keys')
    enriched = [verify_trace(run, row)[0] for row in rows]
    stats = summary(enriched)
    digest = sha(run / 'results.jsonl')
    config = read_json(run / 'config.json')
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    experiment = 'lr6_debug' if meta['phase'] == 'debug' else 'lr6'
    mlflow.set_experiment(experiment)
    registry_path = ROOT / 'data/mlflow_registry.json'
    registry = read_json(registry_path) if registry_path.exists() else {}
    previous = registry.get(digest)
    if previous:
        try:
            recorded = MlflowClient().get_run(previous['run_id'])
        except mlflow.exceptions.MlflowException:
            recorded = None
        if recorded and recorded.info.status == 'FINISHED' and recorded.data.tags.get('results_sha256') == digest:
            print('MLFLOW_ALREADY_REGISTERED', previous['run_id'], run.name)
            return
    with mlflow.start_run(run_name=run.name) as active:
        mlflow.set_tags({'phase': meta['phase'], 'source_commit': meta['source']['commit'],
                         'results_sha256': digest, 'tracking_source': 'completed saved episodes; no new model calls',
                         'architecture': meta.get('architecture', 'multi')})
        agent = config['agent']
        mlflow.log_params({'episodes': len(rows), 'model': config['endpoint']['model'],
                           'max_model_calls': agent['max_model_calls'],
                           'max_tool_calls': agent['max_tool_calls'],
                           'temperature': agent['temperature'],
                           'context_tokens': agent['context_tokens'],
                           'full_query_to_worker': config['multi'].get('full_query_to_worker', False)})
        mlflow.log_metrics({'successes': stats['successes'], 'success_rate': stats['success_rate'],
                            'infrastructure_errors': stats['infrastructure_errors'],
                            'max_input_tokens_median': stats['per_episode_max_input_tokens']['median'],
                            'max_input_tokens_max': stats['per_episode_max_input_tokens']['max']})
        for name, values in stats['costs'].items():
            for statistic, value in values.items():
                mlflow.log_metric(name + '.' + statistic, value)
        for role, values in stats['role_calls'].items():
            mlflow.log_metric('role.' + role + '.model_calls', values['total'])
        mlflow.log_artifacts(str(run))
        registry[digest] = {'run_id': active.info.run_id, 'phase': meta['phase'],
                            'saved_run': run.name, 'results_sha256': digest,
                            'source_commit': meta['source']['commit'], 'new_model_calls': 0}
    dump(registry_path, registry)
    print('MLFLOW_REGISTERED', registry[digest]['run_id'], run.name)


if __name__ == '__main__':
    main()
