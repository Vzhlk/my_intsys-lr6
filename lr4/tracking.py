"""Run metadata, git provenance, immediate records and MLflow archive."""
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def clean_commit():
    if git('status', '--porcelain'):
        raise RuntimeError('Final run requires a clean git tree; use --debug for development')
    return git('rev-parse', 'HEAD')


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append(path, obj):
    with Path(path).open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')
        f.flush()


def versions():
    return {'python': platform.python_version(), 'platform': platform.platform(),
            **{lib: version(lib) for lib in ['agentdojo', 'openai', 'mlflow', 'pydantic', 'httpx', 'pyyaml']}}


def log_mlflow(path, config, meta, result):
    import mlflow
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    mlflow.set_experiment('lr4_debug' if meta['debug'] else 'lr4')
    with mlflow.start_run(run_name=path.name):
        mlflow.set_tags({'commit': meta['commit'], 'series': meta['series'], 'debug': str(meta['debug'])})
        mlflow.log_params({'model': config['endpoint']['model'], 'temperature': config['experiment']['temperature'],
                           'planned': meta['planned'], 'benchmark_version': config['experiment']['benchmark_version'],
                           'max_model_calls': config['experiment']['max_model_calls'],
                           'max_tool_calls': config['experiment']['max_tool_calls']})
        for mode, groups in result['modes'].items():
            mlflow.log_metric(mode + '.success_rate', groups['all']['success_rate'])
        mlflow.log_artifacts(str(path))
