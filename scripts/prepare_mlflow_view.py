"""Create a local MLflow view with portable artifact paths; preserve the source DB."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='mlflow.db')
    ap.add_argument('--output', default='mlflow_view.db')
    args = ap.parse_args()
    source, output = ROOT / args.source, ROOT / args.output
    if not source.is_file():
        raise FileNotFoundError('Extract artifacts/lr6_artifacts.zip into the repository first')
    if output.exists():
        raise FileExistsError('View already exists; use another --output name to keep it intact')
    with closing(sqlite3.connect(f'{source.resolve().as_uri()}?mode=ro', uri=True)) as src:
        entries = src.execute('SELECT run_uuid,experiment_id FROM runs').fetchall()
        for rid, eid in entries:
            path = ROOT / 'mlruns' / str(eid) / rid / 'artifacts'
            if not path.is_dir():
                raise FileNotFoundError(path)
        with closing(sqlite3.connect(output)) as dst:
            src.backup(dst)
            for rid, eid in entries:
                path = ROOT / 'mlruns' / str(eid) / rid / 'artifacts'
                dst.execute('UPDATE runs SET artifact_uri=? WHERE run_uuid=?', (path.resolve().as_uri(), rid))
            for (eid,) in dst.execute('SELECT experiment_id FROM experiments').fetchall():
                dst.execute('UPDATE experiments SET artifact_location=? WHERE experiment_id=?',
                            ((ROOT / 'mlruns' / str(eid)).resolve().as_uri(), eid))
            dst.commit()
    print(f'Created {output.name}: {len(entries)} runs; original {source.name} unchanged')
    print(f'python -m mlflow ui --backend-store-uri sqlite:///{output.name} --port 5000')


if __name__ == '__main__':
    main()
