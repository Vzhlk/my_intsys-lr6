"""Consistent transfer snapshot; never include weights, venv or credentials."""
import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    os.chdir(ROOT)
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='lr6_artifacts.zip');args=ap.parse_args()
    dst=Path(args.output).resolve();dst.parent.mkdir(parents=True,exist_ok=True)
    files=[p for name in ['runs','runs_debug','mlruns','data'] if Path(name).exists()
             for p in Path(name).rglob('*') if p.is_file()]
    files += [Path(name) for name in ['source_lr4.json','deployment_manifest.json','hypothesis.md',
              'debug_hypothesis.md','debug_review.md','frozen.json','selection.json'] if Path(name).exists()]
    temporary=dst.with_suffix(dst.suffix+'.tmp')
    with tempfile.TemporaryDirectory() as td:
        db=Path(td)/'mlflow.db'
        if Path('mlflow.db').exists():
            with closing(sqlite3.connect('mlflow.db')) as source, closing(sqlite3.connect(db)) as target:
                source.backup(target)
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
            for p in files:z.write(p,p.as_posix())
            if db.exists():z.write(db,'mlflow.db')
        with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
        os.replace(temporary,dst)
    digest=hashlib.sha256(dst.read_bytes()).hexdigest()
    print('ARTIFACTS '+json.dumps({'path':str(dst),'bytes':dst.stat().st_size,'sha256':digest}),flush=True)

if __name__=='__main__':main()
