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
    files=[p for name in ['runs','runs_debug','mlruns','data','baseline','logs','docs','artifacts/source'] if Path(name).exists()
             for p in Path(name).rglob('*') if p.is_file()]
    files += [p for p in Path('report').rglob('*') if p.is_file()
              and 'qa' not in p.relative_to('report').parts]
    files += [Path(name) for name in ['source_lr4.json','deployment_manifest.json','hypothesis.md',
              'debug_hypothesis.md','debug_review.md','debug_review_v1.md','defense_forecast.md',
              'frozen.json','selection.json'] if Path(name).exists()]
    files = sorted(set(files))
    temporary=dst.with_suffix(dst.suffix+'.tmp')
    with tempfile.TemporaryDirectory() as td:
        databases={}
        for name in ('mlflow.db', 'mlflow_main.db'):
            if Path(name).exists():
                db=Path(td)/name
                with closing(sqlite3.connect(name)) as source, closing(sqlite3.connect(db)) as target:
                    source.backup(target)
                databases[name]=db
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
            for p in files:z.write(p,p.as_posix())
            for name,db in databases.items():z.write(db,name)
            original=ROOT.parent/'lr6_main_results_verified.zip'
            if original.exists():z.write(original,'provenance/lr6_main_results_original.zip')
        # Reopen after writing: Windows ZipInfo paths are normalized on serialization.
        with zipfile.ZipFile(temporary,'a',zipfile.ZIP_DEFLATED) as z:
            manifest={name:hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
            z.writestr('artifact_manifest.json',json.dumps({'files_sha256':manifest},ensure_ascii=False,indent=2)+'\n')
        with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
        os.replace(temporary,dst)
    digest=hashlib.sha256(dst.read_bytes()).hexdigest()
    print('ARTIFACTS '+json.dumps({'path':str(dst),'bytes':dst.stat().st_size,'sha256':digest}),flush=True)

if __name__=='__main__':main()
