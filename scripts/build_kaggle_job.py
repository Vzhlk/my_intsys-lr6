"""Uploadable private job with a reviewed git snapshot; credentials stay local."""
import argparse
import base64
import hashlib
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--owner',required=True)
    ap.add_argument('--phase',choices=['debug','main'],required=True);args=ap.parse_args()
    assert not subprocess.check_output(['git','status','--porcelain'],text=True),'Commit reviewed source before packaging'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    committed=zipfile.ZipFile(io.BytesIO(subprocess.check_output(['git','archive','--format=zip','HEAD'])))
    files=[n for n in committed.namelist() if not n.endswith('/') and
           not n.startswith(('results/','report/','artifacts/','docs/','notebooks/'))]
    assert all(not n.endswith(('.key','.env')) and 'access_token' not in n for n in files)
    hashes={n:hashlib.sha256(committed.read(n)).hexdigest() for n in files}
    deployment={'commit':commit,'files_sha256':hashes}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for n in files:z.writestr(n,committed.read(n))
        z.writestr('deployment_manifest.json',json.dumps(deployment))
    payload=base64.b64encode(buf.getvalue()).decode()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    phase=args.phase
    boot=f'''# Reviewed source commit: {commit}. No API credentials embedded.
import base64,hashlib,io,json,os,pathlib,subprocess,sys,zipfile,signal
ROOT=pathlib.Path('/kaggle/temp/intsys-lr6');ROOT.mkdir(parents=True,exist_ok=True)
OUTPUT=pathlib.Path('/kaggle/working');OUTPUT.mkdir(exist_ok=True)
PAYLOAD='{payload}'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as z:
    for name in z.namelist():
        p=pathlib.PurePosixPath(name);assert not p.is_absolute() and '..' not in p.parts
    z.extractall(ROOT)
os.chdir(ROOT)
manifest=json.loads((ROOT/'deployment_manifest.json').read_text())
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in manifest['files_sha256'].items())
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['PYTHONUNBUFFERED']='1'
os.environ['LR6_CHECKPOINT_DIR']=str(OUTPUT/'checkpoints')
assert subprocess.run(['nvidia-smi'],capture_output=True).returncode==0,'No GPU: do not run on CPU'
RUNTIME=pathlib.Path('/kaggle/temp/lr6-runtime');PY=RUNTIME/'bin/python'
subprocess.run([sys.executable,'-m','pip','install','-q','virtualenv'],check=True)
subprocess.run([sys.executable,'-m','virtualenv',str(RUNTIME)],check=True)
subprocess.run([str(PY),'-m','pip','install','-r','requirements.txt'],check=True)
def run(*a):
    print('RUN',*a,flush=True)
    subprocess.run([str(PY),'-u',*a],check=True)
try:
    run('-m','pytest','tests/','-q')
    run('scripts/prepare_gpu.py','--prebuilt')
    run('scripts/preflight.py')
    run('scripts/run_multi.py','--phase','{phase}')
    if '{phase}'=='main':
        def completed(phase_name):
            candidates=[p for p in (ROOT/'runs').iterdir() if (p/'metadata.json').exists() and json.loads((p/'metadata.json').read_text()).get('phase')==phase_name and json.loads((p/'metadata.json').read_text()).get('status')=='completed']
            assert len(candidates)==1,(phase_name,candidates)
            return str(candidates[0])
        main_run=completed('main')
        run('scripts/run_multi.py','--phase','context','--main-run',main_run)
        context_run=completed('context')
        run('scripts/run_multi.py','--phase','defense-email-calendar','--main-run',main_run,'--context-run',context_run,'--defense-forecast','defense_forecast.md')
finally:
    run('scripts/pack_artifacts.py','--output',str(OUTPUT/'lr6_artifacts.zip'))
    p=ROOT/'data/server_passport.json'
    if p.exists():
        passport=json.loads(p.read_text());pid=passport['pid'];cmd=pathlib.Path(f'/proc/{{pid}}/cmdline')
        if cmd.exists() and cmd.read_bytes().decode().rstrip('\\0').split('\\0')==passport['command']:
            os.kill(pid,signal.SIGTERM)
print('LR6_JOB_COMPLETED {phase}',flush=True)
'''
    (out/'run.py').write_text(boot,encoding='utf-8',newline='\n')
    slug='intsys-lr6-'+phase
    meta={'id':args.owner+'/'+slug,'title':slug,'code_file':'run.py','language':'python','kernel_type':'script',
          'is_private':True,'enable_gpu':True,'enable_internet':True,'machine_shape':'NvidiaTeslaT4',
          'dataset_sources':[],'kernel_sources':[],'competition_sources':[]}
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (out/'deployment_manifest.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
    print(json.dumps({'job_folder':str(out),'source_commit':commit,'payload_bytes':len(buf.getvalue()),'reference':meta['id']}))

if __name__=='__main__':main()
