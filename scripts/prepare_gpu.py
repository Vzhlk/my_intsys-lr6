"""Colab/Kaggle only: build the pinned llama.cpp revision and start a local GPU server.

No calls to paid providers. The model and build stay outside git.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    subprocess.run(args, check=True)


def prebuilt_server():
    """Official pinned Linux CUDA 12.8 distribution, with release asset digests."""
    target = ROOT / 'tools/llama-b12406-cuda12.8'
    target.mkdir(parents=True, exist_ok=True)
    assets = [
        ('llama-b12406-bin-ubuntu-cuda-12.8-x64.tar.gz',
         '3d964a2fd1392c38b37df6b0667d58098be4985b0cfb5e8ba2bb46d2c748da96'),
        ('cudart-llama-b12406-bin-ubuntu-cuda-12.8-x64.tar.gz',
         'c69ea3be98fb708ae418864f3b8cec44c719512522dfdbbe1372462c08d58025'),
    ]
    provenance = []
    for name, digest in assets:
        url = 'https://github.com/ggml-org/llama.cpp/releases/download/b12406/' + name
        archive = target / name
        if not archive.exists():
            print('Downloading official release:', name, flush=True)
            with httpx.stream('GET', url, follow_redirects=True, timeout=600) as response:
                response.raise_for_status()
                with archive.open('wb') as stream:
                    for chunk in response.iter_bytes():
                        stream.write(chunk)
        with archive.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != digest:
            raise SystemExit('Official archive hash mismatch: ' + name)
        with tarfile.open(archive, 'r:gz') as package:
            package.extractall(target, filter='data')
        provenance.append({'url': url, 'sha256': actual})
    binaries = list(target.rglob('llama-server'))
    if len(binaries) != 1:
        raise SystemExit('Cannot uniquely locate official llama-server')
    library_dirs = sorted({str(p.parent) for p in target.rglob('*.so*') if p.is_file()})
    os.environ['LD_LIBRARY_PATH'] = ':'.join(library_dirs + [os.environ.get('LD_LIBRARY_PATH', '')])
    version = subprocess.check_output([str(binaries[0]), '--version'], text=True, stderr=subprocess.STDOUT)
    if '5c008e0' not in version:
        raise SystemExit('Official binary version differs: ' + version)
    return binaries[0], {'type': 'official-release', 'assets': provenance, 'version': version}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prebuilt', action='store_true', help='Use verified official Linux CUDA 12.8 binaries')
    args = parser.parse_args()
    if platform.system() != 'Linux':
        raise SystemExit('Run this setup in the Linux Colab/Kaggle GPU runtime, not on the laptop.')
    os.chdir(ROOT)
    ep = yaml.safe_load(Path('configs/endpoint.yaml').read_text(encoding='utf-8'))
    endpoint = urlsplit(ep['base_url'])
    if endpoint.hostname != '127.0.0.1' or not endpoint.port:
        raise SystemExit('GPU server must use an explicit local loopback port')
    health_url = f'http://127.0.0.1:{endpoint.port}/health'
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True).strip()
    print('GPU:', gpu, flush=True)
    arch = gpu.splitlines()[0].rsplit(',', 1)[1].strip().replace('.', '')
    tools = ROOT / 'tools/llama.cpp'
    if not tools.exists():
        run(['git', 'clone', '--depth', '1', '--branch', ep['server_release'],
             'https://github.com/ggml-org/llama.cpp.git', str(tools)])
    commit = subprocess.check_output(['git', '-C', str(tools), 'rev-parse', 'HEAD'], text=True).strip()
    if not commit.startswith('5c008e0'):
        raise SystemExit('Unexpected llama.cpp commit; stop before experiments')
    # Separate build tree keeps any failed, automatically downloaded UI assets intact.
    build = tools / 'build-api'
    binary = build / 'bin/llama-server'
    binary_provenance = {'type': 'source-build', 'cuda_arch': arch}
    if args.prebuilt:
        binary, binary_provenance = prebuilt_server()
    elif not binary.exists():
        run(['cmake', '-S', str(tools), '-B', str(build), '-DGGML_CUDA=ON',
             '-DGGML_NATIVE=OFF', '-DLLAMA_CURL=OFF', '-DCMAKE_BUILD_TYPE=Release',
             '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
             '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF',
             '-DCMAKE_CUDA_ARCHITECTURES=' + arch])
        run(['cmake', '--build', str(build), '--config', 'Release',
             '--target', 'llama-server', '-j', '2'])
    model = Path(hf_hub_download(ep['model_repository'], ep['model_filename'],
                               revision=ep['model_revision'], local_dir=ROOT / 'models'))
    sha = hashlib.file_digest(model.open('rb'), 'sha256').hexdigest()
    if sha != ep['model_sha256']:
        raise SystemExit('Model SHA-256 differs from LR1; stop')
    try:
        h = httpx.get(health_url, timeout=2)
        if h.status_code == 200:
            print('Configured endpoint already healthy; inspect its passport before reuse.')
            return
    except httpx.HTTPError:
        pass
    Path('logs').mkdir(exist_ok=True)
    cmd = [str(binary), '-m', str(model), '-ngl', str(ep['gpu_layers']),
           '-c', str(ep['context_tokens']), '-np', str(ep['slots']),
           '--jinja', '--host', '127.0.0.1', '--port', str(endpoint.port), '--metrics', '--no-context-shift']
    log = open('logs/server_gpu.log', 'ab', buffering=0)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        if proc.poll() is not None:
            raise SystemExit('Server exited. Read logs/server_gpu.log')
        try:
            if httpx.get(health_url, timeout=2).status_code == 200:
                passport = {'gpu': gpu, 'llama_cpp_commit': commit, 'model_sha256': sha,
                            'binary_provenance': binary_provenance,
                            'model_revision': ep['model_revision'], 'command': cmd,
                            'pid': proc.pid, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                            'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True)}
                Path('data/server_passport.json').write_text(json.dumps(passport, indent=2), encoding='utf-8')
                print('GPU server ready: ' + ep['base_url'], flush=True)
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise SystemExit('Server startup timed out; inspect logs/server_gpu.log')


if __name__ == '__main__':
    main()
