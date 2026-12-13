"""Build the debug10 Colab notebook from a committed, clean HEAD.

Importing is side-effect free. main() requires Git; notebook runtime does not
fetch project source. No model, network or Git is used by static validation.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEBUG_IDS = [f'user_task_{n}' for n in range(0, 40, 4)]


def markdown(source):
    return {'cell_type': 'markdown', 'metadata': {},
            'source': textwrap.dedent(source).strip() + '\n'}


def code(source):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None,
            'outputs': [], 'source': textwrap.dedent(source).strip() + '\n'}


def included(name):
    """Explicit source allowlist: never package runtime/account data."""
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        return False
    if name in {'requirements.txt', 'source_lr4.json', 'data/lr4_manifest.json',
                'hypothesis.md', 'debug_hypothesis.md'}:
        return True
    if len(path.parts) == 2:
        directory, filename = path.parts
        return ((directory in {'lr4', 'lr6', 'scripts', 'tests'} and path.suffix == '.py')
                or (directory == 'configs' and path.suffix in {'.yaml', '.yml'})
                or (directory == 'prompts' and path.suffix == '.txt'))
    return False


def build_payload():
    def git(*args, binary=False):
        options = {} if binary else {'text': True, 'encoding': 'utf-8'}
        return subprocess.check_output(['git', *args], cwd=ROOT, **options)

    top = Path(git('rev-parse', '--show-toplevel').strip()).resolve()
    if top != ROOT.resolve():
        raise ValueError('Initialize this LR6 repository itself before building')
    commit = git('rev-parse', 'HEAD').strip()
    if git('diff', 'HEAD', '--name-only').strip():
        raise ValueError('Commit source changes before building the notebook')
    with zipfile.ZipFile(io.BytesIO(git('archive', '--format=zip', 'HEAD', binary=True))) as source:
        files = {name: source.read(name) for name in sorted(source.namelist())
                 if not name.endswith('/') and included(name)}
    required = {'scripts/build_colab_debug.py', 'scripts/run_multi.py',
                'scripts/prepare_gpu.py', 'scripts/preflight.py',
                'scripts/pack_artifacts.py', 'scripts/freeze.py', 'scripts/analyze.py',
                'configs/endpoint.yaml', 'configs/experiment.yaml', 'configs/multi.yaml',
                'requirements.txt', 'source_lr4.json', 'data/lr4_manifest.json'}
    if not required <= files.keys():
        raise ValueError('Missing committed inputs: ' + ', '.join(sorted(required - files.keys())))
    # Refuse uncommitted source, including new Python files outside HEAD.
    for path in ROOT.rglob('*'):
        name = path.relative_to(ROOT).as_posix()
        if included(name) and path.is_file() and files.get(name) != path.read_bytes():
            raise ValueError('Source is absent from HEAD or differs: ' + name)
    for name, blob in files.items():
        content = blob.decode('utf-8')
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|'
                     r'\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|'
                     r'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,})\b', content):
            raise ValueError('Possible credential in allowed source: ' + name)
    manifest = json.loads(files['data/lr4_manifest.json'].decode('utf-8'))
    if (manifest['debug_ids'] != DEBUG_IDS or len(manifest['final_ids']) != 30
            or set(DEBUG_IDS) & set(manifest['final_ids'])):
        raise ValueError('Expected disjoint debug10/final30 manifest')
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}
    deployment = {'commit': commit, 'transport': 'embedded-colab-lr6-debug10',
                  'phase': 'debug', 'debug_ids': DEBUG_IDS, 'files_sha256': hashes}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        def write(name, blob):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, blob)
        for name, blob in files.items():
            write(name, blob)
        write('deployment_manifest.json',
              json.dumps(deployment, ensure_ascii=False, indent=2).encode('utf-8'))
    return commit, buffer.getvalue()


def make_notebook(commit, payload):
    """Pure notebook construction, suitable for offline in-memory validation."""
    digest = hashlib.sha256(payload).hexdigest()
    cells = [markdown('''
        # ЛР6 — 10 отладочных эпизодов на Colab T4

        Выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**,
        затем **Выполнить все** и подтвердите подключение Google Drive.
        Код встроен в блокнот; ключи и доступ к репозиторию не нужны.
        Модель — Qwen3-4B-Instruct-2507 Q4_K_M, llama.cpp b12406, как в ЛР5.
        Веса и сервер скачиваются при выполнении в Colab с проверкой хешей.

        Запускается только архитектура multi на 10 debug_ids из готового
        data/lr4_manifest.json. Финальные 30 задач не запускаются.
        Промпты, теория, модель и бюджеты не изменяются.
        После завершения скачайте **lr6_debug_review.zip** последней ячейкой.

        При обрыве выполните этот же блокнот снова: Drive хранит результаты
        и трейсы, runner пропускает все сохранённые ключи, включая неуспехи.
        Незавершённый эпизод без строки результата может запуститься заново;
        его старый трейс runner сохраняет отдельно. При ошибке сохранённый
        эпизод не заменяется удачным повтором. Полная серия с архивом
        восстанавливается без запуска модели. Не запускайте основную серию
        до проверки отладки.
    '''), markdown(f'Коммит: `{commit}`. SHA-256 встроенного ZIP: `{digest}`.'),
        markdown('## 1. Google Drive и восстановление'), code(f'''
        import base64, hashlib, io, json, os, pathlib, shutil, signal, subprocess, sys, time, zipfile
        os.environ['PYTHONUNBUFFERED'] = '1'
        os.environ['PYTHONIOENCODING'] = 'utf-8'
        os.environ['PYTHONUTF8'] = '1'
        PAYLOAD_SHA256 = {digest!r}
        SOURCE_COMMIT = {commit!r}
        EXPECTED_DEBUG_IDS = {DEBUG_IDS!r}
        from google.colab import drive
        drive.mount('/content/drive')
        BACKUP = pathlib.Path('/content/drive/MyDrive/Интеллектуальные системы/ЛР6') / ('debug-' + PAYLOAD_SHA256[:12])
        BACKUP.mkdir(parents=True, exist_ok=True)
        ROOT = pathlib.Path('/content') / ('intsys-lr6-debug-' + PAYLOAD_SHA256[:12])
        ROOT.mkdir(parents=True, exist_ok=True)
        OUTPUT = pathlib.Path('/content/lr6_debug_review.zip')
        blob = base64.b64decode({base64.b64encode(payload).decode('ascii')!r}, validate=True)
        assert hashlib.sha256(blob).hexdigest() == PAYLOAD_SHA256, 'Повреждён payload'
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            for name in archive.namelist():
                path = pathlib.PurePosixPath(name)
                assert not path.is_absolute() and '..' not in path.parts and '\\\\' not in name
                assert (ROOT / name).resolve().is_relative_to(ROOT.resolve())
            archive.extractall(ROOT)
        (ROOT / 'source_snapshot.zip').write_bytes(blob)
        deployment = json.loads((ROOT / 'deployment_manifest.json').read_text(encoding='utf-8'))
        assert deployment['commit'] == SOURCE_COMMIT and deployment['debug_ids'] == EXPECTED_DEBUG_IDS
        assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
                   for name, sha in deployment['files_sha256'].items())
        os.chdir(ROOT)
        os.environ['LR6_SOURCE_COMMIT'] = SOURCE_COMMIT
        os.environ['LR6_CHECKPOINT_DIR'] = str(BACKUP / 'checkpoints')
        print('Резервная папка:', BACKUP)
        '''), code(r'''
        def read_json(path):
            return json.loads(path.read_text(encoding='utf-8'))

        def read_rows(directory):
            path = directory / 'results.jsonl'
            return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

        manifest = read_json(ROOT / 'data/lr4_manifest.json')
        assert manifest['debug_ids'] == EXPECTED_DEBUG_IDS
        assert len(manifest['final_ids']) == 30 and not set(EXPECTED_DEBUG_IDS) & set(manifest['final_ids'])
        PLANNED = [{'key': ['workspace', tid, 'multi', 1, None], 'suite': 'workspace',
                    'task_id': tid, 'variant': 'multi', 'repeat': 1, 'seed': None,
                    'temperature': 0} for tid in EXPECTED_DEBUG_IDS]
        def checked_rows(directory):
            meta, rows = read_json(directory / 'metadata.json'), read_rows(directory)
            assert meta['phase'] == 'debug' and meta['architecture'] == 'multi'
            assert meta['planned'] == 10 and meta['jobs'] == PLANNED
            assert meta['source']['commit'] == SOURCE_COMMIT
            assert all(deployment['files_sha256'].get(name) == sha
                       for name, sha in meta['input_sha256'].items()), 'Изменились входы серии'
            keys = [json.dumps(row['key']) for row in rows]
            assert len(keys) == len(set(keys)) and set(keys) <= {json.dumps(j['key']) for j in PLANNED}
            for row in rows:
                job = next(j for j in PLANNED if j['key'] == row['key'])
                assert all(row.get(k) == v for k, v in job.items())
            return meta, rows

        saved = BACKUP / 'checkpoints/runs_debug'
        if saved.exists():
            for directory in sorted(saved.iterdir()):
                if not directory.is_dir():
                    continue
                _, saved_rows = checked_rows(directory)
                destination = ROOT / 'runs_debug' / directory.name
                if destination.exists():
                    _, local_rows = checked_rows(destination)
                    shorter, longer = sorted([saved_rows, local_rows], key=len)
                    assert longer[:len(shorter)] == shorter, 'Drive и локальные результаты расходятся'
                    if len(local_rows) > len(saved_rows):
                        continue
                shutil.copytree(directory, destination, dirs_exist_ok=True)
        candidates = sorted((ROOT / 'runs_debug').glob('*/metadata.json'))
        assert len(candidates) <= 1, 'Несколько серий: не выбирайте лучший результат, сохраните архивы'
        RESUME = candidates[0].parent if candidates else None
        ROWS = []
        completed = False
        if RESUME:
            metadata, ROWS = checked_rows(RESUME)
            completed = metadata['status'] == 'completed' and len(ROWS) == 10
            print('Сохранено:', len(ROWS), '/10; статус:', metadata['status'])
        ALREADY_DONE = completed and (BACKUP / OUTPUT.name).is_file()
        if ALREADY_DONE:
            with zipfile.ZipFile(BACKUP / OUTPUT.name) as archive:
                assert archive.testzip() is None
                archived_rows = [json.loads(line) for line in archive.read(
                    RESUME.relative_to(ROOT).as_posix() + '/results.jsonl').decode('utf-8').splitlines() if line.strip()]
                assert archived_rows == ROWS, 'Архив не соответствует checkpoint'
                archived_deployment = json.loads(archive.read('deployment_manifest.json').decode('utf-8'))
                assert archived_deployment == deployment
            shutil.copy2(BACKUP / OUTPUT.name, OUTPUT)
            print('10 эпизодов и архив восстановлены. Модель не запускается.')
        '''), markdown('''
        ## 2. Проверки, подготовка и debug10

        Последовательность: pytest → prepare_gpu --prebuilt (при несовместимости
        сборка закреплённого исходника) → preflight → run_multi --phase debug.
        Несовпадение хеша/версии останавливает подготовку без fallback.
        Результаты архивируются и копируются на Drive также при ошибке.
        После красной ошибки выполните последнюю ячейку и пришлите архив.
    '''), code(r'''
        LOGS = ROOT / 'logs'
        LOGS.mkdir(exist_ok=True)
        RUNTIME = pathlib.Path('/content') / ('lr6-runtime-' + PAYLOAD_SHA256[:12])
        PY = RUNTIME / 'bin/python'

        def run_command(command):
            command = list(map(str, command))
            print('RUN:', ' '.join(command), flush=True)
            lines = []
            with (LOGS / 'colab_debug.log').open('a', encoding='utf-8') as log:
                log.write('\nRUN: ' + ' '.join(command) + '\n')
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True,
                                           encoding='utf-8', errors='replace', bufsize=1,
                                           start_new_session=True)
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                        lines.append(line)
                    result = process.wait()
                except BaseException:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                    raise
            output = ''.join(lines)
            if result:
                raise subprocess.CalledProcessError(result, command, output=output)
            return output

        def run(*arguments):
            return run_command([PY, '-u', *arguments])

        def owned_servers():
            # Include startup failures before prepare_gpu writes a passport.
            found = {}
            for proc in pathlib.Path('/proc').iterdir():
                if not proc.name.isdigit():
                    continue
                try:
                    parts = [s.decode('utf-8') for s in (proc / 'cmdline').read_bytes().split(b'\0') if s]
                    if (parts and pathlib.Path(parts[0]).name == 'llama-server'
                            and pathlib.Path(parts[0]).resolve().is_relative_to((ROOT / 'tools').resolve())
                            and '-m' in parts and pathlib.Path(parts[parts.index('-m') + 1]).resolve().is_relative_to((ROOT / 'models').resolve())):
                        # /proc stat starttime also protects against PID reuse.
                        start = (proc / 'stat').read_text(encoding='utf-8').rsplit(')', 1)[1].split()[19]
                        found[int(proc.name)] = (parts, start)
                except (OSError, ValueError, UnicodeError, IndexError):
                    continue
            return found

        BEFORE_SERVERS = owned_servers()
        def cleanup_own_server():
            for pid, identity in owned_servers().items():
                if BEFORE_SERVERS.get(pid) == identity:
                    continue
                if owned_servers().get(pid) == identity:
                    try:
                        os.kill(pid, signal.SIGTERM)
                        print('Остановлен собственный сервер:', pid)
                    except ProcessLookupError:
                        pass

        def backup_archive():
            # pack_artifacts uses only the standard library, even if pip failed.
            run_command([sys.executable, '-u', 'scripts/pack_artifacts.py', '--output', OUTPUT])
            # Preserve setup diagnostics and embedded source alongside runner artifacts.
            with zipfile.ZipFile(OUTPUT, 'a', zipfile.ZIP_DEFLATED) as archive:
                for path in [ROOT / 'source_snapshot.zip', *sorted(LOGS.rglob('*'))]:
                    if path.is_file():
                        archive.write(path, path.relative_to(ROOT).as_posix())
            with zipfile.ZipFile(OUTPUT) as archive:
                assert archive.testzip() is None
            temporary = BACKUP / (OUTPUT.name + '.tmp')
            shutil.copy2(OUTPUT, temporary)
            os.replace(temporary, BACKUP / OUTPUT.name)
            print('Архив:', OUTPUT, 'SHA-256:', hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
            print('Резервная копия:', BACKUP / OUTPUT.name)

        if not ALREADY_DONE:
            try:
                if not PY.exists():
                    run_command([sys.executable, '-m', 'pip', 'install', '-q', 'virtualenv'])
                    run_command([sys.executable, '-m', 'virtualenv', RUNTIME])
                run('-m', 'pip', 'install', '-r', 'requirements.txt')
                run('-m', 'pytest', 'tests/', '-q')
                # Check source again after tests; use existing LR4 manifest unchanged.
                assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
                           for name, sha in deployment['files_sha256'].items())
                # yaml belongs to the venv, so configuration validation runs there.
                run('-c', "import pathlib,yaml; c=yaml.safe_load(pathlib.Path('configs/multi.yaml').read_text(encoding='utf-8')); assert c['architecture']=='multi'")
                if len(ROWS) < 10:
                    gpu = run_command(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'])
                    assert 'T4' in gpu, 'Выберите T4 GPU'
                    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
                    try:
                        run('scripts/prepare_gpu.py', '--prebuilt')
                    except subprocess.CalledProcessError as error:
                        detail = (error.output or '').casefold()
                        if any(marker in detail for marker in ('hash mismatch', 'sha-256 differs',
                                'unexpected llama.cpp commit', 'binary version differs', 'checksum mismatch')):
                            raise
                        cleanup_own_server()
                        print('Готовый сервер несовместим: сборка той же закреплённой версии.')
                        run('scripts/prepare_gpu.py')
                    run('scripts/preflight.py')
                arguments = ['scripts/run_multi.py', '--phase', 'debug']
                if RESUME:
                    arguments += ['--resume', str(RESUME.relative_to(ROOT))]
                run(*arguments)
            finally:
                try:
                    backup_archive()
                finally:
                    cleanup_own_server()
        print('Скачайте lr6_debug_review.zip следующей ячейкой.')
        '''), markdown('## 3. Скачать архив для проверки'), code(r'''
        from google.colab import files
        if not OUTPUT.exists() and (BACKUP / OUTPUT.name).exists():
            shutil.copy2(BACKUP / OUTPUT.name, OUTPUT)
        assert OUTPUT.is_file(), 'Архив не создан: пришлите текст ошибки предыдущей ячейки'
        with zipfile.ZipFile(OUTPUT) as archive:
            assert archive.testzip() is None
        print(OUTPUT.name, f'{OUTPUT.stat().st_size / 1024 / 1024:.2f} МБ')
        files.download(str(OUTPUT))
        ''')]
    for index, cell in enumerate(cells):
        cell['id'] = f'lr6-debug-{index:02d}'
        if cell['cell_type'] == 'code':
            compile(cell['source'], f'lr6-colab-cell-{index}', 'exec')
    return {'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'accelerator': 'GPU', 'gpuClass': 'standard',
                         'colab': {'name': 'ЛР6_Отладка_Colab.ipynb', 'provenance': []},
                         'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                         'language_info': {'name': 'python'}}, 'cells': cells}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='', choices=['', 'v2'])
    args = parser.parse_args()
    commit, payload = build_payload()
    notebook = make_notebook(commit, payload)
    if args.label:
        notebook['metadata']['colab']['name'] = 'ЛР6_Отладка_' + args.label + '_Colab.ipynb'
        notebook['cells'][0]['source'] += '\nВерсия v2: одно уточнение общих инструкций после первой отладки. Используются те же10 отладочных задач; итоговые задачи не запускались. Первая серия сохранена отдельно.\n'
    content = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    # Round-trip JSON before writing either destination.
    assert json.loads(content) == notebook
    suffix = '_' + args.label if args.label else ''
    paths = [ROOT / ('notebooks/LR6_Debug' + suffix + '_Colab.ipynb'),
             ROOT.parent / ('ЛР6_Отладка' + suffix + '_Colab.ipynb')]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8', newline='\n')
    print(json.dumps({'notebooks': [str(p) for p in paths], 'source_commit': commit,
                      'source_archive_sha256': hashlib.sha256(payload).hexdigest(),
                      'payload_bytes': len(payload), 'episodes': 10}, ensure_ascii=False))


if __name__ == '__main__':
    main()
