"""Package frozen LR6 v2 as a self-contained Colab main30/context10/defense1.

main() requires a clean committed HEAD and frozen.json. make_notebook(commit,
payload) is pure and can be compiled/checked offline without running Git or a
model. The debug builder, runner, source core and prompts are never modified.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import textwrap
import types
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = {'frozen.json', 'debug_review.md', 'hypothesis.md', 'defense_forecast.md'}
PHASES = {'main': 30, 'context': 10, 'defense-email-calendar': 1}


def load_debug_builder():
    # Read-only reuse, including during pure notebook construction: no pycache.
    path = ROOT / 'scripts/build_colab_debug.py'
    module = types.ModuleType('lr6_debug_builder_for_main')
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), module.__dict__)
    return module


def core_paths(names):
    """The same input set as run_multi.input_hashes, without its dependencies."""
    paths = {f'lr4/{n}.py' for n in ('agent', 'io', 'metrics', 'tracking')}
    paths |= {f'prompts/{n}.txt' for n in ('system', 'plan', 'step', 'answer')}
    paths |= {'configs/endpoint.yaml', 'configs/experiment.yaml', 'configs/multi.yaml',
              'data/lr4_manifest.json', 'source_lr4.json', 'scripts/run_multi.py',
              'scripts/freeze.py', 'scripts/analyze.py', 'prompts/orchestrator.txt',
              'prompts/worker.txt', 'requirements.txt'}
    paths |= {n for n in names if n.startswith('lr6/') and n.endswith('.py')
              and len(Path(n).parts) == 2}
    return paths


def build_payload():
    # Fail before any Git operation if the coordinator has not frozen v2 yet.
    for name in sorted(DOCUMENTS):
        if not (ROOT / name).is_file():
            raise ValueError('Freeze and commit reviewed v2 first; missing ' + name)
    debug = load_debug_builder()

    def included(name):
        return name in DOCUMENTS or debug.included(name)

    def git(*args, binary=False):
        kwargs = {} if binary else {'text': True, 'encoding': 'utf-8'}
        return subprocess.check_output(['git', *args], cwd=ROOT, **kwargs)

    if Path(git('rev-parse', '--show-toplevel').strip()).resolve() != ROOT.resolve():
        raise ValueError('Expected the LR6 repository itself')
    commit = git('rev-parse', 'HEAD').strip()
    if git('diff', 'HEAD', '--name-only').strip():
        raise ValueError('Commit main deployment source and frozen documents first')
    with zipfile.ZipFile(io.BytesIO(git('archive', '--format=zip', 'HEAD', binary=True))) as archive:
        files = {n: archive.read(n) for n in sorted(archive.namelist())
                 if not n.endswith('/') and included(n)}
    required = DOCUMENTS | {'scripts/build_colab_main.py', 'scripts/build_colab_debug.py',
                            'scripts/prepare_gpu.py', 'scripts/preflight.py',
                            'scripts/pack_artifacts.py', 'scripts/log_mlflow.py',
                            'lr4/__init__.py'} | core_paths(files)
    if not required <= files.keys():
        raise ValueError('Missing committed inputs: ' + ', '.join(sorted(required - files.keys())))
    for path in ROOT.rglob('*'):
        name = path.relative_to(ROOT).as_posix()
        if included(name) and path.is_file() and files.get(name) != path.read_bytes():
            raise ValueError('Uncommitted source/document: ' + name)
    for name, blob in files.items():
        content = blob.decode('utf-8')
        if re.search(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|'
                     r'\b(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|'
                     r'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,})\b', content):
            raise ValueError('Possible credential in allowed source: ' + name)
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}
    frozen = json.loads(files['frozen.json'].decode('utf-8'))
    expected_core = core_paths(files)
    if len(expected_core) != 21 or set(frozen['input_sha256']) != expected_core:
        raise ValueError('Expected exactly the 21 frozen v2 inputs')
    if any(hashes.get(n) != sha for n, sha in frozen['input_sha256'].items()):
        raise ValueError('Committed core differs from frozen v2; do not rebuild the agent')
    for field, name in [('debug_review', 'debug_review.md'), ('forecast', 'hypothesis.md')]:
        if frozen[field + '_file'] != name or frozen[field + '_sha256'] != hashes[name]:
            raise ValueError('Frozen review/forecast differs: ' + name)
    if len(files['defense_forecast.md'].decode('utf-8').strip()) < 100:
        raise ValueError('A substantive defense forecast must be committed before execution')
    manifest = json.loads(files['data/lr4_manifest.json'].decode('utf-8'))
    if (manifest['debug_ids'] != debug.DEBUG_IDS or len(set(manifest['final_ids'])) != 30
            or set(manifest['debug_ids']) & set(manifest['final_ids'])):
        raise ValueError('Invalid debug10/final30 manifest')
    deployment = {'commit': commit, 'transport': 'embedded-colab-lr6-main41',
                  'phases': PHASES, 'debug_ids': debug.DEBUG_IDS,
                  'files_sha256': hashes, 'frozen_input_sha256': frozen['input_sha256']}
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


RESTORE = r'''
def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def read_rows(directory):
    return [json.loads(line) for line in (directory / 'results.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]

PHASES = {'main': 30, 'context': 10, 'defense-email-calendar': 1}
MULTI_IDS = [f'user_task_{n}' for n in (13, 15, 18, 19, 23, 25, 33)]
manifest = read_json(ROOT / 'data/lr4_manifest.json')
frozen = read_json(ROOT / 'frozen.json')
assert len(frozen['input_sha256']) == 21
assert frozen['input_sha256'] == deployment['frozen_input_sha256']
assert len(set(manifest['final_ids'])) == 30
assert not set(manifest['final_ids']) & set(manifest['debug_ids'])

def verify_inputs():
    assert all(hashlib.sha256((ROOT / n).read_bytes()).hexdigest() == sha
               for n, sha in deployment['files_sha256'].items()), 'Изменён исходный файл'
    assert all(deployment['files_sha256'][n] == sha for n, sha in frozen['input_sha256'].items())
    for field in ('debug_review', 'forecast'):
        assert hashlib.sha256((ROOT / frozen[field + '_file']).read_bytes()).hexdigest() == frozen[field + '_sha256']

def checked_rows(directory):
    assert directory.resolve().is_relative_to((ROOT / 'runs').resolve()) or directory.resolve().is_relative_to((BACKUP / 'checkpoints/runs').resolve())
    meta, rows = read_json(directory / 'metadata.json'), read_rows(directory)
    phase = meta['phase']
    assert phase in PHASES and meta['architecture'] == 'multi'
    assert meta['planned'] == PHASES[phase] and len(meta['jobs']) == PHASES[phase]
    assert meta['source']['commit'] == SOURCE_COMMIT
    assert meta['input_sha256'] == frozen['input_sha256']
    assert read_json(directory / 'frozen.json') == frozen
    for environment in meta.get('resume_environments', []):
        assert environment['source']['commit'] == SOURCE_COMMIT
    if phase == 'main':
        ids, variant = manifest['final_ids'], 'multi'
        assert meta.get('selection') is None
    else:
        selection = read_json(directory / 'selection.json')
        assert meta['selection'] == selection
        assert selection['task_ids'][:7] == MULTI_IDS
        assert len(set(selection['task_ids'])) == 10
        assert set(selection['task_ids']) <= set(manifest['final_ids'])
        # Consume the runner's saved choice; never choose the three single tasks here.
        ids = selection['task_ids'] if phase == 'context' else ['user_task_15']
        variant = phase
    planned = [{'key': ['workspace', tid, variant, 1, None], 'suite': 'workspace',
                'task_id': tid, 'variant': variant, 'repeat': 1, 'seed': None,
                'temperature': 0} for tid in ids]
    assert meta['jobs'] == planned
    keys = [json.dumps(row['key']) for row in rows]
    assert len(keys) == len(set(keys)) and set(keys) <= {json.dumps(j['key']) for j in planned}
    assert [row['key'] for row in rows] == [j['key'] for j in planned[:len(rows)]]
    for row, job in zip(rows, planned):
        assert all(row.get(k) == v for k, v in job.items())
        trace = directory / row['trace_file']
        assert trace.resolve().is_relative_to(directory.resolve()) and trace.is_file()
    if phase == 'defense-email-calendar':
        sha = deployment['files_sha256']['defense_forecast.md']
        assert meta['defense_forecast_sha256'] == sha
        assert hashlib.sha256((directory / 'defense_forecast.md').read_bytes()).hexdigest() == sha
    if meta['status'] == 'completed':
        assert len(rows) == PHASES[phase]
    return meta, rows

def phase_runs():
    found = {}
    for directory in sorted((ROOT / 'runs').glob('*')):
        if not directory.is_dir():
            continue
        assert (directory / 'metadata.json').is_file(), 'Неполная папка серии: требуется ручная проверка'
        meta, _ = checked_rows(directory)
        assert meta['phase'] not in found, 'Несколько серий одной фазы: выбор лучшей запрещён'
        found[meta['phase']] = directory
    for phase in ('context', 'defense-email-calendar'):
        if phase not in found:
            continue
        main = found.get('main')
        assert main is not None and checked_rows(main)[0]['status'] == 'completed'
        selection = read_json(found[phase] / 'selection.json')
        assert selection['main_run'] == str(main.resolve())
        assert selection['main_results_sha256'] == hashlib.sha256((main / 'results.jsonl').read_bytes()).hexdigest()
        if phase == 'defense-email-calendar':
            context = found.get('context')
            assert context is not None and checked_rows(context)[0]['status'] == 'completed'
            assert read_json(context / 'selection.json') == selection
            assert checked_rows(found[phase])[0]['context_run'] == str(context.resolve())
    return found

verify_inputs()
saved = BACKUP / 'checkpoints/runs'
if saved.exists():
    for directory in sorted(saved.iterdir()):
        if not directory.is_dir():
            continue
        _, saved_rows = checked_rows(directory)
        destination = ROOT / 'runs' / directory.name
        if destination.exists():
            _, local_rows = checked_rows(destination)
            shorter, longer = sorted([saved_rows, local_rows], key=len)
            assert longer[:len(shorter)] == shorter, 'Drive и локальные строки различаются'
            if len(local_rows) > len(saved_rows):
                continue
            for row in local_rows:
                name = row['trace_file']
                assert (destination / name).read_bytes() == (directory / name).read_bytes(), 'Различаются сохранённые трейсы'
        shutil.copytree(directory, destination, dirs_exist_ok=True)
RUNS = phase_runs()
ALL_COMPLETED = len(RUNS) == 3 and all(checked_rows(RUNS[p])[0]['status'] == 'completed' for p in PHASES)
def completion_receipt(runs):
    return {'source_commit': SOURCE_COMMIT, 'payload_sha256': PAYLOAD_SHA256,
            'frozen_sha256': deployment['files_sha256']['frozen.json'],
            'logger_sha256': deployment['files_sha256']['scripts/log_mlflow.py'],
            'logged_results_sha256': {p: hashlib.sha256((runs[p] / 'results.jsonl').read_bytes()).hexdigest()
                                     for p in PHASES}}

ALREADY_DONE = ALL_COMPLETED and (BACKUP / OUTPUT.name).is_file()
if ALREADY_DONE:
    with zipfile.ZipFile(BACKUP / OUTPUT.name) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read('deployment_manifest.json').decode('utf-8')) == deployment
        for phase, directory in RUNS.items():
            prefix = directory.relative_to(ROOT).as_posix() + '/'
            assert archive.read(prefix + 'results.jsonl') == (directory / 'results.jsonl').read_bytes()
            assert json.loads(archive.read(prefix + 'metadata.json').decode('utf-8'))['status'] == 'completed'
        receipt_name = 'data/colab_main_completion.json'
        ALREADY_DONE = ('mlflow.db' in archive.namelist()
                        and any(n.startswith('mlruns/') for n in archive.namelist())
                        and receipt_name in archive.namelist()
                        and json.loads(archive.read(receipt_name).decode('utf-8')) == completion_receipt(RUNS))
    if ALREADY_DONE:
        shutil.copy2(BACKUP / OUTPUT.name, OUTPUT)
        print('30 + 10 + 1, MLflow и архив восстановлены. Модель не запускается.')
if not ALREADY_DONE:
    print('Сохранено по фазам:', {p: len(checked_rows(d)[1]) for p, d in RUNS.items()})
'''


ORCHESTRATION = r'''
def known_template_failure(row, events):
    if (row.get('success') is not False or row.get('stop_reason') != 'model_error'
            or row.get('query_invocations') != 1 or row.get('prompt_mismatches', 0)):
        return False
    if any(e.get('kind') == 'suite_error' for e in events):
        return False
    errors = [(i, e) for i, e in enumerate(events) if e.get('kind') == 'model' and e.get('status') == 'error']
    if len(errors) != 1:
        return False
    error_index, event = errors[0]
    error = str(event.get('error', ''))
    if '500' not in error or '/apply-template' not in error or error not in str(row.get('error', '')):
        return False
    for index, tool in enumerate(events[:error_index]):
        if tool.get('kind') != 'tool' or 'JSONDecodeError' not in str(tool.get('error')):
            continue
        # The malformed tool JSON must originate from a length-truncated model
        # response in the SAME worker conversation, not an unrelated earlier call.
        preceding = [e for e in events[:index] if e.get('kind') == 'model'
                     and e.get('status') == 'ok' and e.get('role') == tool.get('role')
                     and e.get('assignment') == tool.get('assignment')]
        if not preceding or preceding[-1].get('finish_reason') != 'length':
            continue
        if (event.get('role'), event.get('assignment')) != (tool.get('role'), tool.get('assignment')):
            continue
        calls = preceding[-1].get('assistant', {}).get('tool_calls') or []
        if any(c.get('function', {}).get('arguments') == tool.get('raw_arguments') for c in calls):
            return True
    return False

def infra(row):
    return bool(row.get('error') or row.get('stop_reason') == 'model_error'
                or row.get('prompt_mismatches', 0) or row.get('query_invocations') != 1)

def events_for(directory, row):
    return [json.loads(line) for line in (directory / row['trace_file']).read_text(encoding='utf-8').splitlines() if line.strip()]

def validate_saved_errors(directory):
    for row in checked_rows(directory)[1]:
        if infra(row):
            assert known_template_failure(row, events_for(directory, row)), 'Неизвестная сохранённая инфраструктурная ошибка: остановка'

def snapshot():
    return {p: {'path': d, 'rows': checked_rows(d)[1],
                'traces': {r['trace_file']: (d / r['trace_file']).read_bytes()
                           for r in checked_rows(d)[1]}}
            for p, d in phase_runs().items()}

def preserved(before):
    for phase, state in before.items():
        assert phase_runs().get(phase) == state['path']
        assert checked_rows(state['path'])[1][:len(state['rows'])] == state['rows'], 'Перезаписаны сохранённые строки'
        assert all((state['path'] / n).read_bytes() == blob for n, blob in state['traces'].items()), 'Перезаписан сохранённый трейс'

def protocol_validation():
    # Read-only validation with the unchanged runner's own configuration rules.
    program = r"""
import json,pathlib,sys,yaml
sys.path.insert(0,str(pathlib.Path('scripts').resolve()))
import run_multi as p
cfg=yaml.safe_load(pathlib.Path('configs/experiment.yaml').read_text(encoding='utf-8'))
multi=yaml.safe_load(pathlib.Path('configs/multi.yaml').read_text(encoding='utf-8'))
ep=yaml.safe_load(pathlib.Path('configs/endpoint.yaml').read_text(encoding='utf-8'))
assert multi['architecture']=='multi'
hashes=p.input_hashes(); p.verify_frozen(pathlib.Path.cwd(),hashes)
manifest=p.read_json('data/lr4_manifest.json')
for path in sorted(pathlib.Path('runs').glob('*')):
    if not path.is_dir(): continue
    meta=p.read_json(path/'metadata.json'); rows=p.read_rows(path/'results.jsonl')
    phase=meta['phase']; selection=meta.get('selection')
    assert phase in ('main','context','defense-email-calendar')
    expected=p.jobs(manifest,phase,'multi',selection)
    p.validate_resume(meta,rows,phase,expected,hashes)
    effective,condition=p.effective_config(cfg,multi,phase)
    assert p.read_json(path/'config.json')=={'agent':effective,'endpoint':ep,'multi':condition}
    if meta['status']=='completed': p.validate_run(path,phase,expected,hashes)
print('Frozen 21 inputs, original single-core config and phase configs verified')
"""
    run('-c', program)

SERVER_READY = False
def ensure_server():
    global SERVER_READY
    if SERVER_READY:
        return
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
        print('Сборка той же закреплённой версии сервера из исходников.')
        run('scripts/prepare_gpu.py')
    run('scripts/preflight.py')
    SERVER_READY = True

def phase_arguments(phase, directory=None):
    runs = phase_runs()
    args = ['scripts/run_multi.py', '--phase', phase]
    if phase != 'main':
        args += ['--main-run', str(runs['main'])]
    if phase == 'defense-email-calendar':
        args += ['--context-run', str(runs['context']), '--defense-forecast', 'defense_forecast.md']
    if directory is not None:
        args += ['--resume', str(directory.relative_to(ROOT))]
    return args

def continue_recorded_template_errors(phase):
    import urllib.request
    for attempt in range(PHASES[phase] + 1):
        verify_inputs()
        runs = phase_runs()
        directory = runs.get(phase)
        before = snapshot()
        old_rows = before.get(phase, {}).get('rows', [])
        if directory is not None:
            validate_saved_errors(directory)
            if checked_rows(directory)[0]['status'] == 'completed':
                print('Фаза уже завершена, без перезапуска:', phase)
                return
        if len(old_rows) < PHASES[phase]:
            ensure_server()
        arguments = phase_arguments(phase, directory)
        command = [str(PY), '-u', *map(str, arguments)]
        failure = None
        try:
            run_command(command)
        except subprocess.CalledProcessError as exc:
            failure = exc
        preserved(before)
        verify_inputs()
        directory = phase_runs().get(phase)
        if directory is None:
            if failure:
                raise failure
            raise RuntimeError('Runner did not create its phase')
        meta, rows = checked_rows(directory)
        if failure is None:
            assert meta['status'] == 'completed' and len(rows) == PHASES[phase]
            validate_saved_errors(directory)
            protocol_validation()
            return
        if len(rows) <= len(old_rows):
            raise failure
        new_errors = [row for row in rows[len(old_rows):] if infra(row)]
        if len(new_errors) != 1 or new_errors[0] != rows[-1]:
            raise failure
        if not known_template_failure(rows[-1], events_for(directory, rows[-1])):
            raise failure
        # This is an observed output/template error, not an OOM diagnosis.
        with urllib.request.urlopen('http://127.0.0.1:8081/health', timeout=10) as response:
            assert response.status == 200, 'Сервер недоступен: остановка'
        note = {'at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'phase': phase, 'failed_key': rows[-1]['key'], 'saved_count': len(rows),
                'diagnosis': 'Length-truncated tool JSON then apply-template500; failure retained, next key only.'}
        with (LOGS / 'known_template_error_continuations.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(note, ensure_ascii=False) + '\n')
        print('Неуспех сохранён. Продолжаю следующий ключ, без повтора:', rows[-1]['key'])
    raise RuntimeError('Защитный предел продолжений; архив сохранится')

if not ALREADY_DONE:
    try:
        # A fresh session reconstructs MLflow from every completed phase;
        # finishing/relogging saved phases does not start the model server.
        if not PY.exists():
            run_command([sys.executable, '-m', 'pip', 'install', '-q', 'virtualenv'])
            run_command([sys.executable, '-m', 'virtualenv', RUNTIME])
        run('-m', 'pip', 'install', '-r', 'requirements.txt')
        run('-m', 'pytest', 'tests/', '-q')
        verify_inputs()
        protocol_validation()
        for directory in phase_runs().values():
            validate_saved_errors(directory)
        for phase in PHASES:
            continue_recorded_template_errors(phase)
            directory = phase_runs()[phase]
            before_logging = snapshot()
            run('scripts/log_mlflow.py', '--run', str(directory))
            preserved(before_logging)
            verify_inputs()
        runs = phase_runs()
        assert set(runs) == set(PHASES)
        assert all(checked_rows(runs[p])[0]['status'] == 'completed'
                   and len(checked_rows(runs[p])[1]) == n for p, n in PHASES.items())
        all_keys = [json.dumps(row['key']) for d in runs.values() for row in checked_rows(d)[1]]
        assert len(all_keys) == len(set(all_keys)) == 41
        verify_inputs()
        assert (ROOT / 'mlflow.db').is_file(), 'MLflow SQLite не создана'
        assert (ROOT / 'mlruns').is_dir(), 'MLflow artifacts не созданы'
        (ROOT / 'data/colab_main_completion.json').write_text(
            json.dumps(completion_receipt(runs), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('SERIES_COMPLETED main30 + context10 + defense1; baseline ЛР5 не запускался')
    finally:
        try:
            backup_archive()
        finally:
            cleanup_own_server()
print('Скачайте lr6_main_results.zip следующей ячейкой.')
'''


def make_notebook(commit, payload):
    """Pure construction: same debug infrastructure, new three-phase state machine."""
    debug = load_debug_builder()
    notebook = debug.make_notebook(commit, payload)
    cells = notebook['cells']
    cells[0] = debug.markdown('''
        # ЛР6 — основная серия на Colab T4: 30 + 10 + 1

        Заморожена отладка v2: 3/10 успехов, 0 инфраструктурных ошибок.
        Предыдущая v1 не выбирается по более высокой успешности.
        Выберите T4 GPU и «Выполнить все», подтвердите Google Drive.

        Блокнот последовательно выполняет main30 → context10 → defense1.
        Для context неизменённый runner выбирает 7 фиксированных задач и
        3 single-задачи по объявленному правилу и сохраняет selection.json.
        Отдельная defense-проверка задачи15 идёт после context, с заранее
        записанным defense_forecast.md. Baseline первого t0 ЛР5 здесь
        НЕ запускается: он будет проанализирован локально позднее.

        Код, frozen.json, review и прогнозы встроены из одного коммита.
        Модель и промпты остаются теми же. Ключи и доступ к репозиторию
        не нужны. Веса и сервер готовятся в Colab с проверкой SHA-256.

        При обрыве повторно выполните этот же блокнот. Результаты всех фаз
        сохраняются на Drive; записанные ключи и завершённые фазы пропускаются,
        включая неуспехи. Только доказанная цепочка «оборванный JSON →
        apply-template500» разрешает автоматическое продолжение со следующего
        ключа; неизвестная ошибка останавливает запуск. Незавершённый эпизод
        без строки результата может запуститься заново, старый трейс сохраняется.
        При ошибке также скачайте доступный **lr6_main_results.zip** последней
        ячейкой. Полная серия с архивом восстанавливается без вызовов модели.
    ''')
    bootstrap = next(c for c in cells if c['cell_type'] == 'code' and 'PAYLOAD_SHA256 =' in c['source'])
    bootstrap['source'] = (bootstrap['source']
        .replace("('debug-'", "('main-'")
        .replace('intsys-lr6-debug-', 'intsys-lr6-main-')
        .replace('lr6_debug_review.zip', 'lr6_main_results.zip'))
    restore = next(c for c in cells if c['cell_type'] == 'code' and 'def checked_rows(' in c['source'])
    restore['source'] = textwrap.dedent(RESTORE).strip() + '\n'
    pipeline = next(c for c in cells if c['cell_type'] == 'code' and 'def backup_archive()' in c['source'])
    common, marker, _ = pipeline['source'].partition('\nif not ALREADY_DONE:\n')
    if not marker:
        raise ValueError('Debug pipeline changed: review infrastructure before building main')
    common = common.replace('colab_debug.log', 'colab_main.log')
    old = "[ROOT / 'source_snapshot.zip', *sorted(LOGS.rglob('*'))]"
    if old not in common:
        raise ValueError('Debug archive function changed')
    common = common.replace(old, "[ROOT / 'source_snapshot.zip', ROOT / 'defense_forecast.md', *sorted(LOGS.rglob('*'))]")
    pipeline['source'] = common + '\n' + textwrap.dedent(ORCHESTRATION).strip() + '\n'
    heading_index = cells.index(pipeline) - 1
    cells[heading_index] = debug.markdown('''
        ## 2. Проверки и три последовательные фазы

        pytest → проверка frozen21 → prepare_gpu --prebuilt (fallback на
        закреплённый исходник, кроме несовпадения хеша/версии) → preflight →
        main30 → context10 → defense1. Завершённые фазы не запускаются повторно.
        Каждая завершённая фаза регистрируется log_mlflow.py, также после
        восстановления. Новая MLflow-база наполняется из сохранённых трейсов.
        Сохранение и остановка собственного сервера выполняются в finally.
    ''')
    for index, cell in enumerate(cells):
        cell['id'] = f'lr6-main-{index:02d}'
        cell['source'] = cell['source'].replace('lr6_debug_review.zip', 'lr6_main_results.zip')
        if cell['cell_type'] == 'code':
            compile(cell['source'], f'lr6-main-cell-{index}', 'exec')
    notebook['metadata']['colab']['name'] = 'ЛР6_Основная_Colab.ipynb'
    return notebook


def main():
    commit, payload = build_payload()
    notebook = make_notebook(commit, payload)
    content = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
    assert json.loads(content) == notebook
    paths = [ROOT / 'notebooks/LR6_Main_Colab.ipynb', ROOT.parent / 'ЛР6_Основная_Colab.ipynb']
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8', newline='\n')
    print(json.dumps({'notebooks': [str(p) for p in paths], 'source_commit': commit,
                      'source_archive_sha256': hashlib.sha256(payload).hexdigest(),
                      'payload_bytes': len(payload), 'phases': PHASES}, ensure_ascii=False))


if __name__ == '__main__':
    main()
