"""Freeze a completed, reviewed debug10 and a written forecast before main30."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_multi import (dump, input_hashes, jobs, now, read_json, require, sha,
                       validate_run)


def freeze(debug_run, review='debug_review.md', forecast='hypothesis.md', root=None):
    root = Path(root or ROOT).resolve()
    debug_run = Path(debug_run).resolve()
    hashes = input_hashes(root)
    manifest = read_json(root / 'data/lr4_manifest.json')
    meta = read_json(debug_run / 'metadata.json')
    _, rows = validate_run(debug_run, 'debug', jobs(manifest, 'debug', meta.get('architecture', 'multi')), hashes, clean=True)
    # Verify the full traces, including token accounting, before certifying debug.
    from analyze import verify_trace
    for row in rows:
        verify_trace(debug_run, row)
    documents = {}
    for field, name in [('debug_review', review), ('forecast', forecast)]:
        path = (root / name).resolve()
        require(path.is_relative_to(root), 'Review and forecast must be inside the project')
        require(len(path.read_text(encoding='utf-8').strip()) >= 100,
                f'{field} must contain a substantive written review/prediction (at least 100 characters)')
        documents[field + '_file'] = path.relative_to(root).as_posix()
        documents[field + '_sha256'] = sha(path)
    result = {'frozen_at': now(), 'debug_run': str(debug_run), 'input_sha256': hashes,
              'debug_results_sha256': sha(debug_run / 'results.jsonl'), **documents}
    target = root / 'frozen.json'
    require(not target.exists(), 'frozen.json already exists; preserve the previous study freeze')
    dump(target, result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--debug-run', required=True)
    ap.add_argument('--review', default='debug_review.md')
    ap.add_argument('--forecast', default='hypothesis.md')
    args = ap.parse_args(argv)
    os.chdir(ROOT)
    freeze(args.debug_run, args.review, args.forecast)
    print('Frozen debug10, input SHA, manual review and forecast.')


if __name__ == '__main__':
    main()
