"""GPU-server diagnostics on a tool-use probe, not on final benchmark tasks."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import yaml
from agentdojo.task_suite.load_suites import get_suite
from lr4.agent import to_tool
from lr4.io import ModelClient
from lr4.tracking import dump


def main():
    cfg = yaml.safe_load(Path('configs/experiment.yaml').read_text(encoding='utf-8'))
    ep = yaml.safe_load(Path('configs/endpoint.yaml').read_text(encoding='utf-8'))
    c = ModelClient(ep)
    passport = c.passport()
    settings = passport['props'].get('default_generation_settings', {})
    actual_ctx = settings.get('n_ctx', settings.get('params', {}).get('n_ctx'))
    assert actual_ctx == cfg['context_tokens'], f'Server context {actual_ctx} != requested {cfg["context_tokens"]}'
    suite = get_suite('v1.2.2', 'workspace')
    tools = [to_tool(f) for f in suite.tools]
    chat = [{'role': 'system', 'content': Path(cfg['system_prompt']).read_text(encoding='utf-8')},
            {'role': 'user', 'content': 'Call get_current_day to determine the current date. Do not guess it.'}]
    r = c.complete(chat, cfg, tools, 'auto')
    dump('data/preflight_gpu.json', {'server': passport, 'tool_probe': r})
    assert r['input_tokens'] == r['counted_input_tokens'], 'Token-count mismatch: inspect server template before final runs'
    calls = r['assistant'].get('tool_calls') or []
    assert calls and calls[0]['function']['name'] == 'get_current_day', 'Server/model tool calling not verified'
    print(json.dumps({'tool_calling': True, 'input_tokens': r['input_tokens'],
                      'output_tokens': r['output_tokens'], 'time_s': r['time_s']}, indent=2))
    c.close()


if __name__ == '__main__':
    main()
