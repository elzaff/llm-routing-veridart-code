"""Complete the missing 4B Thinking purchases for the historical 37-task transfer.

Prepare locally with week15_anchor_replay; run this worker from MCI's Pair100
workspace. The worker only writes in runs/anchor37. One seed per missing cell.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from .prompts import extract_code
from .schema import Task
from .week12_data import public_draft, public_request
from .week12_policy import EXPERT, THINK
from .week15_anchor import Anchor
from .week15_grid import CHECKPOINTS, MODES, _digest, _load, _meta

ROOT = Path('runs/anchor37')
CAP = 8192  # Same thinking budget as smoke_think, not Pair100's 16k.


def metadata(task, index, run):
    return dict(_meta(THINK, task, index, run), max_tokens=CAP)


def decode(tasks, run):
    from .week11 import PAUSED, atomic, nv, pressure
    from .week11_decode import Decoder, torch
    from .week11_weights import fetch_revision

    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Unexpected GPU')

    def guard(reserved=None):
        reason = pressure(device, reserved, root=ROOT)
        if reason:
            print('Yielding:', reason, flush=True)
            raise SystemExit(PAUSED)

    missing = [i for i in tasks if not (ROOT/f'{i}.json').exists()]
    if not missing:
        return
    guard()
    model = fetch_revision(ROOT, *CHECKPOINTS[MODES[THINK]])
    guard()
    decoder = Decoder(model)
    for i in missing:
        guard(torch.cuda.memory_reserved())
        decoder.check(tasks[i])
        meta = metadata(tasks[i], i, run)
        row, = decoder.generate(tasks[i], meta['seed'], guard,
                                lambda n, seconds: print(i, n, round(seconds, 1), flush=True), caps=(CAP,))
        atomic(ROOT/f'{i}.json', dict(row, **meta))
        print('Decoded', i, row['output_tokens'], row['finish_reason'], flush=True)


def main():
    import psutil
    from .execution import compile_candidate
    from .week11 import atomic
    from .week11_grade import grade
    from .week15_pair import load

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    data = json.loads((ROOT/'inputs.json').read_text('utf8'))
    if (load()[1] != data['pair_run'] or data['policy'] != sha256(
            Path(__file__).with_name('week15_anchor.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()):
        raise ValueError('Unexpected policy or decoder environment')
    run = _digest(data)
    tasks = {int(i): Task.from_dict(item['task']) for i,item in data['items'].items()}
    if len(tasks) != 4 or any(not grade(replace(t, tests=t.sample_tests+t.tests, sample_tests=[]),
                                       t.reference_solution) for t in tasks.values()):
        raise ValueError('Transfer preflight failed')
    print('References OK', run, flush=True)
    decode(tasks, run)
    rows, choices = {}, {}
    for i,t in tasks.items():
        row = _load(ROOT/f'{i}.json', metadata(t, i, run))
        code = extract_code(row['answer'])
        row['compile_ok'], _ = compile_candidate(code)
        row['sample_tests_ok'] = row['compile_ok'] and grade(replace(t, tests=t.sample_tests, sample_tests=[]), row['answer'])
        rows[i] = row
        expert = data['items'][str(i)]['expert']
        drafts = {THINK: public_draft(row, code, True),
                  EXPERT: public_draft(expert, extract_code(expert['answer']), True)}
        choice = Anchor().route(public_request(t.to_dict()), drafts.__getitem__)
        choices[i] = [choice.first, choice.second, choice.returned]
    atomic(ROOT/'sealed.json', dict(run=run, choices=choices))
    for i,t in tasks.items():
        hidden = replace(t, sample_tests=[])
        rows[i]['full_tests_ok'] = grade(hidden, rows[i]['answer'])
        rows[i]['expert_regraded'] = grade(hidden, data['items'][str(i)]['expert']['answer'])
    atomic(ROOT/'supplement.json', dict(run=run, choices=choices, rows=rows))
    print('Supplement complete', run, flush=True)


if __name__ == '__main__':
    main()
