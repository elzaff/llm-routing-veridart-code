"""Run Week 11 from the project root on MCI; create runs/week11/PAUSE to yield.

Input: algorithm rows from runs/week9/pilot_200x3x7/tasks.jsonl, copied verbatim
into runs/week11/tasks.jsonl. Restart the same command to resume after shutdown.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pynvml as nv

from .schema import Task
from .week11_weights import MODELS, ROOT, fetch

GIB = 2**30
PAUSED = 75
STATUS = ROOT / 'status.json'
INPUT_SHA = 'ea76d0533ee63bd654d079d0c0406be510030c59e38a7871d28b826c7255e9f1'


def atomic(path: Path, record: dict):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding='utf-8')
    # Windows readers can temporarily deny FILE_SHARE_DELETE during a rename.
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def status(state, **fields):
    record = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), state=state, **fields)
    print(json.dumps(record), flush=True)
    try:
        atomic(STATUS, record)
    except PermissionError as exc:
        # Telemetry contention must not discard a decode. Checkpoints stay strict.
        if getattr(exc, 'winerror', None) not in (5, 32, 33) or state == 'complete':
            raise
        print(f'Status snapshot locked; event saved in run.log: {exc}', file=sys.stderr, flush=True)


def tasks() -> list[Task]:
    data = (ROOT / 'tasks.jsonl').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != INPUT_SHA:
        raise ValueError('Week 11 task set differs from the frozen 40-task sample')
    return [Task.from_dict(json.loads(line)) for line in data.splitlines()]


def pressure(device, reserved=None, *, root=ROOT):
    if (root / 'PAUSE').exists():
        return 'manual PAUSE'
    if psutil.virtual_memory().available < 6 * GIB:
        return 'RAM below 6 GiB'
    if shutil.disk_usage(root).free < 20 * GIB:
        return 'disk below 20 GiB'
    if nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU) >= 78:
        return 'GPU temperature'
    mem = nv.nvmlDeviceGetMemoryInfo(device)
    if mem.free < 9 * GIB or mem.used - (reserved or 0) > (4 if reserved else 3) * GIB:
        return 'other VRAM usage'
    if reserved is None and nv.nvmlDeviceGetUtilizationRates(device).gpu >= 15:
        return 'GPU busy'
    # Windows WDDM also lists desktop/graphics clients among compute processes.
    graphics = {p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(device)}
    for p in nv.nvmlDeviceGetComputeRunningProcesses(device):
        if p.pid == os.getpid():
            continue
        try:
            if p.pid not in graphics or psutil.Process(p.pid).name().lower().startswith(
                ('python', 'ollama', 'llama-', 'vllm', 'julia', 'blender', 'matlab', 'wslhost')
            ):
                return 'another GPU worker'
        except psutil.NoSuchProcess:
            continue
    return None


def worker(model_id, sample, device, smoke=False):
    from .week11_decode import Decoder
    from .week11_grade import grade

    def guard(reserved):
        reason = pressure(device, reserved)
        if reason:
            status('yielding', model=model_id, reason=reason)
            raise SystemExit(PAUSED)  # Process exit releases the model and CUDA context.

    revision = MODELS[model_id][1]
    status('loading', model=model_id)
    decoder = Decoder(ROOT / 'weights' / revision)
    decoder.check(sample[0])
    if smoke:
        pair = decoder.generate(sample[0], 42, guard, lambda *_: None, caps=(32, 64))
        assert [x['output_tokens'] for x in pair] == [32, 64]
        print('greedy parity and two cutoffs OK', pair)
        return
    folder = ROOT / 'raw' / model_id
    folder.mkdir(parents=True, exist_ok=True)
    for run_id in range(3):
        for index, task in enumerate(sample):
            seed = 42 + run_id * len(sample) + index
            path = folder / f'{seed}.json'
            if path.exists():
                continue
            meta = dict(task_id=task.task_id, model_id=model_id, model_version=revision,
                        run_id=run_id, seed=seed)

            def progress(tokens, seconds):
                status('decoding', **meta, tokens=tokens, elapsed=round(seconds, 2))

            progress(0, 0)
            pending = path.with_suffix('.pending')
            if not pending.exists():
                pair = decoder.generate(task, seed, guard, progress)
                atomic(pending, {'rows': [dict(row, **meta) for row in pair]})
            rows = json.loads(pending.read_text('utf-8'))['rows']
            scores = {}
            for row in rows:
                answer = row['answer']
                if answer not in scores:
                    scores[answer] = grade(task, answer)
                row['full_tests_ok'] = scores[answer]
            atomic(path, {'rows': rows})
            pending.unlink()
            status('graded', **meta, tokens=rows[-1]['output_tokens'], passed=list(scores.values()))


def completed(model_id, sample):
    result = []
    for run_id in range(3):
        for i, task in enumerate(sample):
            seed = 42 + len(sample) * run_id + i
            path = ROOT / 'raw' / model_id / f'{seed}.json'
            if not path.exists():
                return None
            rows = json.loads(path.read_text('utf-8'))['rows']
            if [r['max_tokens'] for r in rows] != [16384, 24576]:
                raise ValueError(f'Unpaired budgets: {path}')
            for row in rows:
                if (row['task_id'], row['model_id'], row['model_version'], row['run_id'], row['seed']) != (
                    task.task_id, model_id, MODELS[model_id][1], run_id, seed
                ) or not isinstance(row['full_tests_ok'], bool):
                    raise ValueError(f'Invalid record: {path}')
                del row['answer']
                result.append(row)
    return result


def supervise(sample, device):
    from .week11_report import write_report

    all_rows = []
    for model_id, (_, revision) in MODELS.items():
        rows = completed(model_id, sample)
        if rows is None:
            status('preparing', model=model_id)
            fetch(model_id)
            while True:
                reason = pressure(device)
                if reason:
                    status('paused', model=model_id, reason=reason)
                    time.sleep(60)
                    continue
                child = subprocess.run([sys.executable, '-B', '-u', '-m', 'pipeline.week11', '--worker', model_id])
                if child.returncode != PAUSED:
                    child.check_returncode()
                    break
                time.sleep(60)
            rows = completed(model_id, sample)
            if rows is None:
                raise RuntimeError('Incomplete generation grid')
        all_rows.extend(rows)
        status('validated', model=model_id, rows=len(rows))
        weights = ROOT / 'weights' / revision
        if weights.is_dir():
            shutil.rmtree(weights)  # Only the experiment's own pinned download, never the shared HF cache.
    out = Path('weeks/week11_thinking_budget')
    out.mkdir(parents=True, exist_ok=True)
    write_report(all_rows, out)
    status('complete', rows=len(all_rows), report=str(out / 'Laporan_Week_11.md'))


def main():
    import msvcrt

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[key] = '2'
    os.environ.update(HF_HOME=str((ROOT / 'hf').resolve()), HF_HUB_OFFLINE='1',
                      TEMP=str(Path('tmp').resolve()), TMP=str(Path('tmp').resolve()),
                      TOKENIZERS_PARALLELISM='false', PYTHONUTF8='1')
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    if '5090' not in nv.nvmlDeviceGetName(device):
        raise RuntimeError('Expected MCI RTX 5090')
    sample = tasks()
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2], sample, device)
        return
    with (ROOT / 'run.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if sys.argv[1:] == ['--smoke']:
            if reason := pressure(device):
                raise RuntimeError(reason)
            worker(next(iter(MODELS)), sample, device, smoke=True)
        elif not sys.argv[1:]:
            supervise(sample, device)
        else:
            raise SystemExit('Usage: python -m pipeline.week11 [--smoke]')


if __name__ == '__main__':
    main()
