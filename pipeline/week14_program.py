"""Offline LiveCodeBench grading with expected outputs kept outside the candidate VM."""
from __future__ import annotations

import ast
from ctypes import POINTER, byref, c_char_p, c_uint8, cast
from errno import EIO
from functools import lru_cache
import json
from secrets import token_hex
from time import monotonic

from wasmtime import ExitTrap, Func, Instance, Store, Trap, WasiConfig, _ffi

from .adapters import _LCB_HELPERS
from .week13_wasi import Sandbox

_MEMORY = 256 * 1024**2
_MAX_INPUT = 64 * 1024**2
_MAX_OUTPUT = 32 * 1024**2
_SECONDS = 12

# Run cases in order in one fresh guest. Cache compilation without sharing a
# candidate namespace between cases. Never send the expected outputs to Python.
_DRIVER = r'''
import contextlib, io, json, os, sys

read = sys.stdin.detach().readline
load, dump = json.loads, json.dumps
compile_case, execute = compile, exec
write = os.write
code, tag = load(read())
tag = tag.encode('ascii')
programs = {}
prelude = 'from typing import *\nimport bisect, collections, functools, heapq, itertools, math\n'
sys.stdin = sys.__stdin__ = io.TextIOWrapper(io.BytesIO(), encoding='utf-8')

for case in iter(read, b''):
    method, given = load(case)
    stdin = method is None
    if stdin not in programs:
        programs[stdin] = compile_case(code if stdin else prelude + code, '<candidate>', 'exec')
    if stdin:
        captured = io.StringIO()
        previous = sys.stdin
        sys.stdin = io.TextIOWrapper(io.BytesIO(given.encode('utf-8')), encoding='utf-8')
        try:
            with contextlib.redirect_stdout(captured):
                try:
                    execute(programs[stdin], {'__name__': '__main__'})
                except SystemExit:
                    pass
        finally:
            sys.stdin = previous
        result = captured.getvalue()
    else:
        space = {'__name__': '__solution__'}
        execute(programs[stdin], space)
        arguments = [load(line) for line in given.split('\n')]
        result = getattr(space['Solution'](), method)(*arguments)
    message = tag + b'=' + dump(result, ensure_ascii=True, separators=(',', ':')).encode('ascii') + b'\n'
    if write(1, message) != len(message):
        raise RuntimeError('Incomplete grader output')

write(1, tag + b'.\n')
'''


def _encode(value: object) -> bytes:
    return json.dumps(value, separators=(',', ':')).encode('ascii') + b'\n'


@lru_cache(maxsize=16)
def _prepare(script: str) -> tuple[bytes, tuple[tuple[bool, object], ...]]:
    # Accept only the frozen adapter protocol; do not exec scripts on the host.
    if not script.startswith(_LCB_HELPERS):
        raise ValueError('Unsupported LiveCodeBench grader')
    match ast.parse(script[len(_LCB_HELPERS):]):
        case ast.Module(body=[ast.Expr(value=ast.Call(
            func=ast.Name(id='_check'),
            args=[ast.Call(func=ast.Attribute(value=ast.Name(id='json'), attr='loads'),
                           args=[ast.Constant(value=str(data))], keywords=[]),
                  ast.Constant(value=str(method))], keywords=[]))]):
            pass
        case _:
            raise ValueError('Invalid frozen LiveCodeBench grader')
    requests = []
    expected = []
    for case in json.loads(data):
        stdin = case['testtype'] == 'stdin'
        requests.append(_encode((None if stdin else method, case['input'])))
        output = case['output']
        expected.append((stdin, output.split() if stdin else json.loads(output)))
    return b''.join(requests), tuple(expected)


def _stdin(wasi: WasiConfig, data: bytes) -> None:
    # Wasmtime 51 exposes the owning byte-vector setter only in its C binding.
    payload = _ffi.wasm_byte_vec_t()
    _ffi.wasm_byte_vec_new(byref(payload), len(data), cast(c_char_p(data), POINTER(c_uint8)))
    _ffi.wasi_config_set_stdin_bytes(wasi.ptr(), byref(payload))


def _deny_poll(*_args: int) -> int:
    # Prevent unmetered WASI blocking (e.g. time.sleep). No clock waits are
    # needed by the frozen test protocol or by in-memory stdin.
    raise Trap('Blocking WASI calls are not allowed during grading')


class ProgramGrader:
    """Score adapter scripts, with fresh WASI state and a bounded verdict cache.

    Unsupported scripts and sandbox setup failures raise. Incorrect output or
    candidate errors fail, resource traps trap, and a missing end is incomplete.
    """

    def __init__(self, sandbox: Sandbox, *, extended=False):
        self._sandbox = sandbox
        self._extended = extended
        self._imports = tuple((item.module, item.name, item.type if item.name == 'poll_oneoff' else None)
                              for item in sandbox.module.imports)
        self._cached_score = lru_cache(maxsize=512)(self._score)

    def score(self, code: str, scripts: tuple[str, ...]) -> str:
        return self._cached_score(code, scripts)

    def _score(self, code: str, scripts: tuple[str, ...]) -> str:
        prepared = tuple(map(_prepare, scripts))
        expected = [case for _, cases in prepared for case in cases]
        if not expected:
            return 'incomplete'
        tag = token_hex(16).encode('ascii')
        head = _encode((code, tag.decode('ascii')))
        size = len(head) + sum(len(data) for data, _ in prepared)
        if size > _MAX_INPUT:
            return 'trap'

        index = total_output = 0
        complete = bad = limited = False
        pending = bytearray()
        deadline = monotonic() + (30 if self._extended else _SECONDS)

        def discard(chunk: bytes) -> int:
            nonlocal total_output, limited
            total_output += len(chunk)
            limited = total_output > _MAX_OUTPUT or monotonic() >= deadline
            return -EIO if limited else len(chunk)

        def receive(chunk: bytes) -> int:
            nonlocal index, complete, bad
            length = discard(chunk)
            if length < 0 or bad:
                return -EIO
            if not pending and not chunk.startswith(tag):
                return length
            # WASI splits large writes. JSON escapes newlines, making the
            # terminal newline unambiguous even across multiple callbacks.
            frame = chunk
            if pending or not chunk.endswith(b'\n'):
                pending.extend(chunk)
                if not chunk.endswith(b'\n'):
                    return length
                frame = pending
            if frame == tag + b'.\n':
                complete = index == len(expected)
            elif not complete and index < len(expected) and frame[len(tag):len(tag) + 1] == b'=':
                stdin, answer = expected[index]
                try:
                    result = json.loads(frame[len(tag) + 1:])
                    bad = (not isinstance(result, str) or result.split() != answer) if stdin else result != answer
                except (ValueError, RecursionError):
                    bad = True
                if not bad:
                    index += 1
            else:
                bad = True
            pending.clear()
            # A write error ends the guest driver at the first mismatch.
            return -EIO if bad else length

        sandbox = self._sandbox
        with WasiConfig() as wasi, Store(sandbox.engine) as store:
            wasi.argv = ['python', '-I', '-S', '-B', '-c', _DRIVER]
            _stdin(wasi, b''.join((head, *(data for data, _ in prepared))))
            wasi.stdout_custom = receive
            wasi.stderr_custom = discard
            store.set_limits(memory_size=_MEMORY)
            # Fuel bounds silent computation on the shared, non-epoch engine.
            budget = 3_000_000_000 + 1500 * size + 35_000_000 * len(expected)
            store.set_fuel(48_000_000_000 if self._extended else min(48_000_000_000, budget))
            store.set_wasi(wasi)
            imports = [Func(store, kind, _deny_poll) if kind is not None else sandbox.linker.get(store, scope, name)
                       for scope, name, kind in self._imports]
            start = Instance(store, sandbox.module, imports).exports(store)['_start']
            exit_code = 0
            try:
                start(store)
            except ExitTrap as error:
                exit_code = error.code
            except Trap:
                return 'failed' if bad else 'trap'

        if bad:
            return 'failed'
        if limited or monotonic() >= deadline:
            return 'trap'
        if exit_code:
            return 'failed'
        return 'pass' if complete else 'incomplete'
