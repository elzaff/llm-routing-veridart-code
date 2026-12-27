"""Offline function grading. CPython/WASI gets no host directories, env, or sockets."""
from __future__ import annotations

import ast
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import secrets
from urllib.request import urlopen

from wasmtime import Config, Engine, ExitTrap, Linker, Module, Store, Trap, WasiConfig

URL = ('https://github.com/vmware-archive/webassembly-language-runtimes/releases/download/'
       'python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm')
DIGEST = 'e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763'
BINARY = Path('runs/week13/raw/python-3.12.0.wasm')


class Sandbox:
    def __init__(self, path=BINARY):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urlopen(URL, timeout=60) as response:
                data = response.read(26_267_205)
            if sha256(data).hexdigest() != DIGEST:
                raise ValueError('Unexpected Python WASI download')
            path.write_bytes(data)
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError('Changed Python WASI binary')
        config = Config()
        config.consume_fuel = True
        config.parallel_compilation = False
        config.cranelift_opt_level = 'none'
        self.engine = Engine(config)
        self.module = Module.from_file(self.engine, str(path))
        self.linker = Linker(self.engine)
        self.linker.define_wasi()
        if self.score('def f(): return 1', 'f', 'assert f() == 1') != 'pass':
            raise RuntimeError('WASI interpreter did not complete its control')

    @lru_cache(maxsize=512)
    def score(self, code: str, entry: str, checks: str) -> str:
        """One fresh interpreter. Bind just the entry point into the grader namespace."""
        if not entry.isidentifier() or not code.strip() or not checks.strip():
            raise ValueError('Missing code, entry point or checks')
        token = secrets.token_hex(16)
        script = (f'ns = {{}}\nexec({code!r}, ns)\n'
                  f'exec({checks!r}, {{{entry!r}: ns[{entry!r}]}})\nprint({token!r})')
        if len(script) > 2_000_000 or '\x00' in script:
            return 'oversize'
        output = bytearray()

        def capture(chunk):
            if len(output) < 1024:
                output.extend(chunk[:1024 - len(output)])
            return len(chunk)

        wasi = WasiConfig()
        wasi.argv = ['python', '-I', '-S', '-B', '-c', script]
        wasi.stdout_custom = capture
        with Store(self.engine) as store:
            store.set_limits(memory_size=96 * 1024**2)
            # The frozen integer-loop controls include two sweeps of 100k items.
            store.set_fuel(12_000_000_000)
            store.set_wasi(wasi)
            instance = self.linker.instantiate(store, self.module)
            try:
                instance.exports(store)['_start'](store)
            except Trap:
                return 'trap'
            except ExitTrap:
                return 'failed'
        return 'pass' if output.rstrip().endswith(token.encode()) else 'incomplete'


def exact_checks(script: str, entry: str) -> str:
    """Project only EvalPlus's literal, zero-tolerance, exact-equality protocol.

    CPython/WASI lacks NumPy. Reject float references and alternate comparators
    rather than silently approximating their tolerance or changing test inputs.
    """
    tree = ast.parse(script)
    tables = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            tables[stmt.targets[0].id] = ast.literal_eval(stmt.value)
        elif not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.For)):
            raise ValueError('Unsupported test statement')
    loop = f'for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion({entry}(*inp), exp, 0)'
    loops = [s for s in tree.body if isinstance(s, ast.For)]
    if len(loops) != 1 or ast.dump(loops[0]) != ast.dump(ast.parse(loop).body[0]):
        raise ValueError('Unsupported grader loop')
    if set(tables) != {'inputs', 'results'} or not tables['inputs'] or len(tables['inputs']) != len(tables['results']):
        raise ValueError('Missing or unpaired MBPP cases')
    if any(isinstance(x, float) or isinstance(x, (tuple, list)) and all(isinstance(v, float) for v in x)
           for x in tables['results']):
        raise ValueError('Floating point benchmark requires original grader')
    return (f"inputs = {tables['inputs']!r}\nresults = {tables['results']!r}\n"
            f'for inp, exp in zip(inputs, results, strict=True):\n    assert {entry}(*inp) == exp')
