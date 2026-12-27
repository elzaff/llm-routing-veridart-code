"""Exercise the local HTTP boundary against real SmolLM2 decodes, not a benchmark."""
from __future__ import annotations

import ast
from contextlib import closing
from hashlib import file_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from threading import Thread

from fastapi.testclient import TestClient

from .week12_policy import Request
from .week13_repair import MODEL_HASH
from .week15_policy import Observation, fit
from .week15_service import ChatRequest, ServingConfig, create_app, generate_local

MODEL = Path('runs/week13_repair/raw/SmolLM2-360M-Instruct-Q4_K_M.gguf')
CAPS = {'smollm2-short': 12, 'smollm2-long': 64}


def smoke(llm):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.send_error(404)
                return
            query = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            mode = query['model']
            completion = llm.create_chat_completion(messages=query['messages'], temperature=0, seed=15,
                                                     max_tokens=min(query['max_tokens'], CAPS[mode]))
            calls.append((mode, completion))
            body = json.dumps(completion).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/v1'
            config = ServingConfig(models={m: dict(serving_id=m, base_url=url) for m in CAPS})
            training = []
            for number in (12, 987):
                prompt = f'Output only a single Python assignment: result = {number}'
                req = ChatRequest(model='router', messages=[{'role': 'user', 'content': prompt}], max_tokens=64)
                drafts = {m: generate_local(endpoint, req).draft() for m, endpoint in config.models.items()}
                target = ast.dump(ast.parse(f'result = {number}'))
                labels = {m: int(d.compile_ok and ast.dump(ast.parse(d.code.strip())) == target)
                          for m, d in drafts.items()}
                training.append(Observation(Request.parse(prompt, False), drafts, labels, dict.fromkeys(CAPS, 0.)))
            policy = fit(training, tuple(CAPS))
            reports = []
            with TestClient(create_app(policy, config), base_url='http://127.0.0.1') as client:
                client.get('/health').raise_for_status()
                for name, limit in [('router', 64), ('router', 1), ('smollm2-long', 64)]:
                    calls.clear()
                    response = client.post('/v1/chat/completions', json=dict(model=name, max_tokens=limit,
                        messages=[dict(role='user', content='Return only Python code defining a function that adds two numbers.')]))
                    response.raise_for_status()
                    data = response.json()
                    ids = [m for m, _ in calls]
                    trace = data['router']
                    if not 1 <= len(ids) <= 2 or ids != [r['model'] for r in trace['calls']]:
                        raise ValueError('Unreported inference call')
                    actual = dict(calls)[data['model']]['choices'][0]['message']['content']
                    if not actual or actual != data['choices'][0]['message']['content']:
                        raise ValueError('Serving changed the selected response')
                    if data['usage']['total_tokens'] != sum(row['usage']['total_tokens'] for _, row in calls):
                        raise ValueError('Unbilled generation')
                    reports.append(dict(requested=name, limit=limit, calls=ids, returned=data['model'],
                                        reason=trace['reason'], tokens=data['usage']['total_tokens']))
            return dict(weight_sha256=MODEL_HASH, cpu_threads=2, calibration_prompts=len(training),
                        calibration_calls=len(training)*len(CAPS), modes=CAPS, requests=reports)
        finally:
            server.shutdown()
            thread.join()


if __name__ == '__main__':
    from llama_cpp import Llama

    with MODEL.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != MODEL_HASH:
            raise ValueError('Unexpected Week 13 model file')
    with closing(Llama(model_path=str(MODEL), n_ctx=1024, n_threads=2, n_threads_batch=2,
                       n_gpu_layers=0, seed=15, chat_format='chatml', verbose=False)) as llm:
        result = smoke(llm)
    out = Path('weeks/week15_pure_routing/results/live_smoke.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result))
