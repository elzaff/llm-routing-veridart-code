"""Serve the plain HTML routing lab and proxy authenticated Modal calls."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from calibration import calibration_cache_status, load_routing_records, run_calibration
from data_loader import load_benchmark
from modal_inference import MODEL_REGISTRY, compare_on_modal, generate_on_modal
from routing import evaluate_benchmark, route_query


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
HOST = "127.0.0.1"
PORT = 8501
MAX_BODY_BYTES = 64_000
DEFAULT_THRESHOLD = 0.72
DEFAULT_COSTS = {
    "gpt-4-1106-preview": 4.0,
    "mixtral-8x7b-instruct-v0.1": 1.0,
}
_CALIBRATION_LOCK = threading.Lock()
_CALIBRATION_JOB: dict[str, Any] = {
    "job_id": None,
    "status": "idle",
    "phase": None,
    "completed": 0,
    "total": 0,
    "message": "Belum ada kalibrasi berjalan.",
    "result": None,
    "error": None,
}

_MATH_RE = re.compile(r"(?:\d\s*[+*/=^%-]\s*\d|\\[a-zA-Z]+|\b(?:equation|calculate|integral|derivative|proof)\b)", re.I)
_CODE_RE = re.compile(r"```|\b(?:code|function|class|debug|compile|program|script|python|javascript|sql)\b", re.I)
_MULTI_STEP_RE = re.compile(r"\b(?:step by step|langkah demi langkah|tahap demi tahap|first.*then|compare|bandingkan|analyze|analisis|derive|buktikan|explain why)\b", re.I)
_CONSTRAINT_RE = re.compile(r"\b(?:at least|at most|exactly|format|json|table|bullet|maksimal|minimal|wajib|jangan|must include)\b", re.I)


def analyze_prompt(prompt: str) -> dict[str, Any]:
    """Estimate query difficulty from transparent surface features, not an LLM call."""
    words = re.findall(r"\b[\w'-]+\b", prompt, flags=re.UNICODE)
    word_count = len(words)
    multi_step = bool(_MULTI_STEP_RE.search(prompt)) or prompt.count("?") > 1
    code = bool(_CODE_RE.search(prompt))
    math = bool(_MATH_RE.search(prompt))
    constraints = bool(_CONSTRAINT_RE.search(prompt))
    list_items = len(re.findall(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+", prompt))

    difficulty = 0.12 + min(word_count, 240) / 240 * 0.20
    difficulty += 0.16 if multi_step else 0
    difficulty += 0.18 if code else 0
    difficulty += 0.15 if math else 0
    difficulty += 0.09 if constraints else 0
    difficulty += min(list_items, 4) * 0.025
    difficulty = min(0.96, max(0.08, difficulty))
    return {
        "difficulty_score": round(difficulty, 3),
        "word_count": word_count,
        "signals": {
            "multi_step": multi_step,
            "code": code,
            "math": math,
            "constraints": constraints,
            "list_items": list_items,
        },
    }


def score_candidates(prompt: str, threshold: float, strategy: str) -> dict[str, Any]:
    analysis = analyze_prompt(prompt)
    difficulty = analysis["difficulty_score"]
    calibration_records = load_routing_records()
    calibrated = (
        not calibration_records.empty
        and int(calibration_records.loc[calibration_records["split"] == "train", "query_id"].nunique()) >= 10
    )
    candidates: list[dict[str, Any]] = []
    predicted_by_model: dict[str, float] = {}
    if calibrated and strategy == "adaptive":
        train_records = calibration_records.loc[calibration_records["split"] == "train"].copy()
        costs = {key: float(model["relative_cost"]) for key, model in MODEL_REGISTRY.items()}
        prediction = route_query(prompt, train_records, "adaptive", costs, threshold)
        predicted_by_model = prediction["predicted_scores"]
    for key, model in MODEL_REGISTRY.items():
        capability = float(model.get("capability_score", 0.5))
        relative_cost = float(model.get("relative_cost", 1.0))
        predicted_success = (
            float(predicted_by_model.get(key, 0.0))
            if calibrated and strategy == "adaptive"
            else 1 / (1 + math.exp(-8 * (capability - difficulty)))
        )
        candidates.append({
            "model_key": key,
            "model_id": model["model_id"],
            "label": model["label"],
            "capability": capability,
            "relative_cost": relative_cost,
            "predicted_success": round(predicted_success, 3),
            "eligible": predicted_success >= threshold,
        })

    if not candidates:
        raise RuntimeError("Tidak ada model Modal yang terdaftar.")
    if strategy == "cheapest":
        selected = min(candidates, key=lambda row: (row["relative_cost"], row["model_key"]))
        reason = "Baseline hemat: selalu memilih model dengan bobot biaya relatif terendah."
    elif strategy == "best_single":
        selected = max(candidates, key=lambda row: (row["capability"], -row["relative_cost"]))
        reason = "Baseline kualitas: selalu memilih kandidat dengan kemampuan dasar tertinggi."
    elif strategy == "adaptive":
        eligible = [row for row in candidates if row["eligible"]]
        if eligible:
            selected = min(eligible, key=lambda row: (row["relative_cost"], -row["predicted_success"]))
            reason = f"Memilih model termurah yang estimasi kecocokannya mencapai ambang {threshold:.0%}."
        else:
            selected = max(candidates, key=lambda row: (row["predicted_success"], -row["relative_cost"]))
            reason = "Tidak ada kandidat mencapai ambang; memilih estimasi kecocokan tertinggi."
    else:
        raise ValueError("strategy harus adaptive, cheapest, atau best_single.")

    return {
        "strategy": strategy,
        "estimator": "TF-IDF + Ridge dari skor blind Qwen3.8" if calibrated and strategy == "adaptive" else "heuristik fitur prompt; belum terkalibrasi",
        "calibrated": bool(calibrated and strategy == "adaptive"),
        "difficulty_score": difficulty,
        "threshold": threshold,
        "features": analysis,
        "selected_model": selected["label"],
        "selected_model_key": selected["model_key"],
        "selected_model_id": selected["model_id"],
        "reason": reason,
        "scores": candidates,
    }


def _clean_number(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean_number(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_number(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    server_version = "LLMRoutingLab/1.0"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            calibration = calibration_cache_status()
            records = load_routing_records()
            means = records.groupby("model")["score"].mean().to_dict() if not records.empty else {}
            self._json(200, {
                "status": "ok",
                "calibration": calibration,
                "models": [
                    {
                        "model_key": key,
                        "model_id": model["model_id"],
                        "label": model["label"],
                        "relative_cost": model["relative_cost"],
                        "capability": means.get(key),
                        "capability_prior": model["capability_score"],
                        "calibrated": key in means,
                        "capabilities": model["capabilities"],
                    }
                    for key, model in MODEL_REGISTRY.items()
                ],
            })
            return
        if path == "/api/calibration/status":
            with _CALIBRATION_LOCK:
                job = dict(_CALIBRATION_JOB)
            self._json(200, {"job": job, "cache": calibration_cache_status()})
            return

        static_files = {
            "/": WEB / "index.html",
            "/index.html": WEB / "index.html",
            "/styles.css": WEB / "styles.css",
            "/app.js": WEB / "app.js",
        }
        file_path = static_files.get(path)
        if file_path is None or not file_path.is_file():
            self.send_error(404, "Not found")
            return
        body = file_path.read_bytes()
        content_type = "text/html; charset=utf-8" if file_path.suffix == ".html" else (
            "text/css; charset=utf-8" if file_path.suffix == ".css" else "text/javascript; charset=utf-8"
        )
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json()
            if path == "/api/route":
                self._route(payload)
            elif path == "/api/compare":
                self._compare(payload)
            elif path == "/api/evaluate":
                self._evaluate(payload)
            elif path == "/api/calibration/start":
                self._start_calibration(payload)
            else:
                self._json(404, {"error": "Endpoint tidak ditemukan."})
        except (ValueError, KeyError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(502, {"error": f"Permintaan gagal: {exc}"})

    def _read_json(self) -> dict[str, Any]:
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length tidak valid.") from exc
        if size < 1 or size > MAX_BODY_BYTES:
            raise ValueError(f"Ukuran request harus antara 1 dan {MAX_BODY_BYTES} byte.")
        try:
            value = json.loads(self.rfile.read(size))
        except json.JSONDecodeError as exc:
            raise ValueError("Body harus berupa JSON yang valid.") from exc
        if not isinstance(value, dict):
            raise ValueError("Body JSON harus berupa object.")
        return value

    @staticmethod
    def _request(payload: dict[str, Any]) -> tuple[str, str, float, int, float]:
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Tulis prompt terlebih dahulu.")
        if len(prompt) > 12000:
            raise ValueError("Prompt maksimal 12.000 karakter.")
        strategy = payload.get("strategy", "adaptive")
        if strategy not in {"adaptive", "cheapest", "best_single"}:
            raise ValueError("strategy harus adaptive, cheapest, atau best_single.")
        try:
            threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
            max_tokens = int(payload.get("max_tokens", 256))
            temperature = float(payload.get("temperature", 0.3))
        except (TypeError, ValueError) as exc:
            raise ValueError("Nilai threshold, max_tokens, atau temperature tidak valid.") from exc
        if isinstance(payload.get("max_tokens", 256), bool) or not math.isfinite(threshold) or not 0.5 <= threshold <= 0.95:
            raise ValueError("threshold harus antara 0,50 dan 0,95.")
        if not 32 <= max_tokens <= 1024:
            raise ValueError("max_tokens harus antara 32 dan 1.024.")
        if not math.isfinite(temperature) or not 0 <= temperature <= 1.5:
            raise ValueError("temperature harus antara 0 dan 1,5.")
        return prompt.strip(), strategy, threshold, max_tokens, temperature

    def _route(self, payload: dict[str, Any]) -> None:
        prompt, strategy, threshold, max_tokens, temperature = self._request(payload)
        route = score_candidates(prompt, threshold, strategy)
        model_key = payload.get("model_key")
        if model_key is not None:
            if not isinstance(model_key, str):
                raise ValueError("model_key harus berupa string atau null.")
            model_key = model_key.strip()
            if model_key and model_key.lower() != "auto":
                if model_key not in MODEL_REGISTRY:
                    raise ValueError(f"model_key harus salah satu dari: {', '.join(MODEL_REGISTRY)}")
                selected = MODEL_REGISTRY[model_key]
                route.update({
                    "strategy": "manual",
                    "selected_model": selected["label"],
                    "selected_model_key": model_key,
                    "selected_model_id": selected["model_id"],
                    "reason": f"{selected['label']} dipilih langsung dari dropdown; ambang routing tidak digunakan.",
                })
        started = time.perf_counter()
        result = generate_on_modal(route["selected_model_key"], prompt, max_tokens, temperature)
        route["selected_model"] = result["label"]
        route["selected_model_id"] = result["model_id"]
        self._json(200, {
            "request_id": str(uuid.uuid4()),
            "route": route,
            "inference": {
                "answer": result["answer"],
                "latency_seconds": round(float(result["elapsed_seconds"]), 2),
                "request_seconds": round(time.perf_counter() - started, 2),
                "cold_start": None,
            },
        })

    def _compare(self, payload: dict[str, Any]) -> None:
        prompt, strategy, threshold, max_tokens, temperature = self._request(payload)
        route = score_candidates(prompt, threshold, strategy)
        results = compare_on_modal(prompt, max_tokens, temperature)
        self._json(200, {
            "request_id": str(uuid.uuid4()),
            "route": route,
            "results": [
                {
                    **row,
                    "latency_seconds": round(float(row["elapsed_seconds"]), 2),
                }
                for row in results
            ],
        })

    def _evaluate(self, payload: dict[str, Any]) -> None:
        try:
            threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError) as exc:
            raise ValueError("threshold harus numerik.") from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold harus antara 0 dan 1.")
        records = load_benchmark()
        metrics = evaluate_benchmark(
            records,
            DEFAULT_COSTS,
            threshold,
            methods=["cheapest", "best_single", "adaptive", "oracle"],
        )
        self._json(200, {
            "source": "RouteLLM gpt4_judge_battles",
            "rows": int(len(records)),
            "queries": int(records["query_id"].nunique()),
            "models": sorted(records["model"].unique().tolist()),
            "cost_note": "Bobot relatif hipotetis; data ini membandingkan Mixtral dan GPT-4, bukan Qwen yang di-host di Modal.",
            "metrics": metrics.to_dict(orient="records"),
        })

    def _start_calibration(self, payload: dict[str, Any]) -> None:
        try:
            prompt_count = int(payload.get("prompt_count", 80))
            threshold = float(payload.get("threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError) as exc:
            raise ValueError("Jumlah prompt atau ambang tidak valid.") from exc
        if isinstance(payload.get("prompt_count", 80), bool) or not 20 <= prompt_count <= 200:
            raise ValueError("prompt_count harus antara 20 dan 200.")
        if not math.isfinite(threshold) or not 0.5 <= threshold <= 0.95:
            raise ValueError("threshold harus antara 0,50 dan 0,95.")

        job_id = str(uuid.uuid4())
        with _CALIBRATION_LOCK:
            if _CALIBRATION_JOB["status"] in {"queued", "running"}:
                self._json(409, {"error": "Kalibrasi sedang berjalan. Pantau progresnya di panel kalibrasi."})
                return
            _CALIBRATION_JOB.update({
                "job_id": job_id,
                "status": "queued",
                "phase": "preparing",
                "completed": 0,
                "total": prompt_count,
                "message": "Menyiapkan prompt dan memeriksa cache kalibrasi.",
                "result": None,
                "error": None,
            })

        def update_progress(progress: dict[str, Any]) -> None:
            with _CALIBRATION_LOCK:
                _CALIBRATION_JOB.update(progress)
                _CALIBRATION_JOB["status"] = "running"

        def worker() -> None:
            try:
                result = run_calibration(prompt_count, threshold, update_progress)
                with _CALIBRATION_LOCK:
                    _CALIBRATION_JOB.update({
                        "status": "complete",
                        "phase": "complete",
                        "completed": prompt_count,
                        "total": prompt_count,
                        "message": "Kalibrasi selesai dan hasil tersimpan untuk routing live.",
                        "result": result,
                        "error": None,
                    })
            except Exception as exc:
                with _CALIBRATION_LOCK:
                    _CALIBRATION_JOB.update({
                        "status": "failed",
                        "phase": "failed",
                        "message": "Kalibrasi berhenti. Hasil yang sudah tersimpan bisa dilanjutkan tanpa mengulangnya.",
                        "error": str(exc)[:800],
                    })

        threading.Thread(target=worker, name="qwen38-calibration", daemon=True).start()
        self._json(202, {"job_id": job_id, "status": "queued", "prompt_count": prompt_count})

    def _json(self, status: int, value: Any) -> None:
        body = json.dumps(_clean_number(value), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    if not WEB.exists():
        raise SystemExit(f"Folder web/ belum ada: {WEB}")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"LLM Routing Lab berjalan di http://{HOST}:{PORT}")
    print("Tekan Ctrl+C untuk berhenti.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Menutup server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
