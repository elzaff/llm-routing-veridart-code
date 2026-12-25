"""Validate and report the completed, paired Week 11 experiment."""

from __future__ import annotations

import csv
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from random import Random
from typing import NamedTuple

_MODELS = ("qwen3-1.7b-think", "qwen3-4b-original-think", "qwen3-8b-think")
_CAPS = (16_384, 24_576)
_REPEATS = range(3)
_TASK_COUNT = 40
_RUNS_PER_GROUP = _TASK_COUNT * len(_REPEATS)
_GROUPS = tuple(product(_MODELS, _CAPS))
_BOOTSTRAP_SAMPLES = 5_000
_BOOTSTRAP_SEED = 42
_RUN_FIELDS = (
    "model_id", "task_id", "run_id", "seed", "max_tokens", "output_tokens",
    "reasoning_tokens", "finish_reason", "full_tests_ok", "seconds",
    "wall_seconds", "peak_vram_mib", "model_version",
)
_TIMINGS = ("seconds", "wall_seconds", "peak_vram_mib")
_SHARED_FIELDS = tuple(field for field in _RUN_FIELDS if field != "max_tokens")
_PER_RUN_CSV = "per_run.csv"
_SUMMARY_CSV = "summary.csv"

_Group = tuple[str, int]
_Key = tuple[str, str, int, int]
_Totals = tuple[int, int, int, float, float]


class _Metrics(NamedTuple):
    full_test_accuracy: float
    truncation_rate: float
    active_tokens_per_second: float
    wall_tokens_per_second: float
    gpu_seconds_per_pass: float | None


def _validate(rows: list[dict]) -> tuple[dict[_Key, dict], list[str], dict[str, str]]:
    expected = len(_GROUPS) * _RUNS_PER_GROUP
    if len(rows) != expected:
        raise ValueError(f"Week 11 requires {expected} graded rows; got {len(rows)}")

    by_key: dict[_Key, dict] = {}
    tasks: set[str] = set()
    versions: dict[str, str] = {}
    for row_number, row in enumerate(rows, 1):
        where = f"Week 11 row {row_number}"
        missing = set(_RUN_FIELDS).difference(row)
        if missing:
            raise ValueError(f"{where}: missing fields {', '.join(sorted(missing))}")
        model, task, repeat, cap = (row[field] for field in ("model_id", "task_id", "run_id", "max_tokens"))
        if model not in _MODELS or type(cap) is not int or cap not in _CAPS:
            raise ValueError(f"{where}: unexpected model or cap: {model!r}, {cap!r}")
        if not isinstance(task, str) or not task.strip() or type(repeat) is not int or repeat not in _REPEATS:
            raise ValueError(f"{where}: invalid task_id or run_id: {task!r}, {repeat!r}")
        key = (model, task, repeat, cap)
        if key in by_key:
            raise ValueError(f"{where}: duplicate run {key}")

        if type(row["seed"]) is not int or type(row["full_tests_ok"]) is not bool:
            raise ValueError(f"{where}: seed must be an integer and full_tests_ok must be a boolean")
        output, reasoning, finish = (row[field] for field in ("output_tokens", "reasoning_tokens", "finish_reason"))
        if type(output) is not int or type(reasoning) is not int or not 0 <= reasoning <= output <= cap:
            raise ValueError(f"{where}: invalid token counts")
        if finish not in ("stop", "length") or (finish == "length" and output != cap):
            raise ValueError(f"{where}: finish_reason does not match the token limit")
        for field in _TIMINGS:
            value = row[field]
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{where}: invalid {field}")
        if not 0 < row["seconds"] <= row["wall_seconds"]:
            raise ValueError(f"{where}: expected 0 < seconds <= wall_seconds")

        version = row["model_version"]
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{where}: missing model_version")
        if versions.setdefault(model, version) != version:
            raise ValueError(f"{where}: mixed model versions for {model}")
        by_key[key] = row
        tasks.add(task)

    if len(tasks) != _TASK_COUNT:
        raise ValueError(f"Week 11 requires the same {_TASK_COUNT} tasks in every group; got {len(tasks)} distinct tasks")
    # Unique in-domain keys filling the Cartesian product guarantee all three repeats per cell.
    ordered_tasks = sorted(tasks)
    short_cap, long_cap = _CAPS
    for pair in product(_MODELS, ordered_tasks, _REPEATS):
        short, long = by_key[(*pair, short_cap)], by_key[(*pair, long_cap)]
        if long["output_tokens"] <= short_cap:
            if any(short[field] != long[field] for field in _SHARED_FIELDS):
                raise ValueError(f"Week 11 pair {pair}: shared completion differs between caps")
        elif (
            short["finish_reason"] != "length"
            or short["seed"] != long["seed"]
            or short["reasoning_tokens"] > long["reasoning_tokens"]
            or any(short[field] > long[field] for field in _TIMINGS)
        ):
            raise ValueError(f"Week 11 pair {pair}: inconsistent cutoff prefix or measurement")
    return by_key, ordered_tasks, versions


def _totals(rows: list[dict]) -> _Totals:
    return (
        sum(row["full_tests_ok"] for row in rows),
        sum(row["finish_reason"] == "length" for row in rows),
        sum(row["output_tokens"] for row in rows),
        sum(row["seconds"] for row in rows),
        sum(row["wall_seconds"] for row in rows),
    )


def _metrics(passed: int, truncated: int, tokens: int, active: float, wall: float) -> _Metrics:
    return _Metrics(
        passed / _RUNS_PER_GROUP, truncated / _RUNS_PER_GROUP,
        tokens / active, tokens / wall, active / passed if passed else None,
    )


def _summaries(by_key: dict[_Key, dict], tasks: list[str], versions: dict[str, str]):
    summary = {}
    clusters = {}
    for model, cap in _GROUPS:
        by_task = [[by_key[model, task, repeat, cap] for repeat in _REPEATS] for task in tasks]
        group = (model, cap)
        clusters[group] = [_totals(repeats) for repeats in by_task]
        passed, truncated, tokens, active, wall = map(sum, zip(*clusters[group]))
        summary[group] = {
            "model_id": model,
            "model_version": versions[model],
            "max_tokens": cap,
            "tasks": len(tasks),
            "runs": _RUNS_PER_GROUP,
            "passed": passed,
            "truncated": truncated,
            "total_output_tokens": tokens,
            "total_reasoning_tokens": sum(row["reasoning_tokens"] for repeats in by_task for row in repeats),
            "total_active_seconds": active,
            "total_wall_seconds": wall,
            "peak_vram_mib": max(row["peak_vram_mib"] for repeats in by_task for row in repeats),
            **_metrics(passed, truncated, tokens, active, wall)._asdict(),
        }
    return summary, clusters


def _percentile(ordered: list[float], probability: float) -> float:
    index = probability * (len(ordered) - 1)
    lower = int(index)
    return ordered[lower] + (ordered[lower + 1] - ordered[lower]) * (index - lower)


def _paired_intervals(clusters: dict[_Group, list[_Totals]], pairs: list[tuple[_Group, _Group]]):
    samples = [[[] for _ in _Metrics._fields] for _ in pairs]
    rng = Random(_BOOTSTRAP_SEED)
    population = range(_TASK_COUNT)
    for _ in range(_BOOTSTRAP_SAMPLES):
        indices = rng.choices(population, k=_TASK_COUNT)
        measured = {
            group: _metrics(*map(sum, zip(*(totals[index] for index in indices))))
            for group, totals in clusters.items()
        }
        for (target, reference), series in zip(pairs, samples):
            for a, b, values in zip(measured[target], measured[reference], series):
                if a is not None and b is not None:
                    values.append(a - b)

    def interval(values: list[float]) -> tuple[float, float] | None:
        # Do not condition the cost interval on draws where both groups happened to pass.
        if len(values) != _BOOTSTRAP_SAMPLES:
            return None
        values.sort()
        return _percentile(values, 0.025), _percentile(values, 0.975)

    return {pair: tuple(map(interval, series)) for pair, series in zip(pairs, samples)}


def _number(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "—"
    return format(value, "+.2f" if signed else ".2f").replace(".", ",")


def _budget(cap: int) -> str:
    return f"{cap:,}".replace(",", ".")


def _delta_cell(a: float | None, b: float | None, ci: tuple[float, float] | None, scale: int) -> str:
    if a is None or b is None:
        return "—"
    estimate = _number((a - b) * scale, signed=True)
    if ci is None:
        return f"{estimate} [—]"
    low, high = (_number(bound * scale, signed=True) for bound in ci)
    return f"{estimate} [{low}; {high}]"


def _interpret_caps(model: str, low: dict, high: dict, ci: tuple[float, float]) -> str:
    low_cap, high_cap = map(_budget, _CAPS)
    gains = high["passed"] - low["passed"]
    if gains == 0:
        quality = "Jumlah kelulusan sama pada sampel ini."
    else:
        direction = "lebih banyak" if gains > 0 else "lebih sedikit"
        quality = f"Batas {high_cap} menghasilkan {abs(gains)} kelulusan {direction} dari {_RUNS_PER_GROUP} percobaan."
    if ci[0] > 0:
        uncertainty = "IK 95% mendukung kenaikan akurasi."
    elif ci[1] < 0:
        uncertainty = "IK 95% mendukung penurunan akurasi."
    else:
        uncertainty = "IK 95% mencakup nol; hasil ini tidak menunjukkan bahwa kedua batas setara."
    low_time = _number(low["total_active_seconds"] / _RUNS_PER_GROUP)
    high_time = _number(high["total_active_seconds"] / _RUNS_PER_GROUP)
    return (
        f"- **`{model}`**: dari {low_cap} ke {high_cap}, percobaan yang terpotong berubah dari "
        f"{low['truncated']} menjadi {high['truncated']}. {quality} {uncertainty} "
        f"Rata-rata waktu aktif per percobaan: {low_time} → {high_time} detik."
    )


def _best(rows: list[dict], metric: str, *, lower: bool = False) -> str:
    valid = [row for row in rows if row[metric] is not None]
    if not valid:
        return "tidak terdefinisi"
    best = (min if lower else max)(row[metric] for row in valid)
    models = ", ".join(f"`{row['model_id']}`" for row in valid if row[metric] == best)
    scale = 100 if metric == "full_test_accuracy" else 1
    return f"{models} ({_number(best * scale)})"


def _report(summary, clusters) -> str:
    short_cap, long_cap = _CAPS
    cap_pairs = [((model, long_cap), (model, short_cap)) for model in _MODELS]
    model_pairs = [((b, cap), (a, cap)) for cap in _CAPS for a, b in combinations(_MODELS, 2)]
    intervals = _paired_intervals(clusters, cap_pairs + model_pairs)
    short_label, long_label = map(_budget, _CAPS)
    lines = [
        "# Laporan Week 11: Batas Token dan Kinerja pada GPU yang Sama",
        "",
        "## Rancangan eksperimen",
        "",
        f"Eksperimen membandingkan tiga varian Qwen3 dalam mode *thinking* pada batas {short_label} dan "
        f"{long_label} token keluaran. Sampel mencakup {_TASK_COUNT} soal algoritma LiveCodeBench dari "
        "`runs/week9/pilot_200x3x7/tasks.jsonl`, dengan tiga pengulangan per soal dan model. "
        f"Setiap kombinasi model dan batas token memiliki {_RUNS_PER_GROUP} hasil penilaian.",
        "",
        "Inferensi memakai RTX 5090 yang sama, BF16, ukuran batch 1, dan Transformers 4.57.6. "
        f"Setiap pengulangan memakai satu generasi hingga {long_label} token. Jika generasi melampaui "
        f"{short_label} token, keluaran pada batas rendah dinilai dari prefiks tersebut, dengan durasi "
        "dan puncak VRAM yang dicatat saat mencapai batas. Jika EOS tercapai pada atau sebelum batas "
        "rendah, kedua batas memakai hasil dan pengukuran yang sama.",
        "",
        "## Hasil per konfigurasi",
        "",
        "| Model | Batas token | Lulus semua tes | Terpotong | Token/detik aktif | Token/detik wall | GPU-detik/lulus | Puncak VRAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (model, cap), row in summary.items():
        lines.append(
            f"| `{model}` | {_budget(cap)} | {row['passed']}/{_RUNS_PER_GROUP} "
            f"({_number(row['full_test_accuracy'] * 100)}%) | {row['truncated']}/{_RUNS_PER_GROUP} "
            f"({_number(row['truncation_rate'] * 100)}%) | {_number(row['active_tokens_per_second'])} "
            f"| {_number(row['wall_tokens_per_second'])} | {_number(row['gpu_seconds_per_pass'])} "
            f"| {_number(row['peak_vram_mib'])} |"
        )
    lines += [
        "",
        "**Definisi metrik.** Akurasi adalah proporsi percobaan yang lulus seluruh tes. Keluaran "
        "terpotong bila generasi berhenti karena batas token (`length`), bukan karena EOS (`stop`). "
        "Laju token memakai total token keluaran, termasuk token penalaran, dibagi total durasi "
        "pada konfigurasi tersebut. Durasi aktif mencakup *prefill* dan generasi tanpa jeda yang "
        "disengaja; durasi *wall* mencakup jeda tersebut. GPU-detik per jawaban lulus memakai total "
        "durasi aktif semua percobaan, termasuk yang gagal, dibagi jumlah kelulusan. Nilai ini "
        "adalah proksi waktu komputasi, bukan pengukuran utilisasi GPU, energi, atau biaya. "
        "Tanda `—` berarti nilai tidak terdefinisi atau interval tidak dapat dihitung. "
        "Kolom `full_test_accuracy` dan `truncation_rate` pada CSV ringkasan memakai skala 0–1.",
        "",
        "## Selisih berpasangan dan interval kepercayaan 95%",
        "",
        f"IK persentil dihitung dari {_budget(_BOOTSTRAP_SAMPLES)} sampel *bootstrap* (seed {_BOOTSTRAP_SEED}). "
        f"Setiap sampel menarik {_TASK_COUNT} soal dengan pengembalian. Ketiga pengulangan dan seluruh "
        "konfigurasi tiap soal tetap bersama; rasio dihitung ulang dari total pada setiap sampel. "
        "IK GPU-detik/lulus tidak dihitung jika salah satu konfigurasi tidak memiliki kelulusan "
        "pada setidaknya satu sampel ulang. Interval bersifat eksploratif dan tidak dikoreksi "
        "untuk perbandingan berganda.",
        "",
        f"Selisih batas token adalah {long_label} dikurangi {short_label} pada model yang sama. "
        "Selisih antarmodel adalah model kedua dikurangi model pertama pada batas yang sama. "
        "Akurasi dan keterpotongan dinyatakan dalam poin persentase (pp). Nilai positif berarti "
        "metrik meningkat, termasuk untuk keterpotongan dan GPU-detik/lulus, yang lebih baik jika menurun.",
        "",
        "| Perbandingan | Δ akurasi (pp) | Δ terpotong (pp) | Δ token/detik aktif | Δ token/detik wall | Δ GPU-detik/lulus |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (target, reference), cis in intervals.items():
        model, cap = target
        baseline_model, _ = reference
        label = (
            f"`{model}`: {short_label} → {long_label}" if model == baseline_model
            else f"`{baseline_model}` → `{model}` ({_budget(cap)})"
        )
        cells = [
            _delta_cell(summary[target][metric], summary[reference][metric], ci, scale)
            for metric, ci, scale in zip(_Metrics._fields, cis, (100, 100, 1, 1, 1))
        ]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines += ["", "## Implikasi praktis", ""]
    for target, reference in cap_pairs:
        lines.append(_interpret_caps(target[0], summary[reference], summary[target], intervals[target, reference][0]))
    lines += ["", "Peringkat berikut berdasarkan estimasi titik pada sampel ini, bukan bukti keunggulan di luar sampel.", ""]
    for cap in _CAPS:
        group = [summary[model, cap] for model in _MODELS]
        lines.append(
            f"- **{_budget(cap)} token**: akurasi tertinggi (persen) {_best(group, 'full_test_accuracy')}; "
            f"laju aktif tertinggi {_best(group, 'active_tokens_per_second')}; laju *wall* tertinggi "
            f"{_best(group, 'wall_tokens_per_second')}; GPU-detik/lulus terendah "
            f"{_best(group, 'gpu_seconds_per_pass', lower=True)}."
        )
    lines += [
        "",
        "Pilih batas yang lebih tinggi berdasarkan tambahan jawaban lulus dan waktu yang dibutuhkan, "
        "bukan penurunan keterpotongan saja. Untuk kapasitas pada mesin bersama, bandingkan laju "
        "*wall*; untuk efisiensi per jawaban benar, bandingkan GPU-detik/lulus beserta IK selisihnya.",
        "",
        "## Batas interpretasi",
        "",
        f"- Hasil terbatas pada {_TASK_COUNT} soal algoritma ini. Tiga pengulangan tidak menambah "
        "jumlah soal independen; IK yang sempit tidak menunjukkan bahwa hasil berlaku pada dataset lain.",
        "- Batas rendah diukur saat prefiks dihasilkan, bukan dari proses terpisah yang berhenti "
        "pada batas rendah. Total durasi kedua batas tidak dapat dijumlahkan sebagai waktu eksperimen.",
        "- Mesin dipakai bersama dan proses dibatasi. Durasi di sini bukan latensi layanan ujung "
        "ke ujung dan tidak dibandingkan langsung dengan Modal. Eksperimen ini tidak mengukur "
        "energi, tarif, atau biaya uang.",
        "",
        "## Bukti",
        "",
        f"- [Hasil tiap percobaan]({_PER_RUN_CSV}): ID soal, pengulangan, seed, versi model, "
        "token, alasan berhenti, hasil tes, durasi, dan puncak VRAM.",
        f"- [Ringkasan per konfigurasi]({_SUMMARY_CSV}): agregat dan penyebut untuk metrik di laporan.",
    ]
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows, fields) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict], out: Path) -> None:
    """Write Week 11 evidence and report after validating the entire paired grid."""
    by_key, tasks, versions = _validate(rows)
    summary, clusters = _summaries(by_key, tasks, versions)
    report = _report(summary, clusters)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / _PER_RUN_CSV, (by_key[key] for key in sorted(by_key)), _RUN_FIELDS)
    _write_csv(out / _SUMMARY_CSV, summary.values(), next(iter(summary.values())).keys())
    (out / "Laporan_Week_11.md").write_text(report, encoding="utf-8")
