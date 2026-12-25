"""Report matched Week 12 decisions from cached replay records."""

from __future__ import annotations

import csv
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np


PRIMARY = ('v2', 'corrected', 'legacy', 'v0', 'expert', 'best_fixed', 'random_mix', 'retry')
NAMES = {
    'v2': 'VeriDART-V2',
    'corrected': 'VeriDART terkoreksi',
    'legacy': 'VeriDART historis (γ=0,02)',
    'v0': 'V0 (contract)',
    'expert': '8B tetap',
    'best_fixed': 'Model tetap terbaik di data latih',
    'random_mix': 'Campuran acak dua model',
    'retry': 'Ulangan model yang sama',
    'failure': 'Prediksi gagal saja',
    'replace': 'Selalu ganti setelah membeli',
    'menu_3': 'Tiga mode',
    'menu_4': 'Empat mode',
    'no_test_list': 'Tanpa daftar tes MBPP',
    'no_templates': 'Tanpa pola templat awal',
    'same_checkpoint': '4B Original menggantikan Instruct',
}
METRICS = ('accuracy_pp', 'api_usd_1k', 'gpu_usd_1k')
SCALES = np.array([100, 1000, 1000])
BOOTSTRAPS = 5000
API_CAP = 5.409


def _matched(dataset: str, records: list[dict]) -> dict[str, list[dict]]:
    policies = defaultdict(dict)
    task_metadata = {}
    group_folds = {}
    for row in records:
        policy, task, run = row['policy'], row['task_id'], row['run_id']
        group, task_type, fold = row['group'], row['task_type'], row['fold']
        key = (task, run)
        if key in policies[policy]:
            raise ValueError(f'{dataset}/{policy}: duplicate decision {key}')
        if task_metadata.setdefault(task, (group, task_type, fold)) != (group, task_type, fold):
            raise ValueError(f'{dataset}: inconsistent group, type, or fold for {task}')
        if group_folds.setdefault(group, fold) != fold:
            raise ValueError(f'{dataset}: group {group} spans folds')
        policies[policy][key] = row

    if 'v2' not in policies:
        raise ValueError(f'{dataset}: no v2 decisions')
    v2 = policies['v2']
    keys = sorted(v2)
    order = [policy for policy in PRIMARY if policy in policies]
    order.extend(sorted(policies.keys() - PRIMARY))
    matched = {}
    for policy in order:
        rows = policies[policy]
        if rows.keys() != v2.keys():
            raise ValueError(
                f'{dataset}/{policy}: unmatched (task_id, run_id) keys vs v2; '
                f'missing={len(v2.keys() - rows.keys())}, extra={len(rows.keys() - v2.keys())}'
            )
        if any(rows[key]['reference'] != v2[key]['reference'] for key in keys):
            raise ValueError(f'{dataset}/{policy}: mismatched 8B reference verdicts')
        matched[policy] = [rows[key] for key in keys]
    return matched


def _ratio(count: int, total: int) -> float | None:
    return count / total if total else None


def _summary(dataset: str, policy: str, rows: list[dict]) -> dict:
    runs = len(rows)
    passed = fsum(row['passed'] for row in rows)
    gpu_cost = None
    if all(row['gpu'] not in ('', None) for row in rows):
        gpu_cost = 1000 * fsum(row['gpu'] for row in rows) / runs
    result = dict(
        dataset=dataset, policy=policy, runs=runs, tasks=len({row['task_id'] for row in rows}),
        groups=len({row['group'] for row in rows}), passed=passed,
        accuracy_pct=100 * passed / runs,
        delta_vs_reference_pp=100 * (passed - sum(row['reference'] for row in rows)) / runs,
        api_usd_1k=1000 * fsum(row['api'] for row in rows) / runs,
        gpu_usd_1k=gpu_cost,
        second_calls=None, second_call_rate=None, calls_per_request=None, max_calls=None,
        first_wrong=None, first_accepted=None, wrong_and_accepted=None, first_acceptance_rate=None,
        accept_given_wrong=None, wrong_given_accept=None, first_valid_rate=None,
        first_rescues=None, first_harms=None, latency_samples=0,
        latency_p50_us=None, latency_p95_us=None,
    )
    if policy == 'legacy':
        return result
    if policy == 'random_mix':
        # Expectation over a one-call control; do not infer draft outcomes from it.
        return result | dict(second_calls=0, second_call_rate=0.0, calls_per_request=1.0, max_calls=1)

    accepted = wrong = wrong_and_accepted = rescued = harmed = valid = 0
    latency = []
    for row in rows:
        first = row['first_pass']
        no_second = not row['second']
        accepted += no_second
        wrong += not first
        wrong_and_accepted += no_second and not first
        rescued += row['passed'] > first
        harmed += row['passed'] < first
        valid += row['first_valid']
        if row['latency_us'] not in ('', None):
            latency.append(row['latency_us'])

    second_calls = runs - accepted
    result.update(
        second_calls=second_calls, second_call_rate=second_calls / runs,
        calls_per_request=1 + second_calls / runs, max_calls=1 + bool(second_calls),
        first_wrong=wrong, first_accepted=accepted, wrong_and_accepted=wrong_and_accepted,
        first_acceptance_rate=accepted / runs, accept_given_wrong=_ratio(wrong_and_accepted, wrong),
        wrong_given_accept=_ratio(wrong_and_accepted, accepted), first_valid_rate=valid / runs,
        first_rescues=rescued, first_harms=harmed, latency_samples=len(latency),
    )
    if latency:
        result['latency_p50_us'], result['latency_p95_us'] = np.percentile(latency, [50, 95])
    return result


def _paired(dataset: str, rows_by_policy: dict[str, list[dict]], candidate='v2') -> list[dict]:
    """Unequal groups still give each request equal weight in the point estimate.

    >>> win = dict(group='a', passed=1, api=0.002, gpu=0.001)
    >>> loss = dict(win, group='b', passed=0)
    >>> archived = [dict(row, passed=0, gpu='') for row in (win, win, loss)]
    >>> result, = _paired('pilot', {'v2': [win, win, loss], 'legacy': archived})
    >>> assert abs(result['delta_accuracy_pp'] - 200 / 3) < 1e-12
    >>> assert result['loo_worst_group_accuracy_pp'] == 'a'
    >>> assert result['loo_worst_delta_accuracy_pp'] == 0
    >>> assert result['ci_low_gpu_usd_1k'] is None
    """
    baselines = [policy for policy in rows_by_policy if policy != candidate]
    if not baselines:
        return []
    rows = rows_by_policy[candidate]
    groups, group_index, sizes = np.unique(
        [row['group'] for row in rows], return_inverse=True, return_counts=True,
    )

    def scores(rows):
        return np.array([
            (row['passed'], row['api'], np.nan if row['gpu'] in ('', None) else row['gpu'])
            for row in rows
        ], dtype=float)

    candidate_scores = scores(rows)
    group_deltas = np.zeros((len(groups), len(baselines), len(METRICS)))
    for i, policy in enumerate(baselines):
        np.add.at(group_deltas[:, i], group_index, candidate_scores - scores(rows_by_policy[policy]))
    totals = group_deltas.sum(axis=0)
    delta = totals / len(rows) * SCALES

    # Multinomial counts are equivalent to drawing G groups with replacement.
    # Reuse weights across every policy and metric; keep memory bounded by batches.
    rng = np.random.default_rng(42)
    uniform = np.full(len(groups), 1.0 / len(groups))
    estimates = np.empty((BOOTSTRAPS, *delta.shape))
    flat_deltas = group_deltas.reshape(len(groups), -1)
    for start in range(0, BOOTSTRAPS, 128):
        batch = estimates[start:start + 128]
        weights = rng.multinomial(len(groups), uniform, size=len(batch)).astype(float)
        sums = (weights @ flat_deltas).reshape(batch.shape)
        batch[:] = sums / (weights @ sizes)[:, None, None] * SCALES
    low, high = np.percentile(estimates, [2.5, 97.5], axis=0)

    if len(groups) > 1:
        dropped = (totals - group_deltas) / (len(rows) - sizes)[:, None, None] * SCALES
    results = []
    for i, policy in enumerate(baselines):
        result = dict(dataset=dataset, policy=candidate, comparator=policy, groups=len(groups),
                      runs=len(rows), bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=42)
        for j, metric in enumerate(METRICS):
            value = delta[i, j]
            observable = np.isfinite(value)
            result[f'delta_{metric}'] = value if observable else None
            result[f'ci_low_{metric}'] = low[i, j] if observable else None
            result[f'ci_high_{metric}'] = high[i, j] if observable else None
            group = worst = shift_group = shift = None
            if observable and len(groups) > 1:
                without_group = dropped[:, i, j]
                worst_index = (np.argmin if j == 0 else np.argmax)(without_group)
                group, worst = groups[worst_index], without_group[worst_index]
                shifts = without_group - value
                shift_index = np.argmax(np.abs(shifts))
                shift_group, shift = groups[shift_index], shifts[shift_index]
            result[f'loo_worst_group_{metric}'] = group
            result[f'loo_worst_delta_{metric}'] = worst
            result[f'loo_max_shift_group_{metric}'] = shift_group
            result[f'loo_max_shift_{metric}'] = shift
        results.append(result)
    return results


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _number(value, spec='.2f') -> str:
    return '—' if value is None else format(value, spec).replace('.', ',')


def _percent(value: float | None) -> str:
    return '—' if value is None else f'{_number(100 * value, ".1f")}%'


def _cell(value) -> str:
    return str(value).replace('|', r'\|')


def _table(headers, rows) -> list[str]:
    return [
        '| ' + ' | '.join(_cell(header) for header in headers) + ' |',
        '| ' + ' | '.join('---' for _ in headers) + ' |',
        *('| ' + ' | '.join(_cell(value) for value in row) + ' |' for row in rows),
        '',
    ]


def _interval(row: dict, metric: str, spec: str) -> str:
    if row[f'delta_{metric}'] is None:
        return '—'
    delta = _number(row[f'delta_{metric}'], spec)
    low = _number(row[f'ci_low_{metric}'], spec)
    high = _number(row[f'ci_high_{metric}'], spec)
    return f'{delta} [{low}; {high}]'


def _evidence(row: dict) -> str:
    low, high = row['ci_low_accuracy_pp'], row['ci_high_accuracy_pp']
    if row['groups'] < 2:
        return 'Hanya satu grup; tidak cukup untuk inferensi'
    if low <= 0 <= high:
        return 'IK memuat nol; belum ada bukti perbedaan'
    if high < 0:
        return 'V2 lebih rendah; IK di bawah nol'
    if row['loo_worst_delta_accuracy_pp'] <= 0:
        return 'IK di atas nol, tetapi keunggulan hilang tanpa satu grup'
    return 'V2 lebih tinggi; IK di atas nol'


def _gate(summary: dict[str, dict], paired: dict[str, dict]) -> list[str]:
    v2 = summary['v2']
    corrected = summary.get('corrected')
    accuracy_ok = v2['accuracy_pct'] >= 80
    capped = v2['api_usd_1k'] <= API_CAP
    budget_ok = corrected is not None and v2['api_usd_1k'] <= corrected['api_usd_1k']
    calls_ok = v2['max_calls'] <= 2
    passed = accuracy_ok and capped and budget_ok and calls_ok

    def status(ok: bool) -> str:
        return 'terpenuhi' if ok else 'tidak terpenuhi'

    lines = [
        f'**Target operasional pilot: {status(passed)}.**',
        '',
        f'- Akurasi ≥80%: {_number(v2["accuracy_pct"])}% ({status(accuracy_ok)}).',
        f'- API ≤{_number(API_CAP, ".3f")} USD/1.000: '
        f'{_number(v2["api_usd_1k"], ".3f")} ({status(capped)}).',
    ]
    if corrected is None:
        lines.append('- Biaya relatif terhadap pembanding terkoreksi: belum dapat dinilai.')
    else:
        lines.append(
            f'- API tidak lebih mahal dari pembanding terkoreksi '
            f'({_number(corrected["api_usd_1k"], ".3f")} USD/1.000): {status(budget_ok)}.'
        )
    lines.extend((f'- Maksimal dua panggilan: {v2["max_calls"]} ({status(calls_ok)}).', ''))
    comparison = paired.get('corrected')
    if comparison is None:
        lines.append('Tanpa pembanding terkoreksi, hasil pilot hanya diagnostik.')
    elif comparison['groups'] > 1 and comparison['ci_low_accuracy_pp'] > 0 and (
        comparison['loo_worst_delta_accuracy_pp'] > 0
    ):
        lines.append('Bukti peningkatan terhadap pembanding terkoreksi berlaku pada replay pilot ini.')
    else:
        lines.append('Bukti peningkatan terhadap pembanding terkoreksi belum cukup; hasil eksploratif.')
    if not accuracy_ok:
        lines.append('Penghematan biaya tidak menggantikan target akurasi 80%.')
    return [*lines, '']


def _attribution(policies: dict[str, list[dict]]) -> list[str]:
    if not {'v2', 'v0', 'legacy'} <= policies.keys():
        return []
    v2, v0 = policies['v2'], policies['v0']
    extra = sum(bool(r['second']) and not b['second'] for r, b in zip(v2, v0))
    dropped = sum(bool(b['second']) and not r['second'] for r, b in zip(v2, v0))
    wins = sum(r['passed'] > b['passed'] for r, b in zip(v2, v0))
    harms = sum(r['passed'] < b['passed'] for r, b in zip(v2, v0))
    changed = sum(r['returned'] != b['returned'] for r, b in zip(v2, v0))
    legacy_cost = fsum(r['api'] for r in policies['legacy'])
    pct = 100 * (fsum(r['api'] for r in v2) / legacy_cost - 1)
    fragments = [r for r in v2 if r['task_type'] == 'data_science']
    return [
        '### Dampak keputusan V2', '',
        f'Dibanding V0, V2 membeli kandidat kedua pada {extra} permintaan tambahan dan '
        f'melewatkannya pada {dropped} permintaan. Model yang dikembalikan berubah '
        f'{changed} kali. Hasil akhir: {wins} salah menjadi benar, {harms} benar menjadi salah. '
        'Angka ini membandingkan dua kebijakan, bukan jawaban akhir dengan draf pertama.', '',
        f'Pada {len(fragments)} keputusan data science, V2 meminta kandidat kedua '
        f'{sum(bool(r["second"]) for r in fragments)} kali. '
        f'Perubahan biaya API simulasi V2 terhadap arsip historis pada seluruh tipe: {_number(pct, "+.2f")}%.',
        '',
    ]


def _dataset_report(title: str, summary_rows: list[dict], paired_rows: list[dict],
                    slice_rows: list[dict]) -> list[str]:
    summary = {row['policy']: row for row in summary_rows}
    paired = {row['comparator']: row for row in paired_rows}
    v2 = summary['v2']
    lines = [
        f'## {title}', '',
        f'{v2["tasks"]} soal, {v2["groups"]} grup asal, '
        f'{v2["runs"]} keputusan per kebijakan.', '',
    ]
    if v2['dataset'] == 'pilot':
        lines.extend(_gate(summary, paired))
    else:
        lines.extend((
            'Setelah grup asal pilot dikeluarkan, kebijakan yang belajar dilatih ulang dengan '
            'validasi silang lima fold menurut grup pada data non-thinking. Ini bukan transfer '
            'tanpa pelatihan ulang. Arsip ini pernah dianalisis; hasilnya bukan validasi '
            'independen dan tidak dicampur dengan pilot.', '',
        ))

    lines.extend(_table(
        ('Kebijakan', 'Lulus / total', 'Akurasi', 'API (USD/1.000)', 'GPU (USD/1.000)',
         'Panggilan / permintaan', 'Panggilan kedua'),
        ((NAMES[row['policy']], f'{_number(row["passed"], "g")}/{row["runs"]}',
          f'{_number(row["accuracy_pct"])}%', _number(row['api_usd_1k'], '.3f'),
          _number(row['gpu_usd_1k'], '.3f'), _number(row['calls_per_request'], '.3f'),
          _percent(row['second_call_rate'])) for row in summary_rows if row['policy'] in NAMES),
    ))

    def comparison(policy: str) -> tuple:
        if policy not in paired:
            return NAMES[policy], '—', '—', '—', '—', 'Tidak tersedia'
        row = paired[policy]
        worst = _number(row['loo_worst_delta_accuracy_pp'], '+.2f')
        group = row['loo_worst_group_accuracy_pp']
        evidence = _evidence(row)
        if policy == 'legacy':
            evidence += ' (deskriptif; arsip historis)'
        return (NAMES[policy], _interval(row, 'accuracy_pp', '+.2f'),
                _interval(row, 'api_usd_1k', '+.3f'), _interval(row, 'gpu_usd_1k', '+.3f'),
                f'{worst} ({group})' if group is not None else worst, evidence)

    lines.extend(_table(
        ('V2 dikurangi pembanding', 'Δ akurasi (pp) [IK 95%]', 'Δ API [IK 95%]',
         'Δ GPU [IK 95%]', 'Δ akurasi terendah saat satu grup dikeluarkan (pp)', 'Bukti akurasi'),
        (comparison(policy) for policy in PRIMARY if policy != 'v2'),
    ))
    if v2['dataset'] == 'pilot':
        without_tests = paired.get('no_test_list')
        if without_tests is not None:
            lines.append(
                f'Tanpa daftar tes MBPP, varian V2 mencapai '
                f'{_number(summary["no_test_list"]["accuracy_pct"])}%; '
                f'V2 utama dikurangi varian itu {_interval(without_tests, "accuracy_pp", "+.2f")} '
                'pp (IK 95%).'
            )
        else:
            lines.append('Sensitivitas tanpa daftar tes MBPP tidak tersedia pada keputusan pilot.')
    lines.extend(('', '### Keputusan draf dan waktu router', ''))
    lines.extend(_table(
        ('Kebijakan', 'Draf diterima', 'Draf salah', 'Salah dan diterima', 'Terima | salah',
         'Salah | terima', 'Perbaikan / kerusakan', 'p50 / p95 (µs)'),
        ((NAMES[row['policy']], _number(row['first_accepted'], 'd'), _number(row['first_wrong'], 'd'),
          _number(row['wrong_and_accepted'], 'd'), _percent(row['accept_given_wrong']),
          _percent(row['wrong_given_accept']),
          f'{_number(row["first_rescues"], "d")} / {_number(row["first_harms"], "d")}',
          f'{_number(row["latency_p50_us"], ".1f")} / {_number(row["latency_p95_us"], ".1f")}')
         for row in summary_rows if row['policy'] in NAMES and row['first_accepted'] is not None),
    ))

    corrected_by_type = {row['task_type']: row for row in slice_rows if row['policy'] == 'corrected'}
    lines.extend(('### Hasil V2 menurut tipe tugas', ''))
    lines.extend(_table(
        ('Tipe tugas', 'Soal / keputusan', 'Akurasi V2', 'Δ vs terkoreksi (pp)',
         'API V2 (USD/1.000)', 'Perbaikan / kerusakan'),
        ((row['task_type'], f'{row["tasks"]}/{row["runs"]}', f'{_number(row["accuracy_pct"])}%',
          _number(row['accuracy_pct'] - corrected_by_type[row['task_type']]['accuracy_pct'], '+.2f')
          if row['task_type'] in corrected_by_type else '—',
          _number(row['api_usd_1k'], '.3f'), f'{row["first_rescues"]} / {row["first_harms"]}')
         for row in slice_rows if row['policy'] == 'v2'),
    ))
    return lines


def write_report(out: Path, pilot: list[dict], transfer: list[dict], elapsed: float) -> None:
    """Write the Indonesian report and three CSV tables, with one match per request."""
    matched_pilot = _matched('pilot', pilot)
    datasets = [('pilot', 'Pilot lintas model dan mode', matched_pilot)]
    if transfer:
        matched_transfer = _matched('transfer', transfer)
        pilot_groups = {row['group'] for row in matched_pilot['v2']}
        overlap = pilot_groups.intersection(row['group'] for row in matched_transfer['v2'])
        if overlap:
            raise ValueError(f'transfer: {len(overlap)} source groups also occur in pilot')
        datasets.append(('transfer', 'Transfer non-thinking setelah pembersihan', matched_transfer))

    lines = [
        '# Week 12 — VeriDART-V2', '',
        'Replay offline dari hasil yang sudah tersimpan, tanpa generasi baru atau eksekusi jawaban. '
        f'Waktu replay tercatat: {_number(elapsed, ".1f")} detik; ini bukan latensi layanan.', '',
    ]
    summary, paired, slices = [], [], []
    for dataset, title, policies in datasets:
        summary_rows = [_summary(dataset, policy, rows) for policy, rows in policies.items()]
        paired_rows = _paired(dataset, policies)
        slice_rows = []
        for policy, rows in policies.items():
            by_type = defaultdict(list)
            for row in rows:
                by_type[row['task_type']].append(row)
            for task_type, typed_rows in sorted(by_type.items()):
                slice_rows.append(dict(task_type=task_type, **_summary(dataset, policy, typed_rows)))
        summary.extend(summary_rows)
        paired.extend(paired_rows)
        slices.extend(slice_rows)
        lines.extend(_dataset_report(title, summary_rows, paired_rows, slice_rows))
        lines.extend(_attribution(policies))
    if not transfer:
        lines.extend(('## Transfer non-thinking setelah pembersihan', '',
                      'Keputusan transfer tidak tersedia; hasil tidak dilaporkan.', ''))

    lines.extend((
        '## Cara membaca hasil', '',
        '- Jalankan `python -B -m pipeline.week12` dari root proyek. Sumber: arsip Week 10 dan '
        'pool non-thinking, bukan generasi Week 11. V2 memakai Ridge untuk pemilihan akhir serta '
        'regresi manfaat bersih setelah keputusan pemilih diprediksi silang. Hanya draf yang '
        'dibeli dapat diperiksa. Tanpa dry-run lama, pesan error gabungan, atau tes akhir saat routing.',
        '- Lima fold luar per grup. Satu fold dalam memilih menu dan penalti dari 0, 0,02, 0,06. '
        'Jika tak ada yang sesuai anggaran validasi, gunakan yang termurah. Campuran acak memakai '
        'ekspektasi harga latih dengan target biaya validasi V2; harga aktual di fold luar bisa berbeda. '
        'Pembanding terkoreksi mengestimasi ulang kebijakan direct/cascade dua panggilan dengan '
        'verifier satu draf, kalibrasi grup terpisah, prior kontrak publik dan Ridge residual. '
        'Ini rekonstruksi terbatas, bukan salinan identik router lama.',
        '- Varian tanpa templat menonaktifkan klasifikasi awal berbasis frasa. Sinyal kontrak '
        'variabel eksplisit tetap tersedia. Pencatatan CPU dimulai setelah pembacaan log dan '
        'pembuatan kontrak; analisis sintaks dapat memakai cache, dan pembanding terkoreksi '
        'memprakomputasi rencana prompt. Jangan membandingkan angka itu sebagai latensi produksi.',
        '- IK persentil 95% dari 5.000 bootstrap grup asal berpasangan (seed 42). Setiap penarikan '
        'membawa seluruh soal dan ulangan dalam grup, lalu menghitung rerata per permintaan. '
        'Penarikan yang sama dipakai untuk semua pembanding dalam tiap kumpulan. IK per pembanding '
        'tidak dikoreksi untuk perbandingan berganda dan tidak mencakup pengulangan pelatihan.',
        '- Biaya API simulasi dan catatan biaya GPU dilaporkan terpisah dalam USD per 1.000 permintaan. '
        'Arsip historis dan campuran acak memakai nilai rerata atau ekspektasi, bukan verdict biner '
        'per ulangan. Skor historis berasal dari fold arsip; penandingan soal tidak menyamakan '
        'protokol pemisahan atau akuntansi. Biaya GPU, jejak panggilan, draf, dan waktu CPU historis '
        'tidak diketahui.',
        '- “Diterima” berarti draf pertama dikembalikan tanpa membeli draf kedua. Dua rasio mikro '
        'membagi jumlah draf salah yang diterima dengan seluruh draf salah atau seluruh draf yang '
        'diterima. Perbaikan/kerusakan berarti hasil akhir mengubah verdict draf pertama dari '
        'salah ke benar atau sebaliknya. P50/p95 hanya mengukur CPU router pada replay.',
        '- Kedua arsip pernah dilihat. Hasil tidak mengukur generalisasi ke soal baru, perbaikan '
        'repositori lintas berkas, atau dampak biaya dan latensi layanan nyata.', '',
        '[Ringkasan kebijakan](results_v2/summary.csv) · [Pasangan dan pengaruh grup](results_v2/paired.csv) '
        '· [Irisan tipe tugas](results_v2/slices.csv)', '',
        '[Sensitivitas biaya rata-rata, tes publik dan pasangan](results_v2/sensitivity.csv) · '
        '[Seluruh pasangan per soal](results_v2/pairings.csv) · [Pilihan per fold](results_v2/selection.csv) · '
        '[Manifest](results_v2/manifest.json)', '',
        '[Keputusan pilot](results_v2/pilot_decisions.csv) · [Keputusan transfer](results_v2/transfer_decisions.csv) · '
        '[Bobot V2 untuk inferensi](results_v2/router.json). Ekspor dilatih ulang pada seluruh pilot dengan '
        'konfigurasi paling sering dipilih; skor laporan selalu dari fold luar, bukan model ekspor.', '',
    ))
    results = out / 'results_v2'
    results.mkdir(parents=True, exist_ok=True)
    _write_csv(results / 'summary.csv', summary)
    if paired:
        _write_csv(results / 'paired.csv', paired)
    else:
        (results / 'paired.csv').write_text('dataset,policy,comparator\n', encoding='utf-8')
    _write_csv(results / 'slices.csv', slices)
    (out / 'Laporan_Week_12.md').write_text('\n'.join(lines), encoding='utf-8')
