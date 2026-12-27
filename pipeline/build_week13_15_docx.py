"""Render separate reports with Pandoc, python-docx, Matplotlib and SCIENTIFIC_VISUALIZATION."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .build_week11_12_docx import chart, rows, word


WEEKS = {
    13: Path('weeks/week13_adaptive_routing'),
    14: Path('weeks/week14_failure_routing'),
    15: Path('weeks/week15_pure_routing'),
}


def _pilot(source, comparisons):
    pairs = {(r['policy'], r['comparator']): r for r in rows(source)}
    for label, policy, comparator in comparisons:
        r = pairs[policy, comparator]
        if (r['dataset'], r['groups'], r['runs'], r['bootstrap_replicates'], r['bootstrap_seed']) != (
                'pilot', '199', '600', '5000', '42'):
            raise ValueError(f'Unexpected design: {source}')
        yield label, *(float(r[k]) for k in ('delta_accuracy_pp', 'ci_low_accuracy_pp', 'ci_high_accuracy_pp'))


def _adaptive(source):
    summary = json.loads(source.read_text(encoding='utf8'))
    if 'Bootstrap by source, 5000 draws seed 42' not in summary['design']:
        raise ValueError('Review resampling settings before publishing')
    for label, key, groups in [('Pilot', 'pilot', 199), ('Grid', 'grid', 50), ('Pair100', 'pair100', 100)]:
        if summary[key]['full']['groups'] != groups:
            raise ValueError(f'Unexpected number of groups: {key}')
        r = summary[key]['versus_8b']
        yield label, r['delta_pp'], *r['delta_ci95_pp']


def _figure(week, path, force):
    folder = WEEKS[week]
    unit = '199 source groups, 200 tasks, 3 repeats'
    if week == 13:
        source = folder / 'results_selective/pilot_contrasts.csv'
        data = _pilot(source, [
            ('Hibrida awal', 'specialist_selective', 'guarded_hybrid'),
            ('Kesepakatan lokal', 'specialist_selective', 'agreement'),
            ('Semua kasus layak', 'specialist_selective', 'specialist_all'),
        ])
        title = 'Spesialis selektif dikurangi tiap pembanding  |  IK 95%'
    elif week == 14:
        source = folder / 'results/pilot_paired.csv'
        data = _pilot(source, [('Kuota 5%', 'quota', 'w13_max'), ('Tanpa kuota', 'max', 'w13_max')])
        title = 'Selisih terhadap Week 13 dengan spesialis  |  IK 95%'
    else:
        source = folder / 'results/adaptive/summary.json'
        data = _adaptive(source)
        title = 'Adaptive dibanding 8B Thinking  |  IK 95%'
        unit = '199, 50 and 100 source groups respectively, original token limits'
    limits, ticks = ((-1, 15), range(0, 15, 2)) if week == 15 else ((-2.5, 6.5), range(-2, 7, 2))
    return chart(path, source, list(data), title, unit, force, limits=limits, ticks=ticks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--week', type=int, choices=WEEKS, help='Build one report instead of all three')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    skill = Path(os.environ['SCIENTIFIC_VISUALIZATION'])
    sys.path[:0] = [str(skill / 'scripts'), str(skill / 'assets')]
    outputs = {}
    for week in [args.week] if args.week else WEEKS:
        folder = WEEKS[week]
        figure = folder / 'figures/routing'
        manifest = figure.parent / 'provenance.json'
        target = folder / f'Update_LLM_Routing_Week{week}.docx'
        if not args.force and any(p.exists() for p in (target, manifest, figure.with_suffix('.png'))):
            parser.error(f'Use --force to replace existing Week {week} exports')
        outputs[week] = figure, manifest, target
    for week, (figure, manifest, target) in outputs.items():
        evidence = {'routing': _figure(week, figure, args.force)}
        manifest.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
        word(week, target)


if __name__ == '__main__':
    main()
