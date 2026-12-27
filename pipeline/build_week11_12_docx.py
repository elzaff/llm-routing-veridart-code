"""Build separate Week 11 and Week 12 reports from Markdown and published CSVs."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from . import week11_report as w11

W11 = Path('weeks/week11_thinking_budget')
W12 = Path('weeks/week12_lightweight_routing')
WEEKS = {11: W11, 12: W12}
INK, BLUE = '#172B40', '#0072B2'


def rows(path):
    with path.open(encoding='utf8', newline='') as f:
        yield from csv.DictReader(f)


def budget():
    data = list(rows(W11 / 'per_run.csv'))
    for r in data:
        for k in ('seed', 'max_tokens', 'run_id', 'output_tokens', 'reasoning_tokens'):
            r[k] = int(r[k])
        for k in w11._TIMINGS:
            r[k] = float(r[k])
        r['full_tests_ok'] = {'True': True, 'False': False}[r['full_tests_ok']]
    summary, clusters = w11._summaries(*w11._validate(data))
    pairs = [((m, 24576), (m, 16384)) for m in w11._MODELS]
    intervals = w11._paired_intervals(clusters, pairs)
    for name, pair in zip(('1,7B', '4B Original', '8B'), pairs, strict=True):
        a, b = pair
        delta = summary[a]['full_test_accuracy'] - summary[b]['full_test_accuracy']
        yield name, 100 * delta, *(100 * x for x in intervals[pair][0])


def routing():
    pairs = {r['policy']: r for r in rows(W12 / 'results_hybrid/paired.csv')
             if r['dataset'] == 'pilot' and r['comparator'] == 'v2'}
    for key, label in [('pure', 'Router murni'), ('hybrid', 'Hibrida')]:
        r = pairs[key]
        if (r['groups'], r['runs'], r['bootstrap_replicates'], r['bootstrap_seed']) != ('199', '600', '5000', '42'):
            raise ValueError('Unexpected resampling design')
        yield label, *(float(r[k]) for k in ('delta_accuracy_pp', 'ci_low_accuracy_pp', 'ci_high_accuracy_pp'))


def absolute_interval():
    counts = {}
    for r in rows(W12 / 'results_hybrid/pilot_decisions.csv'):
        if r['policy'] == 'hybrid':
            cell = counts.setdefault(r['group'], [0, 0])
            cell[0] += int(r['passed'])
            cell[1] += 1
    totals = np.array([counts[k] for k in sorted(counts)])
    n = len(counts)
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=5000)
    passed, sizes = (draws @ totals).T
    return np.percentile(100 * passed / sizes, [2.5, 97.5]).tolist()


def chart(path, source, data, title, unit, force, *, limits=(-1, 9), ticks=range(0, 10, 2)):
    from figure_export import export_figure
    from style_presets import style_context

    path.parent.mkdir(exist_ok=True)
    labels = [row[0] for row in data]
    with style_context('default', palette_name='okabe_ito_on_white'):
        fig, ax = plt.subplots(figsize=(156 / 25.4, 53 / 25.4), layout='constrained')
        fig.suptitle(title, x=0.02, ha='left', fontsize=11, color=INK, weight='bold')
        if not all(limits[0] <= lo <= x <= hi <= limits[1] for _, x, lo, hi in data):
            raise ValueError('Missing, inconsistent or clipped confidence interval')
        ax.set(xlim=limits, ylim=(len(data) - .45, -.55), yticks=range(len(data)),
               yticklabels=labels, xticks=ticks)
        ax.set_xlabel('Selisih akurasi (poin persentase)', color=INK, fontsize=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=INK)
        ax.grid(False)
        ax.axvline(0, color=INK, ls='--', lw=1)
        for i, (_, x, left, right) in enumerate(data):
            ax.errorbar(x, i, xerr=[[x-left], [right-x]], fmt='o', color=BLUE,
                        capsize=4, capthick=1.5, markersize=6, elinewidth=2)
            text = f'{x:+.2f}  [{left:.2f}; {right:.2f}]'.replace('.', ',').replace('-', '−')
            ax.text(1.02, i, text, transform=ax.get_yaxis_transform(), va='center', fontsize=9, color=INK)
        provenance = dict(source=source.as_posix(), sha256=sha256(source.read_bytes()).hexdigest(),
                          rows=data, columns=['label', 'difference_pp', 'lower_pp', 'upper_pp'],
                          uncertainty='Paired percentile 95% CI; 5000 draws; seed 42; ' + unit,
                          missing='Required values must be present. No interpolation or smoothing.',
                          destination='Repository and mentor update; 156 mm. No journal target specified.')
        report = export_figure(fig, path, formats=['png'], dpi=300, bbox_inches=None,
                               provenance=provenance, overwrite=force, facecolor='white')
        plt.close(fig)
    # Keep local absolute paths out of the public provenance record.
    return {key: report[key] for key in ('settings', 'versions', 'provenance')}


def word(week, target):
    source = Path(f'docs/Update_Week_{week}.md')
    raw = subprocess.check_output(['pandoc', source.name, '-f', 'gfm', '-t', 'docx', '-o', '-'],
                                  cwd=source.parent)
    doc = Document(BytesIO(raw))
    section = doc.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(25)
    section.top_margin = section.bottom_margin = Mm(18)
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(11.5)
    normal.paragraph_format.line_spacing = 1.05
    normal.paragraph_format.space_after = Pt(5)
    for i, p in enumerate(doc.paragraphs):
        if p.style.name.startswith('Heading'):
            main = p.style.name == 'Heading 1'
            p.paragraph_format.page_break_before = main and i > 0
            p.paragraph_format.space_before = Pt(0 if main else 6)
            p.paragraph_format.space_after = Pt(7)
            for run in p.runs:
                run.font.name = 'Times New Roman'
                run.font.size = Pt(17 if main else 13)
                run.font.color.rgb = RGBColor.from_string(INK[1:])
                run.bold = True
        elif p.text.startswith(('Gambar ', 'Penyusunan laporan dan grafik')):
            for run in p.runs:
                run.font.size = Pt(10)
        if p._p.xpath('.//w:drawing'):
            p.paragraph_format.keep_with_next = True
            p.alignment = 1
    for image in doc.inline_shapes:
        image.width, image.height = Mm(156), Mm(53)
    for table in doc.tables:
        table.autofit = False
        widths = (40, 34, 41, 45) if week == 11 else (58, 20, 29, 53)
        for column, width in zip(table.columns, widths, strict=True):
            column.width = Mm(width)
        for i, row in enumerate(table.rows):
            for j, cell in enumerate(row.cells):
                cell.width = Mm(widths[j])
                shade = OxmlElement('w:shd')
                shade.set(qn('w:fill'), 'E2ECF4' if i == 0 else ('F3F6F9' if i % 2 == 0 else 'FFFFFF'))
                cell._tc.get_or_add_tcPr().append(shade)
                for p in cell.paragraphs:
                    p.alignment = 2 if j else 0
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
                    for run in p.runs:
                        run.font.name = 'Times New Roman'
                        run.font.size = Pt(10)
                        run.bold = not i
    doc.core_properties.author = ''
    doc.core_properties.title = f'VeriDART-Code | Week {week}'
    doc.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--week', type=int, choices=WEEKS, help='Build just this week (default: both)')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    skill = Path(os.environ['SCIENTIFIC_VISUALIZATION'])
    sys.path[:0] = [str(skill / 'scripts'), str(skill / 'assets')]
    weeks = [args.week] if args.week else WEEKS
    outputs = {}
    for week in weeks:
        folder = WEEKS[week]
        figure = folder / 'figures' / ('budget' if week == 11 else 'routing')
        manifest = figure.parent / 'provenance.json'
        target = folder / f'Update_LLM_Routing_Week{week}.docx'
        if not args.force and any(p.exists() for p in (target, manifest, figure.with_suffix('.png'))):
            parser.error(f'Use --force to replace existing Week {week} exports')
        outputs[week] = figure, manifest, target

    for week, (figure, manifest, target) in outputs.items():
        if week == 11:
            evidence = dict(budget=chart(
                figure, W11 / 'per_run.csv', list(budget()), '24.576 dibanding 16.384 token  |  IK 95%',
                '40 tasks, 3 repeats per model', args.force))
        else:
            evidence = dict(
                routing=chart(figure, W12 / 'results_hybrid/paired.csv', list(routing()),
                              'Router revisi dibanding V2  |  IK 95%', '199 groups, 200 tasks, 3 repeats', args.force),
                hybrid_absolute_ci_pct=absolute_interval(),
                absolute_source='results_hybrid/pilot_decisions.csv, hybrid, same group bootstrap')
        manifest.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
        word(week, target)


if __name__ == '__main__':
    main()
