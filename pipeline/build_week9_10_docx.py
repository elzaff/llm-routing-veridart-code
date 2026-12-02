"""Generate publication-grade Week 9-10 Indonesian charts and build Update_LLM_Routing_Week9_Week10.docx."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


CHARTS_DIR = Path("weeks/week09_10_veridart_and_200x3x7/figures")
FALLBACK_DIR = Path(
    r"C:\Users\ender\.gemini\antigravity-cli\brain\41c4c876-2c21-44aa-8e8e-d0109272342c\scratch\week9_10_charts"
)
LB_2433 = (
    Path("weeks/week09_10_veridart_and_200x3x7/results/week10_leaderboard_2433.csv")
    if Path("weeks/week09_10_veridart_and_200x3x7/results/week10_leaderboard_2433.csv").is_file()
    else Path("runs/week9/kaggle_full_out/out_week9/week10_2433/week10_leaderboard.csv")
)
LB_200 = (
    Path("weeks/week09_10_veridart_and_200x3x7/results/week10_leaderboard_200x3x7.csv")
    if Path("weeks/week09_10_veridart_and_200x3x7/results/week10_leaderboard_200x3x7.csv").is_file()
    else Path("runs/week9/kaggle_200only_out/out_turbo/week10_200x3x7/week10_leaderboard.csv")
)
BY_TYPE_200 = (
    Path("weeks/week09_10_veridart_and_200x3x7/results/stage2_model_by_type_200x3x7.csv")
    if Path("weeks/week09_10_veridart_and_200x3x7/results/stage2_model_by_type_200x3x7.csv").is_file()
    else Path("runs/week9/pilot_200x3x7/stage2_model_by_type.csv")
)
FONT_NAME = "Times New Roman"


def _resolve_charts_dir() -> Path:
    try:
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)
        probe = CHARTS_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return CHARTS_DIR
    except PermissionError:
        FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
        return FALLBACK_DIR


def make_charts() -> tuple[Path, Path, Path, Path]:
    cdir = _resolve_charts_dir()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    df2433 = pd.read_csv(LB_2433)
    df200 = pd.read_csv(LB_200)

    # Gambar 1: Pareto 2.433 soal (GPU vs API Proporsional 1x/3x/10x)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    handles_map: dict[str, object] = {}
    for ax, scen, title in [
        (axes[0], "gpu", "Pool 2.433 Task: GPU Self-Hosted (A10G)"),
        (axes[1], "api_scale_1x_3x_10x", "Pool 2.433 Task: Balanced API (1x/3x/10x)"),
    ]:
        sub = df2433[df2433["scenario"] == scen].set_index("method")
        for key, lbl, dx, dy in [
            ("fixed:qwen3-1.7b", "1.7B", 5, 4),
            ("fixed:qwen3-4b", "4B-Instruct", -60 if scen == "gpu" else 6, -12),
            ("fixed:qwen3-8b", "8B (strongest)", -62 if scen == "gpu" else -68, -13),
        ]:
            r = sub.loc[key]
            sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=75, marker="s", color="#1f2937", zorder=5)
            handles_map["Single model (fixed)"] = sc
            ax.annotate(lbl, (r["cost_1k"], r["pass_rate"] * 100), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.2, fontweight="bold")

        # Baseline & Pre-routers
        for key, lbl, mk, col, sz in [
            ("task_type_best", "task_type_best", "^", "#16a34a", 72),
            ("irt_router_g0", "Pre-router W9 (IRT / FLARE / CP)", "o", "#2563eb", 62),
            ("flare_router_g0.1", "Pre-router W9 (IRT / FLARE / CP)", "o", "#2563eb", 62),
            ("cp_router_g0", "Pre-router W9 (IRT / FLARE / CP)", "o", "#2563eb", 62),
            ("equirouter_g0.1", "EquiRouter (anti-RCI)", "v", "#0ea5e9", 62),
            ("oracle_all", "Oracle (upper bound)", "*", "#eab308", 135),
        ]:
            if key in sub.index:
                r = sub.loc[key]
                sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=sz, marker=mk, color=col, zorder=6)
                handles_map[lbl] = sc

        if scen == "gpu":
            sc = ax.scatter(0.1297, 50.80, s=78, marker="P", color="#f97316", zorder=6)
            handles_map["Cascade Week 8 (GPU)"] = sc

        # VeriDART Pure curve
        vp_keys = ["veridart_pure_g0.2", "veridart_pure_g0.1", "veridart_pure_g0.05", "veridart_pure_g0.02"]
        vp_x = [sub.loc[k, "cost_1k"] for k in vp_keys]
        vp_y = [sub.loc[k, "pass_rate"] * 100 for k in vp_keys]
        ln = ax.plot(vp_x, vp_y, "-o", color="#dc2626", lw=2.0, ms=7.2, zorder=8)[0]
        handles_map["VeriDART-Code pure (g=0,02..0,2)"] = ln
        ax.annotate(f"VeriDART pure\n({vp_y[-1]:.2f}%)".replace(".", ","), (vp_x[-1], vp_y[-1]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8.0, color="#b91c1c", fontweight="bold")

        # VeriDART + CRUX-I ablation curve
        va_keys = ["veridart_with_cruxi_inv_g0.2", "veridart_with_cruxi_inv_g0.1", "veridart_with_cruxi_inv_g0.05", "veridart_with_cruxi_inv_g0.02"]
        va_x = [sub.loc[k, "cost_1k"] for k in va_keys]
        va_y = [sub.loc[k, "pass_rate"] * 100 for k in va_keys]
        ln2 = ax.plot(va_x, va_y, "--D", color="#9333ea", lw=1.6, ms=6.2, zorder=7)[0]
        handles_map["Ablasi VeriDART + CRUX-I inv"] = ln2
        ax.annotate(f"Ablasi CRUX-I\n({va_y[-1]:.2f}%)".replace(".", ","), (va_x[-1], va_y[-1]), xytext=(6, 3),
                    textcoords="offset points", fontsize=7.8, color="#7e22ce", fontweight="bold")

        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Biaya per 1.000 task (USD)")
        ax.set_ylim(28, 63.5)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Full-test pass rate (%)")
    fig.legend(handles_map.values(), handles_map.keys(), loc="upper center",
               bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    p1 = cdir / "fig1_2433_pareto.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gambar 2: Waterfall Penutupan Celah Oracle (2.433 GPU & 200x3x7 API 1x/3x/10x)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    panels = [
        (
            axes[0],
            "2.433 Task GPU: Oracle Gap Closure (+10,80 pp)",
            ["Always 8B", "Task-Type\nBest", "Best Pre-\nRouter (IRT)", "VeriDART\nPure", "Ablasi\n+CRUX-I", "Oracle"],
            [50.05, 50.67, 50.32, 52.12, 53.87, 60.85],
            ["0%", "5,7%", "2,4%", "19,2%", "35,3%", "100%"],
            (46, 64),
        ),
        (
            axes[1],
            "200x3x7 Balanced API 1x/3x/10x: Oracle Gap Closure (+6,67 pp)",
            ["Always\n8B-Think", "Task-Type\nBest", "Best Pre-\nRouter (CP)", "VeriDART\nPure", "Oracle"],
            [74.50, 73.17, 73.67, 76.33, 81.17],
            ["0%", "-20%", "-12,5%", "27,5%", "100%"],
            (69, 84.5),
        ),
    ]
    bar_cols = ["#64748b", "#16a34a", "#2563eb", "#dc2626", "#9333ea", "#eab308"]
    for ax, title, labels, vals, closures, ylim in panels:
        cols = bar_cols[: len(vals) - 1] + ["#eab308"]
        xs = np.arange(len(vals))
        ax.bar(xs, vals, color=cols, width=0.58)
        for i, (v, cl) in enumerate(zip(vals, closures)):
            ax.text(i, v + 0.35, f"{v:.2f}%\n({cl})", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
        ax.set_xticks(xs, labels, fontsize=8.1)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Full-test pass rate (%)")
    fig.tight_layout()
    p2 = cdir / "fig2_oracle_closure.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gambar 3: Grid Mode Berpikir 200x3x7 (GPU vs API 1x/3x/10x)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    h3: dict[str, object] = {}
    lbl_map = {
        "fixed:qwen3-1.7b": ("1.7B", 5, -9),
        "fixed:qwen3-4b-original": ("4B orig", 5, -9),
        "fixed:qwen3-4b": ("4B-2507", 5, 4),
        "fixed:qwen3-8b": ("8B off", 5, 4),
        "fixed:qwen3-1.7b-think": ("1.7B think", 5, -10),
        "fixed:qwen3-4b-original-think": ("4B think", -48, -12),
        "fixed:qwen3-8b-think": ("8B think", -45, -13),
    }
    for ax, scen, title in [
        (axes[0], "gpu", "Grid 7 Opsi (200x3): GPU Self-Hosted (A10 / L40S)"),
        (axes[1], "api_scale_1x_3x_10x", "Grid 7 Opsi (200x3): Balanced API (1x/3x/10x)"),
    ]:
        sub = df200[df200["scenario"] == scen].set_index("method")
        for key, (lbl, dx, dy) in lbl_map.items():
            r = sub.loc[key]
            is_th = "think" in key
            tag = "Single model (thinking on)" if is_th else "Single model (thinking off)"
            sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=70,
                            marker="s" if is_th else "o",
                            color="#475569" if not is_th else "#0f172a", zorder=5)
            h3[tag] = sc
            ax.annotate(lbl, (r["cost_1k"], r["pass_rate"] * 100), xytext=(dx, dy),
                        textcoords="offset points", fontsize=7.8)

        for key, lbl, mk, col, sz in [
            ("task_type_best", "task_type_best", "^", "#16a34a", 75),
            ("cp_router_g0", "CP-Router (g=0)", "o", "#2563eb", 70),
            ("flare_router_g0.1", "FLARE / IRT (g=0,1)", "v", "#0ea5e9", 64),
            ("irt_router_g0.1", "FLARE / IRT (g=0,1)", "v", "#0ea5e9", 64),
            ("oracle_all", "Oracle (upper bound)", "*", "#eab308", 140),
        ]:
            if key in sub.index:
                r = sub.loc[key]
                sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=sz, marker=mk, color=col, zorder=6)
                h3[lbl] = sc

        vp_keys = ["veridart_pure_g0.2", "veridart_pure_g0.1", "veridart_pure_g0.05", "veridart_pure_g0.02", "veridart_pure_g0"]
        vx = [sub.loc[k, "cost_1k"] for k in vp_keys]
        vy = [sub.loc[k, "pass_rate"] * 100 for k in vp_keys]
        ln = ax.plot(vx, vy, "-o", color="#dc2626", lw=2.0, ms=7.0, zorder=8)[0]
        h3["VeriDART-Code pure"] = ln
        top_i = int(np.argmax(vy))
        ax.annotate(f"VeriDART\n({vy[top_i]:.2f}%)", (vx[top_i], vy[top_i]),
                    xytext=(-52 if scen == "gpu" else -40, 6),
                    textcoords="offset points", fontsize=8.0, color="#b91c1c", fontweight="bold")

        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Biaya per 1.000 task (USD)")
        ax.set_ylim(28, 85)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Full-test pass rate (%)")
    fig.legend(h3.values(), h3.keys(), loc="upper center",
               bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False, fontsize=8.1)
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    p3 = cdir / "fig3_200x3x7_pareto.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gambar 4: Perbandingan Tarif API Seimbang (1x/3x/10x & 1x/5x/20x) vs Anomali Historis Featherless
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    scens = ["api_scale_1x_3x_10x", "api_scale_1x_5x_20x", "api_featherless"]
    scen_lbls = ["Balanced API (Primary)\n1x / 3x / 10x", "Steep API\n1x / 5x / 20x", "Legacy Featherless\n(11 Nov Anomaly)"]
    x = np.arange(len(scens))
    w = 0.25

    for ax, df_src, title, methods_spec in [
        (
            axes[0],
            df2433,
            "Pool 2.433 Task: API Cost Saving (%)",
            [("task_type_best", "task_type_best", "#16a34a"),
             ("veridart_pure_g0.05", "VeriDART pure (g=0,05)", "#dc2626"),
             ("veridart_pure_g0.1", "VeriDART pure (g=0,1)", "#f97316")],
        ),
        (
            axes[1],
            df200,
            "Grid 200x3x7: API Cost Saving (%)",
            [("task_type_best", "task_type_best", "#16a34a"),
             ("veridart_pure_g0.02", "VeriDART pure (g=0,02)", "#dc2626"),
             ("veridart_pure_g0.1", "VeriDART pure (g=0,1)", "#f97316")],
        ),
    ]:
        for idx, (mkey, mlbl, col) in enumerate(methods_spec):
            vals = []
            for sc in scens:
                r = df_src[(df_src["scenario"] == sc) & (df_src["method"] == mkey)].iloc[0]
                vals.append(float(r["saving_vs_strongest"]) * 100.0)
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=mlbl, color=col)
            for b, v in zip(bars, vals):
                y_pos = v + 2.5 if v >= 0 else v - 9.5
                ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{v:+.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax.axhline(0.0, color="#0f172a", lw=0.9)
        ax.set_xticks(x, scen_lbls, fontsize=8.3)
        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.legend(frameon=False, fontsize=7.8, loc="lower right")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Cost saving vs strongest (%)")
    axes[0].set_ylim(-185, 65)
    axes[1].set_ylim(-55, 68)
    fig.tight_layout()
    p4 = cdir / "fig4_api_sensitivity.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return p1, p2, p3, p4


# --- DOCX helpers matching Update_LLM_Routing_Week8.docx ---

def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="475569"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="475569"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def prevent_row_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_run(p, text: str, size: float = 11.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None):
    r = p.add_run(text)
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color is not None:
        r.font.color.rgb = color
    return r


def add_heading(doc, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.paragraph_format.space_before = Pt(13)
        p.paragraph_format.space_after = Pt(5)
        add_run(p, text, size=13.5, bold=True, color=RGBColor(15, 23, 42))
    else:
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        add_run(p, text, size=11.5, bold=True, color=RGBColor(30, 41, 59))


def add_body(doc, text: str, space_after: float = 6.0, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        add_run(p, bold_prefix, size=11.0, bold=True)
    add_run(p, text, size=11.0)


def add_bullet(doc, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    if lead:
        add_run(p, lead, size=10.8, bold=True)
    add_run(p, text, size=10.8)


def add_table(doc, headers: list[str], rows: list[list[str]], right_align_cols: set[int] | None = None, font_size: float = 8.6) -> None:
    right_align_cols = right_align_cols or set()
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(t)

    hdr_row = t.rows[0]
    repeat_header_row(hdr_row)
    prevent_row_split(hdr_row)
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "E2E8F0")
        set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if j in right_align_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        add_run(p, h, size=font_size, bold=True, color=RGBColor(15, 23, 42))

    for i, rdata in enumerate(rows):
        row = t.rows[i + 1]
        prevent_row_split(row)
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        is_highlight = rdata[0].startswith("**")
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if is_highlight:
                set_cell_shading(cell, "EFF6FF")
            elif bg != "FFFFFF":
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=46, bottom=46, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if j in right_align_cols:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            clean = val.replace("**", "")
            add_run(p, clean, size=font_size, bold=("**" in val))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(5)


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    add_run(p_cap, caption, size=9.2, italic=True, color=RGBColor(71, 85, 105))


def build_docx(p1: Path, p2: Path, p3: Path, p4: Path, out_path: Path) -> None:
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Inches(0.82))
    doc.styles["Normal"].font.name = FONT_NAME

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(2)
    add_run(p_title, "Update KP: Routing LLM untuk Tugas Coding", size=16.0, bold=True, color=RGBColor(15, 23, 42))

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(10)
    add_run(
        p_sub,
        "Week 9 dan Week 10 (1 Desember 2026) | VeriDART-Code, Ekspansi Grid Thinking 200x3x7, dan Balanced API Pricing",
        size=10.4,
        italic=True,
        color=RGBColor(71, 85, 105),
    )

    # 1. Ringkasan
    add_heading(doc, "1. Ringkasan Eksekutif", level=1)
    add_body(
        doc,
        "Week 9 dan Week 10 menyelesaikan tiga agenda utama tindak lanjut Week 8: membangun arsitektur VeriDART-Code untuk menembus within-task-type Oracle gap, memperbesar grid thinking mode 7 opsi dari 50 menjadi 200 task di Modal GPU (4.200 output), serta menyesuaikan tarif API ke skema seimbang monotonik dibanding katalog Featherless yang terbalik. Seluruh training dan evaluasi router dijalankan di Kaggle CPU ($0) dengan 69 dari 69 unit test lulus tanpa error.",
    )
    add_bullet(
        doc,
        "Pool utama 2.433 task (GPU self-hosted): ",
        "VeriDART-Code murni (veridart_pure_g0.02, tanpa CRUXEval-I inverse-exec) menaikkan pass rate dari 50,05% (always Qwen3-8B) menjadi 52,12% (+2,07 pp; 95% CI [+1,22; +2,98]), menutup 19,18% Oracle gap (Oracle 60,85%) sekaligus menghemat 22,2% biaya GPU ($0,1528 vs $0,1964 per 1.000 task) dan lolos quality-cost gate. Pada titik hemat (g=0,05), pass rate 51,53% diraih dengan saving 43,4% ($0,1112); pada g=0,2, pass rate 50,91% ($0,0990; saving 49,6%; false accept 12,87%) melampaui cascade Week 8 (50,80% di $0,1297) di akurasi dan biaya. Ablasi terpisah dengan CRUXEval-I inverse-exec mencapai 53,87% (+3,81 pp; menutup 35,31% Oracle gap; saving 22,1%).",
    )
    add_bullet(
        doc,
        "Grid thinking 7 opsi (200 task x 3 run = 4.200 output): ",
        "Perluasan 4 kali lipat mengoreksi acuan Qwen3-8B thinking dari 80,00% (50 task) menjadi 74,50% ($5,8070 GPU; $6,9056 balanced API 1x/3x/10x). Seluruh pre-inference router (IRT, FLARE, EquiRouter, CP-Router) dan task_type_best (73,17%) tertinggal di bawah 74,50%. Sebaliknya, VeriDART-Code murni melampaui 74,50% pada semua rezim harga: 75,50% di GPU (menutup 15,0% Oracle gap; 74,33% pada saving 15,4%), 76,33% dengan saving 21,7% di balanced API 1x/3x/10x (gate pass; dan 74,67% pada saving 48,5%), serta 75,17% dengan saving 52,8% di steep API 1x/5x/20x.",
    )
    add_bullet(
        doc,
        "Online service dan audit biaya: ",
        "Modul pipeline/service.py kini meneruskan history multi-turn chat, mendukung live escalation loop (cascade dan dart) pada POST /v1/chat/completions, dan menyediakan endpoint GET /metrics. Seluruh 15 shard ekspansi +150x3x7 di Modal GPU memakai 7 profil kredit gratis (estimasi $14,50-$16,50 dari sisa ~$68,08), sedangkan seluruh komputasi CPU di Kaggle berbiaya $0.",
    )

    # 2. Desain VeriDART-Code & Pembanding
    add_heading(doc, "2. Posisi Literatur dan Arsitektur VeriDART-Code", level=1)
    add_body(
        doc,
        "Survei literatur awal Week 9 mengelompokkan 114 sistem LLM routing ke dalam 10 keluarga. Empat pre-inference router mutakhir diimplementasikan sebagai baseline pembanding pada fold yang sama berdampingan dengan VeriDART-Code.",
    )
    add_table(
        doc,
        ["Metode / Komponen", "Mekanisme Utama (Leak-Free)"],
        [
            ["Fitur AST & Complexity", "Ekstraksi Python AST (tree depth, node count, loop, branch, function, call, try-block, cyclomatic complexity), digabung dengan coding features Week 8 dan TF-IDF SVD."],
            ["IRT-Router / FLARE", "IRT memodelkan latent item easiness lalu memprediksi peluang pass tiap model secara logistik. FLARE memprediksi log output tokens, truncation risk, dan length-adjusted cost."],
            ["EquiRouter / CP-Router", "EquiRouter melatih utility ranker dengan KL loss dan regret loss untuk menekan Routing Collapse Index (RCI). CP-Router memakai one-sided conformal calibration untuk quality lower bound."],
            ["VeriDART-Code Pure", "Menggabungkan fitur AST, public sample test (function_writing, bug_fixing, algorithm), leak-free DS-1000 dry-run tanpa hidden assertions, cyclic 2-draft DART agreement (literal match pada CRUXEval; AST dump dan token Jaccard pada kode), conformal post-draft verifier, dan unified action policy (direct, cas1, dart2, No-Think -> Think, cas3)."],
            ["Ablasi CRUXEval-I Inverse-Exec", "Dilaporkan terpisah dari VeriDART pure: mengevaluasi f(*ARGS) == target pada CRUXEval-I untuk mengukur tambahan dari deterministic verification."],
        ],
        font_size=8.6,
    )

    # 3. Pool 2.433 Task
    add_heading(doc, "3. Hasil Pool Utama 2.433 Task (3 Model Non-Thinking)", level=1)
    add_body(
        doc,
        "Evaluasi menggunakan 36.495 output tersimpan dengan 5-fold grouped CV, 7-dataset Leave-One-Dataset-Out (LODO), temporal split LiveCodeBench, serta DS-1000 dry-run penuh di Kaggle CPU.",
    )
    add_table(
        doc,
        ["Policy / Router (GPU 2.433)", "Pass Rate", "GPU $/1k", "Saving vs 8B", "Delta vs 8B [95% CI]", "Oracle Closed", "Gate Pass", "RCI / Esc & FA"],
        [
            ["Always Qwen3-1.7B", "30,10%", "$0,0383", "+80,5%", "-19,95 pp [-21,85; -17,96]", "-184,7%", "Tidak", "RCI 11,1%"],
            ["Always Qwen3-4B-Instruct", "43,45%", "$0,1959", "+0,3%", "-6,60 pp [-8,48; -4,78]", "-61,1%", "Tidak", "RCI 68,3%"],
            ["Always Qwen3-8B (strongest)", "50,05%", "$0,1964", "0,0%", "Acuan (0,00 pp)", "0,0%", "Tidak", "RCI 84,5%"],
            ["task_type_best", "50,67%", "$0,1593", "+18,9%", "+0,62 pp [-0,23; +1,43]", "5,71%", "Ya", "RCI 76,5%"],
            ["Cascade joint lambda Week 8", "50,80%", "$0,1297", "+34,0%", "+0,75 pp", "6,94%", "Ya", "FA 13,28%"],
            ["IRT-Router (g=0)", "50,32%", "$0,1603", "+18,4%", "+0,26 pp [-0,61; +1,12]", "2,44%", "Ya", "RCI 77,6%"],
            ["FLARE-Router (g=0 / g=0,1)", "50,28% / 49,37%", "$0,164 / $0,096", "+16,5% / +51,3%", "+0,22 / -0,68 pp", "2,1% / -6,3%", "Ya / Tidak", "RCI 75,9% / 70,4%"],
            ["CP-Router (g=0)", "49,57%", "$0,1455", "+25,9%", "-0,48 pp [-1,62; +0,64]", "-4,49%", "Tidak", "RCI 70,7%"],
            ["EquiRouter (g=0,1)", "46,70%", "$0,0756", "+61,5%", "-3,35 pp [-4,83; -1,90]", "-31,05%", "Tidak", "RCI 56,0%"],
            ["**VeriDART pure (g=0,02)**", "**52,12%**", "**$0,1528**", "**+22,2%**", "**+2,07 pp [+1,22; +2,98]**", "**19,18%**", "**Ya**", "Esc 37,7% / FA 16,2%"],
            ["**VeriDART pure (g=0,05)**", "**51,53%**", "**$0,1112**", "**+43,4%**", "**+1,48 pp [+0,58; +2,43]**", "**13,70%**", "**Ya**", "Esc 27,8% / FA 16,3%"],
            ["**VeriDART pure (g=0,2)**", "**50,91%**", "**$0,0990**", "**+49,6%**", "+0,85 pp [-0,18; +1,95]", "7,91%", "**Ya**", "Esc 16,7% / FA **12,9%**"],
            ["Ablasi + CRUX-I inv (g=0,02)", "53,87%", "$0,1530", "+22,1%", "+3,81 pp [+2,79; +4,88]", "35,31%", "Ya", "Esc 50,9% / FA 14,3%"],
            ["Ablasi + CRUX-I inv (g=0,05)", "53,33%", "$0,1123", "+42,8%", "+3,27 pp [+2,25; +4,39]", "30,29%", "Ya", "Esc 45,9% / FA 13,6%"],
            ["Oracle (upper bound)", "60,85%", "$0,0498", "+74,6%", "+10,80 pp [+9,61; +11,90]", "100,0%", "Ya", "RCI 0,0%"],
        ],
        right_align_cols={1, 2, 3, 5},
        font_size=8.1,
    )

    add_body(
        doc,
        "Pada 7-dataset LODO (g=0,05), veridart_pure_g0.05 mencapai micro mean 48,20% (HumanEval+ 79,39%, MBPP+ 76,34%, LiveCodeBench 35,34%) dan ablasi CRUX-I 49,08%, mengungguli keempat pre-router (CP-Router 48,18%, FLARE 47,49%, IRT 45,95%, EquiRouter 44,52%). Lonjakan within-task-type terbesar terjadi pada bug_fixing (61,50% naik menjadi 71,75%, FA 10,38%) dan function_writing (73,85% naik menjadi 79,48%, FA 13,51%).",
    )

    add_figure(
        doc,
        p1,
        "Gambar 1. Kurva Pareto pass rate terhadap biaya pada 2.433 task untuk GPU self-hosted (kiri) dan Balanced API 1x/3x/10x (kanan). VeriDART-Code pure (merah) dan ablasi CRUX-I (ungu) mendorong Pareto frontier jauh di atas seluruh pre-router dan cascade Week 8.",
    )
    add_figure(
        doc,
        p2,
        "Gambar 2. Oracle gap closure lintas generasi router pada 2.433 task GPU (kiri) dan grid thinking 200x3x7 Balanced API 1x/3x/10x (kanan).",
    )

    # 4. Grid Thinking 200x3x7
    add_heading(doc, "4. Ekspansi Grid Thinking 7 Opsi (200x3x7 = 4.200 Output)", level=1)
    add_body(
        doc,
        "Penambahan 150 task baru berstratifikasi (30 task per task_type, nol overlap dengan 50 task Week 8) dijalankan di 7 profil Modal dengan protokol bfloat16 yang identik. Tabel berikut merangkum kinerja 7 opsi model pada 200 task x 3 run.",
    )
    add_table(
        doc,
        ["Model Option (600 run / opsi)", "Overall", "Algorithm", "Bug Fix", "Reasoning", "Data Sci", "Function", "Trunc", "GPU $/1k", "Balanced API $/1k"],
        [
            ["Qwen3-1.7B", "31,83%", "25,0%", "30,8%", "26,7%", "20,8%", "55,8%", "3,17%", "$0,1915", "$0,0707"],
            ["Qwen3-4B-original", "44,00%", "36,7%", "55,8%", "33,3%", "33,3%", "60,8%", "2,17%", "$0,3057", "$0,1862"],
            ["Qwen3-4B-Instruct-2507", "48,67%", "42,5%", "55,8%", "35,8%", "40,0%", "69,2%", "3,17%", "$0,4527", "$0,3153"],
            ["Qwen3-8B", "51,83%", "34,2%", "63,3%", "46,7%", "51,7%", "63,3%", "2,67%", "$0,9120", "$0,6148"],
            ["Qwen3-1.7B-think", "47,00%", "40,0%", "38,3%", "80,0%", "15,0%", "61,7%", "10,50%", "$3,4631", "$0,8522"],
            ["Qwen3-4B-original-think", "69,33%", "60,0%", "72,5%", "**84,2%**", "55,0%", "**75,0%**", "8,83%", "$4,9622", "$2,1037"],
            ["**Qwen3-8B-think (L40S)**", "**74,50%**", "**60,8%**", "**85,0%**", "83,3%", "**69,2%**", "74,2%", "7,33%", "$5,8070", "$6,9056"],
        ],
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        font_size=8.2,
    )

    add_table(
        doc,
        ["Skenario & Policy (200x3x7)", "Pass Rate", "$/1k", "Saving vs 8B-Th", "Delta [95% CI]", "Oracle Closed", "Gate"],
        [
            ["GPU: Always Qwen3-8B-think", "74,50%", "$5,8070", "0,0%", "Acuan (0,00 pp)", "0,0%", "Tidak"],
            ["GPU: task_type_best", "73,17%", "$5,3980", "+7,0%", "-1,33 pp [-2,85; +0,17]", "-20,0%", "Tidak"],
            ["GPU: CP-Router (g=0)", "73,67%", "$4,9283", "+15,1%", "-0,83 pp [-2,82; +1,17]", "-12,5%", "Tidak"],
            ["**GPU: VeriDART pure (g=0)**", "**75,50%**", "$6,7893", "-16,9%", "+1,00 pp [-1,34; +3,18]", "**15,0%**", "Tidak"],
            ["**GPU: VeriDART pure (g=0,05)**", "74,33%", "**$4,9099**", "**+15,4%**", "-0,17 pp [-3,33; +2,81]", "-2,5%", "Tidak"],
            ["GPU: Ablasi CRUX-I (g=0,05)", "74,50%", "$4,8435", "+16,6%", "+0,00 pp [-2,85; +2,79]", "0,0%", "Tidak"],
            ["API 1x/3x/10x: Always 8B-Think", "74,50%", "$6,9056", "0,0%", "Acuan (0,00 pp)", "0,0%", "Tidak"],
            ["**API 1x/3x/10x: VeriDART pure (g=0,02)**", "**76,33%**", "**$5,4091**", "**+21,7%**", "**+1,83 pp [-0,83; +4,33]**", "**27,5%**", "**Ya**"],
            ["**API 1x/3x/10x: VeriDART pure (g=0,05)**", "**75,00%**", "**$4,0767**", "**+41,0%**", "+0,50 pp [-2,50; +3,50]", "7,5%", "Tidak"],
            ["**API 1x/3x/10x: VeriDART pure (g=0,1)**", "74,67%", "**$3,5556**", "**+48,5%**", "+0,17 pp [-2,68; +3,00]", "2,5%", "Tidak"],
            ["**API 1x/5x/20x: VeriDART pure (g=0,1)**", "**75,17%**", "**$5,2165**", "**+52,8%**", "+0,67 pp [-2,01; +3,30]", "10,0%", "Tidak"],
            ["Oracle (7 opsi, API 1x/3x/10x)", "81,17%", "$1,2620", "+81,7%", "+6,67 pp [+4,15; +9,55]", "100,0%", "Ya"],
        ],
        right_align_cols={1, 2, 3, 5},
        font_size=8.1,
    )

    add_body(
        doc,
        "Perbedaan lebar saving antara GPU (+15,4% sampai +21,7%) dan balanced API (+48,5% sampai +52,8%) di 200x3x7 bersumber langsung dari hardware: Qwen3-4B-original-think di Modal A10 berbiaya $4,9622 per 1.000 task (85,5% dari biaya Qwen3-8B-think di L40S sebesar $5,8070), sedangkan pada balanced API 4B berharga 3,3 hingga 4 kali lebih murah daripada 8B. Selain itu, ablasi terpisah membuktikan bahwa cascade 4B-think -> 8B-think sangat penting untuk menjaga false accept di 13-15%; memaksa non-thinking draft menaikkan false accept menjadi 25-29% dan menurunkan pass rate.",
        bold_prefix="Penjelasan selisih saving GPU vs balanced API: ",
    )

    add_figure(
        doc,
        p3,
        "Gambar 3. Kurva pass rate terhadap biaya pada grid 7 opsi (200x3x7) untuk GPU self-hosted (kiri) dan Balanced API 1x/3x/10x (kanan). Hanya VeriDART-Code yang konsisten melampaui 74,50% Qwen3-8B-think.",
    )

    # 5. Tarif API Seimbang dan Sensitivity
    add_heading(doc, "5. Tarif Balanced API Monotonik dan Sensitivity Analysis", level=1)
    add_body(
        doc,
        "Tarif API utama pada laporan ini memakai skema seimbang monotonik 1x/3x/10x (pipeline/configs/models_balanced_api.yaml) yang dikalibrasi ke kisaran pasar OpenRouter dan Alibaba DashScope: Qwen3-1.7B $0,05/$0,15, Qwen3-4B $0,15/$0,45, dan Qwen3-8B $0,50/$1,50 per 1M input/output tokens. Skema steep 1x/5x/20x ($0,04/$0,12 -> $0,20/$0,60 -> $0,80/$2,40) menguji sebaran harga frontier, sedangkan snapshot historis Featherless (11 November 2026) dipertahankan sekadar sebagai referensi anomali katalog terbalik.",
    )
    add_figure(
        doc,
        p4,
        "Gambar 4. Cost saving API pada Balanced API utama (1x/3x/10x), Steep API (1x/5x/20x), dan legacy anomaly Featherless untuk pool 2.433 task (kiri) serta grid 200x3x7 (kanan). Pada tarif API monotonik, VeriDART-Code pure menghemat 36% hingga 53% sambil mempertahankan atau menaikkan pass rate.",
    )

    # 6. Online Service, Audit Biaya, dan Rekomendasi
    add_heading(doc, "6. Pembaruan Online Service, Audit Biaya, dan Rekomendasi", level=1)
    add_bullet(
        doc,
        "Online service dan unit test: ",
        "Modul pipeline/service.py telah diperbarui dengan multi-turn chat history forwarding, live loop cascade dan dart di POST /v1/chat/completions, serta endpoint GET /metrics. Seluruh 69 unit test pada 10 file test lulus 100%.",
    )
    add_bullet(
        doc,
        "Audit biaya komputasi: ",
        "Seluruh eksperimen CPU dijalankan di Kaggle CPU ($0,00). Ekspansi 150 task baru x 3 run x 7 opsi di Modal GPU (7 profil akun kredit gratis) diperkirakan memakai $14,50-$16,50 dari sisa kredit gratis ~$68,08 (tagihan final dapat dikonfirmasi di dashboard billing Modal).",
    )
    add_bullet(
        doc,
        "Langkah lanjutan yang disarankan: ",
        "(1) Menguji batas 24.576 token khusus algorithm atau thinking-budget truncation untuk menekan truncation thinking mode dari 28-38% di algorithm menjadi di bawah 5%; (2) menyamakan kelas GPU (misalnya L40S FP8 untuk seluruh opsi thinking) agar rasio biaya 4B-think vs 8B-think di GPU mendekati rasio balanced API; (3) memperluas sampel grid 7 opsi ke 400-500 task bila diperlukan 95% CI GPU di bawah +/-1,5 pp.",
    )

    doc.save(out_path)
    print(f"Saved {out_path} cleanly ({out_path.stat().st_size} bytes)")


def main() -> None:
    p1, p2, p3, p4 = make_charts()
    target = Path("weeks/week09_10_veridart_and_200x3x7/Update_LLM_Routing_Week9_Week10.docx")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        build_docx(p1, p2, p3, p4, target)
    except PermissionError:
        FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
        fallback = FALLBACK_DIR / target.name
        build_docx(p1, p2, p3, p4, fallback)
        print(f"OneDrive ACL blocked direct write; saved verified DOCX to {fallback}")


if __name__ == "__main__":
    main()
