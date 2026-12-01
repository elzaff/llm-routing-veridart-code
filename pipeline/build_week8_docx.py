"""Generate focused Week 8 charts and build Update_LLM_Routing_Week8.docx aligned with Week 4-7 terminology."""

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


CHARTS_DIR = Path(r"C:\Users\ender\.gemini\antigravity-cli\brain\90ddd176-4b7b-4bee-a07c-235906d89175\scratch\week8_charts")
FONT_NAME = "Times New Roman"


def make_charts() -> tuple[Path, Path, Path]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    # Gambar 1: Pass rate vs biaya per 1.000 task pada 2.433 task
    pol_df = pd.read_csv("runs/week8/stage1/stage1_policies_summary.csv")
    comp_df = pd.read_csv("runs/week8/stage1/stage1_competitors.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)

    handles_map: dict[str, object] = {}
    for ax, scen, title in [
        (axes[0], "gpu", "GPU self-hosted (Modal A10G)"),
        (axes[1], "api", "API Featherless (11 November 2026)"),
    ]:
        sub = pol_df[(pol_df["scenario"] == scen) & (pol_df["split"] == "cv")].set_index("policy")
        csub = comp_df[comp_df["scenario"] == scen].set_index("policy")

        for key, lbl, dx, dy in [
            ("fixed:qwen3-1.7b", "Qwen3-1.7B", 5, 4),
            ("fixed:qwen3-4b", "Qwen3-4B-Instruct", -72 if scen == "api" else -62, 6),
            ("fixed:qwen3-8b", "Qwen3-8B", 6 if scen == "api" else -42, -12),
        ]:
            r = sub.loc[key]
            sc = ax.scatter(
                r["cost_1k_micro"], r["pass_rate_micro"] * 100,
                s=80, marker="s", color="#1f2937", zorder=5, label="Single model"
            )
            handles_map["Single model"] = sc
            ax.annotate(lbl, (r["cost_1k_micro"], r["pass_rate_micro"] * 100),
                        xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold")

        points = [
            ("predicted_task_type_best", "Prediksi jenis tugas terbaik", "D", "#16a34a", 70),
            ("router_tuned", "Router tuned (tetangga terdekat)", "o", "#2563eb", 70),
            ("router_lambda", "Router lambda (penalti biaya)", "P", "#1d4ed8", 75),
            ("oracle_all", "Oracle (batas atas)", "*", "#eab308", 120),
        ]
        for key, lbl, mk, col, sz in points:
            if key in sub.index:
                r = sub.loc[key]
                sc = ax.scatter(r["cost_1k_micro"], r["pass_rate_micro"] * 100,
                                s=sz, marker=mk, color=col, zorder=6, label=lbl)
                handles_map[lbl] = sc

        cpoints = [
            ("avengerspro_upstream_quality", "AvengersPro upstream (quality)", "v", "#ea580c", 70),
            ("local_adapter:avengerspro_balance", "AvengersPro adapter lokal", "^", "#fb923c", 65),
            ("routerdc_quality", "RouterDC (quality)", "X", "#9333ea", 65),
        ]
        for key, lbl, mk, col, sz in cpoints:
            if key in csub.index:
                r = csub.loc[key]
                sc = ax.scatter(r["cost_1k_micro"], r["pass_rate_micro"] * 100,
                                s=sz, marker=mk, color=col, zorder=5, label=lbl)
                handles_map[lbl] = sc

        if scen == "gpu":
            j_sum = pd.read_csv("runs/week8/stage4/stage4_joint_summary_gpu.csv").set_index("policy")
            jr = j_sum.loc["joint_lambda"]
            sc = ax.scatter(jr["cost_1k"], jr["quality"] * 100,
                            s=85, marker="p", color="#dc2626", zorder=7,
                            label="Cascade joint lambda (GPU)")
            handles_map["Cascade joint lambda (GPU)"] = sc

        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Biaya per 1.000 task (USD)")
        ax.set_ylim(28, 63)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Pass rate full test (%)")
    fig.legend(handles_map.values(), handles_map.keys(),
               loc="upper center", bbox_to_anchor=(0.5, 0.04),
               ncol=3, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    p1 = CHARTS_DIR / "fig1_stage1_tradeoff.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gambar 2: Dekomposisi oracle gap (2.433 task GPU)
    gap_df = pd.read_csv("runs/week8/stage1/stage1_oracle_gap.csv")
    gg = gap_df[(gap_df["scenario"] == "gpu") & (~gap_df["task_type"].str.startswith("ALL"))].copy()
    name_map = {
        "bug_fixing": "Bug fixing\n(160 task)",
        "code_reasoning": "Code reasoning\n(800 task)",
        "data_science": "Data science\n(800 task)",
        "function_writing": "Function writing\n(540 task)",
        "algorithm": "Algorithm\n(133 task)",
    }
    gg["label"] = gg["task_type"].map(name_map)
    gg = gg.sort_values("within_type_gap", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    y = np.arange(len(gg))
    base = gg["fixed_8b"].to_numpy() * 100
    btwn = gg["between_type_gap"].to_numpy() * 100
    wthn = gg["within_type_gap"].to_numpy() * 100
    ttb = gg["task_type_best"].to_numpy() * 100
    ora = gg["oracle"].to_numpy() * 100

    for i in range(len(gg)):
        ax.barh(y[i], ttb[i], height=0.52, color="#64748b",
                label="Satu model per jenis tugas" if i == 0 else "")
        if btwn[i] > 0:
            ax.barh(y[i], btwn[i], left=base[i], height=0.52, color="#22c55e",
                    label="Oracle gap antar-jenis tugas" if i == 1 else "")
        ax.barh(y[i], wthn[i], left=ttb[i], height=0.52, color="#2563eb", alpha=0.88,
                label="Oracle gap dalam-jenis tugas" if i == 0 else "")
        ax.plot([base[i], base[i]], [y[i] - 0.30, y[i] + 0.30], color="#0f172a", lw=2.0,
                label="Strongest (Qwen3-8B)" if i == 0 else "")
        ax.text(ora[i] + 1.0, y[i], f"Oracle {ora[i]:.1f}% (+{wthn[i]:.1f} poin dalam-jenis)",
                va="center", fontsize=8.3, color="#1e293b", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(gg["label"], fontsize=8.8)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Pass rate full test (%)")
    ax.set_title("Dekomposisi Oracle Gap: 94% Ruang Perbaikan Ada di Dalam Jenis Tugas",
                 fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8.3)
    fig.tight_layout()
    p2 = CHARTS_DIR / "fig2_oracle_gap_decomposition.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Gambar 3: Grid thinking 7 opsi (50 task x 3 run)
    by_type = pd.read_csv("runs/week8/pilot_50x3x7/stage2_model_by_type.csv")
    all_m = by_type[by_type["task_type"] == "ALL"].set_index("model_id")
    gate = pd.read_csv("runs/week8/pilot_50x3x7/gate_summary.csv")
    s3 = pd.read_csv("runs/week8/stage3_7opt/stage3_summary.csv")

    labels_7 = {
        "qwen3-1.7b": ("1.7B", 5, -9),
        "qwen3-1.7b-think": ("1.7B thinking", 5, 4),
        "qwen3-4b-original": ("4B original", 5, -9),
        "qwen3-4b": ("4B-2507", 5, 4),
        "qwen3-4b-original-think": ("4B original thinking", 5, -10),
        "qwen3-8b": ("8B", 5, 4),
        "qwen3-8b-think": ("8B thinking", -48, 8),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    h7: dict[str, object] = {}
    for ax, scen, col, title in [
        (axes[0], "gpu", "gpu_usd_per_1k", "Grid 7 Opsi (50×3): GPU self-hosted"),
        (axes[1], "api", "api_usd_per_1k", "Grid 7 Opsi (50×3): API Featherless"),
    ]:
        for mid, (lbl, dx, dy) in labels_7.items():
            r = all_m.loc[mid]
            is_think = "think" in mid
            tag = "Single model (thinking on)" if is_think else "Single model (thinking off)"
            sc = ax.scatter(r[col], r["pass_rate"] * 100, s=75,
                            marker="s" if is_think else "o",
                            color="#dc2626" if is_think else "#1f2937", zorder=5, label=tag)
            h7[tag] = sc
            ldx = 5 if (scen == "api" and mid == "qwen3-8b-think") else dx
            ldy = -11 if (scen == "api" and mid == "qwen3-8b-think") else dy
            ax.annotate(lbl, (r[col], r["pass_rate"] * 100),
                        xytext=(ldx, ldy), textcoords="offset points", fontsize=8.0)

        gsub = gate[gate["scenario"] == scen].set_index("policy")
        for pol, lbl, mk, clr, sz in [
            ("task_type_best", "Satu model per jenis tugas", "^", "#16a34a", 70),
            ("router_tuned", "Router tuned", "o", "#2563eb", 70),
            ("oracle", "Oracle (batas atas)", "*", "#eab308", 120),
        ]:
            if pol in gsub.index:
                r = gsub.loc[pol]
                sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=sz, marker=mk, color=clr, zorder=6, label=lbl)
                h7[lbl] = sc

        s3sub = s3[(s3["scenario"] == scen) & (s3["split"] == "cv")].set_index("variant")
        for var, lbl, mk, clr in [
            ("prior_plus_coding_ridge_g0", "Router fitur coding Regresi Ridge (penalti 0)", "D", "#9333ea"),
            ("prior_plus_coding_ridge_g0.1", "Router fitur coding Regresi Ridge (penalti 0,1)", "X", "#a855f7"),
        ]:
            if var in s3sub.index:
                r = s3sub.loc[var]
                sc = ax.scatter(r["cost_1k"], r["pass_rate"] * 100, s=80, marker=mk, color=clr, zorder=7, label=lbl)
                h7[lbl] = sc

        ax.set_title(title, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("Biaya per 1.000 task (USD)")
        ax.set_ylim(32, 87)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Pass rate full test (%)")
    fig.legend(h7.values(), h7.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.04),
               ncol=3, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=[0, 0.14, 1, 1])
    p3 = CHARTS_DIR / "fig3_7opt_tradeoff.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p1, p2, p3


# --- DOCX helpers matching Update_LLM_Routing_Week7.docx ---


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90) -> None:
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
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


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
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(5)
        add_run(p, text, size=13.5, bold=True, color=RGBColor(15, 23, 42))
    else:
        p.paragraph_format.space_before = Pt(10)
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


def add_table(doc, headers: list[str], rows: list[list[str]], right_align_cols: set[int] | None = None, font_size: float = 9.0) -> None:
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
        set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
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
            set_cell_margins(cell, top=48, bottom=48, left=80, right=80)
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


def add_figure(doc, img_path: Path, caption: str, width_in: float = 6.2) -> None:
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


def build_docx(p1: Path, p2: Path, p3: Path, out_path: Path) -> None:
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Inches(0.85))
    doc.styles["Normal"].font.name = FONT_NAME

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(2)
    add_run(p_title, "Update KP: Routing LLM untuk Tugas Coding", size=16.0, bold=True, color=RGBColor(15, 23, 42))

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(10)
    add_run(p_sub, "Week 8 (24 November 2026) | Baseline Pembanding, Grid Thinking 7 Opsi, Fitur Coding, dan Cascade", size=10.5, italic=True, color=RGBColor(71, 85, 105))

    # Ringkasan
    add_heading(doc, "1. Ringkasan", level=1)
    add_body(doc, "Saya menyelesaikan seluruh evaluasi tindak lanjut Week 7 pada empat tahap dengan dua skenario biaya terpisah: GPU self-hosted (Modal A10G dan L40S) serta harga API Featherless snapshot 11 November 2026.")
    add_bullet(doc, "Pool utama 2.433 task (3 model thinking off): ",
               "Kebijakan prediksi jenis tugas terbaik mencapai pass rate 50,67% (+0,62 poin di atas strongest Qwen3-8B yang mencatat 50,05%) dan menghemat 18,9% biaya GPU. Pada harga API Featherless, always Qwen3-8B paling murah ($0,0780 per 1.000 task) karena tarif token 8B di penyedia tersebut dipatok lebih rendah dari 1.7B dan 4B.")
    add_bullet(doc, "Pembanding router eksternal pada fold yang sama: ",
               "AvengersPro upstream (memakai embedding kalimat all-MiniLM-L6-v2 dan K-Means) mencapai pass rate 50,47% di GPU, lebih tinggi dari adapter lokal TF-IDF (50,13%) dan RouterDC (47,21%). Pada jalur dua model Qwen3-1.7B vs Qwen3-8B, router penalti lambda unggul atas RouteLLM pemfaktoran matriks (48,57% di biaya $0,1104 vs 46,34% di $0,1544).")
    add_bullet(doc, "Grid thinking 7 opsi (pilot 50 task x 3 run = 1.050 keluaran): ",
               "Menyalakan mode thinking pada batas 16.384 token menaikkan pass rate Qwen3-8B dari 62,67% menjadi 80,00%, sedangkan Qwen3-4B versi asli mode thinking mencapai 71,33%. Router fitur coding dengan regresi linear terregularisasi Ridge memangkas biaya GPU 25,1% dengan pass rate tetap 80,00% ($6,08 vs $8,12 per 1.000 task).")
    add_bullet(doc, "Cascade dan biaya sample test: ",
               "Pada skenario GPU 2.433 task, kebijakan gabungan direct routing dan cascade menaikkan pass rate menjadi 50,80% di biaya $0,1297 per 1.000 task (hemat 34,0% dibanding Qwen3-8B). Tambahan biaya CPU sandbox untuk menjalankan sample test hanya $0,0010 per 1.000 request.")

    # Istilah metode
    add_heading(doc, "2. Istilah Kebijakan dan Metode", level=1)
    add_table(
        doc,
        ["Nama kebijakan / metode", "Cara kerjanya"],
        [
            ["Satu model per jenis tugas", "Memilih satu model terbaik untuk tiap jenis tugas (algorithm, bug fixing, code reasoning, data science, function writing) memakai label asli dataset."],
            ["Prediksi jenis tugas terbaik", "Pengklasifikasi teks menebak jenis tugas dari prompt lebih dulu, lalu memakai model terbaik di kelompok itu tanpa melihat label asli."],
            ["Router tuned / router lambda (tetangga terdekat)", "Mencari soal mirip di data latih memakai bobot kata, mencampur hasilnya dengan prior jenis tugas, lalu memilih model dengan ambang kualitas (router tuned) atau penalti biaya lambda (aturan λ). Seluruh parameter disetel lewat validasi bersarang."],
            ["5-fold grouped CV / leave-one-dataset-out", "Pembagian lima fold yang menjaga soal berasal dari induk yang sama tidak bocor antara latih dan uji, ditambah uji pada satu dataset tersembunyi penuh."],
            ["AvengersPro / RouterDC / RouteLLM pemfaktoran matriks", "Tiga router pembanding: pengklasteran embedding kalimat (AvengersPro), pencocokan prompt ke model berbasis jaringan saraf (RouterDC), dan faktor laten dua model (RouteLLM)."],
            ["Router fitur coding (LightGBM / Regresi Ridge)", "Memakai ciri teknis kode sebelum inferensi (panjang prompt, contoh masukan/keluaran, penanda kompleksitas 10^5 atau modulo, pustaka numerik, galat bug) dengan pohon keputusan gradien LightGBM atau regresi linear terregularisasi Ridge."],
            ["Cascade (direct vs eskalasi sample test)", "Kebijakan memilih langsung satu model atau mencoba model lebih murah lalu naik ke model lebih kuat jika sample test gagal, khusus pada function writing, bug fixing, dan algorithm."],
        ],
        font_size=8.8,
    )

    # Tahap 1
    add_heading(doc, "3. Tahap 1: Baseline, Oracle Gap, dan Pembanding Router (2.433 Task)", level=1)
    add_body(doc, "Evaluasi menggunakan 12.165 sampel per model (2.433 task dikali lima run) dengan batas keluaran 8.192 token. Tabel di bawah merangkum pass rate full test, biaya per 1.000 task, rata-rata token, serta persentase truncation.")

    add_table(
        doc,
        ["Model", "Jenis tugas", "Pass rate", "GPU $/1.000", "API $/1.000", "Token prompt / output", "Truncation"],
        [
            ["**Qwen3-1.7B**", "**Semua (2.433)**", "30,10%", "**$0,0383**", "$0,2952", "252 / 134", "0,81%"],
            ["Qwen3-1.7B", "Algorithm / Function writing", "21,65% / 57,04%", "$0,2554 / $0,0223", "$1,602 / $0,166", "—", "7,22% / 0,07%"],
            ["**Qwen3-4B-Instruct**", "**Semua (2.433)**", "43,45%", "$0,1959", "$0,3905", "248 / 364", "1,31%"],
            ["Qwen3-4B-Instruct", "Algorithm / Function writing", "**35,34% / 77,04%**", "$1,4051 / $0,0829", "$2,302 / $0,173", "—", "15,34% / 0,00%"],
            ["**Qwen3-8B**", "**Semua (2.433)**", "**50,05%**", "$0,1964", "**$0,0780**", "252 / 107", "**0,62%**"],
            ["Qwen3-8B", "Bug fixing / Reasoning / Data science", "**61,50% / 42,30% / 42,55%**", "$0,134 / $0,100 / $0,079", "$0,060 / $0,043 / $0,065", "—", "0,0% / 0,5% / 0,1%"],
        ],
        right_align_cols={2, 3, 4, 5, 6},
        font_size=8.6,
    )

    add_body(doc, "Di GPU self-hosted, Qwen3-4B-Instruct ($0,1959) biayanya nyaris sama dengan Qwen3-8B ($0,1964) karena keluarannya 3,4 kali lebih panjang (364 vs 107 token). Di API Featherless tanggal 11 November 2026, tarif 1.7B ($0,32/$1,60 per juta token) dan 4B ($0,40/$0,80) memang dipatok jauh lebih mahal daripada 8B ($0,117/$0,455), sehingga router mana pun wajar memilih Qwen3-8B.", bold_prefix="Catatan pola harga: ")

    add_table(
        doc,
        ["Kebijakan / Router", "Pass rate (Makro jenis)", "GPU $/1.000", "API $/1.000", "Selisih vs Qwen3-8B [CI 95%]", "Leave-one-dataset-out (GPU)"],
        [
            ["Fixed Qwen3-1.7B", "30,10% (30,53%)", "$0,0383", "$0,2952", "−19,95 pp [−21,85; −17,96]", "33,35%"],
            ["Fixed Qwen3-4B-Instruct", "43,45% (47,13%)", "$0,1959", "$0,3905", "−6,60 pp [−8,48; −4,78]", "48,87%"],
            ["Fixed Qwen3-8B (strongest)", "50,05% (50,33%)", "$0,1964", "**$0,0780**", "0,00 pp (acuan)", "52,75%"],
            ["Random", "40,72% (42,83%)", "$0,1609", "$0,2580", "−9,33 pp [−10,82; −7,93]", "45,53%"],
            ["Random cost-matched", "47,75% (49,46%)", "$0,1923", "$0,1513*", "−2,30 pp [−3,35; −1,38]", "52,00%"],
            ["Satu model per jenis tugas (label asli)", "**50,67% (50,82%)**", "**$0,1593**", "$0,2075", "+0,62 pp [−0,23; +1,43]", "**54,06%**"],
            ["**Prediksi jenis tugas terbaik**", "**50,67% (50,82%)**", "**$0,1593**", "$0,2075", "**+0,62 pp [−0,23; +1,43]**", "53,28%"],
            ["Prediksi jenis tugas + tetangga terdekat", "50,14% (50,68%)", "$0,1625", "$0,2006", "+0,09 pp [−0,79; +1,00]", "51,93%"],
            ["Router tuned (tetangga terdekat)", "49,93% (50,50%)", "$0,1612", "$0,0816**", "−0,12 pp [−1,12; +0,89]", "51,03%"],
            ["Router lambda (penalti biaya λ)", "48,67% (48,36%)", "$0,1119", "$0,0822**", "−1,38 pp [−2,43; −0,31]", "51,47%"],
            ["AvengersPro upstream (MiniLM + K-Means)", "50,47% (50,80%)", "$0,1609", "$0,1823", "+0,42 pp [−0,44; +1,28]", "—"],
            ["AvengersPro adapter lokal (TF-IDF)", "50,13%", "$0,1594", "$0,2000", "+0,07 pp [−0,77; +0,87]", "—"],
            ["RouterDC (quality)", "47,21% (48,55%)", "$0,1363", "$0,2170", "−2,84 pp [−4,27; −1,48]", "—"],
            ["**Oracle (batas atas teoritis)**", "**60,85% (61,18%)**", "$0,0498", "$0,1000", "+10,80 pp [+9,61; +11,90]", "64,00%"],
        ],
        right_align_cols={1, 2, 3, 5},
        font_size=8.4,
    )
    add_body(doc, "*Pada API, random cost-matched mendapat pass rate 48,38% ($0,1513). **Pada API, router tuned mencapai 49,97% dan router lambda 49,90% karena keduanya otomatis memilih Qwen3-8B.", space_after=6.0)

    add_figure(doc, p1, "Gambar 1. Pass rate full test terhadap biaya per 1.000 task pada 2.433 task. Di skenario GPU, prediksi jenis tugas terbaik dan cascade menekan biaya secara nyata tanpa turun kualitas; di API Featherless, fixed Qwen3-8B mendominasi kurva kiri atas.")

    add_figure(doc, p2, "Gambar 2. Dekomposisi Oracle gap (+10,80 poin mikro). Sebesar 94% ruang perbaikan (+10,18 poin) berada di dalam jenis tugas yang sama, terutama pada bug fixing (+17,5 poin) dan code reasoning (+11,4 poin).")

    add_body(doc, "Pada uji dua model memakai RouteLLM pemfaktoran matriks, jalur Qwen3-1.7B vs Qwen3-8B (GPU) mencatat APGR 0,553 (pass rate 46,34% di biaya $0,1544 saat memanggil 8B sebanyak 75%), sedangkan router penalti biaya lambda=0,1 mencapai 48,57% di biaya $0,1104. Pada pasangan Qwen3-4B vs Qwen3-8B, RouteLLM mencatat APGR 0,790 (50,46% di $0,1689), sebanding dengan router aturan ambang 0,75 (50,48% di $0,1626).", bold_prefix="Pembanding dua model (RouteLLM): ")

    # Tahap 2
    add_heading(doc, "4. Tahap 2: Grid Thinking 7 Opsi (Pilot 50 Task x 3 Run)", level=1)
    add_body(doc, "Seluruh tujuh opsi memakai bobot bfloat16, seed 42, serta sampling sesuai model card (thinking off: temperature 0,7, top-p 0,8, top-k 20; thinking on: temperature 0,6, top-p 0,95, top-k 20) dengan batas keluaran 16.384 token. Varian Qwen3-8B thinking berjalan di L40S 48 GB karena kartu 24 GB mengalami kehabisan memori pada panjang konteks 20.480 token. Pada smoke check 25 task awal, seluruh empat jenis tugas di luar algorithm mencatat truncation 0,0%.")

    add_table(
        doc,
        ["Opsi model (150 run / opsi)", "Semua", "Algorithm", "Bug fixing", "Reasoning", "Data science", "Function", "Truncation", "GPU $/1.000", "API $/1.000"],
        [
            ["Qwen3-1.7B", "35,33%", "23,3%", "26,7%", "30,0%", "36,7%", "60,0%", "3,33%", "**$0,3024**", "$0,7219"],
            ["Qwen3-1.7B (thinking)", "50,67%", "43,3%", "33,3%", "**90,0%**", "20,0%", "66,7%", "9,33%", "$3,1283", "$8,4654"],
            ["Qwen3-4B original", "50,67%", "46,7%", "60,0%", "40,0%", "46,7%", "60,0%", "**1,33%**", "$0,4260", "$0,3379"],
            ["Qwen3-4B-Instruct-2507", "58,00%", "56,7%", "56,7%", "43,3%", "63,3%", "70,0%", "4,00%", "$0,5664", "$0,6170"],
            ["Qwen3-4B original (thinking)", "71,33%", "60,0%", "80,0%", "**90,0%**", "50,0%", "76,7%", "9,33%", "$4,7655", "$3,4794"],
            ["Qwen3-8B", "62,67%", "46,7%", "66,7%", "60,0%", "**80,0%**", "60,0%", "**2,00%**", "$0,9418", "**$0,1537**"],
            ["**Qwen3-8B (thinking, L40S)**", "**80,00%**", "**66,7%**", "**90,00%**", "**90,00%**", "73,3%", "**80,00%**", "7,33%", "$8,1176", "$1,8950"],
        ],
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
        font_size=8.3,
    )

    add_body(doc, "Syarat truncation di bawah 3% terpenuhi pada Qwen3-4B original (1,33%) dan Qwen3-8B thinking off (2,00%), sedangkan varian thinking masih mencatat 7,33% sampai 9,33% akibat panjang penalaran pada algorithm (16,7% hingga 33,3%). Selain itu, router standar belum lolos gate awal (hemat biaya minimal 10% dan batas bawah CI 95% selisih pass rate minimal −1 poin) pada 50 task pilot ini: di GPU, router lambda hanya hemat 1,9% ($7,97) sedangkan router tuned hemat 14,5% ($6,94) dengan batas bawah CI −3,33 poin.")

    add_figure(doc, p3, "Gambar 3. Kurva kualitas vs biaya pada grid 7 opsi (50 task x 3 run). Mode thinking menaikkan pass rate puncak ke 80,00% sekaligus memperlebar biaya GPU 27x, sementara router fitur coding Regresi Ridge (belah ketupat ungu) menghemat biaya GPU 25,1% tanpa menurunkan pass rate.")

    # Tahap 3
    add_heading(doc, "5. Tahap 3: Router Fitur Coding dan Ablasi Bertahap", level=1)
    add_body(doc, "Tahap ini memprediksi selisih utilitas antar model memakai ciri pra-inferensi khusus kode: probabilitas jenis tugas, panjang prompt dan signature fungsi, jumlah contoh input/output serta assert, penanda kompleksitas (10^5, 10^9, modulo, pemrograman dinamis, graf), pustaka numerik (numpy, pandas, scipy, torch), serta sinyal traceback bug.")

    add_table(
        doc,
        ["Pool & Skenario", "Varian ablasi", "Pass rate", "$/1.000 task", "Hemat vs acuan", "Hasil lintas dataset & temporal"],
        [
            ["2.433 GPU", "Prior prediksi jenis tugas (penalti 0)", "50,61%", "$0,1598", "+18,6%", "Pada penalti 0,1: 49,90% di $0,0952 (hemat 51,5%)"],
            ["2.433 GPU", "**Prior + fitur coding LightGBM (penalti 0)**", "**50,65%**", "$0,1617", "+17,7%", "Leave-one-dataset-out HumanEval+ naik 77,79% -> 82,09%"],
            ["2.433 GPU", "Prior + fitur + tetangga terdekat LightGBM (penalti 0)", "50,60%", "$0,1590", "+19,1%", "Split temporal LiveCodeBench menyamai 4B (29,85%)"],
            ["2.433 API", "Prior + fitur coding LightGBM (penalti 0,1)", "50,05%", "**$0,0780**", "0,0%", "Otomatis memilih Qwen3-8B secara konsisten"],
            ["7-Opsi GPU (50x3)", "Prior jenis tugas / LightGBM (penalti 0)", "80,00%", "$8,1176", "0,0%", "Keduanya mundur aman ke strongest pada data kecil"],
            ["**7-Opsi GPU (50x3)**", "**Prior + fitur coding Regresi Ridge (penalti 0)**", "**80,00%**", "**$6,0800**", "**+25,1%**", "**Selisih +0,00 pp [0,00; 0,00], lolos gate awal**"],
            ["7-Opsi GPU (50x3)", "Prior + fitur coding Regresi Ridge (penalti 0,1)", "79,33%", "**$3,5306**", "**+56,5%**", "Selisih −0,67 pp [−4,00; +2,00]; di API hemat 30,8% ($1,311)"],
        ],
        right_align_cols={2, 3, 4},
        font_size=8.4,
    )

    add_body(doc, "Pada 3 model non-thinking (2.433 task), fitur coding membantu generalisasi leave-one-dataset-out HumanEval+ (+4,30 poin), tetapi selisih keseluruhan atas prior jenis tugas hanya +0,04 poin karena varian thinking belum ada. Begitu pilihan melebar ke 7 opsi, regresi linear terregularisasi Ridge memindahkan task data science ke model thinking off secara konsisten, memotong biaya GPU 25,1% hingga 56,5%.")

    # Tahap 4
    add_heading(doc, "6. Tahap 4: Cascade, Biaya Sample Test, dan Latensi", level=1)
    add_body(doc, "Eskalasi berbasis sample test dibatasi pada function writing, bug fixing, dan algorithm; CRUXEval serta DS-1000 dikecualikan karena sample test kedua dataset tersebut hanya memeriksa format.")

    add_table(
        doc,
        ["Pool & Skenario", "Strongest / Direct λ", "Gabungan direct + cascade", "Frontier membaik?", "Chain / Eskalasi / False accept", "Latensi batch P50 / P95"],
        [
            ["**2.433 GPU**", "50,05% ($0,196) / 48,67% ($0,112)", "**50,80% ($0,1297)**", "**Ya (−34,0%)**", "29,0% / 5,7% / 13,3%", "156 ms / 868 ms"],
            ["2.433 API", "50,05% ($0,078) / 50,00% ($0,080)", "51,02% ($0,1054)", "Tidak (+35,0%)", "16,6% / 3,2% / 13,0%", "168 ms / 1.119 ms"],
            ["7-Opsi GPU", "80,00% ($8,118) / 80,00% ($8,096)", "73,33% ($8,2462)", "Tidak", "32,0% / 7,2% / 33,3%", "6,6 dtk / 57,0 dtk"],
            ["7-Opsi API", "80,00% ($1,895) / 80,00% ($1,890)", "76,00% ($1,9661)", "Tidak", "24,0% / 6,4% / 30,0%", "6,3 dtk / 56,0 dtk"],
        ],
        right_align_cols={1, 2, 4, 5},
        font_size=8.3,
    )

    add_body(doc, "Pengukuran di sandbox Modal CPU atas 300 sampel untuk kebijakan finalis GPU 2.433 task mencatat P50 latensi sample test sebesar 32,6 ms (P95: 181,1 ms; rata-rata algorithm 710,2 ms) dengan biaya $0,00349 per 1.000 request yang dites. Karena proporsi chain hanya 29,02%, beban biaya CPU teramortisasi menjadi $0,0010 per 1.000 request (kurang dari 0,8% biaya inferensi).", bold_prefix="Biaya dan latensi sample test: ")
    add_body(doc, "Seluruh rangkaian uji Week 8 di Modal menghabiskan $18,28 pada delapan akun profil kredit gratis dan menyisakan sekitar $68,08. Secara objektif, efisiensi routing sangat bergantung pada skenario biaya dan variasi opsi: di API Featherless saat ini always Qwen3-8B unggul karena harga 1.7B/4B lebih mahal per token; di GPU sewa mandiri pada 3 model non-thinking, prediksi jenis tugas terbaik (hemat 18,9%) dan cascade joint lambda (hemat 34,0% di 50,80%) memberi penghematan nyata, sedangkan pada grid 7 opsi, router fitur coding berbasis Regresi Ridge menjadi pendekatan terbaik (hemat 25,1% hingga 56,5% biaya GPU).", bold_prefix="Kesimpulan dan pemakaian Modal: ")

    add_heading(doc, "7. Pertanyaan untuk Mas Kurnia", level=1)
    add_bullet(doc, "1. Prioritas ekspansi grid 7 opsi vs kontrol truncation: ",
               "Pada pilot 50 task, router fitur coding Regresi Ridge sudah menghemat 25,1% biaya GPU pada pass rate tetap 80,00%, namun ukuran sampel masih kecil dan truncation varian thinking pada algorithm masih 7,3% sampai 9,3%. Untuk Week 9, apakah sebaiknya kita memperbesar sampel 7 opsi (misalnya 250–500 task) di batas 16.384 token terlebih dulu, atau menguji batas thinking 24k–28k token khusus pada algorithm agar truncation di bawah 3%?")
    add_bullet(doc, "2. Pelaporan harga API Featherless yang terbalik: ",
               "Karena Featherless per 11 November 2026 mematok tarif 1.7B dan 4B lebih mahal daripada 8B, apakah skenario API cukup dilaporkan sesuai snapshot pasar ini (dengan kesimpulan always 8B paling hemat), atau perlu ditambahkan satu analisis sensitivitas harga skala proporsional model?")
    add_bullet(doc, "3. Fokus riset penutupan within-type Oracle gap: ",
               "Karena 94% ruang perbaikan menuju Oracle berada di dalam jenis tugas yang sama dan fitur statis cepat jenuh pada 3 model non-thinking, apakah riset lanjutan sebaiknya difokuskan pada pool 7 opsi (gabungan non-thinking dan thinking) yang variasi biaya dan kualitasnya jauh lebih lebar?")

    doc.save(out_path)
    print(f"Saved {out_path} cleanly ({out_path.stat().st_size} bytes)")


def main() -> None:
    p1, p2, p3 = make_charts()
    build_docx(p1, p2, p3, Path("Update_LLM_Routing_Week8.docx"))


if __name__ == "__main__":
    main()
