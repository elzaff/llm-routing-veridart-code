# Rencana Week 9 & Week 10: VeriDART-Code SOTA & Audit Biaya

**Tanggal:** 1 Desember 2026
**Target:** Menyelesaikan peningkatan SOTA **VeriDART-Code** (Verified Draft-Agreement & Thinking-Budget Coding Router) hari ini untuk menembus celah *within-task-type* (+10,18 pp pada 2.433 soal) dan mengoptimalkan pool *thinking* 7 opsi.

---

## 1. Tujuan & Prinsip Eksekusi (Selesai Hari Ini)

- **Target SOTA:** Bangun **VeriDART-Code** yang menggabungkan pre-router sadar biaya dan panjang token (IRT + FLARE + EquiRouter + fitur AST Triage/Routesplain), *verifier* multi-domain tanpa kebocoran data, **DART** (*Draft-Agreement Routing*), gerbang risiko konformal (*Conformal Risk Control*), dan aksi terpadu *direct + cascade + no-think-to-think*.
- **Aturan komputasi ketat:** **Tidak ada komputasi berat di laptop lokal.** Seluruh pekerjaan CPU (training router, ekstraksi fitur AST/DART, *dry-run* DS-1000, validasi silang 5-fold, LODO 7-dataset, split temporal LiveCodeBench, pembuatan grafik, dan uji statistik) dijalankan di **Kaggle CPU ($0)**.
- **Gerbang GPU besar:** GPU besar (**Modal L40S / A10**) **hanya dijalankan setelah persetujuan eksplisit user**.
- **Kesiapan upload Kaggle:** Ukuran paket data untuk diunggah sebagai Kaggle Dataset (*private*, tanpa *secret* atau *credential*) terdiri dari `runs/kurnia_modal/main` (107,1 MB; `raw/` 25,1 MB), `runs/week8/pilot_50x3x7`, dan `pipeline/` (sekitar **35–40 MB** saat dikompresi zip). CLI `kaggle.exe` sudah terpasang, tinggal menambahkan file token `~/.kaggle/kaggle.json` (saat ini belum ada) atau mengunggah notebook `.ipynb` secara manual melalui browser.

---

## 2. Checklist Pelacakan Progres (Keep On Track)

### Fase 0 — Persiapan Kaggle ($0, Selesai)
- [x] Siapkan token `~/.kaggle/kaggle.json` (OAuth token `elzaff` aktif dan terverifikasi).
- [x] Kemas bundle dataset *private* (tanpa *secret*/*credential*) dan unggah ke Kaggle (`elzaff/llm-routing-week9-data`, 43,39 MB).

### Fase 1 — Week 9 Track A1: SOTA Pre-Inference Routers di Kaggle CPU ($0, Selesai)
- [x] Buat `pipeline/week9_pre_routers.py` dengan ekstraksi fitur AST dan kompleksitas kode (gaya Triage/Routesplain) serta *dense embedding* (`all-MiniLM-L6-v2` / SVD).
- [x] Implementasi 4 router SOTA:
  - **IRT-Router** (kesulitan soal laten × kemampuan model).
  - **FLARE** (prediksi panjang output & risiko *truncation* per soal × model).
  - **EquiRouter** (*pairwise utility ranker* + metrik **RCI / Routing Collapse Index**).
  - **CP-Router** (*Conformal Risk Control* untuk jaminan batas kesalahan).
- [x] Jalankan di Kaggle CPU & evaluasi adil pada 2.433 soal (5-fold *grouped CV*, 7-dataset LODO, dan temporal LiveCodeBench) melawan Always-8B, Task-Type-Best, AvengersPro, RouterDC, dan RouteLLM.

### Fase 2 — Week 9 Track A2: Terobosan VeriDART-Code di Kaggle CPU ($0, Selesai)
- [x] Buat `pipeline/week9_veridart.py` memanfaatkan 36.495 output mentah tersimpan (`run_0..run_4`).
- [x] Implementasi **DART Draft-Agreement** (2 draft murah `run_0` dan `run_1`) untuk CRUXEval-O, CRUXEval-I, dan kode; laporkan ablasi **CRUXEval-I inverse-exec** secara terpisah dari pure-LLM DART.
- [x] Implementasi **DS-1000 dry-run execution verifier** (setup prompt + kandidat di sandbox terisolasi, *leak-free* tanpa menyentuh *assertion* rahasia).
- [x] Implementasi **Post-Draft Verifier** (Logistic/Conformal Gate) di dalam fold latih untuk menekan *false accept* (mencapai 12,87% pada `veridart_pure_g0.2` dan 0,00% di DS-1000 200x3x7).
- [x] Jalankan di Kaggle CPU & evaluasi **VeriDART-Code Unified Action Policy**: terverifikasi **52,12%** murni (+2,07 pp, hemat 22,2% GPU, tutup 19,18% celah Oracle, **GATE PASS**) dan **51,53%** murni (hemat 43,4% GPU, **GATE PASS**); ablasi CRUXEval-I mencapai **53,87%** (+3,81 pp, tutup 35,31% celah Oracle, hemat 22,1%).
- [x] Evaluasi penuh VeriDART-Code langsung pada grid **200×3×7** di Kaggle CPU.

### Fase 3 — Week 9 Track B: Ekspansi Grid Thinking 50 → 200 Soal di Modal GPU (Selesai 100%)
- [x] Konfirmasi pilihan anggaran Modal dari user (**Opsi B disetujui**).
- [x] Siapkan 150 soal baru disjoint berstratifikasi (`pipeline/week9_prepare_200.py` → `runs/week9/pilot_200x3x7/tasks_new_150.jsonl`), memakai protokol beku Week 8 (`max_tokens=8192` non-thinking, `think_max_tokens=16384` thinking) agar gabung bersih dengan 50 soal lama.
- [x] Selesaikan 15 shard paralel (+150 soal baru × 3 ulangan × 7 opsi = 3.150 output baru, dijalankan di 7 profil unik Week 8).
- [x] Gabungkan hasil (`week9_collect_and_merge.py`) dengan `50×3×7` Week 8 menjadi 4.200 baris terverifikasi di `runs/week9/pilot_200x3x7/` dan bangun view API Featherless.

### Fase 4 — Week 10: Evaluasi Final 200×3×7 + Sensitivitas Harga API di Kaggle CPU ($0, Selesai)
- [x] Buat `pipeline/week10_eval_thinking.py`: papan benchmark lengkap (Fixed 7 opsi, Task-Type-Best, IRT, FLARE, EquiRouter, CP-Router, dan **VeriDART-Code No-Think → Think**).
- [x] Jalankan di Kaggle CPU & verifikasi hasil 200×3×7: acuan 8B-think terkoreksi menjadi 74,50% pada 200 soal; VeriDART-Code murni melampaui 8B-think di semua 4 skenario (75,50% GPU; 76,00% Featherless; **76,33% hemat 21,7% GATE PASS** dan 74,67% hemat 48,5% di API 1x/3x/10x; **75,17% hemat 52,8%** di API 1x/5x/20x).
- [x] Implementasi tabel sensitivitas harga API: (a) katalog Featherless asli 11 November 2026 apa adanya, dan (b) rasio harga pasar proporsional 1× / 3× / 10× dan 1× / 5× / 20×.

### Fase 5 — Upgrade Service Online & Unit Tests (Selesai & Terverifikasi 69/69 Passed)
- [x] Sambungkan loop online VeriDART-Code (`generate → verify/DART → escalate`) ke `pipeline/service.py` (`POST /v1/chat/completions`), perbaiki penerusan riwayat *multi-turn chat*, dan tambahkan endpoint `/metrics` (escalation rate/latency/cost/action distribution).
- [x] Tambahkan *unit test* untuk semua modul baru di `pipeline/tests/` (`test_week9_routers.py` + `test_week10_service.py`) dan verifikasi seluruh 69 uji unit lulus.

### Fase 6 — Grafik, Laporan & Presentasi Week 9–10 (Selesai)
- [x] Generate 4 grafik publikasi 200-DPI (Pareto 2.433 soal, Waterfall Penutupan Celah Oracle, Pareto 200×3×7, dan Sensitivitas Harga API) melalui `pipeline/build_week9_10_docx.py`.
- [x] Susun `Laporan_Week_9_10.md`, `Update_LLM_Routing_Week9_Week10.docx`, dan `Naskah_Presentasi_Week_9_10.md`.

---

## 3. Audit Biaya Terukur

Seluruh perhitungan Modal mengacu pada waktu eksekusi aktual di `runs/week8/pilot_50x3x7/modal_timing.json` dan tarif worker penuh Modal per 10 November 2026:
- **A10** (GPU + 4 CPU + 16 GiB RAM): **$1,418/jam**
- **L40S** (GPU + 4 CPU + 16 GiB RAM): **$2,270/jam**
- **CPU Executor** (1 core + 4 GiB RAM): **$0,079/jam**
- **Sisa kredit gratis Modal:** **~$68,08** tersebar pada 8 profil akun.
- **Semua kerja CPU (Fase 0, 1, 2, 4, 6) di Kaggle CPU:** **$0,00**.

### Rincian Modal untuk Ekspansi +150 Soal Baru × 3 Ulangan (450 Output per Opsi, Melengkapi 50 → 200×3×7)

| Opsi Model | GPU | Kecepatan Terukur | Estimasi Jam Worker | Estimasi Biaya Murni |
|---|---|---:|---:|---:|
| `qwen3-1.7b` | A10 | 0,99 dtk/out | 0,16 jam | $0,23 |
| `qwen3-4b-original` | A10 | 1,39 dtk/out | 0,21 jam | $0,30 |
| `qwen3-4b` (2507) | A10 | 1,85 dtk/out | 0,28 jam | $0,40 |
| `qwen3-8b` | A10 | 3,08 dtk/out | 0,44 jam | $0,62 |
| `qwen3-1.7b-think` | A10 | 10,22 dtk/out | 1,37 jam | $1,94 |
| `qwen3-4b-original-think` | A10 | 15,57 dtk/out | 2,02 jam | $2,87 |
| `qwen3-8b-think` | L40S (48 GB wajib) | 14,98 dtk/out | 2,09 jam | $4,74 |
| **Subtotal 7 Opsi GPU** | — | — | **6,57 jam agregat** | **$11,10** |
| **CPU Full-Test + Buffer 25–35% (cap 24k algoritma/shard/retry)** | — | — | — | **+$3,40 s.d. +$5,40** |
| **Total Estimasi Penuh** | — | — | — | **$14,50 – $16,50** |

Total tersebut kurang dari 25% dari sisa kredit gratis Modal (~$68,08).

### Pilihan Strategi Biaya untuk Keputusan User

| Pilihan | Deskripsi Eksekusi | Estimasi Biaya Modal | Catatan Teknis & Risiko |
|---|---|---:|---|
| **Opsi A (Zero Modal Hari Ini)** | Fase 0–2 & 5–6 penuh di Kaggle CPU (2.433 soal + pilot `50×3×7` lama) | **$0,00** | Mengunci SOTA di 2.433 soal terlebih dahulu; sampel *thinking* tetap 50 soal (CI lebih lebar). |
| **Opsi B (Direkomendasikan)** | Semua CPU di Kaggle ($0), seluruh +150×3×7 GPU di Modal | **~$14,50 – $16,50** (kredit gratis) | 100% seragam hardware/BF16 dengan 50 soal Week 8 (nol *drift* FP16 vs BF16, paling bersih secara ilmiah). |
| **Opsi C (Hybrid T4 + Modal 8B)** | Hanya `qwen3-8b` ($0,62) + `qwen3-8b-think` ($4,74) di Modal; 5 opsi kecil di Kaggle T4 FP16 ($0) | **~$7,00 – $8,50** (kredit gratis, dengan buffer) | Risiko perbedaan *dtype* FP16 (T4) vs BF16 (A10) serta waktu GPU T4 tidak bisa digabung langsung ke kurva biaya A10 tanpa kalibrasi ulang. |

---

## 4. Guardrails Metodologi & Keamanan

1. **Zero Data Leakage:** Seluruh *scaler*, *feature transformer*, *post-draft verifier*, *conformal quantile*, dan pemilihan parameter `lambda` wajib di-fit hanya di dalam fold latih (*nested CV*).
2. **Pemisahan Ablasi:** Laporan skor **CRUXEval-I inverse-exec** wajib dipisahkan dari **pure-LLM DART** agar tidak memunculkan bias atau kritik metodologi.
3. **Eksekusi Terisolasi:** Tidak menjalankan skrip komputasi berat di lokal dan tidak men-*submit* job GPU Modal sebelum konfirmasi eksplisit dari user.
4. **Keamanan Data:** Jangan mengunggah kredensial, API key, atau data privat ke dataset Kaggle atau worker Modal.
