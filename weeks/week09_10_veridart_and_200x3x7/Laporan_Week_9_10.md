# Progres Penelitian Week 9 dan Week 10: VeriDART-Code, Ekspansi Grid Thinking 200x3x7, dan Penyesuaian Harga API

Pembaruan: 1 Desember 2026
Tujuan: laporan kemajuan penelitian LLM routing untuk tugas coding pada Week 9 dan Week 10, mencakup survei 114 sistem router, perancangan dan evaluasi VeriDART-Code, ekspansi pool thinking mode menjadi 200 task, penyesuaian tarif API seimbang monotonik, serta pembaruan online service.

Ringkasan status: seluruh tahap eksekusi Week 9 dan Week 10 selesai dijalankan. Inferensi tambahan 150 task baru x 3 run x 7 opsi (3.150 output) dijalankan di Modal GPU lalu digabungkan bersih dengan 50 task Week 8 menjadi 200 task x 3 run x 7 opsi (4.200 output). Seluruh training dan evaluasi router (5-fold grouped CV, 7-dataset LODO, dan temporal split LiveCodeBench) berjalan di Kaggle CPU ($0). Seluruh 69 unit test pada 10 file test di `pipeline/tests/` lulus tanpa error.

## 1. Ringkasan Eksekutif

Week 8 menyisakan tiga masalah utama: pertama, 94,3% Oracle gap (+10,18 dari +10,80 pp pada 2.433 task) berada di dalam `task_type` yang sama sehingga pre-inference router cepat jenuh; kedua, ukuran sampel grid thinking 7 opsi baru 50 task; ketiga, katalog harga API Featherless per 11 November 2026 terbalik (model kecil dipatok lebih mahal daripada Qwen3-8B) sehingga diperlukan tarif API yang seimbang dan monotonik.

Week 9 dan Week 10 menjawab ketiga hal tersebut melalui arsitektur VeriDART-Code (*Verified Draft-Agreement and Thinking-Budget Coding Router*) yang memadukan fitur AST pre-inference, 2-draft agreement (DART), leak-free DS-1000 dry-run execution verifier, conformal post-draft verifier, dan unified action policy (`direct`, `cas1`, `dart2`, same-family `No-Think -> Think`, serta `cas3`).

Temuan utama terverifikasi dari hasil evaluasi Kaggle CPU:

1. Pool utama 2.433 task non-thinking (3 model, 36.495 output, termasuk DS-1000 dry-run penuh):
   - Pada skenario GPU self-hosted, VeriDART-Code murni (`veridart_pure_g0.02`, tanpa CRUXEval-I inverse-exec) menaikkan pass rate dari 50,05% (always Qwen3-8B) menjadi 52,12% (+2,07 pp; 95% CI [+1,22; +2,98]), menutup 19,18% Oracle gap (Oracle 60,85%) sekaligus menghemat 22,2% biaya GPU ($0,1528 vs $0,1964 per 1.000 task) dan lolos quality-cost gate (saving minimal 10% dan batas bawah 95% CI minimal -1 pp).
   - Pada titik hemat biaya (`veridart_pure_g0.05`), VeriDART-Code murni meraih 51,53% (+1,48 pp; 95% CI [+0,58; +2,43]) dengan saving GPU 43,4% ($0,1112 per 1.000 task). Pada `veridart_pure_g0.2`, pass rate tetap 50,91% di biaya $0,0990 per 1.000 task (saving 49,6%, false accept 12,87%), melampaui cascade Week 8 (50,80% di $0,1297) baik dari sisi akurasi maupun biaya.
   - Pada ablasi terpisah yang mengaktifkan CRUXEval-I inverse-exec (`veridart_with_cruxi_inv_g0.02`), pass rate naik ke 53,87% (+3,81 pp; 95% CI [+2,79; +4,88]), menutup 35,31% Oracle gap dengan saving GPU 22,1% ($0,1530 per 1.000 task).
   - Pada tarif API seimbang monotonik, VeriDART-Code murni lolos gate di kedua skala: pass rate 51,43% dengan saving 36,2% pada rasio 1x/3x/10x, serta 51,59% dengan saving 39,1% pada rasio 1x/5x/20x.

2. Ekspansi grid thinking 7 opsi (200 task x 3 run x 7 opsi = 4.200 output):
   - Perluasan sampel dari 50 menjadi 200 task berstratifikasi (40 task per `task_type`, nol overlap dengan Week 8) mengoreksi acuan Qwen3-8B thinking dari 80,00% (pilot 50 task) menjadi 74,50% pada biaya GPU $5,8070 per 1.000 task dan Balanced API 1x/3x/10x sebesar $6,9056 per 1.000 task. Upper bound Oracle berada di 81,17% ($1,5068 GPU; $1,2620 API 1x/3x/10x).
   - Pada 200 task, baseline `task_type_best` turun ke 73,17% (-1,33 pp di bawah Qwen3-8B thinking). Sebaliknya, VeriDART-Code murni melampaui 74,50% pada semua rezim harga: 75,50% di GPU (menutup 15,0% Oracle gap; 74,33% pada saving 15,4% GPU), 76,33% di API seimbang 1x/3x/10x dengan saving 21,7% (gate pass; dan 74,67% pada saving 48,5%), serta 75,17% di API curam 1x/5x/20x dengan saving 52,8%.
   - Selisih saving GPU (+15,4% sampai +21,7%) dibanding API seimbang (+48,5% sampai +52,8%) di 200x3x7 bersumber langsung dari hardware: Qwen3-4B original thinking di Modal A10 berbiaya $4,9622 per 1.000 task (85,5% dari biaya Qwen3-8B thinking di L40S sebesar $5,8070), sedangkan pada tarif API seimbang 4B berharga 3,3 hingga 4 kali lebih murah daripada 8B.

3. Pembaruan online service dan unit test:
   - Layanan `pipeline/service.py` kini meneruskan seluruh history multi-turn chat, menjalankan loop eskalasi online (`cascade` dan `dart`) pada endpoint `POST /v1/chat/completions`, dan menyediakan endpoint telemetri `GET /metrics` untuk memantau escalation rate, distribusi action, latency, serta cost.

## 2. Posisi Literatur dan Arsitektur VeriDART-Code

Survei literatur awal Week 9 mengelompokkan 114 sistem dan paper LLM routing ke dalam 10 keluarga utama: supervised & clustering routers (RouteLLM, AvengersPro, RouterDC), latent difficulty routers (IRT-Router), output-length & truncation-aware routers (FLARE), anti-collapse pairwise utility rankers (EquiRouter dan metrik Routing Collapse Index atau RCI), conformal risk control routers (CP-Router), cascade & verifier routers (FrugalGPT, AutoMix), draft-agreement routing (DART), adaptive thinking-budget routing, AST/structural coding routers (Triage, Routesplain), serta unified routing benchmarks (RouterBench, LLMRouterBench).

Berdasarkan sintesis tersebut, Week 9 dan Week 10 mengimplementasikan dua lapis sistem berdampingan di bawah protokol leak-free:

1. Empat pre-inference router pembanding di [week9_pre_routers.py](../../pipeline/week9_pre_routers.py):
   - Ekstraksi fitur Python AST (tree depth, node count, loops, branches, functions, calls, try-blocks, cyclomatic complexity, dan code-line ratio) digabung dengan coding features Week 8 dan representasi TF-IDF SVD.
   - IRT-Router memodelkan latent item easiness tiap task lalu memprediksi peluang pass tiap model secara logistik.
   - FLARE memprediksi log output tokens, truncation risk, dan length-adjusted cost per pasangan task dan model.
   - EquiRouter melatih utility ranker dengan gabungan KL loss dan regret loss untuk menekan Routing Collapse Index (RCI).
   - CP-Router menerapkan one-sided conformal calibration di dalam training fold untuk membentuk conservative lower bound kualitas tiap model.

2. VeriDART-Code di [week9_veridart.py](../../pipeline/week9_veridart.py):
   - Memanfaatkan stochastic repeats yang sudah tersimpan (`run_0..run_4` pada pool 2.433 task; `run_0..run_2` pada pool 200x3x7) untuk mengekstrak post-draft features tanpa leakage: output tokens, reasoning tokens, rasio output terhadap prompt, AST validity, 4-gram repetition, flag truncation, hasil public sample test (khusus `function_writing`, `bug_fixing`, dan `algorithm`), hasil leak-free DS-1000 dry-run (menjalankan setup prompt + kandidat di sandbox terisolasi tanpa menyentuh hidden test assertions), serta cyclic 2-draft DART agreement (literal match pada CRUXEval; AST dump match dan token Jaccard pada kode).
   - Melatih post-draft verifier per model di dalam setiap training fold dengan conformal threshold untuk menekan false accept rate.
   - Memilih action optimal per task pada unified action space (`direct`, `cas1`, `dart2`, same-family `No-Think -> Think`, serta `cas3`) memakai residual RidgeCV terhadap soft task-type prior.
   - Memisahkan secara tegas pelaporan `veridart_pure` (murni LLM, public sample test, dan DS-1000 dry-run) dari ablasi `veridart_with_cruxi_inv` (yang memakai inverse execution `f(*ARGS) == target` pada CRUXEval-I).

## 3. Hasil Pool Utama 2.433 Task (3 Model Non-Thinking, 36.495 Output)

Seluruh hasil pada bagian ini berasal dari output terverifikasi Kaggle CPU di [week10_leaderboard_2433.csv](results/week10_leaderboard_2433.csv).

### 3.1 Leaderboard Utama Skenario GPU Self-Hosted (2.433 Task)

| Family | Policy / Router | Pass Rate | GPU $/1k | Saving vs 8B | Delta vs 8B [95% CI] | Oracle Gap Closed | Gate Pass | RCI / Esc & FA |
|---|---|---:|---:|---:|---|---:|:---:|---|
| Fixed | Always Qwen3-1.7B | 30,10% | $0,0383 | +80,5% | -19,95 pp [-21,85; -17,96] | -184,7% | Tidak | RCI 11,1% |
| Fixed | Always Qwen3-4B-Instruct | 43,45% | $0,1959 | +0,3% | -6,60 pp [-8,48; -4,78] | -61,1% | Tidak | RCI 68,3% |
| Fixed | Always Qwen3-8B (strongest) | 50,05% | $0,1964 | 0,0% | Acuan (0,00 pp) | 0,0% | Tidak | RCI 84,5% |
| Baseline | `task_type_best` | 50,67% | $0,1593 | +18,9% | +0,62 pp [-0,23; +1,43] | 5,71% | Ya | RCI 76,5% |
| Baseline W8 | AvengersPro upstream (MiniLM) | 50,47% | $0,1609 | +18,1% | +0,42 pp [-0,44; +1,28] | 3,89% | Ya | - |
| Baseline W8 | Cascade joint lambda Week 8 | 50,80% | $0,1297 | +34,0% | +0,75 pp | 6,94% | Ya | FA 13,28% |
| Pre-Router W9 | IRT-Router (`g=0`) | 50,32% | $0,1603 | +18,4% | +0,26 pp [-0,61; +1,12] | 2,44% | Ya | RCI 77,6% |
| Pre-Router W9 | FLARE-Router (`g=0`) | 50,28% | $0,1641 | +16,5% | +0,22 pp [-0,71; +1,24] | 2,05% | Ya | RCI 75,9% |
| Pre-Router W9 | CP-Router (`g=0`) | 49,57% | $0,1455 | +25,9% | -0,48 pp [-1,62; +0,64] | -4,49% | Tidak | RCI 70,7% |
| Pre-Router W9 | FLARE-Router (`g=0,1`) | 49,37% | $0,0957 | +51,3% | -0,68 pp [-1,69; +0,35] | -6,32% | Tidak | RCI 70,4% |
| Pre-Router W9 | EquiRouter (`g=0,1`) | 46,70% | $0,0756 | +61,5% | -3,35 pp [-4,83; -1,90] | -31,05% | Tidak | RCI 56,0% |
| VeriDART Pure | `veridart_pure_g0.02` | 52,12% | $0,1528 | +22,2% | +2,07 pp [+1,22; +2,98] | 19,18% | Ya | Esc 37,7% / FA 16,22% |
| VeriDART Pure | `veridart_pure_g0.05` | 51,53% | $0,1112 | +43,4% | +1,48 pp [+0,58; +2,43] | 13,70% | Ya | Esc 27,8% / FA 16,31% |
| VeriDART Pure | `veridart_pure_g0.1` | 51,27% | $0,1038 | +47,2% | +1,22 pp [+0,27; +2,23] | 11,26% | Ya | Esc 21,2% / FA 15,58% |
| VeriDART Pure | `veridart_pure_g0.2` | 50,91% | $0,0990 | +49,6% | +0,85 pp [-0,18; +1,95] | 7,91% | Ya | Esc 16,7% / FA 12,87% |
| Ablasi Terpisah | `veridart_with_cruxi_inv_g0.02` | 53,87% | $0,1530 | +22,1% | +3,81 pp [+2,79; +4,88] | 35,31% | Ya | Esc 50,9% / FA 14,25% |
| Ablasi Terpisah | `veridart_with_cruxi_inv_g0.05` | 53,33% | $0,1123 | +42,8% | +3,27 pp [+2,25; +4,39] | 30,29% | Ya | Esc 45,9% / FA 13,60% |
| Ablasi Terpisah | `veridart_with_cruxi_inv_g0.1` | 53,14% | $0,1036 | +47,2% | +3,09 pp [+1,96; +4,20] | 28,61% | Ya | Esc 42,1% / FA 12,30% |
| Upper Bound | Oracle (all models) | 60,85% | $0,0498 | +74,6% | +10,80 pp [+9,61; +11,90] | 100,0% | Ya | RCI 0,0% |

Analisis utama pada 2.433 task GPU:
- Keempat pre-inference router (IRT, FLARE, EquiRouter, CP-Router) mengonfirmasi temuan Week 8: sinyal statis sebelum inferensi cepat jenuh di kisaran 49,6% hingga 50,3% pada 3 model non-thinking, walau EquiRouter dan CP-Router berhasil menurunkan RCI dominated fraction dari 84,5% menjadi 56,0% hingga 70,7%.
- VeriDART-Code murni menembus batas jenuh pre-inference secara signifikan secara statistik: batas bawah 95% CI seluruhnya positif pada `g=0.02` (+1,22 pp), `g=0.05` (+0,58 pp), dan `g=0.1` (+0,27 pp). Lonjakan terbesar terjadi di `bug_fixing` (naik dari 61,50% pada always 8B menjadi 71,75% dengan false accept 10,38%) dan `function_writing` (naik dari 73,85% menjadi 79,48% dengan false accept 13,51%).
- Pada 7-dataset LODO (`g=0.05`), `veridart_pure_g0.05` mencatat micro mean 48,20% (HumanEval+ 79,39%, MBPP+ 76,34%, LiveCodeBench 35,34%) dan ablasi CRUXEval-I 49,08%, mengungguli keempat pre-router LODO (CP-Router 48,18%, FLARE 47,49%, IRT 45,95%, EquiRouter 44,52%).

### 3.2 Tarif API Seimbang Monotonik dan Sensitivitas pada 2.433 Task

Sebagai pengganti katalog Featherless 11 November 2026 yang tarifnya terbalik, skenario API utama pada repositori ini memakai tarif API seimbang monotonik `1x/3x/10x` (`pipeline/configs/models_balanced_api.yaml`, dikalibrasi ke skala pasar OpenRouter dan Alibaba DashScope: Qwen3-1.7B $0,05/$0,15; Qwen3-4B $0,15/$0,45; Qwen3-8B $0,50/$1,50 per 1M input/output tokens). Skala curam `1x/5x/20x` ($0,04/$0,12; $0,20/$0,60; $0,80/$2,40) melengkapi sensitivity analysis, sedangkan katalog Featherless lama hanya dipertahankan sebagai referensi anomali historis.

| Skenario Harga API | Always 8B | `task_type_best` | VeriDART Pure (`g=0,02`) | VeriDART Pure (`g=0,05`) | VeriDART Pure (`g=0,1`) | Ablasi CRUX-I (`g=0,05`) |
|---|---|---|---|---|---|---|
| Balanced API Utama `1x/3x/10x` | 50,05% ($0,2861) | 50,67% ($0,2343; +18,1%; Pass) | 52,13% ($0,2476; +13,4%; Pass) | 51,43% ($0,1825; +36,2%; Pass) | 51,11% ($0,1593; +44,3%; Pass) | 53,14% ($0,1788; +37,5%; Pass) |
| Steep API `1x/5x/20x` | 50,05% ($0,4578) | 50,67% ($0,3506; +23,4%; Pass) | 52,10% ($0,3696; +19,3%; Pass) | 51,59% ($0,2787; +39,1%; Pass) | 51,02% ($0,2342; +48,8%; Pass) | 53,26% ($0,2695; +41,1%; Pass) |
| Legacy Anomaly Featherless (11 Nov) | 50,05% ($0,0780) | 50,67% ($0,2075; -165,8%) | 51,49% ($0,1170; -49,9%) | 50,81% ($0,0948; -21,5%; CI [+0,35; +1,22]) | 50,62% ($0,0899; -15,2%) | 51,60% ($0,1094; -40,2%) |

## 4. Ekspansi Grid Thinking 7 Opsi: 50 ke 200 Task (4.200 Output)

### 4.1 Protokol Ekspansi Modal GPU dan Kinerja 7 Opsi

Sebanyak 150 task baru berstratifikasi (30 task per `task_type`, nol overlap `task_id` maupun `group` dengan 50 task Week 8) disiapkan lewat [week9_prepare_200.py](../../pipeline/week9_prepare_200.py), dijalankan dalam 15 shard paralel pada 7 profil akun Modal gratis (A10 untuk 6 opsi dan L40S 48 GB untuk Qwen3-8B thinking dengan protokol beku `bfloat16`, seed 42, `max_tokens=8192` non-thinking dan `16384` thinking), dijalankan full test-nya di Modal CPU sandbox, lalu digabungkan menjadi [stage2_model_by_type_200x3x7.csv](results/stage2_model_by_type_200x3x7.csv) (200 task x 3 run x 7 opsi = 4.200 output).

| Opsi Model (600 sample / opsi) | Overall | Algorithm | Bug Fixing | Code Reasoning | Data Science | Function Writing | Trunc % | GPU $/1k | Balanced API $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 31,83% | 25,0% | 30,8% | 26,7% | 20,8% | 55,8% | 3,17% | $0,1915 | $0,0707 |
| Qwen3-4B-original | 44,00% | 36,7% | 55,8% | 33,3% | 33,3% | 60,8% | 2,17% | $0,3057 | $0,1862 |
| Qwen3-4B-Instruct-2507 | 48,67% | 42,5% | 55,8% | 35,8% | 40,0% | 69,2% | 3,17% | $0,4527 | $0,3153 |
| Qwen3-8B | 51,83% | 34,2% | 63,3% | 46,7% | 51,7% | 63,3% | 2,67% | $0,9120 | $0,6148 |
| Qwen3-1.7B-think | 47,00% | 40,0% | 38,3% | 80,0% | 15,0% | 61,7% | 10,50% | $3,4631 | $0,8522 |
| Qwen3-4B-original-think | 69,33% | 60,0% | 72,5% | 84,2% | 55,0% | 75,0% | 8,83% | $4,9622 | $2,1037 |
| Qwen3-8B-think (L40S) | 74,50% | 60,8% | 85,0% | 83,3% | 69,2% | 74,2% | 7,33% | $5,8070 | $6,9056 |

Temuan kunci dari 4.200 output:
- Ukuran sampel 4 kali lipat mengoreksi varians pilot 50 task: Qwen3-8B thinking turun dari 80,00% ke 74,50%, sedangkan Qwen3-8B non-thinking turun dari 62,67% ke 51,83%. Pada `data_science`, Qwen3-8B thinking (69,2%) kini unggul atas versi non-thinking (51,7%), namun berbiaya 42 kali lebih mahal di GPU ($3,97 vs $0,09 per 1.000 task).
- Qwen3-4B-original-think (69,33% overall) melampaui Qwen3-8B-think pada `code_reasoning` (84,2% vs 83,3%) dan `function_writing` (75,0% vs 74,2%). Qwen3-1.7B-think meraih 80,0% pada `code_reasoning` dengan biaya GPU $1,68 per 1.000 task (separuh biaya 8B-think sebesar $3,54).
- Truncation varian thinking masih 7,33% sampai 10,50% karena `algorithm` (28,3% hingga 37,5% terpotong pada batas 16.384 token).

### 4.2 Leaderboard Router pada Grid 200x3x7 (GPU dan Rezim API)

Seluruh angka diverifikasi langsung dari [week10_leaderboard_200x3x7.csv](results/week10_leaderboard_200x3x7.csv).

**Skenario GPU Self-Hosted (200x3x7)**

| Family | Policy / Router | Pass Rate | GPU $/1k | Saving vs 8B-Think | Delta vs 8B-Think [95% CI] | Oracle Gap Closed | Esc / FA |
|---|---|---:|---:|---:|---|---:|---|
| Fixed | Always Qwen3-8B (off) | 51,83% | $0,9120 | +84,3% | -22,67 pp [-28,48; -15,92] | -340,0% | RCI 92,0% |
| Fixed | Always Qwen3-4B-original-think | 69,33% | $4,9622 | +14,5% | -5,17 pp [-8,67; -1,83] | -77,5% | RCI 90,5% |
| Fixed | Always Qwen3-8B-think | 74,50% | $5,8070 | 0,0% | Acuan (0,00 pp) | 0,0% | RCI 88,0% |
| Baseline | `task_type_best` | 73,17% | $5,3980 | +7,0% | -1,33 pp [-2,85; +0,17] | -20,0% | RCI 89,5% |
| Pre-Router W9 | CP-Router (`g=0`) | 73,67% | $4,9283 | +15,1% | -0,83 pp [-2,82; +1,17] | -12,5% | RCI 84,0% |
| Pre-Router W9 | FLARE-Router (`g=0`) | 73,00% | $5,6817 | +2,2% | -1,50 pp [-3,02; -0,17] | -22,5% | RCI 88,5% |
| Pre-Router W9 | IRT-Router (`g=0`) | 72,83% | $5,6230 | +3,2% | -1,67 pp [-3,17; -0,50] | -25,0% | RCI 88,0% |
| Pre-Router W9 | FLARE-Router (`g=0,1`) | 69,17% | $3,9343 | +32,2% | -5,33 pp [-8,21; -2,65] | -80,0% | RCI 86,5% |
| VeriDART Pure | `veridart_pure_g0` | 75,50% | $6,7893 | -16,9% | +1,00 pp [-1,34; +3,18] | 15,0% | Esc 54,7% / FA 14,92% |
| VeriDART Pure | `veridart_pure_g0.02` | 75,00% | $5,8649 | -1,0% | +0,50 pp [-2,35; +3,18] | 7,5% | Esc 57,5% / FA 13,51% |
| VeriDART Pure | `veridart_pure_g0.05` | 74,33% | $4,9099 | +15,4% | -0,17 pp [-3,33; +2,81] | -2,5% | Esc 59,3% / FA 14,92% |
| VeriDART Pure | `veridart_pure_g0.1` | 73,83% | $4,5484 | +21,7% | -0,67 pp [-3,35; +2,00] | -10,0% | Esc 59,0% / FA 13,95% |
| Ablasi Terpisah | `veridart_with_cruxi_inv_g0.02` | 75,67% | $5,8409 | -0,6% | +1,17 pp [-1,68; +4,00] | 17,5% | Esc 64,3% / FA 12,15% |
| Ablasi Terpisah | `veridart_with_cruxi_inv_g0.05` | 74,50% | $4,8435 | +16,6% | +0,00 pp [-2,85; +2,79] | 0,0% | Esc 61,3% / FA 14,37% |
| Upper Bound | Oracle (7 opsi) | 81,17% | $1,5068 | +74,1% | +6,67 pp [+4,15; +9,55] | 100,0% | RCI 0,0% |

**Skenario Balanced API Monotonik (Utama) vs Sensitivity pada Grid 200x3x7**

| Skenario API (200x3x7) | Always 8B-Think | `task_type_best` | CP-Router (`g=0`) | VeriDART Pure (`g=0,02`) | VeriDART Pure (`g=0,1`) | Ablasi CRUX-I Terbaik |
|---|---|---|---|---|---|---|
| Balanced API Utama `1x/3x/10x` | 74,50% ($6,906) | 73,17% ($5,057; +26,8%) | 73,67% ($4,610; +33,2%) | 76,33% ($5,409; +21,7%; Gate Pass; tutup 27,5% Oracle) | 74,67% ($3,556; +48,5%) | 75,33% ($3,467; +49,8% di `g=0,1`) |
| Steep API `1x/5x/20x` | 74,50% ($11,049) | 73,17% ($7,886; +28,6%) | 73,67% ($7,170; +35,1%) | 75,83% ($8,276; +25,1%; tutup 20,0% Oracle) | 75,17% ($5,216; +52,8%; tutup 10,0% Oracle) | 75,67% ($6,390; +42,2% di `g=0,05`) |
| Legacy Anomaly Featherless (11 Nov) | 74,50% ($2,085) | 73,17% ($2,673; -28,2%) | 73,67% ($2,845; -36,4%) | 76,00% ($2,015; +3,3%; tutup 22,5% Oracle) | 72,50% ($1,699; +18,5%) | 75,83% ($1,799; +13,7%; Gate Pass) |

Temuan utama dari 200x3x7:
- Di seluruh rezim harga, hanya VeriDART-Code yang sanggup melampaui 74,50% milik Qwen3-8B-think. Seluruh pre-inference router (IRT, FLARE, EquiRouter, CP-Router) dan `task_type_best` (73,17%) berada di bawah 74,50%.
- Breakdown per `task_type` di GPU (`veridart_pure_g0.05`) mencatat hasil kuat pada `bug_fixing` (87,50% di $2,60/1k dibanding 8B-think 85,00% di $4,88/1k, false accept 8,33%) dan `data_science` (71,67% dibanding 8B-think 69,17% dengan false accept 0,00% berkat DS-1000 dry-run).
- Ablasi arsitektur terpisah (v4) membuktikan jalur cascade thinking-to-thinking (`4B-think -> 8B-think`) dan residual AST shrinkage 0,6 sangat penting: menghapusnya menaikkan false accept dari 13–15% menjadi 25–29% dan menurunkan pass rate GPU dari 75,50% ke 72,33%.
- Pada GPU 200x3x7, batas bawah 95% CI di titik saving 15,4% (`veridart_pure_g0.05`) berada di -3,33 pp akibat lebar varians sampel 200 task dan karena 4B-think di Modal A10 berbiaya 85,5% dari 8B-think di L40S. Begitu memakai tarif API seimbang `1x/3x/10x`, VeriDART-Code murni langsung lolos gate (76,33%, saving 21,7%, CI [-0,83; +4,33]) dan meraih saving 48,5% hingga 52,8% sambil tetap di atas 74,67%–75,17%.

## 5. Pembaruan Online Service, Unit Test, dan Audit Biaya

1. Online service [pipeline/service.py](../../pipeline/service.py):
   - Memperbaiki penerusan seluruh history multi-turn chat (tidak lagi hanya pesan user terakhir) ke backend model.
   - Menghubungkan live loop VeriDART-Code pada endpoint `POST /v1/chat/completions` untuk mode `cascade` (1 draft murah, cek syntax/AST/format, eskalasi otomatis bila gagal) dan mode `dart` (2 draft paralel untuk cek agreement sebelum eskalasi).
   - Menambahkan endpoint `GET /metrics` untuk memantau request count, escalation rate, rata-rata latency dan cost, serta distribusi model dan action.

2. Verifikasi unit test:
   - Seluruh 69 unit test pada 10 file test (termasuk [test_week9_routers.py](../../pipeline/tests/test_week9_routers.py) dan [test_week10_service.py](../../pipeline/tests/test_week10_service.py)) lulus 100% (69 passed, 0 failed).

3. Audit biaya komputasi Week 9 dan Week 10:
   - Seluruh training, ekstraksi AST/DART, DS-1000 dry-run, 5-fold CV, 7-dataset LODO, dan pembuatan chart dijalankan di Kaggle CPU dengan biaya $0,00.
   - Ekspansi 150 task baru x 3 run x 7 opsi (3.150 output) + full-test execution di 7 profil akun kredit gratis Modal diperkirakan memakai $14,50 hingga $16,50 dari sisa ~$68,08 kredit gratis Modal (tagihan final dapat dicek di dashboard billing masing-masing profil Modal).

## 6. Batasan Penelitian dan Rekomendasi Lanjutan

1. Truncation `algorithm` pada thinking mode: pada batas 16.384 token, 28,3% hingga 37,5% jawaban `algorithm` masih terpotong. Pengujian batas 24.576 token khusus `algorithm` atau thinking-budget truncation menjadi langkah lanjutan prioritas.
2. Paritas kelas GPU untuk opsi thinking kecil: biaya GPU Qwen3-4B-think di A10 ($4,96/1k) mendekati Qwen3-8B-think di L40S ($5,81/1k) akibat perbedaan throughput kartu. Menyamakan kelas GPU (misalnya L40S FP8 untuk seluruh opsi thinking) berpotensi membuka GPU saving mendekati 40–50% seperti pada skenario API seimbang.
3. Ukuran sampel grid 7 opsi: ekspansi ke 200 task sudah membuktikan keunggulan VeriDART-Code atas seluruh baseline dan meloloskan gate di skenario API seimbang, tetapi untuk mempersempit 95% CI GPU di bawah +/-1,5 pp dibutuhkan 400 hingga 500 task.

## 7. Daftar Artefak Terverifikasi

- [week10_leaderboard_2433.csv](results/week10_leaderboard_2433.csv)
- [week10_leaderboard_200x3x7.csv](results/week10_leaderboard_200x3x7.csv)
- [stage2_model_by_type_200x3x7.csv](results/stage2_model_by_type_200x3x7.csv)
- [week9_veridart_summary_gpu_200x3x7.csv](results/week9_veridart_summary_gpu_200x3x7.csv)
- [week9_pre_summary_gpu_200x3x7.csv](results/week9_pre_summary_gpu_200x3x7.csv)
- [week9_pre_routers.py](../../pipeline/week9_pre_routers.py)
- [week9_veridart.py](../../pipeline/week9_veridart.py)
- [week10_eval_thinking.py](../../pipeline/week10_eval_thinking.py)
- [service.py](../../pipeline/service.py)
