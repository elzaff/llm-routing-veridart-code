# Rencana Week 8: Routing LLM untuk coding

## Tujuan

Uji apakah routing per soal menghemat biaya atau meningkatkan pass rate dibanding fixed model, pemetaan jenis tugas, dan router pembanding pada pool coding yang sama. Ukur GPU self-host dan estimasi API sebagai dua skenario berbeda; ukur cascade hanya setelah kebijakan direct jelas.

Posisi awal: Week 7 memiliki 2.433 task × 3 opsi × 5 run. Pada estimasi GPU, terbaik per jenis dengan label asli mencatat 50,67% pada $0,159/1.000 task, sedangkan router tuned 49,93% pada $0,161. Pada snapshot API Featherless, 8B saja menghasilkan 50,05% pada $0,078/1.000 task dan lebih murah daripada router yang dituning ulang. Gap oracle 10,80 pp terdiri dari 0,92 pp antarjenis dan 9,88 pp dalam jenis, memakai terbaik per jenis secara hindsight untuk dekomposisi saja.

## 1. Baseline dari output lama

Tahap ini menguji nilai tambah routing tanpa membayar generasi baru.

- [ ] Bekukan task, `metadata.group`, outer fold, tarif, dan matriks hasil dari [`runs/kurnia_modal/main/`](runs/kurnia_modal/main/) serta [repricing API](runs/kurnia_modal/main_api_featherless_2026-11-11/). Bandingkan fixed 1.7B/4B-2507/8B, random dan random dengan biaya sebanding, terbaik per jenis berdasarkan fold latih, serta oracle per soal. Bedakan baseline jenis dengan label asli versus jenis hasil prediksi. Bandingkan prior jenis saja dengan prior + kNN.
- [ ] Benchmark [Avengers-Pro upstream/LLMRouterBench](https://github.com/ynulihao/LLMRouterBench), lalu [RouterDC](https://github.com/shuhao02/RouterDC). Pakai `aggregate.csv` untuk skor rata-rata full test, token, dan biaya; ekspor ke adaptor tanpa mengubah fold atau melatih embedding/preprocessing dari test. Adapter lokal `pipeline/llmrouterbench_baseline.py` dilaporkan sebagai Avengers-Pro-style. Jalankan [RouteLLM](https://github.com/lm-sys/RouteLLM) di jalur dua opsi; batasi router sendiri ke pasangan yang sama. Gunakan inference embedding lokal/cache bila memungkinkan; embedding API dan training GPU adaptor berat bukan bagian dari estimasi CPU.
- [ ] Buat tabel model × jenis berisi n, pass rate penuh, GPU/API per 1.000 task, mean input/output/reasoning token, dan cap-hit/truncation. Tambahkan fixed 4B-2507, terbaik per jenis, oracle, dan LODO per dataset. Run lama tidak menyimpan `finish_reason`; labeli `output_tokens >= max_tokens` sebagai cap-hit. Hitung gap antarjenis dan dalam jenis dengan bobot task yang sama; jangan pakai hindsight sebagai kebijakan deployable.
- [ ] Verifikasi bahwa policy dibandingkan pada task/pool sama. Laporkan pass rate pada biaya sama, biaya pada target kualitas sama, micro/macro per jenis, dan paired CI dengan bootstrap per grup sumber. Tuning hanya di fold latih. Bila model termurah juga terkuat, jangan pakai normalisasi PGR/APGR yang denominator-nya nol. Contoh gate sebelum evaluasi final: hemat ≥10% dan batas bawah CI untuk Δ pass rate ≥−1 pp; jika tidak tercapai, laporkan hasil negatif.

## 2. Grid thinking, termasuk kontrol 4B

Tahap ini menguji apakah thinking membuka pilihan yang berguna bagi router, bukan apakah model terbesar selalu unggul.

- [ ] Satu grid: **Qwen3 hybrid 1.7B, 4B, 8B × thinking on/off + Qwen3-4B-Instruct-2507**. Bedakan ID hybrid 4B dari ID 4B-2507 yang sekarang bernama `qwen3-4b`. Tambahkan opsi 4B hybrid thinking ke runner. Pin revision, chat template, sampling, dtype, backend, seed, token budget, dan lingkungan full test. Jika sampling berbeda sesuai rekomendasi Qwen, sebut ini perbandingan konfigurasi serving, bukan efek toggle murni.
- [ ] Smoke **25 task, 5 per jenis, × 1 repeat × 7 opsi**. Masukkan sebagian soal algoritma panjang. Uji kandidat cap thinking 16k; jika truncation pada jenis utama tinggi, uji cap lebih besar pada subset smoke yang telah ditentukan. Bekukan satu protokol untuk pilot dan jalankan semua pasangan di protokol itu. Jangan ganti hanya hasil yang terpotong lalu menyebutnya sweep cap baru. Simpan `finish_reason`, total prompt/completion token, reasoning token, dan kasus belum menghasilkan jawaban. Jangan menghitung reasoning dua kali jika sudah termasuk completion.
- [ ] Jika smoke lolos VRAM dan budget, pilot **250 task × 3 repeat × 7 opsi**. Bila estimasi aktual melewati plafon, pakai **150 task × 3 repeat** pada ketujuh opsi dan laporkan ketidakpastian yang lebih besar. Gunakan task dan repeat yang sama untuk tiap opsi; simpan manifest shard dan checkpoint. Reuse hasil lama hanya jika seluruh kontrak cocok; hasil rescue 28k tidak otomatis cocok.
- [ ] Evaluasi ulang baseline pada pool yang baru. Lanjutkan ke lebih banyak task hanya jika ada opsi baru yang memperbaiki frontier kualitas–biaya atau ada alasan statistik konkret untuk menambah sampel. Validasi temporal pada [LiveCodeBench](https://livecodebench.github.io/) yang belum dipakai tuning lebih bernilai daripada langsung mengulang seluruh 2.433 task.

## 3. Router per soal: uji satu varian ringan

Tahap ini menguji bagian gap oracle yang belum dijelaskan jenis tugas.

- [ ] Prediksi manfaat mengganti aksi, misalnya selisih peluang full-pass untuk thinking-on vs off, lalu timbang dengan tambahan biaya. Gunakan fitur sebelum inferensi: panjang prompt/kode, jumlah contoh, batas input, dan library yang disebut. Mulai dari bug fixing dan code reasoning, dua gap dalam jenis terbesar di Week 7.
- [ ] Ablation: prior jenis → prior + fitur coding → prior + fitur + retrieval. Bandingkan pada grouped CV, LODO, dan holdout temporal. Kembali ke prior jenis atau fixed model bila sinyal lemah. Tidak perlu embedding baru sebelum ablation menunjukkan manfaat retrieval. [ACRouter/CodeRouterBench](https://arxiv.org/html/2606.22902v2) opsional sebagai studi eksternal; jangan menyandingkan angka lintas model pool/protokol seolah head-to-head.

## 4. Cascade dan pengukuran sistem

Tahap ini mengukur overhead yang memang dibayar jalur cascade, bukan membebankannya ke direct.

- [ ] Replay direct, cascade, dan terbaik per jenis pada fold yang sama. Prioritaskan bug fixing/function writing jika ada sample test yang menolak jawaban salah; CRUXEval/DS-1000 saat ini tidak punya sample test semantik yang memadai. Full test dipakai menilai hasil, bukan memutuskan eskalasi. Replay lama 4B-2507 → 8B memberi 52,70% vs 50,05%, tetapi 2,95× biaya inferensi API sebelum sample test.
- [ ] Jika replay memperbaiki frontier, ukur 300 sample test CPU pada output tersimpan, false accept, eskalasi, dan warm p50/p95 end-to-end pada policy finalist. Ukur cold start terpisah. Untuk cascade, jumlahkan generasi tahap yang benar-benar dijalankan + sample test + overhead router. Uji direct tanpa biaya sample test. Jalankan kode keluaran di worker terisolasi tanpa jaringan dan secrets, bukan di proses notebook.
- [ ] Catat tarif dan pemakaian aktual per job. Cek summary, integritas pasangan task/opsi, reproduksibilitas split, dan bandingkan biaya estimasi dengan billing aktual. Landing yang diharapkan: hasil benchmark/replay, grid pilot, keputusan go/no-go untuk scale-up, dan profil latensi hanya untuk kebijakan yang lolos.

## Anggaran Modal, USD sebelum kredit

Tarif dasar [Modal](https://modal.com/pricing): A10 GPU **$1,102/jam**; CPU **$0,04716/physical core-jam**; RAM **$0,007992/GiB-jam**. Worker A10 di [`pipeline/modal_batch.py`](pipeline/modal_batch.py) meminta 4 core + RAM 16 GiB: **$0,317/jam** ekstra, total **$1,418/jam**. Worker full test di [`pipeline/modal_exec.py`](pipeline/modal_exec.py) meminta 1 core + RAM 4 GiB: **$0,079/jam**. Ini tarif Modal Functions standar, bukan tarif produk Modal Sandbox. Worker analisis lama 8 core + 32 GiB: **$0,633/jam**; 1–3 jam berarti $0,63–1,90 bila tidak dijalankan lokal.

| Tahap | Output baru | Jam A10 agregat | GPU | CPU/RAM worker GPU | CPU/RAM full test | Total perkiraan |
|---|---:|---:|---:|---:|---:|---:|
| Baseline + replay lokal | 0 | 0 | $0 | $0 | $0 | **$0 cloud** |
| Smoke 25 × 1 × 7 | 175 | 0,6–1,1 | $0,67–1,25 | $0,19–0,36 | < $0,01 | **$0,87–1,62** |
| Pilot 250 × 3 × 7 | 5.250 | 9,8–25,7 | $10,84–28,28 | $3,11–8,13 | $0,03–0,23 | **$14–37** |
| Full 2.433 × 5; tiga opsi lama reusable | 48.660 | 150–407 | $166–448 | $48–129 | $0,27–2,14 | **$213–579** |
| Full 2.433 × 5; tanpa reuse | 85.155 | 155–412 | $171–454 | $49–130 | $0,47–3,74 | **$221–588** |
| Probe latensi opsional | Batasi finalist | 0,5–2,0 alokasi | $0,55–2,20 | $0,16–0,63 | — | **$0,71–2,84** |

### Cara membaca estimasi

- Dasar terukur: [timing utama](runs/kurnia_modal/main/modal_timing.json) dan [kontrol 4B](runs/kurnia_modal/version_control/modal_timing.json) memberi ~0,13 / 0,43 / 0,64 / 0,64 detik batch per jawaban off untuk 1.7B / hybrid 4B / 8B / 4B-2507. Tiga model Week 7 menghabiskan 4,87 jam A10 termasuk load, setara **$6,91** pada tarif worker di atas, bukan invoice.
- Thinking: [1.7B/16k](runs/kurnia_modal/thinking_16k_balanced250/modal_timing.json) **12,14 dtk/jawaban**; [8B/8k](runs/smoke_think/modal_timing.json) **40,93 dtk/jawaban** pada 50 soal; [rescue 1.7B/28k](runs/kurnia_modal/thinking_28k_rescue/modal_timing.json) **64,26 dtk/jawaban** pada 32 soal terpotong yang sengaja dipilih. Belum ada timing 4B hybrid thinking. Skenario per jawaban 1.7B/4B/8B thinking: **12–20 / 12–40 / 20–60 detik**. Ini asumsi, bukan CI atau hard cap; 28k menyeluruh bisa melampaui skenario. Waktu per jawaban ialah waktu batch dibagi jumlah output, bukan latensi pengguna. Estimasi menggunakan 150 detik load per opsi satu kali, dan 0,25–2 detik per jawaban untuk CPU full test; tambahan shard, startup image, idle, retry, timeout, dan pekerjaan adapter belum termasuk.
- Rincian pilot 250 × 3: biaya worker A10 (GPU + CPU/RAM, termasuk satu load per opsi) diperkirakan **$3,60–5,97** untuk 1.7B thinking, **$3,60–11,88** untuk 4B thinking, **$5,97–17,79** untuk 8B thinking, dan **$0,78 total** untuk empat opsi tanpa thinking. CPU full test dihitung terpisah pada tabel.
- Sample test khusus cascade: [pengukuran lama](runs/full2_api_v2/sample_test_cost.csv) rata-rata 0,35 detik per cek. Pada tarif worker sekarang, 300 cek ≈ **$0,0023 murni waktu tes** sebelum startup/idle; sisihkan **$0,05–0,50** untuk probe CPU kecil, lalu verifikasi di billing. Ini estimasi lama, bukan pengukuran matriks thinking.
- Alternatif GPU: L40S **$2,27/jam** dengan 4 core/16 GiB; A100-80GB **$3,39/jam** dengan 8 core/64 GiB. Dibanding A10, perlu sekitar **1,60× / 2,39×** throughput untuk lebih murah pada alokasi ini. Pindah hanya bila smoke 8B thinking menunjukkan keuntungan $/jawaban, VRAM yang diperlukan, atau alasan latensi. Probe lama L40S [mode off](runs/kurnia_modal/gpu_probe/summary.csv) tidak bisa dipakai memprediksi thinking.
- Buat keputusan setelah smoke: **plafon awal $2 untuk smoke**; hitung ulang `sisa output per opsi × detik/output terukur × tarif`, tambah 20% buffer untuk shard/retry. Pilot 250 hanya bila muat anggaran; 150 × 3 × 7 diperkirakan **$8,56–22,15** sebelum buffer dan benchmark CPU opsional. Untuk skenario berbayar hemat, **siapkan plafon tambahan $30**; itu bukan janji bahwa pilot 250 pasti muat. [Starter](https://modal.com/pricing) mencantumkan $30 kredit/bulan; cek [usage limit vs spend limit](https://modal.com/docs/guide/budgets) sebelum start. Tidak ada job baru yang diotorisasi oleh dokumen ini.

## Bisa di Kaggle?

**Bisa untuk baseline CPU dan smoke inferensi. Pilot penuh di Kaggle bergantung kuota, throughput, dan pembuktian 8B long-context pada T4 ×2.**

- Baseline/replay: laptop atau Kaggle CPU. Mulai dari `aggregate.csv`, `per_task.csv`, dan manifest fold/prompt, tanpa raw output, full-test code, atau credentials jika tidak diperlukan. Bila mengunggah, pakai notebook/dataset private dan pastikan data boleh diunggah. Tidak perlu accelerator untuk TF-IDF/kNN, tabel, atau bootstrap. Encoder/training tertentu dapat butuh GPU atau API; catat terpisah.
- Inferensi: pakai opsi T4 ×2 **jika tersedia di akun**. [Kaggle mengumumkan pensiun P100](https://www.kaggle.com/discussions/product-announcements/735239), jadi jangan rencanakan P100 walau dokumen lama masih mencantumkannya. [Dokumentasi notebook](https://www.kaggle.com/docs/notebooks.md) mencantumkan batas sesi CPU/GPU 12 jam. [Kuota accelerator bersifat floating](https://www.kaggle.com/product-feedback/173129); lihat angka akun, jangan mengasumsikan 30 jam/minggu. Simpan output per model/shard sebagai versi notebook atau checkpoint yang bertahan antarsesi; targetkan shard <8 jam agar ada ruang load dan ekspor.
- [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) punya 16 GB per GPU. Runner sekarang memakai `bfloat16`; ubah konfigurasi Kaggle ke **FP16**. Qwen3-8B memiliki [bobot ~16,38 GB (~15,26 GiB)](https://huggingface.co/Qwen/Qwen3-8B/blob/main/model.safetensors.index.json) pada 16-bit, belum termasuk KV cache dan runtime. Satu T4 tidak layak diandalkan untuk 8B thinking panjang. Pilot `tensor_parallel_size=2` pada [vLLM](https://docs.vllm.ai/en/v0.21.0/getting_started/installation/gpu/) dan ukur menyelesaikan prompt panjang tanpa OOM; jika gagal, pindahkan 8B ke Modal. 1.7B/4B lebih realistis pada satu T4, tetapi tetap uji cap dan batch. Dua T4 bukan satu GPU 32 GB tanpa sharding.
- Notebook Kaggle bukan pengganti worker isolasi untuk eksekusi keluaran model. Pisahkan inferensi dari full test di worker CPU terisolasi. Jika final menggabungkan hardware/dtype, catat profil per sel/opsi, cek subset overlap (terutama 8B) untuk kualitas, dan jangan menyamakan latency/biaya Kaggle dengan A10. Untuk benchmark self-host utama, ukur ulang profil sistem final pada hardware yang sama.

**Default:** mulai baseline lokal/Kaggle CPU ($0 cloud), lalu smoke Kaggle GPU bila tersedia atau Modal ≤$2. Gunakan hasil smoke untuk menentukan pilot 150 atau 250 task, bukan langsung membeli full sweep.
