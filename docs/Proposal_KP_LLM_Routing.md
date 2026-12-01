# Routing LLM untuk Tugas Software Engineering: Studi Eksperimen dengan Label Eksekusi Berulang dan Biaya Realistis

Penulis: [Nama Mahasiswa] ([NRP]) · Pembimbing: [Nama Pembimbing] · Tempat KP: [Instansi KP] · Oktober 2026

---

## Ringkasan

Penelitian ini **bukan** klaim bahwa router khusus software engineering belum pernah dibuat. Router untuk tugas software sudah ada, antara lain Routesplain, CoDyn, SWE-Router, dan Agent-as-a-Router dengan CodeRouterBench. Posisi penelitian ini adalah **studi eksperimen**: menguji apakah router sederhana berbasis kemiripan pertanyaan dan ambang kualitas benar-benar bekerja pada tugas software ketika kualitas diukur dari **eksekusi test yang diulang**, biaya dihitung **mendekati kenyataan**, dan hasilnya dibandingkan dengan **baseline sederhana yang kuat**.

Kontribusi yang dikejar bukan arsitektur baru, melainkan bukti pengukuran yang lebih jujur:

1. **Matriks pengukuran** task × model × beberapa run, lengkap dengan pass rate, token input/output, token reasoning, TTFT, latensi, biaya, dan hasil test.
2. **Studi empiris** router sederhana (kNN + ambang) terhadap baseline termurah, terkuat, best single, acak dengan biaya disamakan, dan satu model per jenis tugas.
3. **Uji hipotesis Lee (2026)** bahwa jenis tugas menjelaskan sebagian besar keuntungan routing, khususnya di domain software, ditambah diagnostik **Routing Collapse Index (RCI)**.
4. **Artefak yang bisa dipakai**: router sebagai service dengan API kompatibel OpenAI, modul biaya terpisah, dan log mengikuti OpenTelemetry GenAI semantic conventions.

---

## 1. Latar Belakang dan Posisi Penelitian

### 1.1 Masalah

Model bahasa yang lebih besar umumnya menjawab lebih baik, tetapi biaya per pertanyaan dan latensinya lebih tinggi. Tidak semua pertanyaan membutuhkan model terbesar. Selain itu, tidak ada satu model yang selalu paling benar: model kecil kadang benar pada soal yang dijawab salah oleh model besar. Karena itu, memilih model per pertanyaan berpotensi menurunkan biaya tanpa mengorbankan kualitas.

**LLM routing** adalah keputusan memilih model untuk setiap pertanyaan. Router menerima pertanyaan, memperkirakan kualitas dan biaya setiap kandidat, lalu memilih model yang paling sesuai dengan batas kualitas, biaya, dan latensi yang diminta.

### 1.2 Mengapa routing penting

- Pilihan model makin banyak dan harganya sangat beragam.
- Model saling melengkapi; tidak ada satu model yang dominan di semua tugas.
- Penghematan sudah dilaporkan di literatur, meskipun angkanya tidak bisa dibandingkan langsung karena data, model, dan cara menghitung biaya berbeda.
- Industri sudah memakai routing, tetapi metode dan datanya sering tertutup.

### 1.3 Router khusus software sudah ada

Klaim "ini router pertama untuk software engineering" tidak bisa dipertahankan. Pekerjaan yang paling relevan:

| Pekerjaan | Fokus | Yang sudah dilakukan | Implikasi untuk penelitian ini |
|---|---|---|---|
| **Routesplain** (Štorek dkk., COLM 2026; arXiv 2511.09373) | Tugas software | 16 LLM, 8 jenis tugas software; mengekstrak konsep yang bisa dibaca manusia (task, domain, kompleksitas) lalu routing berdasarkan konsep itu | Klaim "baru" harus dihapus; positioning harus diarahkan ke pengukuran, bukan arsitektur |
| **CoDyn** (Haque dkk., NeurIPS 2025 DL4C) | Tugas coding | 5 model Llama, 5 tugas coding; router hasil fine-tuning LLM classifier; sekitar 43% penghematan biaya | Router untuk coding sudah terbukti; yang belum banyak adalah label eksekusi berulang dan biaya realistis |
| **SWE-Router** (Son dkk., arXiv 2607.00053) | Agentic software engineering multi-turn | Model murah menjalankan beberapa turn eksplorasi, lalu value head membaca partial trajectory untuk memutuskan lanjut atau eskalasi; diuji di SWE-bench Verified | Ini setting agentic multi-turn, bukan single-turn; penelitian ini harus menyatakan batasnya dengan jelas |
| **Agent-as-a-Router / ACRouter** (Zhou dkk., arXiv 2606.22902) | Agentic coding | CodeRouterBench: sekitar 10 ribu task × 8 model frontier; routing sebagai loop Context–Action–Feedback | Benchmark dan protokol evaluasi sudah ada; peluang ada di evaluasi yang lebih ketat dan biaya yang lebih realistis |

Konsekuensinya:

- Penelitian ini **tidak mengklaim** menjadi router software pertama.
- Penelitian ini **tidak bersaing** pada arsitektur router yang lebih rumit.
- Penelitian ini **menguji** apakah router sederhana cukup, dengan protokol evaluasi yang lebih ketat.

### 1.4 Celah yang masih terbuka

**G1. Label kualitas jarang berasal dari eksekusi yang diulang.** Banyak penelitian memakai satu kali jalan, label LLM judge, atau data hasil model yang sudah dinilai. Untuk kode, satu kali jalan itu bising: model yang peluang benarnya 40% bisa terlihat 0% atau 100% karena keberuntungan. Chen (2026, arXiv 2607.03436) menunjukkan bahwa sebagian selisih router–oracle muncul karena oracle diberi banyak kesempatan (hindsight) sedangkan router hanya commit sekali. Pengukuran berulang dan pass rate memperbaiki hal ini.

**G2. Biaya sering dihitung terlalu kasar.** Banyak paper memakai harga per token tetap, ukuran model, atau persentase panggilan ke model mahal. Padahal biaya nyata bergantung pada panjang jawaban, token reasoning, dan untuk model self-host pada TTFT, TPOT, serta tingkat konkurensi. Router yang memakai biaya kasar bisa salah memilih.

**G3. Hipotesis "jenis tugas menjelaskan sebagian besar keuntungan routing" belum diuji khusus di tugas software.** Lee (2026) menunjukkan bahwa satu model terbaik per jenis tugas sudah sangat kuat. Jika temuan itu juga berlaku di software, lapisan router yang rumit mungkin tidak perlu. Ini harus diuji, bukan diasumsikan.

**G4. Generalisasi ke dataset/jenis tugas baru jarang diuji.** Banyak evaluasi memakai split acak, sehingga router bisa belajar ciri format dataset, bukan tingkat kesulitan soal. Diperlukan leave-one-dataset-out dan format prompt yang seragam.

**G5. Belum ada artefak router yang mudah dipakai ulang dengan batasan perusahaan.** Router jarang menyediakan API kompatibel OpenAI, batas biaya/latensi, allowlist model, modul biaya terpisah, dan log observability standar.

### 1.5 Pertanyaan penelitian

**RQ1. Akurasi kualitas.** Seberapa baik router sederhana (kNN + ambang) memprediksi pass rate model pada tugas software, dibanding baseline sederhana, ketika kualitas diukur dari eksekusi test yang diulang 3–5 kali?

**RQ2. Biaya realistis.** Apakah pemodelan biaya yang memperhitungkan panjang output, token reasoning, dan TTFT/TPOT model self-host mengubah keputusan routing dan penghematan dibanding asumsi biaya tetap?

**RQ3. Hipotesis jenis tugas.** Apakah temuan Lee (2026) — jenis tugas menjelaskan sebagian besar keuntungan routing — berlaku di tugas software? Apakah router sederhana masih memberi nilai di atas baseline satu model per jenis tugas?

**RQ4. Generalisasi.** Apakah router tetap bekerja ketika diuji pada dataset yang tidak dilihat saat training (leave-one-dataset-out), dan pada jenis tugas yang komposisinya berbeda?

### 1.6 Kontribusi

1. **Matriks pengukuran software**: 4–6 model × sekitar 2.000–3.000 soal × 3–5 run, dengan pass rate, compile rate, token input/output, token reasoning, TTFT, total latensi, biaya aktual, dan hasil test.
2. **Studi empiris yang jujur**: router sederhana dibanding baseline termurah, terkuat, best single, acak dengan biaya disamakan, satu model per jenis tugas, dan router literatur yang tersedia.
3. **Uji hipotesis Lee + RCI**: mengukur apakah jenis tugas sudah menjelaskan sebagian besar keuntungan routing di software, dan seberapa sering router memilih model mahal yang sebenarnya bisa digantikan model lebih murah.
4. **Artefak**: pipeline eksperimen yang reproducible, modul biaya terpisah, router service kompatibel OpenAI, dan log OpenTelemetry GenAI.

### 1.7 Batasan

- **Single-turn**: satu pertanyaan, satu jawaban. Agentic multi-turn (seperti SWE-Router) dan percakapan panjang di luar cakupan.
- **Bahasa Inggris dulu**. Bahasa Indonesia menjadi eksperimen tambahan, bukan klaim utama.
- **Python dulu**, karena eksekusi test dan harness paling matang. Bahasa pemrograman lain menjadi perluasan.
- **Lima jenis tugas software**: menulis fungsi, soal algoritma, menalar kode, data science, dan memperbaiki kode.
- **4–6 model**: minimal 2 ukuran dari satu keluarga open-weight yang di-host sendiri, 1 model dari keluarga lain, dan 1–2 model API. Daftar final ditentukan bersama pembimbing.
- **Tanpa fine-tuning model kandidat** dan tanpa optimasi serving (batching, kuantisasi, dan sejenisnya) sebagai objek penelitian.
- **Tidak mengklaim** menjadi router software pertama, dan tidak mengklaim hasil terbaik di semua benchmark.

---

## 2. Pekerjaan Terkait

### 2.1 Router umum

| Pendekatan | Contoh | Ide utama | Keterbatasan yang relevan |
|---|---|---|---|
| Cascade | FrugalGPT, AutoMix | Mulai dari model murah; naik kalau jawaban diragukan | Soal sulit membayar beberapa kali |
| Dua model | Hybrid LLM, RouteLLM | Pilih murah atau mahal berdasarkan kesulitan/preferensi | Model menengah tidak terpakai |
| Prediksi kualitas banyak model | Routoo, SelectLLM, RouterDC | Tebak performa tiap model, lalu pilih | Butuh data jawaban semua model; rawan memilih model mahal |
| Struktur khusus | GraphRouter, RadialRouter, IRT-Router | Graf, transformer radial, atau Item Response Theory | Lebih berat; keunggulan sering menyusut saat diuji ulang |
| Kemiripan pertanyaan | ContextualRouter, kNN router (Li, 2025) | Cari pertanyaan lama yang mirip, lihat model mana yang benar | Bergantung pada kualitas embedding dan kelengkapan data |
| Sadar biaya/latensi | FLARE | Tebak panjang jawaban, lalu hitung biaya dan latensi | Butuh catatan serving |
| Berbasis peringkat | EquiRouter (Lai & Ye, 2026) | Belajar urutan model, bukan skor mentah; mencegah routing collapse | Perlu data perbandingan; RCI berguna sebagai diagnostik |

Temuan penting dari literatur terbaru:

- **LLMRouterBench** (Li dkk., 2026) dan **Routing Plateau** (Lu dkk., 2026) menunjukkan bahwa arsitektur rumit tidak otomatis lebih baik; banyak router berkumpul di angka yang mirip.
- **kNN yang diatur dengan baik** bisa menyamai router yang jauh lebih rumit (Li, 2025; ContextualRouter).
- **Router bisa kolaps** ke model mahal ketika dilatih menebak skor, bukan membuat keputusan perbandingan (Lai & Ye, 2026).
- **Jenis tugas** menjelaskan sebagian besar selisih antar-model pada setting Lee (2026).

### 2.2 Router untuk software

Routesplain, CoDyn, SWE-Router, dan ACRouter menunjukkan bahwa routing untuk software sudah menjadi area aktif. Perbedaan penelitian ini:

| Aspek | Routesplain | CoDyn | SWE-Router | ACRouter | Penelitian ini |
|---|---|---|---|---|---|
| Domain | 8 tugas software | 5 tugas coding | Agentic SWE multi-turn | Agentic coding | 5 tugas software single-turn |
| Label | Evaluasi tugas | Metrik tugas | Resolusi issue | Skor task | Eksekusi test, 3–5 run, pass rate |
| Biaya | Biaya task | Biaya token | Cost–resolved curve | Biaya token | API + self-host + reasoning + TTFT/TPOT |
| Fokus | Faithful/intervenable routing | Fine-tuned router | Temporal routing | Agentic memory/feedback | Studi eksperimen router sederhana + RCI + uji Lee |
| Klaim utama | Router software pertama | Router coding hemat | Routing berbasis trajectory | Agent-as-router | Bukti pengukuran yang lebih jujur |

### 2.3 Benchmark dan harness

- **HumanEval+ / MBPP+ (EvalPlus)**: test case lebih ketat dari versi asli. Tetap dipakai sebagai sanity check, bukan bukti utama, karena soalnya sudah terlalu mudah dan berisiko terkontaminasi.
- **LiveCodeBench**: soal kompetisi pemrograman; hanya soal setelah tanggal cutoff semua model yang dipakai.
- **BigCodeBench**: tugas yang lebih realistis dan lebih sulit; berguna untuk menambah variasi.
- **Dataset repair**: misalnya DebugBench, QuixBugs, atau RunBugRun; dipilih satu yang punya test eksekusi.
- **Dataset code reasoning**: misalnya CRUXEval; dipakai untuk tugas menalar output/eksekusi kode.
- **Dataset data science**: misalnya DS-1000 atau subset data science BigCodeBench.
- **RouterBench / LLMRouterBench**: berguna untuk pembanding, tetapi labelnya bukan eksekusi berulang; jangan dijadikan satu-satunya sumber.

---

## 3. Dasar Teori

### 3.1 Dua tebakan dan dua aturan keputusan

Untuk setiap pertanyaan `q` dan model `m`, router membutuhkan:

- `p̂(q, m)`: tebakan kualitas (pass rate yang diharapkan),
- `ĉ(q, m)`: tebakan biaya.

Dua cara keputusan yang umum:

```text
Cara 1 (ambang kualitas): pilih model termurah dengan p̂(q, m) ≥ τ
Cara 2 (tukar-tambah):    pilih model dengan p̂(q, m) − λ · ĉ(q, m) terbesar
```

`τ` adalah batas kualitas minimum; `λ` adalah bobot biaya. Dengan menggeser `τ` atau `λ`, diperoleh kurva biaya terhadap kualitas.

### 3.2 PGR, APGR, CPT

Misalkan model lemah mendapat pass rate 0,60 dan model kuat 0,80. Selisihnya 0,20. Jika router mendapat 0,75, maka PGR = (0,75 − 0,60) / (0,80 − 0,60) = 0,75.

- **PGR**: proporsi selisih kualitas yang berhasil dikejar pada satu titik anggaran.
- **APGR**: rata-rata PGR di sepanjang kurva, dari sedikit sampai banyak panggilan ke model kuat.
- **CPT(x%)**: persentase pertanyaan yang harus dikirim ke model kuat untuk mencapai x% dari selisih kualitas. Makin kecil, makin hemat.

Karena kualitas di sini berupa pass rate kontinu, PGR/APGR/CPT dihitung dengan pass rate sebagai skor. Sebagai pembanding, laporkan juga versi biner "semua run lolos".

### 3.3 Routing Collapse Index (RCI)

RCI mengukur seberapa sering router membuat keputusan yang didominasi model lain. Untuk setiap pertanyaan `n`:

```text
a* = max_j a(n, j)                     # performa terbaik yang bisa dicapai
S  = { j : c(n, j) < c(n, m_n) }       # model yang lebih murah dari pilihan router
K  = |{ j ∈ S : a(n, j) ≥ a(n, m_n) }| # model lebih murah yang sama baik atau lebih baik

s_n = 1                         jika a(n, m_n) < a*
s_n = K / |S|                   jika a(n, m_n) = a* dan S tidak kosong
s_n = 0                         jika a(n, m_n) = a* dan S kosong

RCI = mean(s_n)
```

RCI rendah berarti router tidak sering membuang peluang model yang lebih murah. RCI tinggi berarti ada indikasi routing collapse, dan lapisan anti-kolaps baru perlu dipertimbangkan.

### 3.4 kNN dan shrinkage

Untuk pertanyaan baru, cari `k` pertanyaan lama yang paling mirip di ruang embedding. Tebakan kNN:

```text
p_knn(q, m) = Σ_i sim_i · y_i(m) / Σ_i sim_i
```

dengan `sim_i` adalah kemiripan (0–1) dan `y_i(m)` adalah pass rate model `m` pada pertanyaan lama `i`.

Jika tetangga sedikit atau kemiripannya rendah, tebakan kNN tidak stabil. Karena itu dicampur dengan rata-rata pass rate model di jenis tugas yang sama:

```text
w = M / (M + κ),  M = Σ sim_i
p̂(q, m) = w · p_knn(q, m) + (1 − w) · μ(m, task_type)
```

`M` adalah massa bukti: jumlah kemiripan tetangga. Tetangga yang mirip menambah `M`, tetangga yang jauh hampir tidak menambah, jadi soal tanpa contoh mirip otomatis bergeser ke prior. `κ` adalah jumlah "tetangga semu" milik prior jenis tugas, dan mengatur seberapa cepat kita berpindah ke prior. Ini adalah shrinkage/empirical-Bayes sederhana. Jenis tugas **tidak** dipakai untuk membuang model; ia hanya menjadi jangkar saat bukti dari tetangga lemah.

### 3.5 Eksekusi sebagai label

Untuk tugas kode, kualitas tidak dinilai oleh LLM judge, tetapi oleh eksekusi:

- kode harus compile/parse,
- kode harus lolos public/sample tests,
- kode harus lolos test suite penuh untuk evaluasi.

Pass rate adalah proporsi run yang lolos semua test. Compile rate dan sample-test pass rate dicatat terpisah untuk diagnosis.

---

## 4. Data dan Model

### 4.1 Taksonomi tugas software

| Jenis tugas | Deskripsi | Kandidat dataset | Catatan |
|---|---|---|---|
| Menulis fungsi | Implementasi fungsi dari deskripsi | HumanEval+, MBPP+ | Sanity check; risiko kontaminasi tinggi |
| Soal algoritma | Soal kompetisi/algoritmik | LiveCodeBench | Hanya soal setelah cutoff semua model |
| Menalar kode | Memprediksi output/perilaku kode | CRUXEval | Perlu dicek apakah formatnya cocok untuk single-turn |
| Data science | Manipulasi data, pandas/numpy | DS-1000, subset BigCodeBench | Perlu dicek dependensi dan lisensi |
| Memperbaiki kode | Memperbaiki bug dari kode dan test | DebugBench, QuixBugs, RunBugRun | Pilih satu yang punya test eksekusi jelas |

BigCodeBench dapat dipakai sebagai benchmark tambahan untuk tugas yang lebih realistis. Setiap dataset harus dicatat: versi, lisensi, jumlah soal, bahasa, format prompt asli, dan risiko kontaminasi.

### 4.2 Format prompt seragam

Setiap dataset memiliki format berbeda. Jika perbedaan format dibiarkan, kNN bisa mengenali **dataset** dari gaya prompt, bukan tingkat kesulitan soal. Karena itu semua soal dipetakan ke satu template:

```text
You are given a software engineering task.

Task type: {task_type}          # hanya untuk logging, tidak diberikan ke model
Language: Python
Description:
{description}

Function signature:
{signature}

Examples:
{examples}

Constraints:
- Write a complete, runnable solution.
- Do not include explanations outside the code block.
```

Aturan:

- Buang nama dataset, nama split, dan metadata asli dari prompt.
- Seragamkan format contoh input/output.
- Simpan `task_type` sebagai metadata, bukan bagian prompt, agar classifier benar-benar belajar dari isi soal.
- Sediakan varian "task type diberikan" sebagai upper bound, bukan setting utama.

### 4.3 Protokol eksekusi dan pass rate

- Jalankan setiap pasangan soal–model **3–5 kali** dengan protokol decoding yang sama.
- Catat: `compile_ok`, `sample_tests_ok`, `full_tests_ok`, `passed_tests / total_tests`, `pass_rate`.
- Gunakan timeout, batas memori, dan sandbox. Untuk penelitian, gunakan Docker/gVisor; untuk prototipe lokal, subprocess dengan timeout dan peringatan.
- Evaluasi memakai test suite penuh. Verifier saat deployment hanya boleh memakai contoh/test yang tersedia di soal, bukan test tersembunyi.
- Laporkan pass rate, compile rate, dan sample-test pass rate secara terpisah.

### 4.4 Model pool

- 4–6 model total.
- Minimal 2 ukuran dari satu keluarga open-weight yang sama dan di-host sendiri (misalnya 8B dan 32B dari keluarga yang sama).
- 1 model dari keluarga open-weight lain.
- 1–2 model API, termasuk minimal satu model reasoning jika anggaran memungkinkan.
- Pilih model yang saling melengkapi, bukan sebanyak mungkin.
- Catat nama persis, versi/revision, tanggal akses, harga, context window, dan apakah model reasoning.

### 4.5 Skema log

Satu baris per `(task_id, model_id, run_id)`:

```text
task_id, dataset, task_type, split, fold
model_id, model_version, hosting
run_id, temperature, top_p, max_tokens, seed
prompt_tokens, output_tokens, reasoning_tokens
ttft_ms, total_latency_ms, tokens_per_second
compile_ok, sample_tests_ok, full_tests_ok, passed_tests, total_tests
cost_usd, cost_source, price_snapshot_date
raw_output_path, error
```

Tabel ini adalah artefak utama penelitian. Semua analisis diturunkan dari sini.

---

## 5. Metode

### 5.1 Ringkasan

Router berlapis yang diusulkan tetap memakai alat sederhana: embedding siap pakai, kNN, regresi/logistic regression ringan, dan ambang. Yang berubah dari versi sebelumnya:

1. Jenis tugas menjadi **prior**, bukan filter yang membuang model.
2. Anti-kolaps (4b) menjadi **kondisional**, hanya jika RCI menunjukkan masalah.
3. Jaring pengaman untuk kode memakai **eksekusi**, bukan konsistensi jawaban.
4. Step 6 menjadi **kalibrasi model baru dengan gold set**, bukan self-training dari trafik.
5. Evaluasi memakai **pass rate berulang**, **5-fold + LODO**, dan **baseline wajib**.

### 5.2 Langkah

**Step 1 — Prior jenis tugas (bukan filter).**
Klasifier ringan (misalnya logistic regression di atas embedding) menebak distribusi jenis tugas. Hasilnya dipakai untuk mengambil `μ(m, task_type)` sebagai prior. Tidak ada model yang dieliminasi. Jika classifier salah, router masih bisa memilih model yang benar berdasarkan tetangga.

**Step 2 — Tebak kualitas dengan kNN + shrinkage.**
Cari `k` tetangga terdekat; hitung `p_knn`; campur dengan prior jenis tugas memakai `w` seperti pada 3.4. Nilai `k` dan `κ` dipilih di data validasi.

**Step 3 — Tebak biaya.**
Tebak panjang output dan token reasoning dari tetangga, lalu hitung biaya sesuai hosting (API atau self-host). Untuk API, gunakan harga per token dan token output aktual sebagai target; untuk self-host, gunakan TTFT/TPOT dan biaya GPU per detik. Detail di bagian 6.

**Step 4 — Keputusan.**
Pilih model termurah dengan `p̂ ≥ τ`, sambil mematuhi `max_cost`, `max_latency`, dan `allowed_models`. Jika tidak ada yang memenuhi `τ`, pilih model dengan `p̂` tertinggi (dengan tie-break biaya).

**Step 4b — Anti-kolaps (kondisional).**
Jangan langsung membuat classifier per pasangan model. Hitung RCI pada router baseline. Jika RCI tinggi (misalnya di atas ambang yang ditentukan di validasi), uji penilai berpasangan sebagai ablation. Jika RCI rendah, 4b tidak dipakai dan klaim "tanpa latih ulang" tetap berlaku.

**Step 5 — Verifier eksekusi (khusus kode).**
Jika router ragu (p̂ dekat τ atau kemiripan tetangga rendah), jalankan model murah terlebih dahulu. Eksekusi kode: cek compile dan public/sample tests. Jika lolos, terima; jika gagal, eskalasi ke model berikutnya. Catat biaya dan latensi tambahan, serta false accept/false reject rate.

**Step 6 — Kalibrasi model baru (bukan self-training).**
Model baru diuji pada **gold-labeled probe set** yang mewakili setiap jenis tugas. Hasilnya ditambahkan ke data acuan. Log produksi hanya dipakai untuk monitoring biaya/latensi/drift, bukan sebagai label. Jika ingin belajar dari trafik, gunakan eksplorasi acak kecil atau shadow traffic, dan laporkan desainnya.

### 5.3 Input, proses, output

```text
INPUT
- prompt pengguna
- task_type (opsional)
- batasan: max_cost, max_latency_ms, allowed_models, quality_target τ
- model registry + harga + versi

PROSES
1. embedding prompt
2. prior jenis tugas (opsional)
3. kNN + shrinkage -> p̂ per model
4. prediksi panjang output/reasoning -> ĉ per model
5. keputusan sadar biaya
6. verifier eksekusi jika ragu
7. logging

OUTPUT
- model terpilih
- alasan: jenis tugas, tetangga terdekat, p̂, ĉ, batasan yang aktif
- jawaban model
- catatan log (token, TTFT, latensi, biaya, hasil test)
```

---

## 6. Model Biaya

### 6.1 Model API

```text
biaya = prompt_tokens/1e6 × harga_input
      + output_tokens/1e6 × harga_output
      + reasoning_tokens/1e6 × harga_reasoning   (jika ditagih terpisah)
```

Untuk model reasoning, token reasoning dihitung sebagai output. Jika API melaporkan `reasoning_tokens` di dalam `output_tokens`, jangan dihitung dua kali. Harga harus disimpan bersama tanggal snapshot.

### 6.2 Model self-host

Ukur TTFT dan TPOT di vLLM pada beberapa tingkat konkurensi (misalnya 1, 4, 16 request bersamaan). Konversi ke biaya GPU:

```text
waktu_request = TTFT + TPOT × output_tokens
biaya = waktu_request × harga_gpu_per_detik / utilisasi_gpu
      + cold_start_diamortisasi
```

Tulis asumsi: jenis GPU, harga per detik, utilisasi, cold start, dan apakah ada batching.

### 6.3 Prediksi panjang output

- Baseline kNN: rata-rata panjang output dari tetangga.
- Pembanding FLARE: model BERT kecil yang memprediksi panjang output.
- Metrik: MAE dan MAPE panjang output.
- Metrik keputusan: **decision divergence**, yaitu persentase pertanyaan yang model terpilihnya berubah ketika biaya realistis diganti biaya tetap.
- Jika MAE bagus tetapi keputusan tidak berubah, kompleksitas biaya realistis belum terbukti perlu.

### 6.4 Sensitivitas harga

Uji rasio harga model mahal/murah 5×, 20×, dan 100×. Tujuannya melihat apakah kesimpulan bertahan ketika harga API berubah. Laporkan juga snapshot harga asli.

---

## 7. Desain Eksperimen

### 7.1 Pembagian data

- **5-fold stratified per jenis tugas**: setiap fold punya komposisi jenis tugas yang seimbang.
- **Leave-one-dataset-out (LODO)**: satu dataset disembunyikan sepenuhnya saat training, lalu diuji. Tujuannya menguji generalisasi ke format/jenis soal baru.
- **Random split** sebagai pembanding, untuk melihat apakah hasil terlalu optimistis.

### 7.2 Baseline wajib

| Baseline | Tujuan |
|---|---|
| Selalu model termurah | Batas bawah biaya |
| Selalu model terkuat | Patokan kualitas |
| Best single | Baseline sederhana terkuat |
| Acak dengan biaya disamakan | Kontrol yang adil |
| Satu model per jenis tugas | Pembanding terkuat menurut Lee (2026) |
| kNN saja | Mengukur nilai tambah shrinkage |
| Router literatur (jika tersedia) | Pembanding SOTA, misalnya RouteLLM atau router dari LLMRouterBench |
| Router berlapis | Metode usulan |
| Oracle | Batas atas, memakai label yang diketahui |

### 7.3 Metrik

- Pass rate rata-rata.
- APGR dan CPT(80%).
- Total biaya dan biaya pada kualitas tertentu.
- Quality retention terhadap model terkuat.
- RCI.
- Persentase eskalasi dan biaya tambahan verifier.
- Router overhead (latensi dan biaya non-model).
- Analisis per jenis tugas, per dataset, dan per model.

### 7.4 Statistik

- 95% confidence interval dengan bootstrap, di-resample per task (cluster bootstrap).
- Perbandingan berpasangan antar-router pada task yang sama.
- McNemar untuk status solved/not solved; Wilcoxon untuk biaya/pass rate kontinu.
- Minimal 3 pengulangan eksperimen (fold/seed berbeda).
- Koreksi multiple comparison jika membandingkan banyak router.

### 7.5 Ablasi

- Hard filter vs soft prior.
- Biaya tetap vs biaya realistis.
- Tanpa verifier eksekusi vs dengan verifier.
- Tanpa shrinkage vs dengan shrinkage.
- k dan κ.
- Embedding: TF-IDF vs multilingual-E5 vs model lain.
- Format prompt asli vs format seragam.
- Label satu run vs pass rate 3–5 run.
- 4b hanya jika RCI tinggi.

### 7.6 Anggaran komputasi

Contoh:

```text
5 model × 3.000 soal × 5 run = 75.000 generate
```

Belum termasuk eksekusi test, retry, verifier, dan percobaan berulang. Lakukan pilot 300–500 soal terlebih dahulu untuk mengukur variasi pass rate, biaya per run, dan waktu harness. Setelah itu baru putuskan ukuran full run.

### 7.7 Ancaman validitas

- **Kontaminasi**: HumanEval/MBPP berisiko; gunakan LCB pasca-cutoff dan BigCodeBench.
- **Dataset fingerprinting**: format prompt diseragamkan; LODO menguji generalisasi.
- **Stokastisitas**: 3–5 run dan pass rate; laporkan variasi.
- **Perubahan harga**: sensitivitas 5×/20×/100×.
- **Perubahan versi model**: catat versi dan tanggal; sediakan snapshot.
- **Lingkungan eksekusi**: versi Python, dependensi, timeout, dan resource limit dicatat.
- **Ukuran test set**: bootstrap CI dan paired test.

---

## 8. Implementasi

Pipeline baru berada di folder `pipeline/` dan dipisahkan dari prototipe demo lama.

Modul utama:

- `pipeline/schema.py`: Task, ModelSpec, RunRecord, Prediction.
- `pipeline/prompts.py`: template prompt seragam.
- `pipeline/datasets.py`: loader JSONL, validasi metadata, dan demo sintetis; adapter benchmark ditambahkan per dataset.
- `pipeline/execution.py`: runner subprocess dengan timeout dan pass rate; bukan sandbox produksi (untuk itu pakai Docker/gVisor).
- `pipeline/backends.py`: backend model (mock, OpenAI API, vLLM/OpenAI-compatible).
- `pipeline/cost.py`: biaya API, self-host GPU-detik, token reasoning.
- `pipeline/router.py`: embedding, kNN, shrinkage, keputusan, RCI, verifier.
- `pipeline/evaluate.py`: 5-fold, LODO, baseline, RCI, APGR/CPT, bootstrap, paired test.
- `pipeline/run.py`: orkestrasi generate → eksekusi → log, plus `experiment.json` untuk provenance.
- `pipeline/service.py`: router service kompatibel OpenAI (`/route` dan `/v1/chat/completions`).
- `pipeline/otel.py`: pemetaan atribut OpenTelemetry GenAI.
- `pipeline/cli.py`: `audit`, `run`, `evaluate`, `serve`, `demo`.
- `pipeline/configs/`: contoh konfigurasi model dan eksperimen.
- `pipeline/tests/`: unit test dan smoke test demo end-to-end.

Prototipe lama (`server.py`, `calibration.py`, `routing.py`) tetap disimpan sebagai demo, tetapi tidak dipakai sebagai bukti eksperimen.

---

## 9. Rencana Kerja

| Minggu | Kegiatan |
|---|---|
| 1 | Kunci scope, taksonomi, dataset, model pool; audit lisensi dan cutoff |
| 1–2 | Bangun harness eksekusi dan pipeline logging; pilot 300–500 soal |
| 2–3 | Jalankan pilot 3–5 run; ukur variasi pass rate dan biaya |
| 3–4 | Implementasi router kNN + shrinkage; hitung RCI |
| 4–5 | Implementasi model biaya API/self-host dan prediksi panjang |
| 5–6 | Full run dan evaluasi 5-fold + LODO |
| 6–7 | Ablasi, bootstrap CI, paired test |
| 7–8 | Router service, modul biaya, OTel logging |
| 8–9 | Analisis, laporan, dan presentasi |

Risiko utama:

| Risiko | Mitigasi |
|---|---|
| Biaya generate membengkak | Pilot dulu; batasi model/dataset; simpan output; gunakan self-host untuk model open-weight |
| Dataset terkontaminasi | LCB pasca-cutoff; BigCodeBench; laporkan risiko |
| Hasil tidak stabil | 3–5 run; bootstrap CI; paired test |
| Router tidak mengalahkan baseline sederhana | Itu tetap temuan yang sah; fokus pada bukti dan analisis |
| Waktu KP tidak cukup | Prioritaskan RQ1 dan RQ2; RQ3/RQ4 menyusul |

---

## 10. Hasil yang Diharapkan

1. **Matriks pengukuran** yang bisa dipakai ulang: task × model × run, dengan pass rate dan biaya.
2. **Laporan empiris** tentang kapan router sederhana berguna dan kapan baseline satu-model-per-jenis-tugas sudah cukup.
3. **Analisis biaya** yang menunjukkan apakah biaya realistis mengubah keputusan.
4. **Router service** dengan API kompatibel OpenAI, batasan biaya/latensi, allowlist model, dan log OTel.
5. **Diskusi jujur** tentang perbedaan dengan Routesplain, CoDyn, SWE-Router, dan ACRouter.

---

## Daftar Pustaka

Versi lengkap dan format APA 7 ada di `Daftar_Pustaka.md`. Entri kunci:

- Aggarwal, P., dkk. (2024). AutoMix: Automatically mixing language models. NeurIPS 2024.
- Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. arXiv:2305.05176.
- Chen, T.-R. (2026). What does a routing oracle measure under stochastic decoding? Coupling, scorer choice, and single-commit ceilings. arXiv:2607.03436.
- Cobbe, K., dkk. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Ding, D., dkk. (2024). Hybrid LLM: Cost-efficient and quality-aware query routing. ICLR 2024.
- Fu, Y., Zhong, H., Huang, D., & Lu, Y. (2026). FLARE: Fine-grained length-aware routing for resource-efficient heterogeneous LLM serving. ACL 2026.
- Haque, M., dkk. (2025). CoDyn: Dynamic LLM routing for coding tasks. NeurIPS 2025 DL4C Workshop.
- Hu, Q. J., dkk. (2024). RouterBench: A benchmark for multi-LLM routing system. arXiv:2403.12031.
- Lai, G., & Ye, H.-J. (2026). When routing collapses: On the degenerate convergence of LLM routers. arXiv:2602.03478.
- Lee, J. (2026). Most of the LLM routing gap is task type. arXiv:2608.23023.
- Li, H., dkk. (2026). LLMRouterBench: A massive benchmark and unified framework for LLM routing. Findings of ACL 2026.
- Li, Y. (2025). Rethinking predictive modeling for LLM routing: When simple kNN beats complex learned routers. arXiv:2505.12601.
- Lu, Y., dkk. (2026). The routing plateau: Understanding the accuracy limits of LLM routers. arXiv:2606.07587.
- Ong, I., dkk. (2025). RouteLLM: Learning to route LLMs with preference data. ICLR 2025.
- Shah, S., & Shridhar, K. (2025). Select-then-Route: Taxonomy guided routing for LLMs. EMNLP 2025 Industry Track.
- Son, S., dkk. (2026). SWE-Router: Routing in multi-turn agentic software engineering tasks. arXiv:2607.00053.
- Song, W., dkk. (2025). IRT-Router: Effective and interpretable multi-LLM routing via item response theory. ACL 2025.
- Štorek, A., dkk. (2026). Routesplain: Towards faithful and intervenable routing for software-related tasks. COLM 2026. arXiv:2511.09373.
- Varangot-Reille, C., Bouvard, C., & Gourru, A. (2026). Generalising LLM routing using past performance retrieval: A few-shot router is sufficient. EACL 2026 SRW.
- Zhou, P., dkk. (2026). Agent-as-a-Router: Agentic model routing for coding tasks. arXiv:2606.22902.
- Zheng, L., dkk. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. NeurIPS 2023.

---

## Lampiran A. Perubahan dari Versi Sebelumnya

| Bagian lama | Perubahan |
|---|---|
| Klaim "router baru untuk software engineering" | Diganti menjadi studi eksperimen; router software yang sudah ada dibahas eksplisit |
| Fokus ID + EN | EN dulu; ID menjadi eksperimen tambahan |
| Kategori umum (matematika, kode, pengetahuan, instruksi) | Diganti 5 jenis tugas software |
| Step 1 sebagai filter keras | Diganti soft prior + shrinkage |
| Step 4b sebagai lapis tetap | Menjadi kondisional; diukur dulu dengan RCI |
| Step 5 cek konsistensi | Diganti verifier eksekusi (compile + sample tests) |
| Step 6 belajar dari setiap hasil | Diganti kalibrasi model baru dengan gold set; log produksi hanya monitoring |
| Label LLM judge | Label eksekusi; judge hanya sekunder dan harus dikontrol bias verbosity |
| Satu kali jalan, benar/salah | 3–5 run, pass rate |
| Split 60/20/20 | 5-fold stratified + LODO |
| Biaya proxy | API + self-host GPU-detik + token reasoning; sensitivitas harga |
| Tanpa baseline lengkap | Baseline wajib, bootstrap CI, paired test, ablasi |
| Demo sebagai bukti | Demo dipisahkan; pipeline eksperimen baru di `pipeline/` |
