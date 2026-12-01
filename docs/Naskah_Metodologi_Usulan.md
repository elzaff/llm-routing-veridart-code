# Naskah Penjelasan Metodologi: Studi Eksperimen Routing LLM untuk Tugas Software

Pegangan untuk menjelaskan metode dan desain eksperimen. Sumber utama: `Proposal_KP_LLM_Routing.md` bagian 5 sampai 7. Pipeline implementasinya ada di `pipeline/`.

---

## 0. Inti dalam satu napas

> Penelitian ini tidak mengklaim membuat router software pertama. Router untuk software sudah ada, misalnya Routesplain, CoDyn, SWE-Router, dan ACRouter. Yang saya lakukan adalah **menguji router sederhana** di tugas software dengan tiga hal yang masih jarang: label kualitas dari **eksekusi test yang diulang**, biaya yang **realistis** (termasuk token reasoning dan model self-host), dan perbandingan yang jujur terhadap **baseline sederhana yang kuat**.

Kalau ditanya "kebaruannya apa", jawab:

> Kebaruannya bukan arsitektur. Kebaruannya adalah **protokol pengukuran**: pass rate dari beberapa run, biaya aktual, uji hipotesis jenis tugas, dan RCI sebagai diagnostik. Saya juga membuat pipeline dan router service yang bisa dipakai ulang.

---

## 1. Alur cerita yang disarankan

1. **Latar belakang.** Model besar mahal; model saling melengkapi; routing bisa menghemat.
2. **Router software sudah ada.** Sebut Routesplain, CoDyn, SWE-Router, ACRouter. Akui posisi.
3. **Celah.** Label eksekusi berulang, biaya realistis, uji Lee di software, generalisasi.
4. **Pertanyaan dan kontribusi.** Tiga RQ utama; empat kontribusi.
5. **Metode.** Soft prior, kNN, biaya, keputusan, verifier eksekusi, kalibrasi model baru.
6. **Desain eksperimen.** 5-fold + LODO, baseline, metrik, CI, ablasi.
7. **Deployment.** Router service, batasan, OTel.
8. **Penutup.** Kontribusi dan batasan.

Benang merahnya: **setiap keputusan metodologis menjawab satu kritik yang mungkin muncul.**

---

## 2. Naskah per bagian

### Bagian 1: Latar belakang

> Model bahasa yang lebih besar umumnya lebih pintar, tetapi biayanya per pertanyaan bisa jauh lebih tinggi. Tidak semua pertanyaan butuh model terbesar. Selain itu, tidak ada satu model yang selalu paling benar: model kecil kadang benar di soal yang dijawab salah model besar. Jadi kalau kita bisa memilih model per pertanyaan, kita bisa lebih murah tanpa mengorbankan kualitas.

### Bagian 2: Router software sudah ada

> Saya perlu jujur: router khusus software sudah ada. Routesplain menguji 16 LLM di 8 jenis tugas software dan memakai konsep yang bisa dibaca manusia. CoDyn menguji 5 model Llama di 5 tugas coding dan melaporkan sekitar 43% penghematan. SWE-Router menangani agent multi-turn di SWE-bench Verified. ACRouter punya CodeRouterBench dengan sekitar 10 ribu task dan 8 model frontier. Jadi saya tidak mengklaim menjadi yang pertama.

> Posisi saya adalah **studi eksperimen**: menguji apakah router sederhana cukup, dan apakah cara kita mengukur selama ini sudah cukup jujur.

### Bagian 3: Celah

> Ada empat hal yang masih jarang.
>
> Pertama, label kualitas jarang berasal dari eksekusi yang diulang. Untuk kode, satu kali jalan itu bising. Model yang peluang benarnya 40% bisa terlihat 0% atau 100% karena keberuntungan. Chen (2026) menunjukkan sebagian selisih router–oracle muncul karena oracle diberi banyak kesempatan, sedangkan router hanya commit sekali.
>
> Kedua, biaya sering dihitung terlalu kasar. Padahal panjang jawaban, token reasoning, dan cara model dijalankan sangat memengaruhi biaya.
>
> Ketiga, temuan Lee (2026) bahwa jenis tugas menjelaskan sebagian besar keuntungan routing belum diuji khusus di software.
>
> Keempat, generalisasi ke dataset baru jarang diuji. Router bisa saja hanya mengenali format dataset, bukan tingkat kesulitan soal.

### Bagian 4: Pertanyaan penelitian dan kontribusi

> Ada tiga pertanyaan utama.
>
> RQ1: seberapa akurat router sederhana memprediksi pass rate model pada tugas software?
>
> RQ2: apakah biaya realistis mengubah keputusan dan penghematan?
>
> RQ3: apakah jenis tugas sudah menjelaskan sebagian besar keuntungan routing di software, dan apakah router masih berguna di atas baseline satu model per jenis tugas?
>
> RQ4 sebagai tambahan: apakah router tetap bekerja pada dataset yang tidak dilihat saat training?
>
> Kontribusinya: matriks pengukuran, studi empiris, uji hipotesis Lee + RCI, dan artefak router service.

### Bagian 5: Metode

Jangan bacakan semua langkah. Kelompokkan jadi tiga pertanyaan.

**a. Model mana yang mampu? (Step 1 dan 2)**

> Pertama, router menebak jenis tugas, tetapi **tidak membuang model**. Jenis tugas hanya menjadi prior. Kalau classifier salah, model yang benar masih punya kesempatan.
>
> Kedua, router mencari pertanyaan lama yang paling mirip dan melihat pass rate tiap model. Kalau tetangganya sedikit atau tidak mirip, tebakan kNN dicampur dengan rata-rata pass rate model di jenis tugas itu. Jadi tebakannya tidak ngawur.

**b. Berapa biayanya? (Step 3)**

> Biaya tidak dihitung dari harga rata-rata. Router menebak panjang output dan token reasoning dari tetangga, lalu menghitung biaya sesuai hosting. Untuk model API, pakai harga token. Untuk model self-host, pakai TTFT, TPOT, dan biaya GPU per detik.

**c. Pilih yang mana, dan bagaimana kalau ragu? (Step 4, 4b, 5, 6)**

> Router memilih model termurah yang tebakan kualitasnya di atas τ, sambil mematuhi batas biaya, latensi, dan daftar model yang boleh dipakai.
>
> Anti-kolaps tidak langsung dipakai. Saya ukur dulu RCI: seberapa sering router memilih model mahal padahal ada model lebih murah yang sama baik. Kalau RCI rendah, anti-kolaps tidak perlu. Kalau tinggi, baru diuji sebagai ablation.
>
> Kalau router ragu, untuk kode saya tidak mengecek konsistensi jawaban. Saya jalankan kodenya: cek compile dan sample tests. Kalau gagal, baru naik ke model berikutnya.
>
> Terakhir, model baru tidak dilatih ulang. Model baru diuji pada gold-labeled probe set, lalu hasilnya ditambahkan. Log produksi hanya untuk monitoring, bukan label.

### Bagian 6: Desain eksperimen

> Saya memakai 5-fold stratified per jenis tugas, ditambah leave-one-dataset-out. Tujuannya melihat apakah router masih bagus saat bertemu dataset atau format soal yang baru.
>
> Baseline wajib: selalu termurah, selalu terkuat, best single, acak dengan biaya disamakan, dan satu model per jenis tugas. Yang terakhir itu pembanding terkuat menurut Lee (2026).
>
> Hasilnya dilaporkan dengan 95% bootstrap CI, perbandingan berpasangan, dan minimal 3 pengulangan. Saya juga menulis perkiraan beban komputasi: 5 model × 3.000 soal × 5 run = 75.000 generate, belum termasuk eksekusi test.

### Bagian 7: Deployment

> Routernya dibuat sebagai service dengan API kompatibel OpenAI. Inputnya prompt, jenis tugas opsional, batas biaya, batas latensi, dan daftar model yang boleh dipakai. Outputnya model terpilih dan alasannya.
>
> Jenis tugas opsional karena di alur kerja multi-langkah biasanya sudah jelas dari langkahnya. Daftar model yang boleh dipakai berguna untuk perusahaan, misalnya data sensitif hanya boleh diproses model lokal.
>
> Modul biaya dipisah, dan log mengikuti OpenTelemetry GenAI semantic conventions.

---

## 3. Contoh satu pertanyaan (ilustrasi)

Angka di bawah dikarang untuk ilustrasi, bukan hasil eksperimen.

**Model kandidat:**

- A: 8B open-weight, murah.
- B: 32B open-weight, menengah.
- C: model API kuat, mahal.

**Pengaturan:** τ = 0,75; batas "ragu" = 0,05; `κ` = 4; `k` = 5.

**Pertanyaan masuk:**

> Tulis fungsi `merge_intervals(intervals)` yang menggabungkan interval yang overlap. Contoh: `[[1,3],[2,6],[8,10]]` menghasilkan `[[1,6],[8,10]]`.

**Step 1, prior jenis tugas.** Classifier menebak "menulis fungsi" dengan keyakinan 0,80. Rata-rata pass rate di jenis itu: A 0,55; B 0,80; C 0,92. Tidak ada model yang dibuang.

**Step 2, kNN + shrinkage.** Lima soal lama paling mirip ditemukan. Rata-rata kemiripan 0,78, jadi massa bukti `M` = 5 × 0,78 = 3,9; `w` = 3,9 / (3,9 + 4) = 0,49. (Angka `w` sengaja dibuat kecil untuk menunjukkan efek prior.)

| Model | Pass rate 5 tetangga | Prior jenis tugas | p̂ = 0,47 × kNN + 0,53 × prior |
|---|---|---|---|
| A | 0,60 | 0,55 | 0,57 |
| B | 0,85 | 0,80 | 0,82 |
| C | 0,95 | 0,92 | 0,93 |

**Step 3, biaya.** Dari tetangga, panjang output A 120 token, B 180 token, C 320 token. Dengan harga masing-masing, perkiraan biaya per 1.000 soal: A $0,06; B $0,31; C $4,80. C sekitar 15 kali B.

**Step 4, keputusan.** B adalah model termurah dengan p̂ ≥ 0,75. C tidak dipilih karena selisih kualitas hanya 0,11 tetapi biayanya jauh lebih tinggi.

**Step 5, ragu atau tidak?** Selisih B dengan τ adalah 0,07, di atas batas ragu 0,05. Router yakin, jadi B dijalankan sekali. (Kalau τ dinaikkan ke 0,80, selisihnya 0,02; router ragu. B dijalankan dulu, compile dan sample tests dicek. Kalau lolos, dipakai; kalau gagal, naik ke C.)

**Output.**

> Jawaban dari B: `[[1,6],[8,10]]`.
> Alasan: jenis tugas menulis fungsi; 4 dari 5 soal mirip dijawab benar oleh B; perkiraan biaya $0,00031; C sekitar 15 kali lebih mahal untuk selisih kualitas kecil.

**Step 6, kalibrasi.** Kalau ada model D baru, D diuji pada probe set yang kunci jawabannya sudah ada. Hasilnya ditambahkan ke data acuan. Log produksi tidak dipakai sebagai label.

**RCI.** Dari 100 soal, router memilih C di 18 soal. Dari jumlah itu, 12 soal sebenarnya bisa dijawab B dengan kualitas sama dan biaya lebih murah. RCI dihitung dari skor per soal; kalau nilainya tinggi, 4b diuji. Kalau rendah, 4b tidak dipakai.

---

## 4. Rumus yang mungkin perlu ditunjukkan

```text
Tebakan kNN:
  p_knn(q, m) = Σ_i sim_i · y_i(m) / Σ_i sim_i

Massa bukti dan shrinkage:
  M = Σ_i sim_i
  w = M / (M + κ)
  p̂(q, m) = w · p_knn(q, m) + (1 − w) · μ(m, task_type)

Biaya API:
  ĉ = prompt_tokens/1e6 × harga_input
    + output_tokens/1e6 × harga_output
    + reasoning_tokens/1e6 × harga_reasoning   (jika ditagih terpisah)

Biaya self-host:
  waktu_request = TTFT + TPOT × output_tokens
  ĉ = waktu_request × harga_gpu_per_detik / utilisasi + cold_start_diamortisasi

Keputusan:
  pilih model termurah dengan p̂ ≥ τ
  dan biaya ≤ max_cost, latensi ≤ max_latency, model ∈ allowed_models
  kalau tidak ada yang mencapai τ, pilih p̂ tertinggi dengan tie-break biaya

RCI:
  a* = max_j a(n, j)
  S  = { j : c(n, j) < c(n, m_n) }
  K  = |{ j ∈ S : a(n, j) ≥ a(n, m_n) }|
  s_n = 1 jika a(n, m_n) < a*
  s_n = K / |S| jika a(n, m_n) = a* dan S tidak kosong
  s_n = 0 jika a(n, m_n) = a* dan S kosong
  RCI = mean(s_n)
```

---

## 5. Kemungkinan pertanyaan dan jawaban

**"Apa bedanya dengan Routesplain?"**
Routesplain membuat router software dengan konsep yang bisa dibaca manusia dan menguji 16 LLM di 8 tugas software. Penelitian ini tidak bersaing pada arsitektur; fokusnya pada label eksekusi berulang, biaya realistis, uji hipotesis Lee, dan RCI. Saya juga memakai router sederhana sebagai objek studi, bukan sebagai klaim metode baru.

**"Apa bedanya dengan CoDyn?"**
CoDyn melatih router classifier untuk 5 model Llama di 5 tugas coding. Penelitian ini tidak melakukan fine-tuning router; saya menguji kNN + ambang, dan menambahkan evaluasi pass rate berulang serta biaya self-host/reasoning.

**"Apa bedanya dengan SWE-Router?"**
SWE-Router adalah routing temporal untuk agent multi-turn. Penelitian ini single-turn. Saya menyebutnya sebagai batas cakupan, bukan pesaing langsung.

**"Apa bedanya dengan ACRouter/CodeRouterBench?"**
ACRouter adalah agent-as-router dengan loop feedback dan benchmark sendiri. Penelitian ini memakai task single-turn dan fokus pada protokol pengukuran. CodeRouterBench bisa menjadi inspirasi skema data, bukan baseline yang harus ditiru seluruhnya.

**"Kalau sudah ada, apa novelty-nya?"**
Novelty-nya bukan "router software pertama". Novelty-nya adalah bukti empiris dengan protokol yang lebih ketat: pass rate 3–5 run, biaya aktual termasuk reasoning dan self-host, uji Lee di software, RCI, 5-fold + LODO, dan baseline satu model per jenis tugas.

**"Kenapa tidak memakai LLM judge?"**
Karena dataset kode punya kunci jawaban dari eksekusi. LLM judge menambah bias, terutama bias panjang jawaban. Jawaban panjang juga lebih mahal, jadi bias itu bisa mendorong router ke model mahal. Judge hanya dipakai untuk kasus sekunder, dengan nama model disembunyikan, urutan diacak, dan kontrol panjang.

**"Kenapa 3–5 run?"**
Satu run itu bising. Pass rate memberi estimasi peluang keberhasilan. Ini juga membuat perbandingan dengan oracle lebih adil: oracle tidak lagi mendapat keuntungan hanya karena diberi banyak kesempatan.

**"Kenapa Step 1 tidak membuang model?"**
Kalau classifier salah, model yang sebenarnya cocok ikut terbuang. Jenis tugas lebih aman dipakai sebagai prior. Kalau tetangga sedikit, prior diperbesar; kalau tetangga banyak dan mirip, kNN yang dominan.

**"Kenapa 4b tidak langsung dipakai?"**
Karena kita belum tahu router benar-benar kolaps. RCI mengukur itu. Kalau RCI rendah, 4b hanya menambah kompleksitas dan melanggar klaim "tanpa latih ulang". Kalau RCI tinggi, 4b diuji sebagai ablation.

**"Kenapa Step 6 bukan self-training?"**
Karena di produksi kita tidak tahu jawaban yang benar, dan yang tercatat hanya model yang dipilih router. Data jadi berat sebelah. Kalibrasi model baru harus memakai gold-labeled probe set. Kalau mau belajar dari trafik, perlu eksplorasi acak atau shadow traffic.

**"Apa itu RCI?"**
Ukuran seberapa sering router membuat keputusan yang didominasi model lain: memilih model yang bukan terbaik, atau memilih model mahal padahal ada model lebih murah yang sama baik. RCI rendah berarti router tidak boros.

**"Bagaimana kalau router kalah dari satu model per jenis tugas?"**
Itu tetap temuan yang sah. Justru itu menjawab RQ3: kalau jenis tugas sudah menjelaskan sebagian besar keuntungan, lapisan router yang rumit tidak perlu. Kontribusinya adalah bukti itu, bukan kemenangan router.

**"Bagaimana mencegah kNN mengenali dataset?"**
Format prompt diseragamkan, nama dataset dibuang, dan evaluasi memakai leave-one-dataset-out. Kalau router tetap bagus di dataset yang tidak dilihat, berarti ia belajar kesulitan soal, bukan format.

**"Bagaimana biaya self-host dihitung?"**
Ukur TTFT dan TPOT di vLLM pada beberapa tingkat konkurensi, lalu konversi ke biaya GPU per detik. Tulis asumsi utilisasi dan cold start. Jangan memakai jumlah parameter sebagai proxy biaya.

**"Bagaimana kalau harga API berubah?"**
Uji sensitivitas 5×, 20×, dan 100×. Laporkan snapshot harga asli. Kesimpulan harus bertahan pada beberapa rasio harga.

**"Kalau waktu KP tidak cukup?"**
Prioritas: RQ1 dan RQ2 dulu. RQ3 dan RQ4 menyusul. Untuk eksperimen, pilot 300–500 soal dulu; full run setelah harness stabil.

**"Apakah ini bisa dipakai di domain lain?"**
Ya. Software adalah testbed pertama karena label eksekusinya kuat. Setelah pipeline stabil, domain riset dan business process bisa memakai kerangka yang sama, dengan penyesuaian label dan biaya.

---

## 6. Catatan deck

Struktur deck baru ada di `Naskah_Presentasi.md`. Jangan menambal PDF lama; beberapa slide berubah total, terutama slide tentang router software yang sudah ada, data/label, metode, dan desain eksperimen.

Perbaikan kecil yang tetap berlaku:

- Hapus duplikat "kNN ditambah perkiraan biaya realistis" di slide metodologi lama.
- Ganti baris 2b yang salah salin.
- Ganti judul slide "Biaya lebih realistis" yang isinya soal keandalan.
- Samakan istilah: "pass rate", "RCI", "soft prior", "verifier eksekusi".
