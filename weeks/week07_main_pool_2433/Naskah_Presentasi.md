# Naskah Presentasi: Routing LLM untuk Tugas Software

Naskah untuk deck baru (16 slide). Teks di dalam kotak kutipan adalah yang diucapkan. Catatan di luar kotak untuk kamu saja.

Perkiraan durasi 13–15 menit. Kalau hanya 8 menit: lewati slide 7, 11, dan 14; langsung dari slide 10 ke 13.

---

## Slide 1. Judul (±20 detik)

> Selamat pagi, Bapak dan Ibu. Saya Fazle Mawla Wahyuhanda, NRP 5054241020.
>
> Minggu ini saya memaparkan rancangan penelitian untuk topik KP saya: routing LLM untuk tugas software engineering. Pertanyaan intinya: untuk setiap soal, model mana yang paling murah tetapi jawabannya masih benar?

---

## Slide 2. Latar belakang (±1 menit)

Di layar: tiga angka penghematan dari literatur, plus ilustrasi model besar vs kecil.

> Pilihan model bahasa sekarang banyak. Model besar umumnya lebih pintar, tetapi biayanya per pertanyaan bisa jauh lebih tinggi. Kalau semua pertanyaan dikirim ke model terbesar, kita membayar mahal untuk pertanyaan yang bisa dijawab model kecil.
>
> Alasan kedua, tidak ada satu model yang selalu paling benar. Model kecil kadang benar di soal yang dijawab salah model besar. Jadi kalau kita bisa memilih model per pertanyaan, hasilnya bisa lebih murah sekaligus lebih baik.
>
> FrugalGPT, Hybrid LLM, dan RouteLLM melaporkan penghematan besar pada setting masing-masing. Angkanya tidak bisa diadu langsung karena data dan modelnya berbeda, tetapi arahnya jelas: routing berguna.

---

## Slide 3. Router software sudah ada (±1 menit)

Di layar: empat kartu — Routesplain, CoDyn, SWE-Router, ACRouter/CodeRouterBench.

> Saya perlu jujur di awal: router khusus software sudah ada.
>
> Routesplain menguji 16 LLM di 8 jenis tugas software dan memakai konsep yang bisa dibaca manusia. CoDyn menguji 5 model Llama di 5 tugas coding dan melaporkan sekitar 43% penghematan. SWE-Router menangani agent multi-turn di SWE-bench Verified. ACRouter punya CodeRouterBench dengan sekitar 10 ribu task dan 8 model frontier.
>
> Jadi saya tidak mengklaim menjadi yang pertama. Posisi saya adalah studi eksperimen: menguji apakah router sederhana cukup, dan apakah cara kita mengukur sudah cukup jujur.

---

## Slide 4. Celah yang masih terbuka (±1 menit)

Di layar: empat kotak — label eksekusi berulang, biaya realistis, uji Lee, generalisasi.

> Ada empat celah.
>
> Pertama, label kualitas jarang berasal dari eksekusi yang diulang. Untuk kode, satu kali jalan itu bising. Model yang peluang benarnya 40% bisa terlihat 0% atau 100% karena keberuntungan. Chen 2026 menunjukkan sebagian selisih router–oracle muncul karena oracle diberi banyak kesempatan, sedangkan router hanya commit sekali.
>
> Kedua, biaya sering dihitung terlalu kasar. Padahal panjang jawaban, token reasoning, dan cara model dijalankan sangat memengaruhi biaya.
>
> Ketiga, temuan Lee 2026 bahwa jenis tugas menjelaskan sebagian besar keuntungan routing belum diuji khusus di software.
>
> Keempat, generalisasi ke dataset baru jarang diuji. Router bisa saja hanya mengenali format dataset, bukan tingkat kesulitan soal.

---

## Slide 5. Pertanyaan penelitian dan kontribusi (±1 menit)

Di layar: RQ1–RQ4 dan empat kontribusi.

> Ada tiga pertanyaan utama, plus satu tambahan.
>
> RQ1: seberapa akurat router sederhana memprediksi pass rate model pada tugas software?
>
> RQ2: apakah biaya realistis mengubah keputusan dan penghematan?
>
> RQ3: apakah jenis tugas sudah menjelaskan sebagian besar keuntungan routing di software, dan apakah router masih berguna di atas baseline satu model per jenis tugas?
>
> RQ4: apakah router tetap bekerja pada dataset yang tidak dilihat saat training?
>
> Kontribusinya: matriks pengukuran, studi empiris, uji hipotesis Lee + RCI, dan artefak router service.

---

## Slide 6. Dasar teori (±1 menit)

Di layar: `p̂`, `ĉ`, dua aturan keputusan, PGR/APGR/CPT.

> Secara teknis, router hanya butuh dua tebakan untuk setiap pasangan soal dan model: seberapa bagus jawabannya, dan berapa biayanya.
>
> Keputusannya bisa dengan ambang: pilih model termurah yang tebakan kualitasnya minimal τ. Atau dengan tukar-tambah: pilih model dengan nilai kualitas dikurangi λ kali biaya yang paling besar.
>
> Untuk mengukur router, saya pakai PGR, APGR, dan CPT dari RouteLLM. PGR adalah proporsi selisih kualitas yang berhasil dikejar. APGR adalah rata-ratanya di sepanjang kurva. CPT menjawab sebaliknya: berapa persen pertanyaan yang harus dikirim ke model kuat untuk mencapai target tertentu.
>
> Karena kualitas di sini pass rate kontinu, metrik itu saya adaptasi; versi biner "semua run lolos" tetap dilaporkan sebagai pembanding.

---

## Slide 7. Pendekatan yang ada (±45 detik)

Di layar: tabel ringkas — cascade, dua model, prediksi kualitas banyak model, struktur khusus, kNN, sadar biaya, berbasis peringkat.

> Di literatur, ada beberapa keluarga pendekatan: cascade, dua model, prediksi kualitas banyak model, struktur khusus, kemiripan pertanyaan, sadar biaya, dan berbasis peringkat.
>
> Saya tidak memilih salah satu sebagai klaim baru. Saya memakai kNN dan ambang karena sederhana dan sudah terbukti kompetitif, lalu menambahkan biaya realistis dan verifier eksekusi. Yang saya uji adalah apakah tambahan itu benar-benar memberi nilai.

---

## Slide 8. Data dan label (±1,5 menit)

Di layar: diagram eksekusi — model → kode → test → pass rate; tabel 3–5 run.

> Ini bagian yang paling saya tekankan.
>
> Untuk tugas kode, kualitas tidak dinilai LLM judge, tetapi dari eksekusi. Kode harus compile, lolos sample tests, lalu lolos test suite penuh.
>
> Setiap pasangan soal–model dijalankan 3 sampai 5 kali. Nilainya pass rate, bukan benar atau salah sekali jalan. Saya juga mencatat compile rate dan sample-test pass rate secara terpisah.
>
> Dataset tetap memakai HumanEval+ dan MBPP+ dari EvalPlus karena test case-nya lebih ketat, tetapi hanya sebagai sanity check. Soal itu sudah terlalu mudah dan berisiko terkontaminasi. Bukti utama dari LiveCodeBench yang terbit setelah cutoff semua model, ditambah BigCodeBench, satu tugas repair, dan satu tugas code reasoning.
>
> Format prompt diseragamkan. Kalau tiap dataset punya gaya sendiri, kNN bisa mengenali dataset dari formatnya, bukan dari kesulitan soalnya.

---

## Slide 9. Taksonomi dan dataset (±1 menit)

Di layar: lima jenis tugas dan dataset pasangannya.

> Ada lima jenis tugas software: menulis fungsi, soal algoritma, menalar kode, data science, dan memperbaiki kode.
>
> Masing-masing punya kandidat dataset. HumanEval+ dan MBPP+ untuk menulis fungsi. LiveCodeBench untuk soal algoritma. CRUXEval untuk menalar kode. DS-1000 atau subset BigCodeBench untuk data science. DebugBench atau QuixBugs untuk repair.
>
> Saya juga mencatat lisensi, versi, jumlah soal, dan risiko kontaminasi tiap dataset. Fokus awal bahasa Inggris dan Python, karena eksekusi test-nya paling matang.

---

## Slide 10. Metode (±2 menit)

Di layar: alur lima langkah — prior jenis tugas, kNN + shrinkage, biaya, keputusan, verifier eksekusi.

> Metodenya lima langkah.
>
> Pertama, router menebak jenis tugas, tetapi **tidak membuang model**. Jenis tugas hanya menjadi prior. Kalau classifier salah, model yang benar masih punya kesempatan.
>
> Kedua, router mencari pertanyaan lama yang paling mirip dan melihat pass rate tiap model. Kalau tetangganya sedikit atau tidak mirip, tebakan kNN dicampur dengan rata-rata pass rate model di jenis tugas itu. Jadi tebakannya tidak ngawur.
>
> Ketiga, router menebak panjang output dan token reasoning, lalu menghitung biaya sesuai hosting.
>
> Keempat, router memilih model termurah yang tebakan kualitasnya di atas τ, sambil mematuhi batas biaya, latensi, dan daftar model yang boleh dipakai.
>
> Kelima, kalau ragu, untuk kode saya jalankan kodenya: cek compile dan sample tests. Kalau gagal, baru naik ke model berikutnya.

Contoh singkat (boleh dilewati kalau waktu sempit):

> Misalnya ada soal menulis fungsi `merge_intervals`. Lima soal mirip ditemukan. Model menengah punya pass rate 0,85, model besar 0,95. Tapi model besar sekitar 15 kali lebih mahal. Kalau ambangnya 0,75, model menengah sudah lolos, jadi model menengah yang dipilih.

---

## Slide 11. Yang tidak dipakai dan yang kondisional (±1 menit)

Di layar: tiga kotak — 4b hanya jika RCI tinggi; Step 6 hanya kalibrasi model baru; judge hanya sekunder.

> Ada tiga hal yang saya sengaja tidak jadikan lapis tetap.
>
> Pertama, anti-kolaps. Saya ukur dulu RCI: seberapa sering router memilih model mahal padahal ada model lebih murah yang sama baik. Kalau RCI rendah, anti-kolaps tidak perlu. Kalau tinggi, baru diuji sebagai ablation.
>
> Kedua, Step 6. Saya tidak melakukan self-training dari trafik. Di produksi kita tidak tahu jawaban yang benar, dan yang tercatat hanya model yang dipilih router, jadi datanya berat sebelah. Model baru cukup diuji pada probe set yang kunci jawabannya sudah ada.
>
> Ketiga, LLM judge. Untuk kode, labelnya dari eksekusi. Judge hanya dipakai untuk kasus sekunder, dengan kontrol bias panjang jawaban.

---

## Slide 12. Biaya (±1,5 menit)

Di layar: tiga kotak — API, self-host, reasoning; rumus singkat.

> Biaya dihitung dari dua sisi.
>
> Untuk model API: token input dikali harga input, ditambah token output dikali harga output. Untuk model reasoning, token reasoning dihitung sebagai output. Kalau API melaporkan token reasoning di dalam token output, jangan dihitung dua kali.
>
> Untuk model self-host: saya ukur TTFT dan TPOT di vLLM pada beberapa tingkat konkurensi, lalu konversi ke biaya GPU per detik. Saya tulis asumsinya, misalnya utilisasi GPU.
>
> Panjang output ditebak dari soal mirip. Saya bandingkan dengan FLARE yang memakai BERT kecil. Nilainya dilihat dari dua sisi: akurasi tebakan panjang, dan apakah keputusan router berubah dibanding kalau biaya dianggap tetap.
>
> Saya juga menguji rasio harga 5×, 20×, dan 100×, karena harga API sering berubah.

---

## Slide 13. Desain eksperimen (±1,5 menit)

Di layar: 5-fold + LODO, daftar baseline, metrik, CI, anggaran komputasi.

> Pembagian data memakai 5-fold yang proporsional per jenis tugas, ditambah leave-one-dataset-out. Tujuannya melihat apakah router masih bagus saat bertemu dataset yang benar-benar baru.
>
> Baseline wajib: selalu model termurah, selalu model terkuat, best single, acak dengan biaya disamakan, dan satu model per jenis tugas. Yang terakhir itu pembanding terkuat menurut Lee 2026.
>
> Hasilnya dilaporkan dengan 95% bootstrap CI, perbandingan berpasangan, dan minimal 3 kali ulang.
>
> Saya juga menulis perkiraan beban komputasi. Contoh: 5 model × 3.000 soal × 5 run = 75.000 generate, belum termasuk eksekusi test. Karena itu saya mulai dari pilot 300–500 soal.

---

## Slide 14. Deployment (±1 menit)

Di layar: diagram API — request, constraints, router, response.

> Supaya bisa dipakai di sistem lain, router dibuat sebagai service dengan API kompatibel OpenAI.
>
> Inputnya prompt, jenis tugas yang boleh kosong, batas biaya, batas latensi, dan daftar model yang boleh dipakai. Outputnya model terpilih dan alasannya.
>
> Jenis tugas opsional karena di alur kerja multi-langkah biasanya sudah jelas dari langkahnya. Daftar model yang boleh dipakai berguna untuk perusahaan, misalnya data sensitif hanya boleh diproses model lokal.
>
> Modul biaya dipisah, dan log mengikuti OpenTelemetry GenAI semantic conventions.

---

## Slide 15. Kontribusi dan batasan (±45 detik)

Di layar: empat kontribusi dan batasan singkat.

> Kontribusinya: matriks pengukuran, studi empiris yang jujur, uji hipotesis Lee di software, dan artefak router service.
>
> Batasannya: single-turn, bahasa Inggris dulu, Python dulu, lima jenis tugas, dan 4–6 model. Agentic multi-turn seperti SWE-Router di luar cakupan.
>
> Saya juga tidak mengklaim mengalahkan semua router. Kalau ternyata baseline satu model per jenis tugas sudah cukup, itu tetap temuan yang sah.

---

## Slide 16. Penutup (±15 detik)

> Itu rancangan penelitian saya. Terima kasih, Bapak dan Ibu. Saya siap menerima masukan dan pertanyaan.

---

## Catatan persiapan

1. Jangan menyebut "router baru untuk software engineering". Ganti dengan "studi eksperimen".
2. Jangan menyebut LLM judge sebagai sumber label utama.
3. Jangan mengklaim "tanpa latih ulang" kalau 4b dipakai. 4b hanya kondisional.
4. Jangan memakai angka demo RouteLLM/Qwen sebagai hasil eksperimen.
5. Siapkan jawaban untuk: "Apa bedanya dengan Routesplain/CoDyn/SWE-Router/ACRouter?", "Kenapa 3–5 run?", "Apa itu RCI?", "Kenapa tidak self-training?", "Bagaimana kalau kalah dari baseline sederhana?"
6. Kalau ditanya "mana hasilnya?", jawab: ini rancangan; pilot dan full run belum dilakukan. Jangan menampilkan angka ilustrasi sebagai hasil.
