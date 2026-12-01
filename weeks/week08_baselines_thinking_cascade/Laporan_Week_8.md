# Progres Penelitian Week 8: Evaluasi Baseline, Ekspansi Mode Berpikir 7 Opsi, Router Fitur Pemrograman, dan Cascade

**Pembaruan:** 24 November 2026  
**Tujuan:** laporan perkembangan penelitian routing model bahasa untuk tugas pemrograman beserta ringkasan bahan presentasi.

> **Ringkasan status:** seluruh empat tahap rencana Week 8 selesai dijalankan menggunakan eksekusi terisolasi di Modal dan skenario dua harga biaya (GPU sewa mandiri serta harga API publik Featherless bertanggal 11 November 2026). Seluruh angka pada laporan ini telah diverifikasi ulang dan dilengkapi bukti uji unit yang lolos seluruhnya (33 dari 33 uji pada modul router, evaluasi, dan biaya).

---

## 1. Ringkasan Singkat

Penelitian ini mencari cara memilih model bahasa yang paling efisien untuk menjawab setiap soal pemrograman tanpa menurunkan tingkat kelulusan tes. Pada Week 7, evaluasi menunjukkan bahwa sistem masih menyisakan ruang perbaikan besar hingga batas atas teoritisnya, sementara variasi mode berpikir (*thinking*) dan kontrol versi Qwen3-4B belum diuji dalam satu papan perbandingan yang seragam.

Pada Week 8, pekerjaan dilakukan melalui empat tahap berurutan:

1. **Evaluasi ulang dan pembanding router pada data utama (2.433 soal, 3 model non-berpikir):**
   - Memilih model terbaik sesuai **prediksi jenis tugas dari isi soal** mencapai **50,67% tingkat kelulusan**, unggul tipis +0,62 poin persentase (selang kepercayaan 95%: −0,23 hingga +1,43 poin persentase) di atas selalu memakai Qwen3-8B (50,05%), sambil menghemat **18,9% biaya GPU** ($0,1593 dibanding $0,1964 per 1.000 soal).
   - Pada skenario **API Featherless 11 November 2026**, selalu memakai **Qwen3-8B** tetap menjadi pilihan termurah sekaligus sama kuatnya (**$0,0780 per 1.000 soal**), karena harga per token Qwen3-8B jauh lebih rendah dibanding Qwen3-4B maupun Qwen3-1.7B serta keluarannya paling singkat.
   - Seluruh router yang hanya membaca prompt sebelum model menjawab masih kesulitan mengalahkan batas bawah kesenjangan kualitas sebesar **10,18 poin persentase di dalam jenis tugas yang sama**, terutama pada soal perbaikan bug (kesenjangan 17,50 poin persentase) dan penalaran kode (11,45 poin persentase).
   - Dari tiga router pembanding luar yang diuji pada data dan pembagian lipatan yang persis sama, **AvengersPro versi resmi berbasis pengklasteran embedding kalimat** mencatat 50,47% di GPU (sedikit di atas implementasi tiruan lokal berbasis TF-IDF sebesar 50,13%), mengalahkan **RouterDC berbasis pencocokan prompt ke model** (47,21%), sedangkan **RouteLLM berbasis pemfaktoran matriks** tertinggal dari router berpenalti biaya lambda pada jalur dua model Qwen3-1.7B melawan Qwen3-8B.

2. **Eksperimen grid 7 opsi dengan mode berpikir (pilot 50 soal × 3 pengulangan × 7 opsi = 1.050 keluaran):**
   - Menambahkan mode berpikir pada batas 16.384 token menghasilkan lompatan kualitas besar: **Qwen3-8B dengan mode berpikir** mencapai **80,00%** kelulusan (naik dari 62,67% tanpa mode berpikir), diikuti **Qwen3-4B versi asli dengan mode berpikir** (**71,33%**), melampaui seluruh opsi non-berpikir.
   - Setiap model menunjukkan spesialisasi tugas yang sangat kontras. Pada **penalaran kode**, **Qwen3-1.7B dengan mode berpikir** menyamai **Qwen3-8B dengan mode berpikir** di angka **90,00%**, namun biaya GPU-nya tiga kali lebih hemat ($1,73 dibanding $5,32 per 1.000 soal). Sebaliknya pada **sains data**, **Qwen3-8B tanpa mode berpikir** justru lebih akurat (**80,00%** di biaya GPU $0,11 per 1.000 soal) daripada Qwen3-8B dengan mode berpikir (73,33% di biaya $4,39 per 1.000 soal, atau empat puluh kali lipat lebih mahal).
   - Router bawaan berbasis tetangga terdekat belum lolos syarat kelayakan awal di sampel pilot 50 soal ini. Sebagai gantinya, **router gabungan fitur pemrograman menggunakan regresi linear terregularisasi Ridge** pada tahap ketiga mampu mempertahankan kelulusan **80,00%** sambil memangkas biaya GPU sebesar **25,1%** ($6,08 dibanding $8,12 per 1.000 soal).

3. **Router khusus pemrograman berbasis fitur sebelum inferensi:**
   - Penambahan fitur khusus kode (panjang deskripsi, jumlah contoh masukan/keluaran, penanda kompleksitas seperti batas angka `10^5` atau modulo, daftar pustaka seperti `numpy` atau `pandas`, dan penanda galat kode) pada **model pohon keputusan gradien LightGBM** mengangkat akurasi validasi silang pada pool 2.433 soal ke **50,65%** (tertinggi di antara model router langsung) dan menaikkan generalisasi pada soal HumanEval+ yang disembunyikan sebesar +4,30 poin persentase.
   - Pada grid 7 opsi, **regresi linear terregularisasi Ridge** menghemat biaya GPU antara **25,1%** (kelulusan 80,00%) hingga **56,5%** (kelulusan 79,33%, $3,53 per 1.000 soal), serta menghemat biaya API hingga **30,8%**.

4. **Strategi eskalasi bertahap (Cascade) beserta biaya dan latensi sample test:**
   - Menggabungkan pemilihan model langsung dan **rantai eskalasi bertahap berbasis sample test** memperbaiki kurva kualitas terhadap biaya pada **skenario GPU 2.433 soal**: kelulusan naik ke **50,80%** (+0,75 poin persentase) dengan biaya **$0,1297 per 1.000 soal** (hemat **34,0%** dibanding selalu Qwen3-8B).
   - Pengujian 300 jawaban secara terisolasi di Modal CPU membuktikan bahwa tambahan biaya menjalankan sample test pada soal yang memenuhi syarat hanya **$0,0010 per 1.000 permintaan** setelah dirata-ratakan ke seluruh trafik kebijakan akhir, dengan waktu tunggu tengah **32,6 milidetik**. Pada skenario API dan pada grid 7 opsi berukuran 50 soal, rantai eskalasi belum mengalahkan pemilihan langsung.

---

## 2. Penjelasan Metode dan Istilah yang Dipakai

Agar mudah diikuti tanpa harus membuka kode program, berikut arti setiap metode kebijakan dan ukuran yang muncul di dalam tabel:

| Nama dalam laporan | Cara kerjanya |
|---|---|
| **Selalu Qwen3-1.7B / Qwen3-4B / Qwen3-8B** | Kebijakan statis yang selalu mengirim seluruh soal ke satu model saja tanpa router. |
| **Pemilihan acak (Random)** | Memilih model secara acak dengan peluang seragam untuk setiap soal. |
| **Pemilihan acak dengan biaya disamakan** | Pemilihan model acak yang bobotnya diatur agar total biayanya menyamai biaya router. Tujuannya memisahkan apakah keberhasilan router berasal dari kecerdasan memilih soal atau sekadar karena mengeluarkan uang lebih banyak. |
| **Model terbaik per jenis tugas asli** | Memakai label benchmark asli soal (penulisan fungsi, perbaikan bug, sains data, penalaran kode, atau algoritma), lalu memilih satu model yang rata-ratanya terbaik di kelompok tersebut pada data latih. |
| **Model terbaik per prediksi jenis tugas** | Pengklasifikasi teks menebak jenis tugas soal dari isi prompt lebih dulu, lalu memakai model terbaik untuk kelompok tersebut. Tidak memakai label tersembunyi. |
| **Router berbasis tetangga terdekat (nilai k dan kappa hasil validasi bersarang)** | Mencari soal serupa di data latih dengan bobot TF-IDF lalu memilih model yang keseimbangan kualitas dan biayanya paling baik, dengan parameter disetel lewat lipatan validasi dalam agar adil. |
| **Router berbasis tetangga terdekat dengan penalti biaya lambda** | Sama seperti router tetangga terdekat, tetapi keputusan memilih model berdasarkan skor **kualitas dikurangi pengali lambda kali biaya**. Nilai pengali lambda juga disetel lewat validasi dalam. |
| **Oracle (batas atas teoritis)** | Memilih model dengan kelulusan tertinggi dan biaya terendah setelah seluruh hasil tes penuh diketahui. Ini batas teoritis, bukan kebijakan yang dapat dijalankan di dunia nyata. |
| **Validasi silang lima lipatan berkelompok** | Data dibagi lima bagian untuk menguji generalisasi. Soal yang berasal dari induk masalah yang sama dipastikan tidak terpisah antara data latih dan data uji. |
| **Uji lintas dataset tersembunyi (Leave-One-Dataset-Out)** | Router dilatih pada enam dataset dan diuji pada satu dataset benchmark yang sama sekali belum pernah dilihat selama pelatihan. |
| **Selang kepercayaan 95% (Paired Bootstrap)** | Rentang ketidakpastian selisih kualitas antara dua kebijakan dengan membandingkan kedua kebijakan secara berpasangan di soal yang sama sebanyak 1.000 pengulangan acak. |
| **AvengersPro versi resmi vs tiruan lokal** | Router pembanding dari penelitian luar yang mengelompokkan embedding kalimat prompt memakai algoritma K-Means, lalu memilih model di klaster tersebut. Versi resmi memakai embedding saraf (*all-MiniLM-L6-v2*), sedangkan versi lokal sebelumnya memakai TF-IDF. |
| **RouterDC** | Router pembanding berbasis jaringan saraf tiruan yang memetakan vektor prompt dan vektor identitas model ke dalam ruang kesamaan yang sama memakai kerugian kontrastif. |
| **RouteLLM pemfaktoran matriks (Matrix Factorization)** | Router pembanding dua model (satu model lemah, satu model kuat) yang mempelajari faktor laten prompt dan model, lalu merutekan soal ke model kuat jika probabilitas menang melewati ambang tertentu. |
| **Router fitur pemrograman LightGBM / Regresi Ridge** | Router baru Week 8 yang mengekstrak ciri teknis kode dari prompt sebelum inferensi untuk memprediksi selisih utilitas antar model memakai pohon keputusan gradien LightGBM atau regresi linear terregularisasi Ridge. |
| **Kebijakan gabungan langsung atau eskalasi bertahap (Cascade)** | Router memutuskan apakah soal cukup langsung dikirim ke satu model atau dijalankan lewat rantai model kecil terlebih dulu baru dieskalasikan jika tes contoh gagal. Tes contoh dibatasi khusus pada penulisan fungsi, perbaikan bug, dan algoritma. |

---

## 3. Tahap 1: Evaluasi Mendalam pada Data Utama (2.433 Soal)

Semua perhitungan di tahap ini menggunakan keluaran yang sudah tersimpan pada direktori eksperimen utama Week 7 (lima percobaan per pasang soal dan model, total 12.165 sampel per model) tanpa membangkitkan jawaban ulang.

### 3.1 Rincian Kinerja Model per Jenis Tugas

| Model | Jenis Tugas | Jumlah Soal | Kelulusan Tes Penuh | Biaya GPU / 1.000 Soal | Biaya API / 1.000 Soal | Rata-rata Token Prompt | Rata-rata Token Keluaran | Persentase Terpotong Batas Token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | **Semua jenis tugas** | 2.433 | 30,10% | **$0,0383** | $0,2952 | 252,0 | 134,1 | 0,81% |
| Qwen3-1.7B | Algoritma | 133 | 21,65% | $0,2554 | $1,6022 | 535,6 | 894,2 | 7,22% |
| Qwen3-1.7B | Perbaikan bug | 160 | 30,63% | $0,1042 | $0,6557 | 225,4 | 364,8 | 2,38% |
| Qwen3-1.7B | Penalaran kode | 800 | 25,60% | $0,0095 | $0,1033 | 155,7 | 33,4 | 0,23% |
| Qwen3-1.7B | Sains data | 800 | 17,73% | $0,0286 | $0,2850 | 389,9 | 100,2 | 0,53% |
| Qwen3-1.7B | Penulisan fungsi | 540 | 57,04% | $0,0223 | $0,1661 | 128,5 | 78,1 | 0,07% |
| Qwen3-4B-Instruct-2507 | **Semua jenis tugas** | 2.433 | 43,45% | $0,1959 | $0,3905 | 248,0 | 364,1 | 1,31% |
| Qwen3-4B-Instruct-2507 | Algoritma | 133 | **35,34%** | $1,4051 | $2,3021 | 531,6 | 2.611,8 | 15,34% |
| Qwen3-4B-Instruct-2507 | Perbaikan bug | 160 | 61,25% | $0,0435 | $0,1533 | 221,4 | 80,9 | 0,00% |
| Qwen3-4B-Instruct-2507 | Penalaran kode | 800 | 25,48% | $0,2476 | $0,4289 | 151,7 | 460,3 | 1,25% |
| Qwen3-4B-Instruct-2507 | Sains data | 800 | 36,55% | $0,0498 | $0,2284 | 385,9 | 92,6 | 0,18% |
| Qwen3-4B-Instruct-2507 | Penulisan fungsi | 540 | **77,04%** | $0,0829 | $0,1731 | 124,5 | 154,2 | 0,00% |
| Qwen3-8B | **Semua jenis tugas** | 2.433 | **50,05%** | $0,1964 | **$0,0780** | 252,0 | 106,7 | 0,62% |
| Qwen3-8B | Algoritma | 133 | 31,43% | $1,7858 | $0,5042 | 535,6 | 970,4 | 7,82% |
| Qwen3-8B | Perbaikan bug | 160 | **61,50%** | $0,1342 | $0,0595 | 225,4 | 72,9 | 0,00% |
| Qwen3-8B | Penalaran kode | 800 | **42,30%** | $0,1003 | $0,0430 | 155,7 | 54,5 | 0,45% |
| Qwen3-8B | Sains data | 800 | **42,55%** | $0,0790 | $0,0651 | 389,9 | 42,9 | 0,08% |
| Qwen3-8B | Penulisan fungsi | 540 | 73,85% | $0,1398 | $0,0496 | 128,5 | 76,0 | 0,07% |

**Cara membaca tabel ini:**
- **Qwen3-4B-Instruct-2507 melampaui Qwen3-8B** pada soal penulisan fungsi (77,04% vs 73,85%) dan soal algoritma (35,34% vs 31,43%), tetapi menuliskan jawaban rata-rata 3,4 kali lebih panjang (364,1 vs 106,7 token) sehingga batas 8.192 token pada algoritma sering tercapai (15,34%).
- Pada **harga API Featherless**, Qwen3-8B justru tiga sampai lima kali lebih murah daripada Qwen3-1.7B dan Qwen3-4B karena tarif per tokennya paling rendah serta jawabannya paling ringkas.

### 3.2 Perbandingan Kebijakan Routing, Validasi Lintas Dataset, dan Ablation

**Skenario Biaya GPU Sewa Mandiri (A10G)**

| Kebijakan | Kelulusan Keseluruhan | Rata-rata Makro per Jenis Tugas | Biaya GPU / 1.000 Soal | Selisih vs Qwen3-8B [Selang Kepercayaan 95%] | Rata-rata Uji Lintas 7 Dataset Tersembunyi | Biaya GPU Lintas Dataset |
|---|---:|---:|---:|---|---:|---:|
| Selalu Qwen3-1.7B | 30,10% | 30,53% | $0,0383 | −19,95 poin persentase [−21,85; −17,96] | 33,35% | $0,0650 |
| Selalu Qwen3-4B-Instruct-2507 | 43,45% | 47,13% | $0,1959 | −6,60 poin persentase [−8,48; −4,78] | 48,87% | $0,3088 |
| Selalu Qwen3-8B | 50,05% | 50,33% | $0,1964 | Acuan (0,00) | 52,75% | $0,3576 |
| Pemilihan acak seragam | 40,72% | 42,83% | $0,1609 | −9,33 poin persentase [−10,82; −7,93] | 45,53% | $0,2283 |
| Pemilihan acak biaya disamakan | 47,75% | 49,46% | $0,1923 | −2,30 poin persentase [−3,35; −1,38] | 52,00% | $0,3289 |
| Model terbaik per jenis tugas asli | **50,67%** | **50,82%** | **$0,1593** | **+0,62 poin persentase [−0,23; +1,43]** | **54,06%** | $0,3383 |
| Model terbaik per prediksi jenis tugas | **50,67%** | **50,82%** | **$0,1593** | **+0,62 poin persentase [−0,23; +1,43]** | 53,28% | $0,2713 |
| Prediksi jenis tugas + tetangga terdekat | 50,14% | 50,68% | $0,1625 | +0,09 poin persentase [−0,79; +1,00] | 51,93% | $0,3038 |
| Router tetangga terdekat (parameter tuned) | 49,93% | 50,50% | $0,1612 | −0,12 poin persentase [−1,12; +0,89] | 51,03% | $0,2841 |
| Router tetangga terdekat (penalti lambda) | 48,67% | 48,36% | $0,1119 | −1,38 poin persentase [−2,43; −0,31] | 51,47% | $0,2723 |
| Oracle (batas atas teoritis) | 60,85% | 61,18% | $0,0498 | +10,80 poin persentase [+9,61; +11,90] | 64,00% | $0,0829 |

**Skenario Biaya API Featherless (Snapshot 11 November 2026)**

| Kebijakan | Kelulusan Keseluruhan | Rata-rata Makro per Jenis Tugas | Biaya API / 1.000 Soal | Selisih vs Qwen3-8B [Selang Kepercayaan 95%] | Rata-rata Uji Lintas 7 Dataset Tersembunyi | Biaya API Lintas Dataset |
|---|---:|---:|---:|---|---:|---:|
| Selalu Qwen3-1.7B | 30,10% | 30,53% | $0,2952 | −19,95 poin persentase [−21,85; −17,96] | 33,35% | $0,4439 |
| Selalu Qwen3-4B-Instruct-2507 | 43,45% | 47,13% | $0,3905 | −6,60 poin persentase [−8,48; −4,78] | 48,87% | $0,5573 |
| Selalu Qwen3-8B | 50,05% | 50,33% | **$0,0780** | Acuan (0,00) | 52,75% | **$0,1176** |
| Pemilihan acak seragam | 40,72% | 42,83% | $0,2580 | −9,33 poin persentase [−10,82; −7,93] | 45,53% | $0,3493 |
| Pemilihan acak biaya disamakan | 48,38% | 49,95% | $0,1513 | −1,67 poin persentase [−2,65; −0,78] | 51,95% | $0,3452 |
| Model terbaik per jenis tugas asli | **50,67%** | **50,82%** | $0,2075 | +0,62 poin persentase [−0,23; +1,43] | **54,06%** | $0,1530 |
| Model terbaik per prediksi jenis tugas | **50,67%** | **50,82%** | $0,2075 | +0,62 poin persentase [−0,23; +1,43] | 53,28% | $0,4447 |
| Prediksi jenis tugas + tetangga terdekat | 50,14% | 50,68% | $0,2006 | +0,09 poin persentase [−0,79; +1,00] | 51,93% | $0,3408 |
| Router tetangga terdekat (jumlah k dan bobot lambda hasil validasi bersarang) | 49,99% | 50,29% | $0,0793 | −0,07 poin persentase [−0,22; +0,08] | 53,19% | $0,1273 |
| Router tetangga terdekat (parameter validasi bersarang standar) | 49,97% | 50,15% | $0,0816 | −0,08 poin persentase [−0,21; +0,02] | 53,04% | $0,1268 |
| Router tetangga terdekat (penalti lambda) | 49,90% | 50,10% | $0,0822 | −0,16 poin persentase [−0,32; −0,02] | 52,57% | $0,1181 |
| Oracle (batas atas teoritis) | 60,85% | 61,18% | $0,1000 | +10,80 poin persentase [+9,61; +11,90] | 64,00% | $0,1510 |

**Cara membaca tabel ablation:**
- Menebak jenis tugas langsung dari teks soal bekerja sangat tepat, sehingga **model terbaik per prediksi jenis tugas** mencatat akurasi identik dengan pemakaian label asli (**50,67%**) pada validasi silang lima lipatan.
- Menambahkan sinyal tetangga terdekat di atas prior jenis tugas ternyata justru sedikit menurunkan kelulusan menjadi **50,14%**, dan router bertetangga terdekat yang dioptimalkan turun ke **49,93%** di GPU. Artinya, kemiripan kosakata permukaan dari TF-IDF belum mampu membedakan soal sulit dan soal mudah di dalam satu jenis tugas yang sama.

### 3.3 Pemecahan Kesenjangan Menuju Oracle (Antar-Jenis vs Dalam-Jenis)

| Jenis Tugas | Jumlah Soal | Selalu Qwen3-8B | Terbaik per Jenis Tugas | Oracle | Kesenjangan Antar-Jenis | Kesenjangan Dalam-Jenis | Total Kesenjangan |
|---|---:|---:|---:|---:|---:|---:|---:|
| Algoritma | 133 | 31,43% | 35,34% | 40,15% | +3,91 poin | **+4,81 poin** | +8,72 poin |
| Perbaikan bug | 160 | 61,50% | 56,88% | 74,38% | −4,63 poin | **+17,50 poin** | +12,88 poin |
| Penalaran kode | 800 | 42,30% | 42,30% | 53,75% | +0,00 poin | **+11,45 poin** | +11,45 poin |
| Sains data | 800 | 42,55% | 42,55% | 51,98% | +0,00 poin | **+9,43 poin** | +9,43 poin |
| Penulisan fungsi | 540 | 73,85% | 77,04% | 85,63% | +3,19 poin | **+8,59 poin** | +11,78 poin |
| **Keseluruhan (Mikro)** | **2.433** | **50,05%** | **50,67%** | **60,85%** | **+0,62 poin** | **+10,18 poin** | **+10,80 poin** |
| **Keseluruhan (Makro)** | **2.433** | **50,33%** | **50,82%** | **61,18%** | **+0,49 poin** | **+10,36 poin** | **+10,85 poin** |

Temuan paling penting dari tabel ini terlihat pada kolom kanan: **lebih dari 94% ruang peningkatan menuju oracle berasal dari kesenjangan di dalam satu jenis tugas (+10,18 dari +10,80 poin persentase)**. Kesenjangan terbesar ada pada **perbaikan bug (+17,50 poin)** dan **penalaran kode (+11,45 poin)**, tempat model kecil kadang bisa memecahkan soal yang gagal dijawab model besar atau sebaliknya secara individual per soal.

### 3.4 Benchmark Router Pembanding pada Pool yang Sama

| Skenario | Router Pembanding | Kelulusan Keseluruhan | Biaya / 1.000 Soal | Selisih vs Qwen3-8B [Selang Kepercayaan 95%] |
|---|---|---:|---:|---|
| GPU | AvengersPro resmi (fokus kualitas, MiniLM + K-Means 64) | **50,47%** | $0,1609 | +0,42 poin [−0,44; +1,28] |
| GPU | AvengersPro resmi (bobot seimbang 0,9, top-4 klaster) | 50,42% | $0,1691 | +0,37 poin [−0,34; +1,09] |
| GPU | AvengersPro resmi (bobot seimbang 0,7, 1 klaster terdekat) | 49,89% | $0,1552 | −0,16 poin [−1,34; +1,03] |
| GPU | Tiruan lokal AvengersPro (fokus kualitas, TF-IDF) | 50,13% | $0,1594 | +0,07 poin [−0,77; +0,87] |
| GPU | Tiruan lokal AvengersPro (seimbang, TF-IDF) | 49,58% | $0,1780 | −0,47 poin [−0,99; +0,04] |
| GPU | RouterDC (fokus kualitas) | 47,21% | $0,1363 | −2,84 poin [−4,27; −1,48] |
| GPU | RouterDC (penalti biaya 0,2) | 46,72% | $0,1261 | −3,34 poin [−4,75; −1,90] |
| API | AvengersPro resmi (fokus kualitas) | 50,51% | $0,1823 | +0,46 poin [−0,37; +1,31] |
| API | AvengersPro resmi (seimbang 0,5, top-4 klaster) | 50,05% | **$0,0782** | 0,00 poin [0,00; 0,00] |
| API | RouterDC (penalti biaya 0,5) | 48,00% | $0,1728 | −2,06 poin [−3,26; −0,85] |

Pada pembanding dua model menggunakan **RouteLLM pemfaktoran matriks**:
- Jalur **Qwen3-1.7B melawan Qwen3-8B** (GPU): RouteLLM pemfaktoran matriks mendapat rata-rata area kurva kualitas-biaya (*Average Performance Gain Rate*) **0,553** (saat memanggil Qwen3-8B sebanyak 75% permintaan, kelulusannya **46,34%** dengan biaya $0,1544 per 1.000 soal). Router kita berpenalti biaya lambda=0,1 mendominasi di pasangan yang persis sama dengan kelulusan **48,57%** pada biaya lebih murah (**$0,1104 per 1.000 soal**).
- Jalur **Qwen3-4B melawan Qwen3-8B** (GPU): RouteLLM pemfaktoran matriks meraih nilai area **0,790** (kelulusan **50,46%** pada $0,1689 per 1.000 soal di panggilan 8B 75%), setara dengan router kita dengan ambang kepercayaan 0,75 (**50,48%** pada biaya **$0,1626 per 1.000 soal**).

![Kurva Trade-off Kualitas vs Biaya Stage 1](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage4/stage1_tradeoff.png)

---

## 4. Tahap 2: Grid Mode Berpikir 7 Opsi (Pilot Ringan)

### 4.1 Spesifikasi Model Terkunci dan Konfigurasi Serving

Seluruh tujuh opsi dijalankan menggunakan bobot `bfloat16`, *seed* 42, dan batas keluaran **16.384 token** (dengan GPU A10 24 GB untuk enam opsi serta **L40S 48 GB** khusus untuk Qwen3-8B dengan mode berpikir karena kapasitas 24 GB mengalami *out-of-memory* pada panjang konteks 20.480 token):

- **Tanpa mode berpikir** (`temperature = 0,7`, `top_p = 0,8`, `top_k = 20`): Qwen3-1.7B (`Qwen/Qwen3-1.7B`, revisi `70d244c`), Qwen3-4B versi asli (`Qwen/Qwen3-4B`, revisi `1cfa9a7`), Qwen3-4B-Instruct-2507 (`Qwen/Qwen3-4B-Instruct-2507`, revisi `cdbee75`), dan Qwen3-8B (`Qwen/Qwen3-8B`, revisi `b968826`).
- **Dengan mode berpikir** (`temperature = 0,6`, `top_p = 0,95`, `top_k = 20`): Qwen3-1.7B mode berpikir, Qwen3-4B versi asli mode berpikir, dan Qwen3-8B mode berpikir.

Setiap catatan hasil menyimpan alasan berhenti generasi (*finish reason*), token prompt, token keluaran total, serta token penalaran (*reasoning tokens*), dengan biaya API menghitung token keluaran total satu kali agar tidak terjadi penghitungan ganda.

### 4.2 Hasil Uji Pendahuluan 25 Soal dan Pilot 50 Soal × 3 Pengulangan (1.050 Run)

Pada uji pendahuluan 25 soal seimbang (memasukkan tiga prompt terpanjang LiveCodeBench di kelompok algoritma), **seluruh empat jenis tugas non-algoritma mencatat 0,0% keluaran terpotong di ketujuh model**.

Tabel lengkap hasil pilot seimbang **50 soal × 3 pengulangan × 7 opsi** (150 sampel per model, dibagi paralel ke 12 pecahan kerja di delapan profil Modal gratis):

| Opsi Model | Kelulusan Keseluruhan | Algoritma | Perbaikan Bug | Penalaran Kode | Sains Data | Penulisan Fungsi | Terpotong Batas 16k | Rata-rata Token Keluaran (Token Penalaran) | Biaya GPU / 1.000 Soal | Biaya API / 1.000 Soal | Latensi Batch (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 35,33% | 23,3% | 26,7% | 30,0% | 36,7% | 60,0% | 3,33% | 391 (0) | **$0,3024** | $0,7219 | 988 |
| Qwen3-1.7B (mode berpikir) | 50,67% | 43,3% | 33,3% | **90,0%** | 20,0% | 66,7% | 9,33% | 5.232 (5.012) | $3,1283 | $8,4654 | 10.223 |
| Qwen3-4B versi asli | 50,67% | 46,7% | 60,0% | 40,0% | 46,7% | 60,0% | **1,33%** | 272 (0) | $0,4260 | $0,3379 | 1.392 |
| Qwen3-4B-Instruct-2507 | 58,00% | 56,7% | 56,7% | 43,3% | 63,3% | 70,0% | 4,00% | 623 (0) | $0,5664 | $0,6170 | 1.851 |
| Qwen3-4B versi asli (mode berpikir) | 71,33% | 60,0% | 80,0% | **90,0%** | 50,0% | 76,7% | 9,33% | 4.201 (4.063) | $4,7655 | $3,4794 | 15.573 |
| Qwen3-8B | 62,67% | 46,7% | 66,7% | 60,0% | **80,0%** | 60,0% | **2,00%** | 261 (0) | $0,9418 | **$0,1537** | 3.078 |
| Qwen3-8B (mode berpikir, L40S) | **80,00%** | **66,7%** | **90,0%** | **90,0%** | 73,3% | **80,0%** | 7,33% | 4.089 (3.968) | $8,1176 | $1,8950 | 14.977 |

**Cara membaca dan pemeriksaan target kelayakan awal:**
- **Batas truncation di bawah 3%** tercapai pada Qwen3-4B versi asli (1,33%) dan Qwen3-8B tanpa berpikir (2,00%), sedangkan ketiga opsi mode berpikir masih mengalami pemotongan antara **7,33% hingga 9,33%** (berasal terutama dari soal algoritma dengan pemotongan 16,7% hingga 33,3%).
- **Efek biaya jauh lebih ekstrem di GPU**: Qwen3-8B mode berpikir mencapai puncak 80,00%, namun biayanya **27 kali lipat** dari Qwen3-1.7B dan **8,6 kali lipat** dari Qwen3-8B biasa.
- **Router standar gagal memenuhi gate awal** (syarat: hemat biaya minimal 10% dibanding model terkuat sekaligus batas bawah selang kepercayaan 95% selisih kelulusan tidak kurang dari −1 poin persentase):
  - Di **GPU**: router berpenalti biaya lambda mencapai **80,67%** tetapi hanya menghemat 1,9% biaya ($7,97 per 1.000 soal); router bertetangga terdekat dengan parameter hasil validasi bersarang menghemat 14,5% ($6,94 per 1.000 soal) tetapi kelulusannya 78,67% (batas bawah selang kepercayaan −3,33 poin persentase); kebijakan terbaik per jenis tugas turun ke 76,67% ($5,41 per 1.000 soal).
  - Di **API**: router bertetangga terdekat dengan parameter hasil validasi bersarang mencapai 80,00% dengan penghematan biaya hanya 8,1% ($1,74 per 1.000 soal, belum mencapai syarat 10%).

![Kurva Trade-off Kualitas vs Biaya Grid 7 Opsi](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage4_7opt/stage2_7opt_tradeoff.png)

---

## 5. Tahap 3: Router Khusus Pemrograman Menggunakan Fitur Pre-Inferensi

Alih-alih hanya mengganti representasi teks generik, router pada tahap ini memprediksi selisih utilitas antar model memakai kombinasi fitur teknis pemrograman yang diekstrak sebelum inferensi: distribusi probabilitas pengklasifikasi jenis tugas, panjang teks deskripsi dan tanda tangan fungsi, jumlah contoh masukan/keluaran serta pernyataan `assert`, kata kunci kompleksitas (`10^5`, `10^9`, `modulo`, pemrograman dinamis, graf), jumlah dan nama pustaka seperti `numpy`/`pandas`/`scipy`/`torch`, serta penanda *traceback* atau potongan bug. Jika prompt jauh dari data latih atau kepercayaan prediksi rendah, keputusan otomatis kembali ke model terbaik per prediksi jenis tugas.

### 5.1 Ablation Bertahap pada Data Utama 2.433 Soal dan Pemisahan Waktu LiveCodeBench

| Skenario | Pembagian Uji | Varian Router | Kelulusan | Biaya / 1.000 Soal | Penghematan vs Qwen3-8B | Selisih vs Qwen3-8B [Selang Kepercayaan 95%] |
|---|---|---|---:|---:|---:|---|
| GPU | Validasi silang 5 lipatan | Prior prediksi jenis tugas (penalti biaya 0) | 50,61% | $0,1598 | +18,6% | +0,56 poin [−0,27; +1,46] |
| GPU | Validasi silang 5 lipatan | **Prior + fitur pemrograman (LightGBM, penalti biaya 0)** | **50,65%** | $0,1617 | +17,7% | **+0,60 poin [−0,21; +1,46]** |
| GPU | Validasi silang 5 lipatan | Prior + fitur pemrograman + tetangga terdekat (LightGBM, penalti biaya 0) | 50,60% | $0,1590 | +19,1% | +0,55 poin [−0,32; +1,42] |
| GPU | Validasi silang 5 lipatan | Prior prediksi jenis tugas (penalti biaya 0,1) | 49,90% | **$0,0952** | **+51,5%** | −0,16 poin [−1,06; +0,79] |
| GPU | Lintas dataset HumanEval+ | Prior jenis tugas → tambah fitur pemrograman LightGBM | 77,79% → **82,09%** | $0,079 → $0,096 | — | Naik +4,30 poin persentase |
| GPU | Split temporal LiveCodeBench (67 soal terbaru) | Selalu 8B / Selalu 4B | 28,66% / **29,85%** | $1,838 / $1,362 | — | Acuan split masa depan |
| GPU | Split temporal LiveCodeBench (67 soal terbaru) | Prior (biaya 0,1) → +fitur LightGBM (biaya 0,1) → +tetangga terdekat (biaya 0) | 15,52% → 16,72% → **29,85%** | $0,329 → $0,354 → $1,362 | — | Fitur pemrograman + tetangga terdekat menyamai 4B |
| API | Validasi silang 5 lipatan | Prior + fitur pemrograman LightGBM (penalti biaya 0,1) | 50,05% | **$0,0780** | 0,0% | Tepat konvergen ke Qwen3-8B |

### 5.2 Ablation Bertahap pada Grid 7 Opsi (`50×3×7`)

| Skenario | Varian Router | Kelulusan | Biaya / 1.000 Soal | Penghematan vs Qwen3-8B Berpikir | Selisih vs Acuan [Selang Kepercayaan 95%] | Memenuhi Gate? |
|---|---|---:|---:|---:|---|---|
| GPU | Prior jenis tugas / LightGBM (penalti biaya 0) | 80,00% | $8,1176 | 0,0% | +0,00 poin | Tidak |
| GPU | **Prior + fitur pemrograman (Regresi Ridge, penalti biaya 0)** | **80,00%** | **$6,0800** | **+25,1%** | **+0,00 poin [+0,00; +0,00]** | **Ya** |
| GPU | **Prior + fitur pemrograman (Regresi Ridge, penalti biaya 0,1)** | **79,33%** | **$3,5306** | **+56,5%** | −0,67 poin [−4,00; +2,00] | Tidak (lebar selang pada 50 soal) |
| GPU | Prior + fitur + tetangga terdekat LightGBM (penalti biaya 0,2) | 73,33% | $3,6255 | +55,3% | −6,67 poin [−15,33; +2,00] | Tidak |
| API | Prior prediksi jenis tugas (penalti biaya 0,1) | 79,33% | $1,8214 | +3,9% | −0,67 poin [−4,00; +2,00] | Tidak |
| API | **Prior + fitur pemrograman (Regresi Ridge, penalti biaya 0,1)** | **79,33%** | **$1,3113** | **+30,8%** | −0,67 poin [−4,00; +2,00] | Tidak |

**Temuan utama tahap ketiga:**
- Pada tiga model tanpa mode berpikir (2.433 soal), model pohon keputusan LightGBM membantu pada validasi silang (50,65%) dan dataset HumanEval+ (+4,30 poin), tetapi selisih keseluruhan terhadap prior jenis tugas masih sangat tipis (+0,04 poin) dan mengalami penurunan bila fitur bergeser ekstrem di luar distribusi data latih seperti pada CRUXEval-O (terbantu kembali bila digabungkan dengan sinyal tetangga terdekat).
- Sebaliknya pada **grid 7 opsi**, **regresi linear terregularisasi Ridge** bekerja lebih stabil dibanding pohon keputusan pada data latih berukuran kecil: tanpa menurunkan satu pun kelulusan dari Qwen3-8B mode berpikir (tetap **80,00%**), biaya GPU turun seperempatnya (**$6,08 per 1.000 soal**) karena mengalihkan soal sains data dan soal mudah ke model tanpa mode berpikir atau berbobot lebih kecil.

---

## 6. Tahap 4: Evaluasi Eskalasi Bertahap (Cascade), Biaya Sample Test, dan Latensi

Rantai eskalasi berbasis hasil sample test dibatasi **khusus pada tiga jenis tugas dengan sample test bermakna semantik** (penulisan fungsi, perbaikan bug, dan algoritma), sementara CRUXEval dan DS-1000 dikecualikan dari eskalasi otomatis karena sample test keduanya hanya memeriksa format sintaksis.

| Pool & Skenario | Model Terkuat | Kelulusan / Biaya Model Terkuat | Router Langsung Lambda | Kebijakan Gabungan Langsung + Cascade Lambda | Frontier Membaik? | Proporsi Pakai Rantai | Tingkat Eskalasi | Tingkat Lolos Palsu (*False Accept*) | Latensi Batch Tengah / Persentil ke-95 (ms) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| 2.433 Soal GPU | Qwen3-8B | 50,05% / $0,1964 | 48,67% / $0,1119 | **50,80% / $0,1297** | **Ya (hemat 34,0%, +0,75 poin)** | 29,02% | 5,69% | 13,28% | 156,4 / 867,8 |
| 2.433 Soal API | Qwen3-8B | 50,05% / $0,0780 | 50,00% / $0,0797 | 51,02% / $0,1054 | Tidak (+35,0% biaya) | 16,61% | 3,15% | 13,01% | 168,4 / 1.118,9 |
| 7 Opsi GPU (50×3) | Qwen3-8B Berpikir | 80,00% / $8,1176 | 80,00% / $8,0961 | 73,33% / $8,2462 | Tidak | 32,00% | 7,20% | 33,33% | 6.626,7 / 56.982,9 |
| 7 Opsi API (50×3) | Qwen3-8B Berpikir | 80,00% / $1,8950 | 80,00% / $1,8896 | 76,00% / $1,9661 | Tidak | 24,00% | 6,40% | 30,00% | 6.283,9 / 55.957,7 |

Karena **hanya skenario GPU 2.433 soal** yang menggeser kurva trade-off ke atas pada uji simulasi offline (titik sapuan biaya pengali `0,02` bahkan mencatat **51,71%** kelulusan dengan p-value `0,0018` di biaya `$0,1660 per 1.000 soal`), pengukuran biaya eksekusi sample test di sandbox Modal dilakukan **hanya untuk kebijakan finalis tersebut** (300 jawaban acak, tanpa membebankan biaya tes ke jalur langsung):

- **Latensi eksekusi sample test**: waktu tengah **32,6 ms**, persentil ke-95 sebesar **181,1 ms**, dan rata-rata keseluruhan **158,9 ms** (algoritma rata-rata `710,2 ms`, penulisan fungsi `73,6 ms`, perbaikan bug `32,3 ms`).
- **Biaya CPU sample test**: **$0,00349 per 1.000 permintaan yang dites**. Karena hanya 29,02% trafik kebijakan gabungan menggunakan rantai, tambahan biaya CPU teramortisasi hanya **$0,0010 per 1.000 permintaan**, kurang dari 0,8% dari total biaya GPU $0,1297 per 1.000 soal.

---

## 7. Batasan dan Kesimpulan Objektif

1. **Perbedaan drastis antara biaya GPU sewa mandiri dan biaya API Featherless**: di API Featherless per 11 November 2026, Qwen3-8B non-berpikir jauh lebih murah dari Qwen3-1.7B sehingga selalu memanggil Qwen3-8B sulit dikalahkan pada pool 3 model. Pada GPU sendiri, waktu komputasi berbanding lurus dengan panjang token keluaran sehingga perutean memberi penghematan 18,9% (direct prior jenis tugas) sampai 34,0% (kebijakan gabungan cascade).
2. **Batas informasi sebelum inferensi pada model tanpa mode berpikir**: pada pool 2.433 soal, selisih antar jenis tugas kecil (+0,62 poin persentase), sedangkan kesenjangan dalam jenis tugas (+10,18 poin persentase) tidak dapat ditutup tuntas hanya lewat fitur statis prompt sebelum generasi berjalan.
3. **Dampak grid mode berpikir (7 opsi)**: menggabungkan model tanpa berpikir dan mode berpikir memperbesar kesenjangan biaya GPU hingga 27 kali lipat serta mengangkat kelulusan puncak dari 62,67% ke 80,00%. Router fitur pemrograman berbasis regresi Ridge berhasil memanfaatkan spesialisasi tersebut untuk memotong biaya GPU 25,1% hingga 56,5%, namun jumlah soal pilot 50 masih terlalu kecil untuk menghasilkan selang kepercayaan yang sempit dan pemotongan batas 16.384 token pada soal algoritma masih melampaui ambang 3% (7,3% hingga 9,3% pada varian mode berpikir).
4. **Penggunaan anggaran Modal**: seluruh rangkaian uji pendahuluan 25 soal, pilot penuh 7 opsi (1.050 run), dan pengukuran sample test di Modal memakai total **$18,28** yang tersebar pada delapan akun profil Modal, menyisakan **~$68,08**.

---

## 8. Daftar File Keluaran Utama

- Ringkasan model × jenis tugas 2.433 soal: [runs/week8/stage1/stage1_model_by_type.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage1/stage1_model_by_type.csv)
- Ringkasan seluruh kebijakan, lintas dataset, dan bootstrap 2.433 soal: [runs/week8/stage1/stage1_policies_summary.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage1/stage1_policies_summary.csv)
- Pemecahan kesenjangan oracle 2.433 soal: [runs/week8/stage1/stage1_oracle_gap.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage1/stage1_oracle_gap.csv)
- Benchmark AvengersPro resmi vs tiruan lokal & RouterDC: [runs/week8/stage1/stage1_competitors.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage1/stage1_competitors.csv)
- Benchmark RouteLLM pemfaktoran matriks 2-model: [runs/week8/stage1/stage1_routellm_2model.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage1/stage1_routellm_2model.csv)
- Hasil uji pendahuluan 25×1×7 & pilot 50×3×7 beserta cek gate: [runs/week8/pilot_50x3x7/stage2_model_by_type.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/pilot_50x3x7/stage2_model_by_type.csv) & [gate_summary.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/pilot_50x3x7/gate_summary.csv)
- Evaluasi router fitur pemrograman (pool 2.433 & 7 opsi): [stage3/stage3_summary.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage3/stage3_summary.csv) & [stage3_7opt/stage3_summary.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage3_7opt/stage3_summary.csv)
- Evaluasi cascade, latensi, dan biaya sample test finalis: [stage4/stage4_summary.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage4/stage4_summary.csv) & [stage4_sample_test_cost_gpu.csv](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/runs/week8/stage4/stage4_sample_test_cost_gpu.csv)
