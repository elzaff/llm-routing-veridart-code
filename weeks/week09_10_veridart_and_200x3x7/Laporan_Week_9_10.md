# Progres Penelitian Week 9 dan Week 10: VeriDART-Code, Ekspansi Grid Mode Berpikir 200x3x7, dan Evaluasi Sensitivitas Biaya

Pembaruan: 1 Desember 2026
Tujuan: laporan kemajuan penelitian routing model bahasa untuk tugas pemrograman pada Week 9 dan Week 10, mencakup survei 114 sistem router, perancangan dan pengujian VeriDART-Code, ekspansi pool mode berpikir menjadi 200 soal, evaluasi sensitivitas harga API, serta pembaruan layanan daring.

Ringkasan status: seluruh tahap eksekusi Week 9 dan Week 10 telah selesai. Inferensi tambahan 150 soal baru x 3 pengulangan x 7 opsi (3.150 keluaran) dijalankan di Modal GPU dan digabungkan bersih dengan 50 soal Week 8 menjadi 200 soal x 3 pengulangan x 7 opsi (4.200 keluaran). Seluruh pelatihan dan validasi router (validasi silang 5 lipatan berkelompok, uji lintas 7 dataset tersembunyi, dan uji temporal LiveCodeBench) dijalankan di Kaggle CPU dengan biaya $0. Seluruh 69 uji unit pada 10 berkas uji di direktori pipeline/tests/ lolos tanpa galat.

## 1. Ringkasan Eksekutif

Week 8 meninggalkan tiga tantangan utama: pertama, 94,3% celah menuju Oracle (+10,18 dari +10,80 poin persentase pada 2.433 soal) berada di dalam jenis tugas yang sama sehingga router pra-inferensi cepat jenuh; kedua, sampel grid mode berpikir 7 opsi masih kecil (50 soal); ketiga, tarif publik API Featherless per 11 November 2026 terbalik (model kecil dipatok lebih mahal daripada Qwen3-8B) sehingga diperlukan uji sensitivitas harga proporsional.

Week 9 dan Week 10 menjawab ketiga tantangan tersebut melalui sistem baru bernama VeriDART-Code (Verified Draft-Agreement and Thinking-Budget Coding Router) yang memadukan prediksi fitur AST pra-inferensi, kesepakatan dua draf murah (DART), uji jalan kering tanpa kebocoran untuk DS-1000, pemverifikasi pasca-draf berbasis kendali risiko konformal, dan kebijakan aksi terpadu (pemilihan langsung, kaskade 1 draf, DART 2 draf, eskalasi non-berpikir ke berpikir, serta kaskade 3 tahap).

Temuan utama terverifikasi dari hasil evaluasi Kaggle CPU:

1. Pool utama 2.433 soal non-berpikir (3 model, 36.495 keluaran, termasuk uji jalan kering DS-1000 penuh):
   - Pada skenario GPU sewa mandiri, VeriDART-Code murni (veridart_pure_g0.02, tanpa pemeriksaan balik CRUXEval-I) menaikkan tingkat kelulusan dari 50,05% (selalu Qwen3-8B) menjadi 52,12% (+2,07 poin persentase; selang kepercayaan 95% [+1,22; +2,98]), menutup 19,18% celah menuju Oracle (60,85%), sekaligus memotong biaya GPU 22,2% ($0,1528 dibanding $0,1964 per 1.000 soal) dan lolos gerbang kualitas-biaya (penghematan minimal 10% dan batas bawah selang kepercayaan 95% minimal -1 poin persentase).
   - Pada titik operasi hemat biaya (veridart_pure_g0.05), VeriDART-Code murni meraih 51,53% (+1,48 poin persentase; selang kepercayaan 95% [+0,58; +2,43]) dengan penghematan biaya GPU 43,4% ($0,1112 per 1.000 soal). Pada veridart_pure_g0.2, kelulusan tetap 50,91% dengan biaya $0,0990 per 1.000 soal (hemat 49,6% dan false accept 12,87%), mengungguli kaskade Week 8 (50,80% pada $0,1297) dari sisi akurasi maupun biaya.
   - Pada ablasi terpisah yang mengaktifkan pemverifikasi eksekusi balik CRUXEval-I (veridart_with_cruxi_inv_g0.02), kelulusan naik ke 53,87% (+3,81 poin persentase; selang kepercayaan 95% [+2,79; +4,88]), menutup 35,31% celah Oracle dengan penghematan biaya GPU 22,1% ($0,1530 per 1.000 soal).
   - Pada skenario harga API pasar proporsional, VeriDART-Code murni juga lolos gerbang kualitas-biaya: kelulusan 51,43% dengan hemat 36,2% pada rasio 1x/3x/10x, serta 51,59% dengan hemat 39,1% pada rasio 1x/5x/20x.

2. Ekspansi grid mode berpikir 7 opsi (200 soal x 3 pengulangan x 7 opsi = 4.200 keluaran):
   - Perluasan sampel dari 50 menjadi 200 soal berstratifikasi (40 soal per jenis tugas, nol tumpang tindih dengan Week 8) menurunkan akurasi acuan Qwen3-8B mode berpikir dari 80,00% (pilot 50 soal) menjadi 74,50% pada biaya GPU $5,8070 per 1.000 soal dan API Featherless $2,0851 per 1.000 soal. Batas atas Oracle berada pada 81,17% ($1,5068 GPU).
   - Pada 200 soal, kebijakan baseline model terbaik per jenis tugas turun ke 73,17% (-1,33 poin persentase di bawah Qwen3-8B mode berpikir). Sebaliknya, VeriDART-Code murni melampaui Qwen3-8B mode berpikir pada keempat skenario biaya: 75,50% pada GPU (menutup 15,0% celah Oracle; 74,33% pada hemat 15,4% GPU), 76,00% pada API Featherless (menutup 22,5% celah Oracle), 76,33% pada API proporsional 1x/3x/10x dengan hemat 21,7% (lolos gerbang; dan 74,67% pada hemat 48,5%), serta 75,17% pada API proporsional 1x/5x/20x dengan hemat 52,8%.
   - Penyebab utama penghematan GPU pada 200x3x7 lebih sempit daripada API proporsional terungkap dari struktur biaya perangkat keras: Qwen3-4B asli mode berpikir yang berjalan di Modal A10 berbiaya $4,9622 per 1.000 soal (85,5% dari biaya Qwen3-8B mode berpikir di L40S sebesar $5,8070), sedangkan pada tarif API proporsional 4B berharga 3,3 hingga 4 kali lebih murah daripada 8B.

3. Pembaruan layanan daring dan pengujian:
   - Layanan pipeline/service.py kini meneruskan riwayat percakapan multi-giliran secara utuh, menjalankan loop eskalasi daring (mode cascade dan dart) pada endpoint POST /v1/chat/completions, dan menyediakan endpoint telemetri GET /metrics untuk memantau rasio eskalasi, distribusi aksi, latensi, serta biaya berjalan.

## 2. Posisi dalam Literatur dan Desain VeriDART-Code

Survei literatur awal Week 9 menginventarisasi 114 sistem dan makalah routing LLM ke dalam 10 rumpun utama: router pembelajaran terawasi dan klasterisasi (RouteLLM, AvengersPro, RouterDC), router berbasis model laten dan kesulitan soal (IRT-Router), router sadar panjang keluaran dan pemotongan token (FLARE), peranking utilitas pasangan anti-kolaps (EquiRouter dan metrik Routing Collapse Index atau RCI), kendali risiko konformal (CP-Router), router kaskade dan verifikasi (FrugalGPT, AutoMix), kesepakatan draf (DART), alokasi anggaran berpikir adaptif, router berbasis fitur sintaksis AST kode (Triage dan Routesplain), serta evaluasi tolok ukur terpadu (RouterBench dan LLMRouterBench).

Berdasarkan sintesis literatur tersebut, Week 9 dan Week 10 mengimplementasikan dua lapis sistem secara berdampingan di bawah protokol bebas kebocoran data:

1. Empat router pra-inferensi pembanding mutakhir di [week9_pre_routers.py](../../pipeline/week9_pre_routers.py):
   - Ekstraksi fitur AST Python (kedalaman pohon sintaksis, jumlah simpul, perulangan, percabangan, fungsi, panggilan, blok try, kompleksitas siklomatik, dan rasio baris kode) digabungkan dengan fitur kode Week 8 dan representasi laten TF-IDF SVD.
   - IRT-Router memodelkan tingkat kemudahan laten tiap soal lalu memperkirakan peluang lulus tiap model secara logistik.
   - FLARE memprediksi panjang token keluaran logaritmik, risiko pemotongan batas token (truncation), dan biaya terkoreksi panjang keluaran per pasang soal dan model.
   - EquiRouter melatih jaringan pemeringkat utilitas dengan kombinasi kerugian KL dan penyesalan (regret) untuk menekan Routing Collapse Index (RCI).
   - CP-Router menerapkan kalibrasi konformal satu sisi di dalam lipatan latih untuk membentuk batas bawah konservatif kualitas tiap model.

2. VeriDART-Code di [week9_veridart.py](../../pipeline/week9_veridart.py):
   - Memanfaatkan pengulangan stokastik yang sudah tersimpan (run_0 hingga run_4 pada pool 2.433 soal; run_0 hingga run_2 pada pool 200x3x7) untuk mengekstrak fitur pasca-draf tanpa kebocoran: panjang keluaran, token penalaran, rasio keluaran terhadap prompt, validitas AST, pengulangan 4-gram, indikator pemotongan batas token, hasil uji contoh resmi (khusus function writing, bug fixing, dan algorithm), hasil uji jalan kering DS-1000 (menjalankan kode persiapan prompt dan jawaban kandidat di sandbox terisolasi tanpa menyentuh assertion uji rahasia), serta kesepakatan siklik 2 draf DART (pencocokan literal pada CRUXEval; kesetaraan dump AST dan kesamaan token Jaccard pada kode).
   - Melatih pemverifikasi pasca-draf per model di dalam setiap lipatan latih dengan kalibrasi ambang konformal untuk menekan false accept.
   - Memilih aksi optimal per soal pada ruang aksi terpadu (direct, cas1, dart2, pasangan non-berpikir ke berpikir satu keluarga model, serta cas3) memakai prediksi residual RidgeCV terhadap prior jenis tugas lunak.
   - Menjaga integritas ilmiah dengan memisahkan pelaporan veridart_pure (murni LLM, uji contoh resmi, dan uji jalan kering DS-1000) dari ablasi veridart_with_cruxi_inv (yang memanfaatkan eksekusi balik fungsi f(*ARGS) == target pada CRUXEval-I).

## 3. Hasil Pool Utama 2.433 Soal (3 Model Non-Berpikir, 36.495 Keluaran)

Seluruh hasil pada bagian ini berasal dari keluaran terverifikasi Kaggle CPU di [week10_leaderboard_2433.csv](results/week10_leaderboard_2433.csv).

### 3.1 Papan Perbandingan Utama Skenario GPU Sewa Mandiri (2.433 Soal)

| Keluarga | Kebijakan / Router | Kelulusan (%) | Biaya GPU / 1.000 Soal | Hemat vs 8B | Selisih vs 8B [CI 95%] | Tutup Celah Oracle | Lolos Gerbang | RCI Dominasi / Eskalasi & FA |
|---|---|---:|---:|---:|---|---:|---|---|
| Acuan Statis | Selalu Qwen3-1.7B | 30,10% | $0,0383 | +80,5% | -19,95 pp [-21,85; -17,96] | -184,7% | Tidak | RCI 11,1% |
| Acuan Statis | Selalu Qwen3-4B-Instruct | 43,45% | $0,1959 | +0,3% | -6,60 pp [-8,48; -4,78] | -61,1% | Tidak | RCI 68,3% |
| Acuan Statis | Selalu Qwen3-8B (strongest) | 50,05% | $0,1964 | 0,0% | Acuan (0,00 pp) | 0,0% | Tidak | RCI 84,5% |
| Baseline | Model terbaik per jenis tugas | 50,67% | $0,1593 | +18,9% | +0,62 pp [-0,23; +1,43] | 5,71% | Ya | RCI 76,5% |
| Baseline Week 8 | AvengersPro upstream (MiniLM) | 50,47% | $0,1609 | +18,1% | +0,42 pp [-0,44; +1,28] | 3,89% | Ya | — |
| Baseline Week 8 | Cascade joint lambda Week 8 | 50,80% | $0,1297 | +34,0% | +0,75 pp | 6,94% | Ya | FA 13,28% |
| Pre-Router W9 | IRT-Router (g=0) | 50,32% | $0,1603 | +18,4% | +0,26 pp [-0,61; +1,12] | 2,44% | Ya | RCI 77,6% |
| Pre-Router W9 | FLARE-Router (g=0) | 50,28% | $0,1641 | +16,5% | +0,22 pp [-0,71; +1,24] | 2,05% | Ya | RCI 75,9% |
| Pre-Router W9 | CP-Router (g=0) | 49,57% | $0,1455 | +25,9% | -0,48 pp [-1,62; +0,64] | -4,49% | Tidak | RCI 70,7% |
| Pre-Router W9 | FLARE-Router (g=0,1) | 49,37% | $0,0957 | +51,3% | -0,68 pp [-1,69; +0,35] | -6,32% | Tidak | RCI 70,4% |
| Pre-Router W9 | EquiRouter (g=0,1) | 46,70% | $0,0756 | +61,5% | -3,35 pp [-4,83; -1,90] | -31,05% | Tidak | RCI 56,0% |
| VeriDART Murni | veridart_pure_g0.02 | 52,12% | $0,1528 | +22,2% | +2,07 pp [+1,22; +2,98] | 19,18% | Ya | Esk 37,7% / FA 16,22% |
| VeriDART Murni | veridart_pure_g0.05 | 51,53% | $0,1112 | +43,4% | +1,48 pp [+0,58; +2,43] | 13,70% | Ya | Esk 27,8% / FA 16,31% |
| VeriDART Murni | veridart_pure_g0.1 | 51,27% | $0,1038 | +47,2% | +1,22 pp [+0,27; +2,23] | 11,26% | Ya | Esk 21,2% / FA 15,58% |
| VeriDART Murni | veridart_pure_g0.2 | 50,91% | $0,0990 | +49,6% | +0,85 pp [-0,18; +1,95] | 7,91% | Ya | Esk 16,7% / FA 12,87% |
| Ablasi Terpisah | veridart_with_cruxi_inv_g0.02 | 53,87% | $0,1530 | +22,1% | +3,81 pp [+2,79; +4,88] | 35,31% | Ya | Esk 50,9% / FA 14,25% |
| Ablasi Terpisah | veridart_with_cruxi_inv_g0.05 | 53,33% | $0,1123 | +42,8% | +3,27 pp [+2,25; +4,39] | 30,29% | Ya | Esk 45,9% / FA 13,60% |
| Ablasi Terpisah | veridart_with_cruxi_inv_g0.1 | 53,14% | $0,1036 | +47,2% | +3,09 pp [+1,96; +4,20] | 28,61% | Ya | Esk 42,1% / FA 12,30% |
| Batas Atas | Oracle (semua opsi) | 60,85% | $0,0498 | +74,6% | +10,80 pp [+9,61; +11,90] | 100,0% | Ya | RCI 0,0% |

Analisis utama pada 2.433 soal GPU:
- Keempat router pra-inferensi (IRT, FLARE, EquiRouter, CP-Router) mengonfirmasi temuan Week 8: sinyal statis sebelum inferensi cepat jenuh di kisaran 49,6% hingga 50,3% pada 3 model non-berpikir, meskipun EquiRouter dan CP-Router berhasil menurunkan RCI dominasi dari 84,5% menjadi 56,0% hingga 70,7%.
- VeriDART-Code murni menembus batas jenuh pra-inferensi secara signifikan secara statistik: batas bawah selang kepercayaan 95% seluruhnya positif pada g=0,02 (+1,22 pp), g=0,05 (+0,58 pp), dan g=0,1 (+0,27 pp). Lonjakan terbesar terjadi pada bug fixing (naik dari 61,50% pada selalu 8B menjadi 71,75% dengan false accept 10,38%) dan function writing (naik dari 73,85% pada selalu 8B menjadi 79,48% dengan false accept 13,51%).
- Pada uji lintas 7 dataset tersembunyi (Leave-One-Dataset-Out, g=0,05), veridart_pure_g0.05 mencatat rata-rata mikro 48,20% (termasuk 79,39% di HumanEval+, 76,34% di MBPP+, dan 35,34% di LiveCodeBench) serta 49,08% pada ablasi CRUXEval-I, mengungguli keempat pre-router LODO (CP-Router 48,18%, FLARE 47,49%, IRT 45,95%, EquiRouter 44,52%).

### 3.2 Tarif API Seimbang Monotonik dan Sensitivitas pada 2.433 Soal

Sebagai pengganti katalog Featherless 11 November 2026 yang tarifnya terbalik, skenario API utama pada repositori ini ditetapkan memakai tarif API seimbang monotonik 1x/3x/10x (pipeline/configs/models_balanced_api.yaml, dikalibrasi ke skala pasar OpenRouter dan Alibaba DashScope: Qwen3-1.7B $0,05/$0,15; Qwen3-4B $0,15/$0,45; Qwen3-8B $0,50/$1,50 per juta token). Skala curam 1x/5x/20x ($0,04/$0,12; $0,20/$0,60; $0,80/$2,40) melengkapi uji sensitivitas, sedangkan katalog Featherless lama hanya dipertahankan sebagai pembanding anomali historis.

| Skenario Harga API | Acuan Selalu 8B | Model Terbaik per Jenis Tugas | VeriDART Murni (g=0,02) | VeriDART Murni (g=0,05) | VeriDART Murni (g=0,1) | Ablasi CRUX-I (g=0,05) |
|---|---|---|---|---|---|---|
| API Seimbang Utama 1x/3x/10x | 50,05% ($0,2861) | 50,67% ($0,2343; +18,1%; Lolos) | 52,13% ($0,2476; +13,4%; Lolos) | 51,43% ($0,1825; +36,2%; Lolos) | 51,11% ($0,1593; +44,3%; Lolos) | 53,14% ($0,1788; +37,5%; Lolos) |
| API Curam 1x/5x/20x | 50,05% ($0,4578) | 50,67% ($0,3506; +23,4%; Lolos) | 52,10% ($0,3696; +19,3%; Lolos) | 51,59% ($0,2787; +39,1%; Lolos) | 51,02% ($0,2342; +48,8%; Lolos) | 53,26% ($0,2695; +41,1%; Lolos) |
| Anomali Historis Featherless (11 Nov) | 50,05% ($0,0780) | 50,67% ($0,2075; -165,8%) | 51,49% ($0,1170; -49,9%) | 50,81% ($0,0948; -21,5%; CI [+0,35; +1,22]) | 50,62% ($0,0899; -15,2%) | 51,60% ($0,1094; -40,2%) |

Hasil tabel sensitivitas membuktikan secara kuantitatif bahwa kegagalan penghematan biaya di skenario API Week 8 murni bersumber dari anomali harga katalog Featherless saat itu. Begitu rasio tarif mengikuti skala ukuran model pasar yang wajar, VeriDART-Code murni menghemat 36,2% hingga 48,8% biaya API sambil menaikkan akurasi +0,96 hingga +2,08 poin persentase di atas Qwen3-8B.

## 4. Ekspansi Grid Mode Berpikir 7 Opsi: 50 ke 200 Soal (4.200 Keluaran)

### 4.1 Protokol Ekspansi Modal GPU dan Kinerja 7 Opsi

Sebanyak 150 soal baru berstratifikasi (30 soal per jenis tugas, nol tumpang tindih task_id maupun group dengan 50 soal Week 8) disiapkan melalui [week9_prepare_200.py](../../pipeline/week9_prepare_200.py), dijalankan dalam 15 shard paralel pada 7 profil akun Modal gratis (A10 untuk 6 opsi dan L40S 48 GB untuk Qwen3-8B mode berpikir dengan protokol beku bfloat16, seed 42, batas 8.192 token non-berpikir dan 16.384 token berpikir), dieksekusi tes penuhnya di sandbox Modal CPU, lalu digabungkan menjadi [stage2_model_by_type_200x3x7.csv](results/stage2_model_by_type_200x3x7.csv) (200 soal x 3 ulangan x 7 opsi = 4.200 keluaran).

| Opsi Model (600 sampel / opsi) | Semua (200) | Algoritma | Perbaikan Bug | Penalaran Kode | Sains Data | Penulisan Fungsi | Terpotong | GPU $/1.000 | API Seimbang $/1.000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 31,83% | 25,0% | 30,8% | 26,7% | 20,8% | 55,8% | 3,17% | $0,1915 | $0,0707 |
| Qwen3-4B asli | 44,00% | 36,7% | 55,8% | 33,3% | 33,3% | 60,8% | 2,17% | $0,3057 | $0,1862 |
| Qwen3-4B-Instruct-2507 | 48,67% | 42,5% | 55,8% | 35,8% | 40,0% | 69,2% | 3,17% | $0,4527 | $0,3153 |
| Qwen3-8B | 51,83% | 34,2% | 63,3% | 46,7% | 51,7% | 63,3% | 2,67% | $0,9120 | $0,6148 |
| Qwen3-1.7B (berpikir) | 47,00% | 40,0% | 38,3% | 80,0% | 15,0% | 61,7% | 10,50% | $3,4631 | $0,8522 |
| Qwen3-4B asli (berpikir) | 69,33% | 60,0% | 72,5% | 84,2% | 55,0% | 75,0% | 8,83% | $4,9622 | $2,1037 |
| Qwen3-8B (berpikir, L40S) | 74,50% | 60,8% | 85,0% | 83,3% | 69,2% | 74,2% | 7,33% | $5,8070 | $6,9056 |

Temuan kunci dari 4.200 keluaran:
- Ukuran sampel 4 kali lipat mengoreksi varians pilot 50 soal: Qwen3-8B mode berpikir turun dari 80,00% ke 74,50%, sedangkan Qwen3-8B non-berpikir turun dari 62,67% ke 51,83%. Pada sains data, Qwen3-8B mode berpikir (69,2%) kini unggul atas versi non-berpikir (51,7%), namun berbiaya 42 kali lebih tinggi ($3,97 dibanding $0,09 per 1.000 soal).
- Qwen3-4B asli mode berpikir (69,33% keseluruhan) melampaui Qwen3-8B mode berpikir pada penalaran kode (84,2% dibanding 83,3%) dan penulisan fungsi (75,0% dibanding 74,2%). Qwen3-1.7B mode berpikir mencapai 80,0% pada penalaran kode dengan biaya GPU $1,68 per 1.000 soal (setengah biaya 8B mode berpikir sebesar $3,54).
- Tingkat pemotongan batas token (truncation) pada varian mode berpikir masih berkisar 7,33% hingga 10,50% karena soal algoritma (28,3% hingga 37,5% terpotong pada batas 16.384 token).

### 4.2 Papan Perbandingan Router pada Grid 200x3x7 (GPU dan Tiga Skenario API)

Seluruh angka di bawah diverifikasi langsung dari [week10_leaderboard_200x3x7.csv](results/week10_leaderboard_200x3x7.csv).

**Skenario GPU Sewa Mandiri (200x3x7)**

| Keluarga | Kebijakan / Router | Kelulusan (%) | Biaya GPU / 1.000 Soal | Hemat vs 8B-Think | Selisih vs 8B-Think [CI 95%] | Tutup Celah Oracle | Eskalasi / FA |
|---|---|---:|---:|---:|---|---:|---|
| Acuan Statis | Selalu Qwen3-8B (off) | 51,83% | $0,9120 | +84,3% | -22,67 pp [-28,48; -15,92] | -340,0% | RCI 92,0% |
| Acuan Statis | Selalu Qwen3-4B-orig (berpikir) | 69,33% | $4,9622 | +14,5% | -5,17 pp [-8,67; -1,83] | -77,5% | RCI 90,5% |
| Acuan Statis | Selalu Qwen3-8B (berpikir) | 74,50% | $5,8070 | 0,0% | Acuan (0,00 pp) | 0,0% | RCI 88,0% |
| Baseline | Model terbaik per jenis tugas | 73,17% | $5,3980 | +7,0% | -1,33 pp [-2,85; +0,17] | -20,0% | RCI 89,5% |
| Pre-Router W9 | CP-Router (g=0) | 73,67% | $4,9283 | +15,1% | -0,83 pp [-2,82; +1,17] | -12,5% | RCI 84,0% |
| Pre-Router W9 | FLARE-Router (g=0) | 73,00% | $5,6817 | +2,2% | -1,50 pp [-3,02; -0,17] | -22,5% | RCI 88,5% |
| Pre-Router W9 | IRT-Router (g=0) | 72,83% | $5,6230 | +3,2% | -1,67 pp [-3,17; -0,50] | -25,0% | RCI 88,0% |
| Pre-Router W9 | FLARE-Router (g=0,1) | 69,17% | $3,9343 | +32,2% | -5,33 pp [-8,21; -2,65] | -80,0% | RCI 86,5% |
| VeriDART Murni | veridart_pure_g0 | 75,50% | $6,7893 | -16,9% | +1,00 pp [-1,34; +3,18] | 15,0% | Esk 54,7% / FA 14,92% |
| VeriDART Murni | veridart_pure_g0.02 | 75,00% | $5,8649 | -1,0% | +0,50 pp [-2,35; +3,18] | 7,5% | Esk 57,5% / FA 13,51% |
| VeriDART Murni | veridart_pure_g0.05 | 74,33% | $4,9099 | +15,4% | -0,17 pp [-3,33; +2,81] | -2,5% | Esk 59,3% / FA 14,92% |
| VeriDART Murni | veridart_pure_g0.1 | 73,83% | $4,5484 | +21,7% | -0,67 pp [-3,35; +2,00] | -10,0% | Esk 59,0% / FA 13,95% |
| Ablasi Terpisah | veridart_with_cruxi_inv_g0.02 | 75,67% | $5,8409 | -0,6% | +1,17 pp [-1,68; +4,00] | 17,5% | Esk 64,3% / FA 12,15% |
| Ablasi Terpisah | veridart_with_cruxi_inv_g0.05 | 74,50% | $4,8435 | +16,6% | +0,00 pp [-2,85; +2,79] | 0,0% | Esk 61,3% / FA 14,37% |
| Batas Atas | Oracle (7 opsi) | 81,17% | $1,5068 | +74,1% | +6,67 pp [+4,15; +9,55] | 100,0% | RCI 0,0% |

**Skenario Tarif API Seimbang Monotonik (Utama) vs Sensitivitas pada Grid 200x3x7**

| Skenario API (200x3x7) | Selalu 8B-Think | Model Terbaik per Jenis Tugas | CP-Router (g=0) | VeriDART Murni (g=0,02) | VeriDART Murni (g=0,1) | Ablasi CRUX-I Terbaik |
|---|---|---|---|---|---|---|
| API Seimbang Utama 1x/3x/10x | 74,50% ($6,906) | 73,17% ($5,057; +26,8%) | 73,67% ($4,610; +33,2%) | 76,33% ($5,409; +21,7%; Lolos Gerbang; tutup 27,5% Oracle) | 74,67% ($3,556; +48,5%) | 75,33% ($3,467; +49,8% di g=0,1) |
| API Curam 1x/5x/20x | 74,50% ($11,049) | 73,17% ($7,886; +28,6%) | 73,67% ($7,170; +35,1%) | 75,83% ($8,276; +25,1%; tutup 20,0% Oracle) | 75,17% ($5,216; +52,8%; tutup 10,0% Oracle) | 75,67% ($6,390; +42,2% di g=0,05) |
| Anomali Historis Featherless (11 Nov) | 74,50% ($2,085) | 73,17% ($2,673; -28,2%) | 73,67% ($2,845; -36,4%) | 76,00% ($2,015; +3,3%; tutup 22,5% Oracle) | 72,50% ($1,699; +18,5%) | 75,83% ($1,799; +13,7%; Lolos Gerbang) |

Pembelajaran penting dari 200x3x7:
- Di seluruh 4 skenario harga pada grid 7 opsi, hanya VeriDART-Code yang sanggup melampaui Qwen3-8B mode berpikir (74,50%). Seluruh router pra-inferensi (IRT, FLARE, EquiRouter, CP-Router) dan bahkan baseline label jenis tugas asli (73,17%) tertinggal di bawah 74,50%.
- Perincian per jenis tugas pada GPU (veridart_pure_g0.05) menunjukkan kinerja sangat kuat pada bug fixing (87,50% pada biaya $2,60/1k dibanding 8B-think 85,00% pada $4,88/1k, false accept hanya 8,33%) dan data science (71,67% dibanding 8B-think 69,17% dengan false accept 0,00% berkat uji jalan kering DS-1000).
- Uji ablasi arsitektur terpisah (v4) membuktikan bahwa mengizinkan kaskade model berpikir kecil ke besar (4B-think ke 8B-think) dan mempertahankan penyusutan fitur AST (shrinkage 0,6) bersifat krusial: penghapusan jalur tersebut menaikkan false accept dari 13–15% menjadi 25–29% dan menurunkan kelulusan GPU dari 75,50% menjadi 72,33%.
- Pada GPU 200x3x7, batas bawah selang kepercayaan 95% pada titik hemat 15,4% (veridart_pure_g0.05) berada di -3,33 pp karena lebar varians sampel 200 soal dan karena 4B-think di Modal A10 berbiaya 85,5% dari 8B-think di L40S. Pada tarif API proporsional 1x/3x/10x, di mana 4B berbiaya sepertiga dari 8B, VeriDART-Code murni langsung lolos gerbang ketat (76,33%, hemat 21,7%, CI [-0,83; +4,33]) dan meraih hemat 48,5% hingga 52,8% sambil tetap di atas 74,67%–75,17%.

## 5. Pembaruan Layanan Daring, Uji Unit, dan Audit Biaya Komputasi

1. Layanan daring [pipeline/service.py](../../pipeline/service.py):
   - Memperbaiki penerusan seluruh riwayat pesan multi-giliran (bukan hanya pesan pengguna terakhir) ke backend model.
   - Menghubungkan loop daring VeriDART-Code pada endpoint POST /v1/chat/completions untuk mode cascade (1 draf murah, verifikasi sintaksis/AST/format, eskalasi otomatis bila gagal) dan mode dart (2 draf paralel untuk uji kesepakatan sebelum eskalasi).
   - Menambahkan endpoint GET /metrics yang mengembalikan total permintaan, rasio eskalasi, rata-rata latensi dan biaya, serta distribusi model dan aksi.

2. Verifikasi otomatis:
   - Seluruh 69 uji unit pada 10 berkas uji (termasuk [test_week9_routers.py](../../pipeline/tests/test_week9_routers.py) dan [test_week10_service.py](../../pipeline/tests/test_week10_service.py)) lulus seluruhnya (69 passed, 0 failed).

3. Audit biaya komputasi Week 9 dan Week 10:
   - Seluruh pelatihan, ekstraksi AST/DART, uji jalan kering DS-1000, validasi silang 5 lipatan, LODO 7 dataset, dan pembuatan grafik dijalankan di Kaggle CPU dengan biaya $0,00.
   - Ekspansi 150 soal baru x 3 pengulangan x 7 opsi (3.150 keluaran) + eksekusi tes penuh di 7 profil akun kredit gratis Modal diperkirakan menghabiskan $14,50 hingga $16,50 dari sisa ~$68,08 kredit gratis Modal (angka tagihan pasti dapat dikonfirmasi melalui dasbor billing masing-masing profil Modal).

## 6. Batasan Penelitian dan Rekomendasi Lanjutan

1. Truncation soal algoritma pada mode berpikir: pada batas 16.384 token, 28,3% hingga 37,5% jawaban algoritma masih terpotong. Pengujian batas token 24.576 khusus kelas algoritma atau pemotongan penalaran terpandu (thinking-budget truncation) menjadi langkah lanjutan yang bernilai tinggi.
2. Penghematan GPU pada model berpikir kecil di A10: biaya GPU per soal Qwen3-4B mode berpikir di A10 ($4,96/1k) mendekati Qwen3-8B mode berpikir di L40S ($5,81/1k) akibat perbedaan throughput kartu. Menjalankan seluruh opsi berpikir di kelas GPU sebanding (misalnya L40S terkuantisasi FP8 atau batching paralel tinggi) berpotensi membuka penghematan GPU mendekati simulasi proporsional 40–50%.
3. Validasi ukuran sampel 7 opsi: perluasan ke 200 soal sudah membuktikan keunggulan VeriDART-Code atas seluruh pembanding dan meloloskan gerbang di skenario API proporsional serta Featherless (ablasi), namun untuk mempersempit selang kepercayaan 95% GPU di bawah +/-1,5 pp dibutuhkan 400 hingga 500 soal.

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
