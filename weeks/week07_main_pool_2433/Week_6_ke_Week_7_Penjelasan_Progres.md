# Progres Penelitian Week 6 ke Week 7

## LLM routing untuk tugas coding

**Pembaruan terakhir:** 11 November 2026  
**Tujuan:** bahan presentasi yang menjelaskan masalah, rancangan, hasil, dan pekerjaan lanjutan dari dasar.

> **Ringkasan status:** evaluasi utama Week 7 pada 2.433 task sudah selesai. Kontrol versi Qwen3-4B, uji thinking dengan batas token lebih panjang, serta pengukuran latensi request-level juga sudah selesai. Penghitungan ulang biaya API dan evaluasi router pada harga baru masih berjalan di Modal CPU, jadi angka biaya API terbaru belum final. Worker pertama berhenti sebelum menyimpan hasil; container baru mulai mencoba ulang sekitar 15:55 WIB.

## 1. Ringkasan singkat

Penelitian ini mencari cara memilih model bahasa yang tepat untuk setiap tugas pemrograman. Model besar biasanya lebih mampu, tetapi juga lebih mahal. Model kecil lebih murah, tetapi bisa gagal pada tugas tertentu. Sistem routing mencoba memilih model atau rangkaian model yang memberi kualitas baik dengan biaya lebih rendah.

Perubahan utama dari Week 6 ke Week 7:

1. Evaluasi bertambah dari **774 task** menjadi sampel utama **2.433 task terverifikasi**. Jumlah task per jenis dibatasi agar kelompok code reasoning yang besar tidak menguasai hasil.
2. Evaluasi utama menggunakan **3 model × 5 percobaan per task–model**, atau **36.495 keluaran**. Nilai tiap task–model dihitung dari rata-rata lima percobaan.
3. Data diperiksa untuk duplikasi dan kebocoran. Empat task yang seluruh full-test case-nya terlihat dalam prompt dikeluarkan; grouping cross-validation menjaga soal terkait tetap pada fold yang sama.
4. Router tuned mencapai **49,93% pass rate**, sedangkan Qwen3-8B mencapai **50,05%**. Selisihnya kecil dan belum jelas secara statistik. Pada estimasi GPU, router tuned sekitar **18% lebih murah**.
5. Kontrol versi Qwen3-4B menunjukkan versi Instruct-2507 unggul **7,28 poin persentase** atas versi dasar pada subset seimbang.
6. Truncation eksperimen utama di bawah 3% untuk semua model. Uji thinking 16k masih memiliki truncation 12,8%; rescue terarah 28k menurunkan truncation sampel gabungan menjadi 0,4%, tetapi belum menjadi sweep 28k untuk semua task.
7. P50/p95 latensi request-level selesai diukur dengan 100 request per model di A10G. Pengukuran biaya sample test dan analisis harga API terbaru masih menunggu laporan CPU Modal.

## 2. Dasar penelitian: masalah yang ingin diselesaikan

Untuk satu tugas coding, kita bisa memakai model kecil, menengah, atau besar. Setiap pilihan punya dua sisi:

- **Kualitas:** apakah kode yang dihasilkan lulus tes?
- **Biaya:** berapa banyak sumber daya atau uang yang dibutuhkan?

Kalau semua pertanyaan selalu dikirim ke model terbesar, kualitas bisa tinggi, tetapi biaya boros. Kalau semua pertanyaan selalu dikirim ke model termurah, biaya turun, tetapi lebih banyak tugas gagal. **LLM router** mencoba memilih model sesuai karakteristik pertanyaan.

Alur eksperimennya:

1. Ambil task dari benchmark coding.
2. Susun prompt dengan instruksi yang konsisten.
3. Jalankan beberapa model pada task yang sama.
4. Jalankan kode hasil model melalui sample test dan full test.
5. Catat kelulusan, token, latency, dan biaya.
6. Evaluasi router dari data hasil tadi.
7. Bandingkan kualitas dan biaya router dengan baseline, misalnya selalu memakai model terkuat.

Penelitian ini tidak melatih model dari nol. Fokusnya adalah **memilih model saat inferensi** berdasarkan bukti kinerja per task.

## 3. Istilah dasar

| Istilah | Arti sederhana |
|---|---|
| **Task** | Satu soal pemrograman dari benchmark. |
| **Run** | Satu percobaan model untuk menjawab satu task. Model dapat memberi jawaban berbeda antar percobaan. |
| **Pass rate** | Proporsi task yang jawabannya lulus full test. Angka utama dirata-ratakan dari lima run untuk setiap pasangan task–model. |
| **Sample test** | Tes cepat atau contoh tes untuk memeriksa jawaban. Kadang hanya memeriksa format. |
| **Full test** | Seluruh tes resmi benchmark, termasuk kasus tersembunyi yang tidak ditampilkan kepada model. Ini menjadi ukuran kualitas utama. |
| **Truncation** | Jawaban berhenti karena batas token tercapai sebelum solusi selesai. Jawaban terpotong sering gagal, sehingga truncation tinggi dapat membuat kemampuan model tampak lebih rendah. |
| **Token** | Unit teks yang diproses model. Prompt dan jawaban sama-sama memakai token. |
| **Direct routing** | Router langsung memilih satu model untuk menjawab task. |
| **Cascade** | Task dicoba dahulu dengan model kecil, lalu diteruskan ke model besar jika hasil awal kurang meyakinkan. |
| **Oracle** | Batas atas teoritis: pilihan terbaik ditentukan setelah hasil model untuk task itu diketahui. Sistem nyata tidak mengetahui hasil ini sebelumnya. |
| **P50 / P95 latency** | P50 adalah waktu tengah dari request; P95 adalah waktu yang mencakup 95% request. P95 memperlihatkan request yang lambat. |
| **Paired bootstrap** | Cara menghitung ketidakpastian dengan mengambil ulang task secara berpasangan, sehingga dua kebijakan dibandingkan pada task yang sama. |
| **Grouped cross-validation** | Pembagian data latih/uji yang menjaga soal terkait tetap di fold yang sama agar hasil uji tidak bocor. |
| **λ (lambda)** | Pengali biaya di skor keputusan. Contohnya Q − λC: kualitas prediksi dikurangi penalti biaya. λ lebih tinggi berarti biaya lebih diperhatikan. |

## 4. Titik awal: apa yang ditemukan di Week 6?

Week 6 menindaklanjuti analisis Week 5 pada **774 task**, **5 model**, dan **5 run**, total 19.350 jawaban. Modelnya mencakup Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Phi-4-mini, dan Qwen3.8-27B.

Temuan penting Week 6:

- Masalah truncation yang dikhawatirkan memang nyata. Pada soal algoritma, **49,7% jawaban Qwen3.8-27B terpotong** dan **31,3% jawaban Qwen3-4B terpotong**. Jawaban terpotong hampir selalu gagal full test.
- Penyebabnya berbeda antar model. Model kecil cenderung mengulang teks; Qwen3.8-27B dapat menghabiskan batas token untuk penalaran sebelum menulis kode.
- Cara menghitung biaya mengubah kesimpulan. Cascade 4B→27B tampak menghemat sekitar **9%** pada estimasi GPU dan **25%** pada estimasi API.
- Smoke test baru memakai **50 task dan satu run**. Thinking menaikkan pass rate Qwen3-8B dari 44% ke 64%, dan Qwen3.8-27B dari 52% ke 68%. Namun, sampel itu terlalu kecil untuk kesimpulan akhir. Batas keluaran 8.192 token juga belum cukup untuk sebagian jawaban thinking.

Jadi, Week 6 berhasil menunjukkan masalah pada evaluasi lama. Namun, truncation, sampel kecil, dan harga API dari beberapa sumber membuat hasilnya belum cukup kuat sebagai kesimpulan utama.

## 5. Perubahan rancangan di Week 7

### 5.1 Memperbesar dan menyeimbangkan data

Pool awal berisi **3.355 task**. Setelah lima duplikat data dihapus dan empat task yang seluruh full-test case-nya terlihat dalam prompt dikeluarkan, tersisa **3.346 task layak**.

Data lalu diberi batas maksimum **800 task per jenis**. Ini mencegah CRUXEval/code reasoning mendominasi hanya karena jumlahnya paling besar.

| Jenis tugas | Task layak | Dipakai pada eksperimen utama |
|---|---:|---:|
| Algoritma | 133 | 133 |
| Perbaikan bug | 160 | 160 |
| Penalaran kode | 1.587 | 800 |
| Sains data | 926 | 800 |
| Penulisan fungsi | 540 | 540 |
| **Total** | **3.346** | **2.433** |

Artinya, eksperimen utama memakai semua task layak dari tiga kelompok kecil dan mengambil sampel 800 untuk code reasoning serta data science. Angka 2.433 bukan seluruh pool; ini sampling terkontrol.

### 5.2 Memeriksa sample test dan kebocoran

Audit memeriksa apa yang model lihat di prompt dan tes apa yang dijalankan.

| Dataset / kelompok | Sample test | Catatan |
|---|---|---|
| CRUXEval-I | Memastikan ARGS berupa literal Python yang bisa dibaca. | Pemeriksaan format, bukan bukti jawaban benar. |
| CRUXEval-O | Memastikan ANSWER berupa literal Python yang bisa dibaca. | Pemeriksaan format, bukan bukti jawaban benar. |
| DS-1000 | Memastikan respons berisi kode yang tidak kosong. | Pemeriksaan dangkal; grouping memakai perturbation_origin_id. |
| HumanEval+ | Contoh docstring atau beberapa input awal. | Full test juga mencakup kasus yang tidak tampak di prompt. |
| HumanEvalFix | example_test yang ditampilkan di prompt. | Tiga task yang seluruh full test-nya terlihat dikeluarkan; 160 task lain memiliki hidden case. |
| LiveCodeBench | Contoh input/output publik. | Satu task all-visible dikeluarkan; task lain memiliki hidden case. |
| MBPP+ | Tes asli MBPP; prompt memperlihatkan tes awal. | Tes tambahan benchmark membantu menguji kasus lain. |

Grouping mencegah soal terkait muncul sekaligus pada data latih dan data uji: pasangan CRUXEval-I/O dan HumanEval+/HumanEvalFix dikelompokkan menurut sumber soal, sedangkan DS-1000 menggunakan perturbation_origin_id. Audit melaporkan tidak ada group yang menyeberangi fold.

**Catatan presentasi:** sample test tidak sama kuatnya di semua dataset. Pada CRUXEval dan DS-1000, sample test terutama memeriksa format. Klaim kualitas utama harus menggunakan **full test**, bukan sample test.

### 5.3 Mengunci model dan revisinya

Eksperimen utama memakai tiga model di Modal A10G:

| Model | Hugging Face repo | Revision |
|---|---|---|
| Qwen3-1.7B | Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e |
| Qwen3-4B Instruct-2507 | Qwen/Qwen3-4B-Instruct-2507 | cdbee75f17c01a7cc42f958dc650907174af0554 |
| Qwen3-8B | Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |

Setelan eksperimen utama: temperature 0,7; top-p 0,8; top-k 20; maksimum keluaran 8.192 token; thinking dimatikan. Repo dan revision dicatat agar percobaan berikutnya memakai bobot model yang sama.

Matriks utama mencakup **2.433 task × 3 model × 5 run = 36.495 keluaran**.

## 6. Hasil utama Week 7

Pass rate dihitung per task setelah lima run dirata-ratakan. CI 95% dihitung dengan bootstrap per task. Biaya pada tabel adalah estimasi GPU per 1.000 task; angka ini bukan invoice Modal dan tidak mencakup seluruh biaya CPU/memori container.

### Perbandingan model

| Model | Pass rate rata-rata | Estimasi GPU per 1.000 task |
|---|---:|---:|
| Qwen3-1.7B | 30,10% | $0,038 |
| Qwen3-4B-Instruct-2507 | 43,45% | $0,196 |
| Qwen3-8B | 50,05% | $0,196 |

### Perbandingan kebijakan

| Kebijakan | Pass rate | CI 95% | Estimasi GPU per 1.000 task |
|---|---:|---:|---:|
| Selalu model termurah (Qwen3-1.7B) | 30,10% | 28,43–31,92% | $0,038 |
| Router λ | 48,67% | 46,89–50,51% | $0,112 |
| Router tuned | 49,93% | 48,13–51,79% | $0,161 |
| Model terkuat (Qwen3-8B) | 50,05% | 48,17–52,03% | $0,196 |
| Oracle, batas atas | 60,85% | 59,07–62,68% | $0,050 |

Cara membaca hasil:

- **Router tuned hampir menyamai model terkuat.** Selisihnya sekitar −0,12 poin persentase; CI berpasangan −1,13 sampai +0,83. Rentang ini mencakup nol, jadi belum terlihat perbedaan kualitas yang jelas.
- **Router tuned menghemat sekitar 18% biaya GPU** dibanding memakai Qwen3-8B untuk setiap task.
- **Router λ lebih hemat lagi**, sekitar 43% dibanding Qwen3-8B, tetapi kualitasnya turun sekitar 1,38 poin persentase.
- Model termurah menunjukkan bahwa biaya rendah saja tidak cukup: pass rate-nya sekitar 30%.
- Oracle bukan kebijakan yang dapat dipakai langsung. Oracle mengetahui model mana yang lulus setelah semua hasil dan full test dilihat. Angkanya hanya menunjukkan ruang peningkatan teoritis.

Hasil ini lebih kuat daripada pilot kecil karena jumlah task lebih besar, tiap pasangan task–model memiliki lima run, dan perbandingan dilakukan pada task yang sama.

## 7. Kontrol versi Qwen3-4B

Di hasil Week 7, 4B Instruct-2507 tampak mengungguli 8B. Itu belum tentu efek ukuran karena versi 4B adalah rilis instruct yang lebih baru. Kontrol versi dilakukan pada **250 task seimbang** (50 per jenis), lima run tiap versi:

| Model 4B | Pass rate |
|---|---:|
| Qwen3-4B-Instruct-2507 | 52,56% |
| Qwen3-4B dasar | 45,28% |
| **Selisih Instruct-2507 − dasar** | **+7,28 poin persentase** |

Paired bootstrap 10.000 resample menghasilkan CI 95% **+2,08 sampai +12,56 poin**. Pada subset ini, versi Instruct-2507 memang memberi hasil lebih tinggi. Maka perbandingan utama 4B vs 8B perlu dibaca sebagai perbandingan **model sekaligus versi**, bukan eksperimen murni tentang jumlah parameter.

Revision model dasar adalah Qwen/Qwen3-4B, commit 1cfa9a7208912126459214e8b04321603b3df60c; revision Instruct-2507 tercantum di tabel model.

## 8. Thinking dan truncation dengan batas token lebih panjang

### 8.1 Batas truncation eksperimen utama

Di eksperimen utama, semua model berada di bawah ambang 3%:

| Model | Keluaran terpotong | Persentase |
|---|---:|---:|
| Qwen3-1.7B | 99 dari 12.165 | 0,81% |
| Qwen3-4B-Instruct-2507 | 159 dari 12.165 | 1,31% |
| Qwen3-8B | 75 dari 12.165 | 0,62% |

### 8.2 Uji thinking 16k dan rescue 28k

Uji thinking memakai Qwen3-1.7B-think pada **250 task seimbang**, satu run per task, maksimum 16.384 token keluaran:

- Pass rate full test: **45,2%**.
- Rata-rata keluaran: **5.754 token**.
- **32 dari 250 jawaban (12,8%)** masih mencapai batas; truncation paling besar pada soal algoritma, yaitu 52%.

Sebanyak 32 task yang terpotong dicoba ulang dengan maksimum **28.672 token keluaran**. Batas ini menyisakan ruang prompt dalam konteks 32k. Pada rescue:

- **1 dari 32** jawaban masih mencapai batas.
- Rata-rata keluaran sekitar 17.929 token.
- Jika 32 hasil lama diganti dengan hasil rescue, truncation pada sampel 250 task menjadi **1 dari 250 (0,4%)**.

Ini **rescue terarah pada task yang gagal di 16k**, bukan percobaan 28k lengkap pada semua 250 task atau seluruh dataset. Pass rate rescue tidak boleh disebut pass rate benchmark penuh.

## 9. Latensi request-level dan pilihan GPU

Latensi diukur di A10G secara berurutan: lima warm-up request, lalu 100 request terukur per model, concurrency 1. Waktu load model dicatat terpisah; P50/P95 di bawah adalah waktu request setelah model siap.

| Model | Waktu load | P50 request | P95 request |
|---|---:|---:|---:|
| Qwen3-1.7B | 127,16 dtk | 577 ms | 3.902 ms |
| Qwen3-4B-Instruct-2507 | 66,45 dtk | 2.174 ms | 46.232 ms |
| Qwen3-8B | 70,90 dtk | 1.639 ms | 16.708 ms |

P95 jauh di atas P50 karena sebagian task menghasilkan jawaban panjang; beberapa keluaran mencapai batas token. Angka ini berasal dari satu sampel prompt dan concurrency 1, bukan jaminan latensi produksi paralel.

Perbandingan A10G dan L40S memakai 50 prompt seimbang:

- Qwen3-4B di L40S sekitar **1,18× lebih cepat**, tetapi biaya komputasi total sekitar **1,35×** biaya A10G.
- Qwen3-8B di L40S sekitar **1,35× lebih cepat**, tetapi biaya total sekitar **1,18×**.

L40S lebih cepat, tetapi tidak lebih murah pada beban ini. Run utama diteruskan di A10G. PC A30 MCI tidak dipakai: batas RAM sistem 4 GiB lebih rendah daripada permintaan worker vLLM 16 GiB.

## 10. Baseline routing dan pilihan direct/cascade

Selain membandingkan router dengan satu model, eksperimen menjalankan baseline lokal yang meniru pendekatan **AvengersPro** dari LLMRouterBench.

| Baseline lokal | Pass rate | Biaya per task pada file hasil |
|---|---:|---:|
| AvengersPro balance | 49,58% | $0,000136 |
| AvengersPro quality | 50,13% | $0,000200 |

**Batas penting:** ini adapter/reimplementasi lokal bergaya AvengersPro. Paket dan seluruh baseline resmi LLMRouterBench belum diintegrasikan dan diverifikasi. Angka biaya baseline perlu diselaraskan dengan harga API terbaru sebelum dianggap final.

Kebijakan lanjutan memberi router dua opsi:

1. **Direct:** pilih satu model untuk menjawab.
2. **Cascade:** coba model kecil dulu; bila kualitas diperkirakan kurang atau tes awal gagal, eskalasi ke model lebih besar.

Skor keputusan adalah **Q − λC**: Q adalah kualitas yang diperkirakan, C adalah biaya, dan λ mengatur seberapa berat biaya diperhitungkan. Kode kebijakan gabungan sudah ada di pipeline. Namun, laporan terbaru yang mengoptimalkan kebijakan memakai harga API Featherless untuk matriks utama masih dihitung, jadi angkanya belum final.

## 11. Harga API, biaya sample test, dan billing Modal

Draft Week 7 menggunakan harga **DeepInfra proxy bertanggal 10 November 2026**. Tarif berasal dari model Qwen3.5 sebagai proxy untuk model Qwen3 yang diuji, bukan harga persis repo yang dijalankan. Draft memperkirakan router tuned $0,051 per 1.000 task dan Qwen3-8B $0,041; angka ini sementara. Router saat itu juga masih dioptimalkan berdasarkan biaya GPU, bukan harga API.

Tindak lanjut memakai satu sumber harga, **Featherless dengan snapshot 11 November 2026**, lalu menghitung ulang kurva harga, cascade, dan kebijakan Q − λC. Eksekusi sample test juga diukur untuk menghitung waktu dan biaya per task, lalu dibandingkan dengan billing Modal. **Per 15:55 WIB, 11 November, worker CPU pertama berhenti sebelum menulis CSV final dan container baru sedang mencoba ulang; belum ada CSV hasil**, sehingga biaya API terbaru dan biaya sample test belum boleh dipresentasikan sebagai hasil final. Percobaan ulang ini dapat memperpanjang waktu penyelesaian.

Status billing Modal pada pembaruan tersebut:

- Profil: riset-kp.
- Pemakaian November pada billing report terbaru: **$24,57**.
- Ambang pemantauan: **$30**.
- Angka itu adalah pemakaian seluruh profil bulan ini, bukan biaya eksperimen ini saja.
- Probe GPU latensi selesai dan container A10G dihentikan. Hanya container CPU untuk analisis biaya/router yang masih aktif. Container pertama berhenti sebelum menyimpan laporan; container baru mulai ulang pukul 15:55:28 WIB. Tarif worker CPU sebelumnya sekitar $0,60 per jam, sehingga pantau billing lagi selama retry.

Periksa billing lagi sebelum presentasi. Jangan menyebut $24,49 sebagai biaya final eksperimen.

## 12. Status masukan Mas Kurnia

| Masukan | Status per 11 November 2026 |
|---|---|
| Gunakan task terverifikasi dengan batas per jenis. | **Diterapkan dengan cap.** Pool layak 3.346; sampel utama 2.433, maksimum 800 per jenis besar. |
| Audit leakage, grouping, dan sample test. | **Audit dan penyaringan diterapkan.** Empat all-visible task dikeluarkan; grouping fold dan sample test didokumentasikan. Sample test CRUXEval/DS-1000 tetap dangkal, sehingga full test menjadi ukuran kualitas utama. |
| Cantumkan repo/revision; kendalikan versi 4B; perbaiki truncation; uji thinking 16k–32k. | **Sebagian besar dicoba.** Repo/revision tercatat; kontrol 4B selesai; truncation main <3%; uji thinking 16k dan rescue 28k selesai pada subset. Full 28k sweep belum dilakukan. |
| Harga API satu sumber bertanggal, rasio harga, latency, biaya sample test, dan billing. | **Sebagian.** Latensi p50/p95 selesai. Repricing Featherless, analisis ulang router, biaya sample test, dan pencocokan billing masih berjalan. |
| Analisis per task, rata-rata lima run, paired bootstrap. | **Diterapkan** pada eksperimen utama. Lima run dirata-ratakan untuk task–model; ketidakpastian dihitung pada unit task dan dibandingkan berpasangan. |
| Oracle dari rata-rata pass per task–model. | **Diterapkan** memakai rata-rata lima run, bukan satu run acak. |
| Direct/cascade dengan Q − λC. | **Kode ada; evaluasi ulang harga API matriks utama belum selesai.** |
| Baseline LLMRouterBench. | **Baseline AvengersPro-style lokal sudah dijalankan; integrasi resmi framework upstream belum selesai.** |

## 13. Batasan yang perlu disebut

1. Eksperimen utama memakai 2.433 dari 3.346 task layak. Cap per jenis memperbaiki keseimbangan, tetapi hasilnya bukan hasil seluruh pool.
2. Kontrol 4B memakai 250 task; hasilnya mendukung adanya efek versi, tetapi tetap perlu dibaca sesuai ukuran subset.
3. Uji thinking 16k hanya satu run per task. Rescue 28k hanya mengulang 32 task yang sebelumnya terpotong.
4. P95 dipengaruhi panjang output dan diuji pada concurrency 1; perlu pengujian lain untuk klaim produksi.
5. Sample test CRUXEval dan DS-1000 terutama memeriksa format. Kualitas akhir harus dilaporkan dari full test.
6. Harga API di draft Week 7 adalah proxy. Repricing Featherless masih menunggu hasil akhir.
7. Baseline LLMRouterBench saat ini meniru AvengersPro secara lokal, bukan integrasi upstream penuh.
8. Billing bulanan adalah total profil dan mencakup penggunaan sebelumnya, bukan biaya eksperimen Week 7 saja.

## 14. Alur presentasi yang disarankan

1. **Masalah:** satu model tidak selalu efisien untuk semua coding task.
2. **Pelajaran Week 6:** sampel 774 task dan output terpotong membuat hasil lama belum stabil.
3. **Perbaikan data:** audit 3.355 task awal, buang duplikat dan task bocor, cap 800 per jenis sehingga 2.433 task masuk matriks.
4. **Desain eksperimen:** tiga model, lima run, full test, grouped cross-validation, paired bootstrap.
5. **Hasil utama:** router tuned hampir menyamai Qwen3-8B dan menurunkan estimasi biaya GPU sekitar 18%.
6. **Kontrol model:** versi 4B Instruct-2507 memberi hasil lebih baik dari 4B dasar pada subset seimbang.
7. **Truncation dan latency:** main <3% truncation; thinking perlu ruang lebih besar; p50/p95 request sudah tersedia.
8. **Biaya dan router lanjutan:** harga API Featherless, sample test, direct/cascade, dan baseline resmi masih perlu dituntaskan.
9. **Batasan dan rencana:** jelaskan kualitas sample test, subset task, dan harga proxy.

### Contoh pembuka lisan

> “Tujuan penelitian saya adalah menurunkan biaya penggunaan model coding tanpa kehilangan terlalu banyak kualitas. Week 6 menunjukkan bahwa hasil lama dipengaruhi truncation dan perbedaan cara menghitung biaya. Di Week 7, evaluasi diperbesar menjadi 2.433 task yang sudah diaudit, lima percobaan per model, lalu router dibandingkan dengan Qwen3-8B. Router tuned hampir menyamai kualitas model terkuat dan lebih murah pada estimasi GPU. Saya juga mengontrol versi Qwen3-4B dan mengukur p50/p95 request. Penghitungan biaya API serta biaya sample test masih dituntaskan, jadi angka API terbaru belum saya klaim final.”

## 15. Langkah berikutnya

1. Selesaikan worker CPU Modal untuk menghasilkan tabel harga Featherless, kurva rasio harga, kebijakan direct/cascade, dan biaya eksekusi sample test.
2. Cocokkan estimasi dengan billing Modal setelah laporan selesai; bedakan biaya eksperimen dari total profil bulanan.
3. Perbarui grafik dan narasi biaya dengan satu snapshot harga dan tanggal yang jelas.
4. Bila waktu dan anggaran memungkinkan, integrasikan paket upstream LLMRouterBench dan bandingkan dengan adapter AvengersPro lokal.
5. Lakukan pemeriksaan manual terakhir terhadap kasus leakage dan dokumentasikan bahwa task yang dipakai masih memiliki hidden full-test case.

## 16. Sumber lokal

- [Laporan Week 6](Update_LLM_Routing_Week6.docx)
- [Laporan Week 7](Update_LLM_Routing_Week7.docx)
- [Tindak lanjut masukan mentor](Hasil_Feedback_Mentor.md)
- [Ringkasan pemilihan task](runs/kurnia_modal/data_selection.md)
- [Audit dataset, sample test, leakage, dan grouping](runs/kurnia_modal/data_audit.md)
- [Hasil utama Week 7](runs/kurnia_modal/main/summary.csv)
- [Bootstrap hasil utama](runs/kurnia_modal/main/bootstrap.csv)
- [Perbandingan berpasangan router tuned](runs/kurnia_modal/main/paired_tuned.csv)
- [Baseline AvengersPro-style](runs/kurnia_modal/main/llmrouterbench_baseline_summary.csv)
- [Kontrol versi Qwen3-4B](runs/kurnia_modal/version_control/paired_bootstrap_model_versions.csv)
- [Truncation kontrol versi](runs/kurnia_modal/version_control/truncation.csv)
- [Uji thinking 16k](runs/kurnia_modal/thinking_16k_balanced250/truncation.csv)
- [Probe GPU A10G vs L40S](runs/kurnia_modal/gpu_probe/summary.csv)
- [Latensi request-level](runs/kurnia_modal/main/latency_probe/summary.csv)
