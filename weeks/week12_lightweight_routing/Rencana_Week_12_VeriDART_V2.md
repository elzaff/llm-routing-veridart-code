# Week 12 — VeriDART-V2: kapan perlu meminta jawaban kedua?

**Keputusan: pertahankan 4B sebagai pilihan awal untuk tugas yang bisa diuji, tetapi buka pilihan mode kedua untuk fragmen kode yang tidak punya tes fungsional.** Mengubah ambang eskalasi ke 8B Think saja tidak cukup untuk mencapai 80% pada keluaran yang kita punya. Prioritas pertama adalah memperbaiki pembanding dan memisahkan sinyal publik dari hasil tes akhir.

Catatan sebelum pelatihan. Hasil pelaksanaan ada di [laporan V2](Laporan_Week_12.md) dan [eksperimen hibrida](Riset_Week_12_Hybrid.md). Keduanya belum mengganti layanan.

## 1. Sasaran dan batas yang benar-benar terukur

Acuan historis: [VeriDART γ=0,02](../week09_10_veridart_and_200x3x7/results/week10_leaderboard_200x3x7.csv), harga API simulasi `api_scale_1x_3x_10x`, 458/600 (76,33%), $5,409 per 1.000 permintaan. Acuan kedua: aturan eksploratif `contract` dari [riset awal](Riset_Week_12.md), selanjutnya disebut **V0**. V0 mencetak 462/600 (77,00%), $4,888. Selisihnya +0,67 poin persentase (pp), IK bootstrap berpasangan 95% [−1,30; +2,63]. Pada 188 dari 200 soal, jumlah benar keduanya sama. V0 unggul pada tujuh soal dan kalah pada lima. Ini bukan bukti kemenangan.

### Berapa banyak jawaban benar yang tersedia?

Saya pasangkan hasil per `(task_id, run_id)` di [grid 200 × 3 × 7](../../runs/week9/pilot_200x3x7/). Angka di bawah menjawab pertanyaan hipotetis: jika pemilih sudah tahu hasil tes akhir, berapa kali setidaknya satu kandidat benar? Angka ini mengabaikan harga, keterbatasan fitur, dan batas dua panggilan bila menu lebih besar. **Tidak satu pun baris oracle adalah hasil router siap pakai.**

| Kandidat yang boleh dilihat oracle | Benar maksimal pada pasangan ini | Akurasi | Tambahan terhadap V0 |
|---|---:|---:|---:|
| Model awal V0 atau 8B Think | 469/600 | 78,17% | 7 |
| 4B Instruct, 4B Think, 8B Think | 481/600 | 80,17% | 19 |
| Tiga di atas + 8B tanpa thinking | 487/600 | 81,17% | 25 |
| Semua tujuh model/mode pada indeks ulangan yang sama | 492/600 | 82,00% | 30 |
| Semua tujuh × tiga ulangan, satu sukses cukup untuk seluruh soal | 169/200 | 84,50% | Beda unit, tidak bisa dibandingkan langsung |

**80% membutuhkan 480/600**, tambahan bersih 18 dari V0. Pada menu empat mode berarti harus menangkap setidaknya 18 dari 25 peluang tanpa kehilangan jawaban benar lain. Untuk 82% harus menangkap semua 30 peluang dari tujuh mode pada pasangan ini. Jadi 80% target ambisius; 82% bukan janji. Jika target harus dicapai, jangan menghabiskan waktu berminggu-minggu menyetel bobot pada kumpulan yang sama.

**Jangan salah baca 81,17%.** Angka lama 487/600 memilih satu dari tujuh model per soal dengan melihat rerata tiga hasil tes akhir. Angka empat mode di atas memilih per ulangan. Kebetulan sama, definisinya berbeda. Saat dua pengulangan dipakai memilih model dan pengulangan ketiga untuk menilai, rata-rata tiga rotasi hanya 75,90% bila seri dirata-ratakan. Jika seri diputuskan dengan urutan 8B Think, 4B Think, 4B Instruct lalu sisa urutan arsip, hasilnya 78,17%. Itu pemeriksaan kestabilan dengan informasi istimewa, bukan estimasi produksi.

Sebagai uji sensitivitas, anggap sampel antarmodel independen dan hitung `1 − ∏(1 − proporsi_lulus_model)` per soal. Cakupan empat mode turun ke 80,92%, tujuh mode ke 81,75%. Untuk dua panggilan saja, 4B Think + 8B Think mencakup 78,78%, sedangkan dua jawaban 8B Think dari ulangan berbeda mencakup 78,67%. Selisih kecil ini menuntut pembanding retry model yang sama, bukan hanya pembanding satu panggilan.

## 2. Di mana kesalahannya?

| Kelompok | V0 salah | Bisa diselamatkan dalam empat mode | Dalam tujuh mode | Soal yang gagal di seluruh 21 keluaran |
|---|---:|---:|---:|---:|
| Algoritma | 43 | 2 | 4 | 11 |
| Perbaikan bug | 18 | 3 | 3 | 5 |
| Penalaran kode | 16 | 2 | 2 | 4 |
| Data science | 37 | 17 | 17 | 5 |
| Penulisan fungsi | 24 | 1 | 4 | 6 |
| **Total** | **138** | **25** | **30** | **31** |

**Data science menyumbang 17 dari 25 peluang empat mode.** V0 selalu memakai 8B Think di sini. Menggantinya tanpa syarat dengan 4B Think memberi 10 perbaikan tetapi merusak 27 jawaban; 8B non-thinking juga memberi 10 perbaikan tetapi merusak 31. Menambah 8B non-thinking untuk seluruh 120 kasus DS hanya menambah $0,045 per 1.000 permintaan pada distribusi pilot, dibanding $0,306 untuk menambah 4B Think. Harga itu belum termasuk verifikasi, latensi, atau pergantian model. Ini alasan menguji 8B non-thinking sebagai kandidat kedua, bukan alasan mengganti semua jawaban.

**Kemenangan semu yang perlu dihindari:** seluruh keunggulan VeriDART lama atas V0 di DS berasal dari dua soal: `ds1000/653` (+3) dan `ds1000/440` (+1). Dalam pemeriksaan eksploratif, mencoba 8B non-thinking dahulu hanya bila tersedia penanda `# SOLUTION START` lalu memakai 8B Think bila dry-run gagal menghasilkan 465/600 (77,50%; $4,838). Seluruh +3 berasal dari `/653`. Kelima soal berpenanda semuanya Matplotlib. Jangan memasukkan aturan ini ke produksi atau mengklaimnya sebagai peningkatan yang menyeluruh.

**Untuk perbaikan bug, pertahankan eskalasi yang sudah bekerja.** Dari 44 draf yang ditolak, 8B Think menyelesaikan 35. Pada 41 draf algoritma yang ditolak, 8B Think hanya menyelesaikan lima dan menyerap $1,618 dari biaya total $4,888 per 1.000 permintaan. Di cabang algoritma, prediksi apakah model lain bisa membantu lebih penting daripada sekadar menemukan draf yang salah.

### Konfirmasi terpisah dari Week 11

[Data RTX 5090](../week11_thinking_budget/per_run.csv), 40 soal algoritma × tiga ulangan, BF16 pada perangkat sama. Simulasi menggunakan satu jawaban 4B Think lalu 8B Think pada batas yang sama hanya jika `finish_reason=length`. Hitung kedua durasi jika beralih.

| Kebijakan | Lulus / 120 | Detik aktif rata-rata / permintaan |
|---|---:|---:|
| 4B Think 16.384 | 74 | 152,77 |
| 4B 16.384 → 8B bila terpotong | 75 | 256,81 |
| 4B Think 24.576 | 77 | 182,86 |
| 4B 24.576 → 8B bila terpotong | 79 | 245,53 |

Pada batas 16.384, **35 dari 39** kasus 4B terpotong juga terpotong di 8B. Melanjutkan 4B ke 24.576 lebih akurat sekaligus lebih cepat daripada memulai ulang di 8B 16.384 pada sampel ini. Di 24.576, ganti model membeli dua jawaban tambahan dengan sekitar 34% waktu aktif ekstra. Jangan otomatis mengeskalasi semua truncation. Jangan mencampur angka MCI dengan skor/biaya Modal. Cache tidak mengukur efek memaksa model berhenti berpikir lebih dini atau memperbaiki jawaban dengan pesan error.

## 3. Audit bug dan risiko, berurutan menurut dampak

| Prioritas | Temuan terverifikasi | Tindakan sebelum mengklaim peningkatan |
|---|---|---|
| P0 | **Label tes akhir tersimpan dalam kolom yang kelihatan aman.** [execution.py:165–192](../../pipeline/execution.py#L165) menggabungkan error publik dan tersembunyi. Setelah awalan truncation dihapus, `error` tidak kosong pada 971/971 keluaran pilot yang lulus sampel tetapi gagal tes akhir, kosong pada 2.179/2.179 yang lulus keduanya. `passed_tests` sama dengan target biner pada 40.695 baris. | Gunakan daftar fitur yang diizinkan. Larang `error`, `passed_tests`, `tests`, `reference_solution`, label akhir, identitas dataset, serta total durasi/biaya kandidat masa depan. Ini **risiko**, bukan tuduhan bahwa V0 membaca label. Ubah semua kolom terlarang saat prediksi; keputusan harus tetap identik. |
| P0 | **Verifier melihat draf kedua tanpa selalu membayarnya.** [week9_veridart.py:298–318, 361–368, 451–518](../../pipeline/week9_veridart.py#L298). Arsip API memakai 89 `cas1` dan 83 `cas3`. Jika tetap mempertahankan keputusan dan menagih hanya partner tahap pertama pada semua jalur itu, biaya bertambah $0,375/1.000 menjadi $5,785. | Itu skenario akuntansi, bukan harga pembanding terkoreksi. Latih ulang satu-draf tanpa fitur partner; untuk dua draf, bayar semua draf sebelum membaca kesepakatan. `dart2` harus bisa memilih draf kedua. Pertahankan arsip sebagai pembanding historis terpisah. |
| P0 | **ID grup DS-1000 bertabrakan lintas pustaka.** [adapters.py:383–391](../../pipeline/adapters.py#L383) hanya memakai nomor asal. Rekaman resmi [Pandas 42/43](https://datasets-server.huggingface.co/rows?dataset=xlangai%2FDS-1000&config=default&split=test&offset=42&length=2) dan [Matplotlib 553/554](https://datasets-server.huggingface.co/rows?dataset=xlangai%2FDS-1000&config=default&split=test&offset=553&length=2) sama-sama memakai origin 42. Dari 211 grup lama, 112 mencakup beberapa pustaka. | Kunci `(library, perturbation_origin_id)` menghasilkan 402 grup DS tanpa dua baris `Origin` di grup sama; 44 grup tidak memiliki baris asli dalam subset. Ini **penggabungan berlebih**, bukan bukti kebocoran. Terapkan kunci yang sama ke pemisahan, deduplikasi, dan bootstrap. Jangan timpa arsip. |
| P0 | **Kalibrasi dan pelaporan salah sasaran.** [week9_veridart.py:378–422](../../pipeline/week9_veridart.py#L378) memisah per baris, melatih ulang setelah kalibrasi, membatasi kuantil, dan cabang satu kelas memakai rerata seluruh `sub`. [Baris 801](../../pipeline/week9_veridart.py#L801) merata-ratakan rasio per soal. | Bekukan verifier sebelum kalibrasi pada grup berbeda. Hanya statistik latih untuk kasus satu kelas. Bedakan `P(terima | salah)` dari `P(salah | terima)`; laporkan pembilang, penyebut, dan cakupan. Jangan klaim jaminan conformal. Pilih acuan biaya dari data latih atau patok 8B Think sejak awal. |
| P1 | **DS dry-run tanpa setup.** [week9_veridart.py:107–116](../../pipeline/week9_veridart.py#L107) hanya menemukan setup di 5/40 soal. Pencocokan hash ke cache mencakup 840 keluaran. Pada 35 soal lainnya, 287 jawaban benar mendapat dry-run gagal. Hanya 5 dari 66 dry-run yang lolos tanpa setup ternyata benar. | Status `tidak tersedia` berbeda dari `gagal`. Jalur utama tanpa dry-run lama. Uji sinyal statis dari kontrak publik: nama yang harus diisi, referensi variabel, bentuk potongan dan validitas sintaks. Jika nanti menguji eksekusi, gunakan setup publik yang benar dan isolasi; jangan ambil konteks tes rahasia. |
| P1 | **Tes publik bukan selalu bagian tes akhir.** Bertentangan dengan [data_audit.py:112–121](../../pipeline/data_audit.py#L112), 24 keluaran pilot dan 62 keluaran utama lulus tes akhir tetapi gagal sampel. `mbpp_plus/87` menyumbang 21/24. Hanya satu assert ditampilkan ke model; pemeriksa memakai daftar lengkap. | Pisahkan profil dengan tes klien lengkap dan tanpa `test_list`. V0 turun 462→456 bila daftar tidak tersedia. Jika mensyaratkan tes akhir **dan** sampel fungsional, V0 459 dan 8B 444. Jangan mengubah label lama atau menganggap tanpa daftar sama dengan satu contoh. |
| P1 | **Ekstraksi dan pengujian bisa menutupi kualitas model.** [prompts.py:51–65](../../pipeline/prompts.py#L51) memilih blok terpanjang. Contoh `cruxeval_o/263` (4B, ulangan 0, arsip mentah lokal) memiliki literal akhir benar tetapi blok contoh dipilih. Dua fitur pendeteksi CRUX [week8_stage3.py](../../pipeline/week8_stage3.py#L65) nol pada 40/40 soal penalaran. `ds1000/874` di pool besar: 10/15 keluaran terkena `return` di luar fungsi. | Uji ekstraksi berbasis kontrak terpisah dari router. Cek indentasi fragmen, bukan hanya baris sebelumnya berakhir `:`. Perubahan ekstraksi memerlukan penilaian ulang semua pembanding yang terdampak; jangan kreditkan keberhasilan secara retrospektif. |
| P1 | **Timeout dan status bersama.** [execution.py](../../pipeline/execution.py#L165) menjalankan sampel dan tes akhir dalam satu proses dengan satu anggaran. LiveCodeBench memasukkan kasus publik lagi di tes akhir. Ada 31 timeout setelah sampel lulus dari 75 kegagalan akhir jenis ini di pilot LCB. | Tandai untuk audit, jangan ubah menjadi benar. Hasil cache tidak bisa memisahkan solusi lambat dari pengaruh anggaran bersama. Tidak ada penilaian ulang mahal di eksperimen inti. |

### Uji transfer yang tidak menggandakan soal

Pada 2.433 soal non-thinking, membuang 200 ID saja tidak cukup. Grup lama menyisakan 1.953 soal. Kunci DS yang diperbaiki menyisakan **2.095 soal / 1.479 grup** setelah mengeluarkan semua grup pilot. Uji sederhana pada 10.475 keputusan: 8B non-thinking 49,01% ($0,262), 4B Instruct bila ada tes lalu 8B bila gagal 50,90% ($0,273). Lebih akurat tetapi lebih mahal. Data ini pernah dianalisis, bukan holdout baru. Jangan campur dengan tujuh mode thinking atau mengutip hasil ini sebagai skor V2.

## 4. Tambahan riset dan keputusan desain

Landasan lama tetap berlaku: [SWE-Router](https://arxiv.org/abs/2607.00053) membeli observasi sebelum memilih; [CodeRescue](https://arxiv.org/abs/2607.19338) membedakan tindakan pemulihan; [Signed Rescue Routing](https://arxiv.org/abs/2609.07786) memisahkan perbaikan dan kerusakan. Dari produk, pakai ambang selisih kualitas seperti [Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-routing.html) dan penyaringan kandidat yang tersedia seperti [Copilot Auto](https://docs.github.com/en/copilot/concepts/models/auto-model-selection). Tidak ada bukti publik bahwa ambang mereka cocok untuk data ini.

| Sumber tambahan | Konsekuensi untuk V2 |
|---|---|
| [Lightweight Reranking, ACL 2024](https://aclanthology.org/2024.acl-long.376/), [diversitas solusi, Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.10/) | Pilih pasangan yang kesalahannya berbeda. Kemiripan dua jawaban bersifat simetris: Jaccard saja tidak bisa menentukan pemenang. Butuh sinyal berbeda per kandidat. Jangan membeli tiga draf hanya untuk voting. |
| [SWE-Gym, ICML 2025](https://proceedings.mlr.press/v267/pan25g.html), [Reflexion, NeurIPS 2023](https://proceedings.neurips.cc/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf) | Pisahkan cakupan kandidat dari kemampuan memilih. Pertahankan jawaban awal saat bukti untuk menggantinya lemah. Agen repositori dan perbaikan dengan umpan balik bukan padanan sampel independen. |
| [Think Less, Code Better, ACL SRW 2026](https://aclanthology.org/2026.acl-srw.13/), [Reasoning-Trace Overflow](https://arxiv.org/abs/2611.06095), [Elastic Reasoning](https://arxiv.org/abs/2505.05315) | Pisahkan mode berpikir, batas total, dan anggaran untuk menulis jawaban. Week 11 mengukur batas total saja. Jangan menyamakan perbandingan 4B Instruct-2507 vs 4B Original Think dengan efek thinking murni: checkpoint berbeda. Bandingkan mode dengan checkpoint sama dalam ablasi. |
| [Routing Oracle under Stochastic Decoding](https://arxiv.org/abs/2607.03436), [When Strong Reasoners Join the Pool](https://arxiv.org/abs/2611.04098) | Ukur efek jumlah sampel, pilihan model, dan pasangan indeks secara terpisah. Bandingkan dengan retry model sama. |
| [Opportunity Is Not Realizability](https://arxiv.org/abs/2608.08265), [Dynamic LLM Routers Are Often Misguided](https://arxiv.org/abs/2610.02762) | Bandingkan dengan campuran acak dua model pada harga setara, pilihan model ditetapkan di data latih. Selain biaya aktual, uji dengan biaya rata-rata per model dari data latih agar keuntungan dari keluaran pendek terlihat. |

Sumber arXiv di atas adalah prapublikasi kecuali ada publikasi yang disebut. Penelusuran tambahan memakai utilitas pencarian arXiv dan halaman penerbit. [Ketentuan akses arXiv](https://info.arxiv.org/help/api/index.html); periksa lisensi masing-masing naskah. Hasil paper lintas benchmark tidak dipakai sebagai prediksi besaran kenaikan kita.

## 5. Rancangan V2 yang dibekukan sebelum eksperimen

**Batas:** CPU lokal, maksimum dua thread, 30 menit komputasi setelah implementasi, tanpa akses GPU, generasi baru, API berbayar, unduhan bobot, atau eksekusi jawaban. Maksimal dua panggilan model per permintaan simulasi. Durasi 30 menit adalah batas berhenti, bukan perkiraan waktu menulis kode. Simpan hasil per tahap dan tandai tahap yang tidak selesai.

1. **Pilih draf awal.** Pembanding V0 tetap. Kandidat V2 memakai fitur umum yang tersedia sebelum generasi: panjang, bentuk keluaran, kode awal, jenis bukti publik, dan ketersediaan pengujian. Tidak menggunakan nama dataset atau `task_type` asli. Jalur 4B Instruct untuk fungsi atau perbaikan, 4B Think untuk penalaran atau program, dan langsung 8B Think bila tidak ada pemeriksaan yang informatif. Uji tanpa frasa templat. Jangan memetakan library ke model dengan aturan yang dipetik dari hasil pilot.
2. **Putuskan apakah membeli kandidat kedua.** Pilihan dari empat mode, termasuk 8B non-thinking untuk fragmen. Target per alternatif `a`: `Y(a) − Y(draf)` dari pasangan data latih. Pakai satu Ridge teratur dengan identitas tindakan dan interaksi fitur sederhana. Bandingkan dengan prediktor gagal berfitur sama. Hanya lanjut bila prediksi tambahan keberhasilan sepadan dengan estimasi biaya. Jika draf tak dapat dipakai, pilih alternatif yang paling mungkin memberi jawaban valid dalam anggaran. Jangan memakai ciri kandidat kedua sebelum membayar.
3. **Pilih jawaban setelah kedua kandidat ada.** Bandingkan validitas kontrak, kelulusan tes yang sah, dan skor masing-masing kandidat. Pertahankan draf pertama jika seri. Untuk keputusan membeli, estimasikan manfaat dari *kebijakan pemilihan akhir* dengan prediksi silang di data latih; jangan memakai `max(Y1,Y2)` sebagai manfaat yang bisa dicapai. Sebagai ablasi murah, bandingkan dengan selalu mengembalikan jawaban kedua. Hindari dua kepala klasifikasi per model di pilot kecil sebelum model gabungan menunjukkan manfaat.
4. **Tolak sinyal yang tidak tersedia.** DS tanpa setup tidak otomatis gagal. Literal yang lolos format bukan bukti kebenaran. Hilangkan kolom label sebelum membuat fitur. Jangan beri nilai pada perbaikan berbasis stderr, tes sintetis, atau kuota thinking baru yang belum pernah dihasilkan.

### Urutan eksekusi dan batas waktu

| Menit CPU | Pekerjaan | Syarat lanjut |
|---|---|---|
| 0–5 | Bekukan hash input, grup, mode, biaya dan lima fold luar. Reproduksi 447, 458, 462. Uji invariansi terhadap pengacakan kolom terlarang saat prediksi. | Berhenti jika grid tidak lengkap, ada grup bocor, biaya tidak cocok, atau keputusan berubah. |
| 5–12 | Bentuk VeriDART terkoreksi, V0, model tetap terbaik dari fold latih, campuran acak dua model dan retry model sama. | Pisahkan skenario historis dari pembanding bersih. Jika pembanding bersih belum selesai, hasil hanya diagnostik. |
| 12–22 | Uji V2 tiga vs empat mode; prediksi gagal vs manfaat bersih; ganti otomatis vs pertahankan kandidat terbaik. Batasi pilihan penalti ke tiga nilai dari validasi internal. | Jika mode keempat tidak memberi keuntungan pada validasi latih, pilih versi sederhana. Jangan pilih konfigurasi dari skor fold luar. |
| 22–27 | Sensitivitas tanpa `test_list`, tanpa pola templat, tanpa dry-run; cek semua 3×3 pasangan antarmodel dan enam pasangan berbeda untuk retry satu model. Uji transfer non-thinking bila waktu tersisa. | Rata-ratakan pasangan dalam soal. Jangan menghitung kombinasi sebagai sampel independen. |
| 27–30 | Simpan keputusan per permintaan dan biaya tiap panggilan, jumlah perbaikan dan kerusakan, p50/p95 CPU, hasil per kelompok dan 5.000 bootstrap berpasangan per grup. | Hentikan komputasi. Laporkan apa yang belum terukur; tidak memperpanjang run otomatis. |

Gunakan lima fold menurut grup, idealnya sama dengan arsip pilot. Semua ulangan dan soal kembar satu asal selalu bersama. Latih transformasi, prediktor, kalibrasi, dan pemilihan ambang hanya di fold latih. Untuk pasangan model berbeda pertahankan indeks sama sebagai laporan historis dan laporkan rata-rata lintas pasangan sebagai sensitivitas. Untuk retry model sama gunakan dua indeks berbeda. Harga API simulasi dan biaya GPU tercatat dilaporkan terpisah. Waktu replay tidak sama dengan latensi layanan.

### Keputusan akhir

- **Target utama:** ≥80% pada pilot, biaya API ≤$5,409/1.000 dan tidak lebih mahal dari pembanding terkoreksi pada anggaran yang sama. Maksimal dua panggilan. Tampilkan juga skor terhadap V0, bukan hanya 8B.
- **Bukti peningkatan:** laporkan selisih beserta interval berpasangan terhadap pembanding terkoreksi, sensitivitas tanpa daftar MBPP, dan dampak bila satu grup paling berpengaruh dilepas. Jika interval memuat nol atau hasil bergantung pada satu soal, sebut eksploratif. Pilot yang sudah dilihat tidak menggantikan evaluasi pada soal baru.
- **Jika belum mencapai 80%:** jangan mengubah definisi sukses menjadi sekadar lebih murah. Jika kandidat benar sudah ada tetapi tidak dipilih, prioritaskan verifikasi. Jika kandidat benar tidak tersedia, catat kebutuhan generasi baru sebagai eksperimen terpisah. Tidak ada komitmen run GPU untuk Week 12.

## 6. Jejak audit untuk reproduksi

- [Skrip replay awal](../../pipeline/week12_replay.py): `python -B -m pipeline.week12_replay` menghasilkan [keputusan](results/decisions.csv), [skor](results/replay.csv), [interval](results/paired.csv). Skrip tersebut hanya mereproduksi V0 dan pembanding awal, bukan melatih V2.
- Hitungan peluang: untuk setiap keputusan V0 yang gagal, hitung sekali jika **ada** `full_tests_ok` di menu yang diuji pada soal dan indeks yang sama. `31` adalah jumlah soal dengan jumlah kelulusan nol di 21 keluaran. `138 − 93 = 45` kesalahan V0 punya setidaknya satu keluaran benar bila semua ulangan boleh dilihat. Jangan gabungkan dengan 25 peluang menu empat mode.
- Arsip historis: `runs/week9/kaggle_200only_out/out_turbo/week10_200x3x7/veridart/api_scale_1x_3x_10x/week9_veridart_per_task_api_scale_1x_3x_10x.csv`, filter `split=cv` dan `policy=veridart_pure_g0.02`. Kode verifier arsip sama dengan kode lokal setelah normalisasi akhir baris. Untuk simulasi biaya partner, jumlahkan biaya tiga indeks model pertama setiap `cas1`/`cas3` lalu kalikan `1000/600`; rotasi partner tidak mengubah jumlah itu.
- DS: gabungkan `veridart_cache/ds1000_dryrun_cache.json` pada direktori eksperimen yang sama dengan `task_id::md5(extract_code(raw))[:12]` mengikuti kode lama. Ada 471 kunci untuk 840 keluaran; semua terpetakan. Hitungan di atas berbobot keluaran, bukan kunci unik. Uji transfer memakai `runs/kurnia_modal/main/{tasks,runs}.jsonl`, bukan keluaran thinking.
- Week 11: pasangan `(task_id, run_id, max_tokens)` lintas model. Pada draf terpotong gunakan verdict 8B dan tambahkan detik aktifnya, selain itu pertahankan 4B. [Laporan lengkap](../week11_thinking_budget/Laporan_Week_11.md).

**Belum terjawab:** seberapa besar efek memperbaiki grader, berapa biaya dan latensi nyata pada satu layanan, serta apakah kebijakan baru menggeneralisasi ke perbaikan repositori lintas berkas. Cache saat ini tidak dapat membuktikan ketiganya.
