# Week 13 · Kapan draf kedua sepadan dengan biayanya?

[Laporan Week 13](../../docs/Update_Week_13.md) · [Word](Update_LLM_Routing_Week13.docx) · [Data grafik](figures/provenance.json)

**Tanpa spesialis eksternal, router hibrida mencapai 494/600 (82,33%) pada tes akhir pilot.** Jika jawaban juga wajib lulus tes publik, hasilnya 491/600 (81,83%). Evaluasi ini menggunakan keluaran Qwen yang sudah tersimpan dan alat lokal, bukan layanan produksi.

## Perbaikan draf dan keputusan berhenti lebih awal

Ketika draf pertama gagal pada tes publik, router mencoba dua jalur. Jalur pertama memperbaiki kode dalam soal atau menyusun fungsi dari contoh. Jalur kedua memperbaiki draf yang sudah dibeli. Untuk fungsi aritmetika sederhana, jalur kedua mencoba mengganti satu operator tanpa menyesuaikan konstanta dengan jawaban. Usulan harus unik di antara perubahan yang lulus setidaknya tiga contoh bilangan bulat dan harus lulus semua tes publik.

| Kebijakan lokal | Lulus pilot | Lulus transfer | Estimasi API Qwen, USD/1.000 pilot |
|---|---:|---:|---:|
| Pembanding `guarded_hybrid` | 482/600 | 5.854/10.475 | 4,821 |
| Perbaikan soal sesudah dua kegagalan (`local_after`) | 491/600 | 5.893/10.475 | 4,821 |
| Perbaikan soal sebelum eskalasi (`local_first`) | 488/600 | 5.890/10.475 | 4,303 |
| Tambah perbaikan draf sesudah dua kegagalan (`draft_after`) | 494/600 | 5.895/10.475 | 4,821 |
| Berhenti jika dua usulan lulus tes publik (`two_pass`) | 494/600 | 5.894/10.475 | 4,456 |
| Wajib sepakat juga pada masukan tambahan (`agreement`) | 494/600 | 5.894/10.475 | 4,587 |

**Apa kontribusi router?** Perbaikan draf menambah tiga kelulusan dibanding `local_after` (selisih +0,50 poin persentase; IK 95% 0,00 hingga +1,51). Kebijakan `two_pass` menghemat 7,57% estimasi biaya API pilot dibanding `draft_after` pada skor yang sama. Pada transfer, penghentian dini mengorbankan satu kelulusan dibanding `draft_after`. Biaya simulasi tidak mencakup CPU dan waktu pencarian lokal. Kedua jalur bisa menghasilkan kode identik sehingga dua kelulusan tidak berarti dua bukti independen.

`agreement` mengubah satu argumen contoh publik, lalu membandingkan tipe dan nilai keluaran kedua usulan pada 3–8 masukan baru tanpa label. Jika hasil berbeda, terjadi galat, atau masukan terlalu sedikit, router tetap membeli draf kedua. Pemeriksaan tambahan ini tidak mengungguli `two_pass` pada kedua arsip. Untuk prioritas akurasi transfer, pilih `draft_after`; untuk menghemat panggilan Qwen pada pilot, pilih `two_pass`.

**Audit ambang 82%.** Seluruh kenaikan dari 491 ke 494 berasal dari tiga ulangan `mbpp_plus/430`. Untuk koefisien (5, 3, 2), contoh publik meminta −198. Pada konvensi \(y=ax^2+bx+c\), rumus direktriks memberi 1,5. Penggantian pembagian dengan perkalian cocok dengan penilai, tetapi tidak membuktikan kebenaran matematika. Tanpa memberi kredit atas tiga jawaban tersebut, skor tetap 491/600. Jika seluruh soal itu dikeluarkan, hasilnya 491/597 (82,24%). Kedua perhitungan ini analisis sensitivitas; penyebut utama tetap 600. Aturan dikembangkan setelah melihat kegagalan pilot. Transfer memakai kelompok sumber berbeda, tetapi arsipnya sudah pernah dianalisis.

[Hasil pilot lokal](results_local/pilot_summary.csv) · [Transfer lokal](results_local/transfer_summary.csv) · [Perbandingan pilot](results_local/pilot_contrasts.csv) · [Perbandingan transfer](results_local/transfer_contrasts.csv) · [Jejak keputusan](results_local/pilot_changes.csv)

### Berapa sering spesialis diperlukan?

Pada soal perbaikan kode, `specialist_selective` membatalkan eskalasi jika kedua perbaikan lokal lulus tes publik dan sepakat pada masukan tambahan. Jika tidak, spesialis menggantikan panggilan Qwen kedua. `specialist_all` menggunakan spesialis untuk setiap kegagalan pertama yang memenuhi syarat pada soal perbaikan kode. Keduanya memakai `draft_after` pada penulisan fungsi dan tidak melebihi dua panggilan model per keputusan.

| Varian | Tes akhir pilot | Publik dan akhir pilot | Panggilan spesialis pilot | Tes akhir transfer | Panggilan spesialis transfer |
|---|---:|---:|---:|---:|---:|
| Selektif | 500/600 | 497/600 | 31 | 5.974/10.475 | 139 |
| Semua kegagalan yang memenuhi syarat | 503/600 | 500/600 | 52 | 5.982/10.475 | 181 |

Varian selektif mengurangi panggilan spesialis sebesar 40,38% di pilot dengan kehilangan tiga kelulusan dibanding `specialist_all`. Masing-masing tetap memakai komponen Qwen sebesar 4,126 USD per 1.000 permintaan pilot. Untuk batas 5 USD per 1.000, biaya rata-rata spesialis selektif harus paling tinggi sekitar 0,01691 USD per panggilan. Ini batas anggaran, bukan harga terukur. Simulasi menggunakan ulang jawaban spesialis dari eksperimen sebelumnya, bukan pengambilan sampel baru.

[Hasil pilot campuran](results_selective/pilot_summary.csv) · [Transfer campuran](results_selective/transfer_summary.csv) · [Selisih pilot](results_selective/pilot_contrasts.csv) · [Selisih transfer](results_selective/transfer_contrasts.csv)

### Kandidat kontribusi riset

[PaT](https://aclanthology.org/2026.acl-long.1703/) memanggil perencana setelah verifikasi gagal. [LEVER](https://proceedings.mlr.press/v202/ni23b.html) mempelajari verifikasi program lewat hasil eksekusi. [SRank](https://aclanthology.org/2024.findings-acl.220/) memanfaatkan kemiripan fungsi untuk mengurutkan solusi. Pertanyaan yang diuji di sini lebih sempit: kapan perbaikan dari soal dan dari draf pertama cukup untuk membatalkan panggilan kedua? Klaim kebaruan dan SOTA masih memerlukan pembandingan langsung pada soal baru dengan model, tes publik, anggaran, serta biaya eksekusi yang setara.

## Eksperimen sebelumnya: spesialis dan perbaikan soal

Pembandingnya `guarded_hybrid` dari eksperimen awal. Ketika draf pertama gagal pada contoh publik soal perbaikan kode, `specialist` mengganti panggilan kedua ke Qwen dengan satu jawaban dari model lain. Model itu hanya menerima deskripsi, tanda tangan fungsi, dan tes publik. Ia tidak melihat jawaban Qwen kedua. `combined` juga mencoba perbaikan lokal bila kedua draf gagal di tes publik. Sistem memeriksa usulan lokal sebelum menggunakannya.

| Kebijakan | Pilot, 600 keputusan | Transfer, 10.475 keputusan | Panggilan spesialis di pilot |
|---|---:|---:|---:|
| Pembanding W13 | 482 (80,33%) | 5.854 (55,89%) | 0 |
| Lokal sebelum panggilan kedua | 488 (81,33%) | 5.890 (56,23%) | 0 |
| Lokal setelah kedua draf gagal | 491 (81,83%) | 5.893 (56,26%) | 0 |
| Spesialis saja | 497 (82,83%) | 5.981 (57,10%) | 52 |
| Spesialis dan perbaikan lokal | **500 (83,33%)** | **5.982 (57,11%)** | 52 |

Dalam varian gabungan, spesialis menyumbang 15 tambahan kelulusan pilot. Sintesis fungsi dari contoh publik menambah tiga lagi. Tidak ada jawaban benar yang berubah menjadi salah. Jika wajib lulus tes publik sekaligus tes akhir, hasilnya 497/600 (82,83%), dibanding 479/600 (79,83%). Perbaikan lokal tanpa spesialis sesudah dua kegagalan menambah sembilan kelulusan tanpa mengubah estimasi biaya API Qwen (4,821 USD per 1.000 permintaan). Biaya komputasi lokal tidak termasuk.

**Batas bukti.** Tambahan 18 kelulusan pilot berasal dari tujuh kelompok soal, bukan 18 soal independen. Selisihnya +3,00 poin persentase (IK 95% +1,00 hingga +5,50). Pada arsip transfer tanpa kelompok pilot, tambahan bersih 128 kelulusan dari 31 kelompok memberi +1,22 poin (IK 95% +0,79 hingga +1,69). Interval memakai 5.000 sampel ulang berpasangan per kelompok sumber, seed 42. Kami mengembangkan aturan setelah meninjau kegagalan pilot. Interval ini tidak memperhitungkan pemilihan varian atau variasi jawaban dari pemanggilan ulang spesialis. Arsip transfer memakai kombinasi model dan soal yang berbeda. Hasil ini bukan bukti akurasi 83% pada soal baru atau pekerjaan repositori nyata.

**Biaya dan replikasi.** Varian gabungan tetap memakai maksimal dua panggilan model, rata-rata 1,108 pada pilot. Komponen Qwen saja diperkirakan 4,126 USD per 1.000 permintaan. Untuk batas simulasi 5 USD per 1.000, biaya rata-rata spesialis harus paling tinggi 0,01008 USD per panggilan. Label `smol` menunjukkan tingkat model pada alat pembuat jawaban, bukan nama model, ukuran parameter, atau SmolLM2 di percobaan terpisah. Versi dan harga penyedia tidak terverifikasi. Kami menyimpan satu jawaban per permintaan unik (18 pilot, 41 transfer) dan menggunakannya kembali untuk ulangan yang memicu eskalasi. Simulasi tetap menghitung 52 dan 181 panggilan. Kemungkinan model mengenal soal publik saat pelatihan tidak dapat dikesampingkan.

[Pilot](results_recovery/pilot_summary.csv) · [Transfer](results_recovery/transfer_summary.csv) · [Selisih pilot](results_recovery/pilot_paired.csv) · [Selisih transfer](results_recovery/transfer_paired.csv) · [Perubahan pilot](results_recovery/pilot_changes.csv) · [Perubahan transfer](results_recovery/transfer_changes.csv)

## Eksperimen awal

V3 adaptif menurunkan estimasi biaya API pilot sebesar 24,0%, tetapi kehilangan empat kelulusan. Varian yang mempertahankan keputusan Week 12 dan hanya memeriksa draf tunggal memberi satu tambahan kelulusan.

| Kebijakan pada 200 soal × 3 ulangan | Lulus | Akurasi | USD per 1.000 |
|---|---:|---:|---:|
| Week 12 murni | 465 | 77,50% | 5,086 |
| V3 adaptif murni | 460 | 76,67% | 3,921 |
| Week 12 + pemeriksa, murni | 466 | 77,67% | 5,087 |
| Week 12 hibrida | 481 | 80,17% | 4,820 |
| V3 adaptif hibrida | 477 | 79,50% | 3,662 |
| Pemeriksa dan cadangan tetap, hibrida | 482 | 80,33% | 4,822 |
| Week 12 + pemeriksa, hibrida | 482 | 80,33% | 4,821 |

[Hasil pilot](results/pilot_summary.csv) · [Per jenis tugas](results/pilot_slices.csv) · [Semua keputusan V3](results/pilot_decisions.csv)

### Apa yang berubah?

Pada pilot, V3 adaptif hibrida memperbaiki dua keputusan dan merusak enam dibanding Week 12. Selisih akurasi −0,67 poin persentase (IK 95% −2,01 hingga +0,34); selisih biaya simulasi −1,158 USD per 1.000 (IK 95% −1,721 hingga −0,647). Router kehilangan dua kelulusan bersih pada algoritma dan tiga pada penulisan fungsi, tetapi menambah satu pada data science. Biaya turun terutama karena pengulangan 4B menggantikan panggilan 8B pada algoritma, bukan karena jumlah panggilan berkurang.

Tanpa pemeriksaan tambahan, V3 adaptif hibrida lulus 475 kali. Menghapus penalti risiko, memakai satu pasangan saat pelatihan, atau mematikan uji metamorfik satu per satu tidak mengubah jumlah kelulusan. Dari draf awal penulisan fungsi yang lulus pemeriksaan bawaan, 18 memenuhi relasi metamorfik dan 86 tidak dapat dinilai. Pada data science, eskalasi terhadap draf awal yang salah naik dari 2/37 ke 6/37; AUROC dalam soal naik dari 0,55 ke 0,60 pada sepuluh soal dengan hasil bervariasi. Tanpa daftar tes MBPP, V3 adaptif hibrida mencapai 474/600 (79,00%).

**Analisis tambahan setelah melihat hasil utama.** `guarded_pure` dan `guarded_hybrid` menerapkan `Router.guard` di atas tindakan Week 12 yang tersimpan. Hanya draf tunggal yang valid menurut pemeriksaan lama tetapi ditandai pemeriksa baru yang mendapat alternatif. Keputusan alat dan keputusan yang sudah membeli dua draf tetap. Satu tambahan kelulusan pilot berasal dari `ds1000/194`; tanpa kelompok itu selisihnya nol. IK 95% untuk selisih +0,17 poin mencakup nol [0,00; +0,50]. Jika tes akhir dan sampel fungsional harus sama-sama lulus, hibrida dengan pemeriksa hanya mencapai 479/600 (79,83%).

Pada [10.475 keputusan transfer](results/transfer_summary.csv), Week 12 lulus 5.841 kali (55,76%), V3 adaptif 5.797 (55,34%), dan Week 12 dengan pemeriksa 5.854 (55,89%). Seluruh tambahan bersih varian terakhir berasal dari [data science](results/transfer_slices.csv): 23 perbaikan dan 10 kemunduran. Selisih keseluruhan +0,12 poin (IK 95% −0,08 hingga +0,36), dengan biaya naik dari 0,2693 ke 0,2728 USD per 1.000. Varian tambahan ini dipilih setelah meninjau kedua arsip, sehingga perlu diuji lagi pada soal baru.

**Keputusan:** sasaran 80% murni dan 82% hibrida belum tercapai. Semua kebijakan mematuhi batas dua panggilan. Pertahankan Week 12 sebagai pembanding; uji pemeriksa secara terpisah sebelum mengganti kebijakan. [Jejak transfer](results/transfer_decisions.csv) · [Hash masukan dan waktu proses](results/manifest.json).

## Protokol VeriDART V3

[Router](../../pipeline/week13_policy.py) menerima permintaan dan fungsi untuk membeli draf. Pemilihan model pertama mengikuti aturan revisi Week 12. Pada jalur hibrida, alat lokal boleh menjawab soal literal sebelum model dipanggil. Penilai terpisah memeriksa hasilnya. Jalur murni tidak menghasilkan jawaban dari alat.

Jika draf pertama lulus pemeriksaan, router mempertahankannya. Jika draf gagal, terpotong saat gagal, atau bertentangan dengan kontrak publik, tabel tindakan memilih antara berhenti, mengulang model pertama, dan membeli satu alternatif. Berhenti pada draf gagal tetap dihitung sebagai kegagalan jika tes akhir menolaknya. Pemilih mengutamakan validitas publik, sintaks, jumlah masalah yang lebih sedikit, lalu keluaran yang tidak terpotong. Jika seri, draf pertama tetap dipakai. Semua draf yang dibeli dikenai biaya.

Untuk setiap jenis permintaan, model awal, dan kondisi draf, [tabel estimasi](results/action_values.csv) mencatat seberapa sering penggantian memperbaiki jawaban salah (`fix`) dan merusak jawaban benar (`harm`). Keduanya dihitung **setelah** aturan pemilihan diterapkan. Tes akhir tersedia hanya saat menyusun tabel pada kelompok latih dan saat menilai hasil.

- Tiga ulangan menghasilkan sembilan pasangan untuk dua model berbeda atau enam pasangan berurutan untuk model yang sama. Tiap draf awal menyumbang satu rata-rata. Pasangan bukan soal baru.
- Untuk tiap alternatif, `sd` ialah rata-rata simpangan baku populasi perubahan skor antarcalon kedua, bersyarat pada draf pertama. `n` ialah banyak draf awal yang memicu kondisi tersebut dibagi jumlah ulangan. `price` ialah rata-rata estimasi USD tambahan per 1.000 permintaan pada kondisi itu.
- Nilai tindakan: `(n × (fix − harm − 0,10 × sd) + 2 × prior) / (n + 2) − 0,004 × price`. Nilai awal 0,25 hanya untuk model cadangan baku pada kegagalan selain pemotongan, nol untuk yang lain. Router berhenti jika nilai terbaik tidak positif. Untuk kondisi yang belum pernah terlihat, router memakai cadangan baku. Parameter ditetapkan sebelum menjalankan perbandingan V3. Batas USD 5 per 1.000 adalah sasaran evaluasi pilot, bukan pemotongan pengeluaran setelah melihat data uji.
- Ini adaptasi gagasan [DARS](https://github.com/AIGNLAI/DARS) dan [FlexRouter](https://proceedings.colm.cc/paper_files/paper/2026/file/c8a4dd7d9e13583d714ce8580da7bbc7-Paper-Conference.pdf), tanpa parafrasa baru maupun optimisasi himpunan model. [Pemeriksa](../../pipeline/week13_verify.py) hanya memakai informasi publik. Ketika relasi metamorfik tidak dapat diverifikasi, hasilnya `abstain`, bukan kegagalan.

## Cara membaca hasil

[Pilot](results/pilot_summary.csv) menggunakan lima lipatan Week 12. Setiap soal dan seluruh ulangannya ditahan bersama kelompok asal. Untuk perbandingan utama, model berbeda memakai indeks ulangan sama; pengulangan model memakai indeks berikutnya secara siklis. [Sensitivitas pasangan](results/pairings.csv) merata-ratakan semua ulangan kedua yang sah, dengan bobot sama untuk setiap draf pertama. [Router ekspor](results/router.json) memakai seluruh pilot **setelah** prediksi lintas lipatan selesai. Skornya tidak dihitung pada data latihnya sendiri.

[Transfer](results/transfer_summary.csv) membatasi menu ke 1,7B, 4B Instruct, dan 8B tanpa *thinking*. [Tabel transfer](results/router_non_thinking.json) dibentuk dari pilot saja, lalu dibekukan. Seluruh kelompok asal pilot dikeluarkan dari arsip besar. Pembanding Week 12 di sini adalah V2 dengan alat literal, bukan versi tujuh mode. Kedua arsip pernah diteliti; ini bukan pengujian prospektif.

- `joint_passed`: lulus tes akhir dan, jika tersedia, pemeriksaan fungsional publik. `no_list` menahan daftar MBPP saat menyusun tabel dan memilih jawaban, bukan saat menghitung metrik gabungan.
- `fixed_fallback` mempertahankan pemeriksa baru tetapi selalu menggunakan cadangan baku saat terpicu. `retry_only` memakai model awal lagi. `single_pair` hanya memakai satu pasangan per draf awal saat pelatihan. `no_risk` menghapus penalti simpangan baku. `static_only` menonaktifkan uji metamorfik. `no_verifier` menonaktifkan pemeriksaan tambahan tanpa membuang hasil kompilasi dan pemeriksaan publik bawaan.
- [Audit](results/pilot_audit.csv) mengelompokkan keputusan akhir yang salah menurut keadaan draf **pertama**. `alternative` berarti setidaknya satu dari tujuh kandidat pada indeks yang sama benar, tanpa batas biaya. Itu informasi retrospektif. Kolom `pass`, `violation`, `abstain` menghitung pemeriksaan metamorfik pada draf awal yang valid, termasuk bila diperiksa hanya untuk audit.
- [Pemicu eskalasi](results/pilot_gates.csv): AUROC keputusan biner membeli draf berikutnya terhadap kegagalan draf awal. Rata-rata dalam soal hanya mencakup soal yang draf awalnya pernah berhasil dan pernah gagal. Sel kosong berarti tidak terdefinisi.
- [Interval pilot](results/pilot_paired.csv) dan [transfer](results/transfer_paired.csv) memakai 5.000 sampel ulang berpasangan menurut kelompok asal, seed 42. Selisih selalu kebijakan pada kolom `policy` dikurangi `comparator`. Tidak ada koreksi pemilihan aturan pada pilot atau perbandingan berganda. Biaya API simulasi mengikuti [tarif per token](../../pipeline/configs/models_balanced_api.yaml), tanpa biaya CPU lokal.

## Uji terpisah: agen pada repositori nyata

[Rekaman Nebius SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories/tree/ed7fa382d5a6bbdd1524a0fde184f76fc88982e8) menyediakan hasil agen pada 111 masalah dari 65 repositori. [Eksperimen](../../pipeline/week13_swe.py) memakai dua ulangan pertama untuk 13 konfigurasi `swelike` dalam `multilingual_2026_07`. Dari 8.880 baris, 1.665 memakai kerangka agen lain dan 4.329 merupakan ulangan lanjutan. Semua masalah memiliki pasangan lengkap.

Seluruh repositori yang sedang diuji dikeluarkan saat mengestimasi tingkat keberhasilan agen awal dan manfaat beralih penyedia. Pilihan pertama selalu Fable 5. Status keluar semuanya `submit`, sehingga hanya bahasa pemrograman yang membedakan konteks pemicu dalam tiap lipatan. Kedua strategi lanjutan memulai ulang 49 masalah yang sama dan selalu menyerahkan hasil kedua. Satu percobaan agen dapat melibatkan banyak panggilan LLM.

| Kebijakan | Masalah selesai | Percobaan agen |
|---|---:|---:|
| Agen pertama saja | 73/111 | 111 |
| Ulangi agen yang sama | 70/111 | 160 |
| Ganti penyedia | 70/111 | 160 |

Dibanding mengulang agen yang sama, pergantian penyedia memberi enam kemenangan dan enam kekalahan. IK 95% selisihnya −8,04 hingga +7,83 poin persentase (5.000 sampel ulang per repositori, seed 13). Tidak tersedia harga USD pada 84 rekaman yang diperiksa. Pada 50 masalah dengan data pemakaian berpasangan, rata-rata jumlah token tercatat masing-masing 2,22 juta, 3,07 juta, dan 3,45 juta. Cara penyedia menghitung token dapat berbeda. [Hasil lengkap](results/swe_summary.json) · [Keputusan per masalah](results/swe_per_issue.csv).

## Uji terpisah: perbaikan lintas keluarga

Pada [delapan soal HumanEvalFix](results/repair_summary.json) dengan hash ID terkecil yang memenuhi kontrak publik, lima draf awal Qwen3-4B Original lulus. Untuk tiga kegagalan, SmolLM2-360M-Instruct Q4_K_M menghasilkan satu perbaikan dengan umpan balik dan satu jawaban baru sebagai pembanding terpisah. Setiap kebijakan membayar paling banyak satu jawaban tambahan, maksimal 192 token keluaran. Kebijakan adaptif memilih perbaikan jika sebagian asersi publik lulus (satu soal), dan regenerasi jika tidak (dua soal). Pilihan dibuat sebelum jawaban kedua tersedia.

Ketiga kebijakan dua panggilan tetap lulus **5/8** pada tes akhir Monty, sama dengan draf pertama saja. Tidak ada kontrak yang dikeluarkan saat penilaian. Hanya tiga kegagalan memicu model lain; hasil ini tidak menilai seluruh keluarga model atau manfaat *repair* secara umum. [Jejak per soal](results/repair_cases.jsonl) · [Implementasi](../../pipeline/week13_repair.py).

## Reproduksi

Jalankan dari akar repositori dengan Python 3.12. Diperlukan arsip mentah lokal [Week 12](../week12_lightweight_routing/README.md#reproduction), termasuk CSV lipatan dan keluaran model yang tidak didistribusikan di Git. Pemeriksaan hash mengikuti [manifest Week 12](../week12_lightweight_routing/results_v2/manifest.json). `--pilot-only` melewati transfer. Perintah berikut menulis ulang hasil Week 13, bukan Week 12.

```sh
uv run --no-project --python 3.12 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -B -m pipeline.week13
```

Untuk uji lokal, gunakan keputusan awal di `results/`. Jalur bawaan `week13_local` tidak membaca jawaban spesialis. Tambahkan `--with-specialist` untuk menulis pembanding campuran secara terpisah di `results_selective/` menggunakan jawaban tersimpan di `results_recovery/`. Tidak ada panggilan model baru. Perintah `week13_recovery` mereproduksi eksperimen sebelumnya.

```sh
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with wasmtime==51.0.0 python -B -m pipeline.week13_local
```

Pada eksekusi pertama, skrip mengunduh CPython 3.12.0 untuk WASI dan memeriksa SHA-256. Pencarian lokal mengubah struktur kode atau menyusun ekspresi dari contoh publik. Setelah pilihan terkunci, skrip menjalankan tes akhir dalam WASI tanpa akses direktori host dan memeriksa ulang hasil pembanding untuk setiap keputusan yang berubah. Untuk MBPP, skrip hanya menerima pasangan masukan dan keluaran literal dengan pembandingan eksak, tanpa toleransi numerik. Berkas `*_sources.json` mencatat usulan dan waktu pencarian lokal.

```sh
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with wasmtime==51.0.0 python -B -m pipeline.week13_recovery
```

Validasi SWE berdiri sendiri. Skrip mengambil kolom metadata dan sebagian data pemakaian lewat HTTP Range, lalu menyimpan hasil proyeksi di `runs/week13/raw/`. Anggaran 48 MiB hanya untuk pemeriksaan pemakaian. Skrip tidak menjalankan kode repositori eksternal.

```sh
uv run --no-project --with pyarrow==23.0.1 python -B -m pipeline.week13_swe --cost-mib 48
uv run --no-project --python 3.12 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 --with pytest python -B -m pytest -q pipeline/tests/test_week12.py pipeline/tests/test_week12_hybrid.py pipeline/tests/test_week13.py pipeline/tests/test_week13_verify.py pipeline/tests/test_week13_repair.py pipeline/tests/test_week13_swe.py
```

Untuk percobaan perbaikan, simpan [GGUF yang dipatok](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q4_K_M.gguf) di `runs/week13_repair/raw/`. Skrip memeriksa ukuran dan SHA-256 sebelum memuat model. Perintah ini memakai wheel CPU Windows x64:

```sh
uv run --no-project --python 3.12 --with pydantic-monty==1.7.0 --with numpy --with 'llama-cpp-python @ https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp312-cp312-win_amd64.whl' python -B -m pipeline.week13_repair --model runs/week13_repair/raw/SmolLM2-360M-Instruct-Q4_K_M.gguf
```
