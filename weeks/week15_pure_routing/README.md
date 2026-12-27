# Week 15 · Memilih jawaban model tanpa membuat jawaban baru

[Laporan Week 15](../../docs/Update_Week_15.md) · [Word](Update_LLM_Routing_Week15.docx) · [Data grafik](figures/provenance.json)

Router memanggil satu atau dua konfigurasi model yang berbeda dan mengembalikan salah satu jawaban apa adanya. Pemeriksa boleh menolak kandidat. Ia tidak mencari argumen pengganti, memperbaiki kode, atau memanggil spesialis Week 14.

## Adaptive: kapan perlu meminta jawaban kedua?

**Hasil uji ulang luring.** [Adaptive](../../pipeline/week15_adaptive.py) memilih mode berdasarkan permintaan dan draf pertama. Router dapat meminta satu jawaban tambahan, termasuk dari model yang lebih kecil. Hasil terbaik mempertahankan batas token asli setelah memilih mode. Layanan dan profil bawaan tidak berubah.

| Arsip | 8B Thinking | Reviewed | Adaptive | Panggilan Adaptive | Hemat dibanding 8B |
|---|---:|---:|---:|---:|---:|
| [Pilot, 200 soal × 3](results/adaptive/pilot.csv) | 447 | 470 | 484 | 767 | 34,21% biaya GPU batch |
| [Grid, 50 soal](results/adaptive/grid.csv) | 44 | 46 | 47 | 59 | 52,84% waktu dekode aktif |
| [Grid tanpa tes terstruktur](results/adaptive/grid_no_tests.csv) | 44 | 46 | 46 | 60 | 15,14% waktu dekode aktif |
| [Pair100](results/adaptive/pair100.csv) | 78 | 82 | 84 | 143 | 16,21% waktu dekode aktif |
| [Transfer, 37 soal, tiga mode](results/adaptive/smoke_reduced.csv) | 26 | 27 | 27 | 46 | 29,35% token keluaran |

**Pair100.** Sebanyak 75 dari 100 permintaan dimulai di 4B. Draf pertama lulus 54 kali. Setelah 43 panggilan kedua, router mencapai batas atas arsip: dari 200 jawaban tersimpan, hanya 84 soal yang punya jawaban benar. Tidak semua mode tersedia untuk setiap soal. Evaluasi memakai daftar mode tetap dan berhenti jika jawaban yang diminta tidak ada. Untuk mencapai 85%, setidaknya satu dari 16 soal yang tersisa memerlukan jawaban baru. Penghematan waktu belum mencapai target 30%.

**Dampak pemilihan model.** Untuk pencarian argumen, router dapat mencoba 4B Thinking lebih dulu dan memeriksa usulan terhadap target publik. Untuk prediksi keluaran yang melibatkan format angka atau teks, router memilih 8B Thinking tanpa menjalankan fungsi pengguna. Pada tugas koleksi sederhana, kegagalan tes publik dapat memicu 1,7B tanpa penalaran panjang. Router tetap meminta 8B untuk kasus nilai hilang. Dua perulangan dengan rentang identik pada input besar juga dapat memicu pemeriksaan kedua. Pada pilot dan grid, membatasi pilihan dari tujuh ke empat mode menurunkan hasil menjadi 480 dan 46. Semua mode berasal dari keluarga Qwen3.

**Anggaran token.** Dalam simulasi, panggilan *thinking* kedua mendapat 4.096 token bila draf pertama tampak valid atau 12.288 token bila draf gagal atau terpotong. Batas mencakup penalaran dan jawaban. Jika batas tercapai, router tetap membayar token yang terpakai dan mengembalikan draf pertama. Simulasi ini menurunkan hasil Pair100 menjadi 73 dan pilot menjadi 470. Tidak ada pengukuran waktu GPU untuk jawaban yang dipotong. [Ringkasan dan tujuh skenario batas token](results/adaptive/summary.json) memisahkan hitungan token dari biaya generasi yang tercatat.

**Kekuatan bukti.** Pada pilot, Adaptive memperbaiki 14 keputusan Reviewed dari delapan kelompok sumber tanpa kehilangan kelulusan (+2,33 poin persentase; IK 95% +0,82 hingga +4,36; p = 0,0078). Dibanding [profil Review terdahulu](results/review/pilot_decisions.csv) yang lulus 483 kali, selisihnya hanya satu kelulusan (enam menang, lima kalah; p = 1), dengan biaya GPU batch 36,80% lebih rendah. Di Pair100, selisih terhadap Reviewed belum meyakinkan (dua menang, tanpa kekalahan; p = 0,50). Uji permutasi tanda dua sisi dan 5.000 sampel ulang berpasangan (seed 42) memakai kelompok sumber, bukan ulangan terpisah.

Pilot, grid dan Pair100 sudah dilihat saat menyusun aturan. Nilai p dan interval tidak memperhitungkan pemilihan aturan. Kedua baris grid memakai jawaban yang sama. Uji transfer memakai kelompok terpisah tetapi dibatasi pada tiga mode yang tersedia bersama. Hasilnya seri dengan Reviewed. Tidak ada klaim validasi baru pada Blind24. Waktu dekode mencakup kedua panggilan, termasuk jawaban yang ditolak, tanpa waktu muat model atau pemeriksaan kode.

Reproduksi: jalankan `python -B -m pipeline.week15_adaptive_replay` dari akar proyek dengan arsip Economy, laporan Anchor dan keputusan Review terdahulu. [Evaluasi](../../pipeline/week15_adaptive_replay.py) hanya membaca generasi lokal. Pemeriksaan contoh yang didukung memakai Monty 1.7.0.

## Economy: mencoba 4B sebelum 8B

[Economy](../../pipeline/week15_economy.py) memakai Qwen3-4B-Instruct-2507 tanpa *thinking* untuk fungsi, algoritma dan perbaikan kode yang punya tes publik. Jika tes gagal, kode terpotong, perbaikan mengulang rumus yang bermasalah atau ada risiko kasus batas, router meminta pendapat kedua. Cadangan utama adalah 8B Thinking. Khusus program yang mencapai batas token, router mencoba 8B tanpa *thinking* agar tidak membayar satu lagi penalaran panjang. Prediksi keluaran dengan perulangan atau fungsi bersarang dimulai dari 4B Thinking. Permintaan lain mengikuti Guarded.

Satu permintaan memakai paling banyak dua mode berbeda. Jawaban dikembalikan apa adanya. Pemeriksaan publik tidak menjamin kelulusan tes privat. Jika kedua jawaban bermasalah, router bisa tetap mengembalikan jawaban pertama. Nama tugas, data acuan, hasil tes privat, harga aktual dan keluaran yang belum diminta tidak dipakai untuk memilih model.

### Hasil pengembangan

| Set | Economy | 8B Thinking | Mulai di 4B | Panggilan | Penghematan dibanding 8B |
|---|---:|---:|---:|---:|---:|
| [Pilot, 199 kelompok sumber](results/economy/pilot.csv) | 470/600 | 447/600 | 375/600 | 749 | 32,52% biaya GPU batch |
| [Grid MCI](results/economy/grid.csv) | 46/50 | 44/50 | 34/50 | 62 | 46,23% waktu dekode aktif |
| [Grid melalui chat](results/economy/grid_no_tests.csv) | 46/50 | 44/50 | 24/50 | 63 | 9,73% waktu dekode aktif |
| [Transfer arsip](results/economy/smoke.csv) | 27/37 | 26/37 | 21/37 | 46 | 30,96% token keluaran |

[Ringkasan pengembangan](results/economy/development.json). Selisih pilot +3,83 poin persentase (interval 95% +0,84 hingga +6,83); penghematan biaya 21,88–43,47% pada interval yang sama. Dua baris grid memakai jawaban yang sama. Versi chat hanya bisa memeriksa contoh yang tertulis dalam prompt. Uji transfer menggabungkan generasi dari perangkat berbeda sehingga **tidak** mengukur penghematan GPU. Set ini sudah dipakai untuk pengembangan. Interval tidak mengoreksi pemilihan kebijakan.

Biaya mencakup panggilan kedua meski jawabannya ditolak. Penghematan = `100 × (1 − jumlah biaya router / jumlah biaya 8B)`. Pilot memakai biaya GPU yang dialokasikan per jawaban dari batch lama, bukan tagihan layanan daring. Di MCI, `seconds` mengurangi jeda pembatasan GPU yang disengaja dari waktu generasi. Tidak termasuk unduh dan pemuatan bobot, perpindahan model, pemeriksaan kode, antrean, atau energi. Hasil bukan penghematan waktu menyeluruh jika model harus dimuat bergantian.

### Uji MCI dan batas generalisasi

[Hasil lengkap](results/economy/summary.json). Target awal: lebih banyak soal lulus daripada 8B Thinking, waktu dekode aktif turun minimal 30%. Economy tidak mencapai kedua syarat pada Pair100 maupun 24 soal baru.

| Set | Profil | Lulus | 8B Thinking | Mulai di 4B | Panggilan | Hemat waktu dekode |
|---|---|---:|---:|---:|---:|---:|
| [Pair100](results/economy/pair100.csv), pengembangan | Economy | 74/100 | 78/100 | 69/100 | 138 | 20,19% |
| [24 soal baru](results/economy/blind24.csv), prospektif | Economy | 17/24 | 18/24 | 24/24 | 43 | 18,00% |
| [Pair100](results/economy/reviewed_pair100.csv), sesudah revisi | Reviewed | 82/100 | 78/100 | 69/100 | 147 | 11,95% |

Dua puluh empat soal Python disusun khusus untuk uji ini: delapan algoritma, delapan fungsi, delapan perbaikan bug. Deskripsi dan prompt yang identik setelah normalisasi dikeluarkan saat penyusunan. Tema masih dapat beririsan dengan soal lama. Setiap mode menghasilkan satu jawaban per soal. Aturan Economy dan soal dikunci sebelum generasi. Pilihan disimpan sebelum tes privat. Hasil ini tidak mewakili perubahan lintas berkas di repositori nyata.

4B langsung lulus 6/24. Semua enam soal itu juga lulus dengan 8B. Bahkan jika selalu tahu jawaban mana yang benar dari dua kandidat tersebut, batas atasnya tetap **18/24**. Enam soal gagal di kedua model. Untuk melewati 8B pada set ini perlu kandidat lain yang bisa menyelesaikan setidaknya satu kegagalan bersama. Selisih Economy −4,17 poin persentase (interval bootstrap 95% −12,50 sampai 0); penghematan waktu 2,57–37,28% pada interval 95%.

[Reviewed](../../pipeline/week15_reviewed.py) adalah revisi eksploratif setelah melihat kegagalan Pair100. Untuk jawaban 4B yang lolos contoh, router juga memeriksa apakah implementasi berisiko melanggar syarat seperti pengurutan, pembulatan atau batas indeks. Sembilan panggilan tambahan menghasilkan delapan kelulusan tambahan dibanding Economy di Pair100. Dibanding 8B, Reviewed menang pada lima soal dan kalah pada satu soal (uji McNemar eksak dua sisi, p = 0,219). Selisih +4 poin persentase (interval 95% 0–9) belum membuktikan keunggulan umum. Waktu dekode turun 11,95% (interval 95% 2,73–21,65%).

Revisi tidak dinilai ulang pada 24 soal tadi. Pada [pilot](results/economy/reviewed_pilot.csv), hasilnya tetap 470/600 dengan penghematan 28,83% biaya GPU batch. Hasil [grid](results/economy/reviewed_grid.csv), [chat](results/economy/reviewed_grid_no_tests.csv) dan [transfer](results/economy/reviewed_smoke.csv) sama dengan Economy. Dari 25 soal arsip uji singkat Week 8, hanya [tiga soal LiveCodeBench](results/economy/reviewed_archive3.csv) tersisa setelah membuang kelompok sumber yang sudah dipakai. Reviewed dan 8B sama-sama gagal pada ketiganya. Belum ada validasi prospektif untuk Reviewed, sehingga profil ini hanya aktif jika dipilih dengan `--reviewed` sebagai pengganti `--economy`.

### Menjalankan Economy

Salin [konfigurasi empat mode](anchor.example.json) dan sesuaikan alamat server lokal. Jalankan `python -B -m pipeline.week15_service --economy --config weeks/week15_pure_routing/anchor.example.json --timeout 900`. Untuk chat tanpa tes dari pemanggil, sertakan tanda tangan seperti `def inc(x):` dan baris `assert inc(2) == 3`. Contoh literal yang didukung diperiksa di Monty 1.7.0. Kegagalan menjalankan contoh bukan bukti jawaban benar. Tanpa tes atau contoh yang dapat dibaca, jangan mengasumsikan penghematan yang sama dengan grid.

[Protokol dan tugas terkunci](results/economy/manifest.json) · [Pekerja MCI](../../pipeline/week15_economy_study.py) · [Evaluasi berpasangan](../../pipeline/week15_economy_replay.py). Jalankan `python -B -m pipeline.week15_economy_replay --development` dari akar proyek dengan arsip Week 15 yang sama seperti Anchor dan `runs/week8/smoke_25x1x7/`. Untuk studi MCI gunakan direktori Pair100 terpisah, manifest yang sudah tersedia dan `python -B -m pipeline.week15_economy_study STAGE`, berurutan `preflight`, `fast`, `expert`, `plain`, `finish`. Salin `runs/budget/{sealed,supplement}.json` ke `runs/week15/budget/` lokal. Jalankan ulang evaluasi tanpa `--development`. Protokol menyimpan pilihan sebelum penilaian privat dan memakai 5.000 sampel ulang kelompok berpasangan, seed 42.

## Generalisasi: kapan perlu kalibrasi lokal?

**Profil baru membantu setelah mendapat contoh dari distribusi tujuan. Tanpa contoh itu, hasilnya turun.** Profil ini opsional. Profil awal dan pemeriksaan draf yang mencapai 80,50% di pilot tetap tersedia. Tidak ada perubahan default layanan.

| Data uji dan data latih | Pembanding Week 15 | Profil baru | Akurasi gerbang baru | Panggilan lama → baru |
|---|---:|---:|---:|---:|
| [Pilot tujuh mode](results/general/pilot7_summary.csv), lima lipatan | 467/600 (77,83%) | 453/600 (75,50%) | 86,83% | 725 → 690 |
| [Pilot tiga mode](results/general/pilot3_summary.csv), lima lipatan | 346/600 (57,67%) | 346/600 (57,67%) | 78,50% | 737 → 760 |
| [Transfer tiga mode](results/general/transfer3_summary.csv), hanya belajar dari pilot | 5.500/10.475 (52,51%) | 5.435/10.475 (51,89%) | 74,66% | 12.431 → 13.700 |
| Transfer tiga mode, pilot + empat lipatan transfer | 5.483/10.475 (52,34%) | 5.542/10.475 (52,91%) | 67,17% | 12.680 → 12.485 |

Tiga mode memakai 1,7B, 4B dan 8B tanpa *thinking*. Pada **600 keputusan yang sama**, pembanding lama kehilangan 121 kelulusan saat menu dikurangi. Batas atas tiga mode hanya 367/600 (61,17%). Karena itu, membandingkan pilot tujuh mode dengan transfer tiga mode mencampur efek menu dan efek perbedaan soal.

**Transfer langsung.** `general` dan `original` hanya mengenal pilot. Akurasi gerbang naik dari 66,81% ke 74,66%, tetapi draf pertama yang benar turun dari 5.172 ke 4.716. Hasil akhir turun 65 keputusan (−0,62 poin; IK 95% −1,10 hingga −0,16). [Galat kalibrasi](results/general/transfer3_calibration.csv) turun dari 0,081 ke 0,035. Menonaktifkan batas keyakinan dan deteksi permintaan asing (`unguarded`) menambah 36 kelulusan dengan 1.861 panggilan tambahan. Prediksi risiko yang lebih akurat tidak otomatis menghasilkan pilihan model lebih baik.

**Adaptasi.** Untuk tiap lipatan uji, `expanded` dan `expanded_base` mendapat kumpulan sumber latih yang sama, tanpa kelompok uji. Selisih +59 keputusan (+0,56 poin; IK 95% +0,13 hingga +1,01): penulisan fungsi +36, penalaran kode +24, algoritma −1. Estimasi tarif per 1.000 turun dari USD 0,2980 ke USD 0,2962, tetapi interval selisih biaya mencakup nol. Dibanding profil lama yang hanya dilatih pada pilot, kenaikan 42 keputusan belum meyakinkan (+0,40 poin; IK 95% −0,09 hingga +0,90). Pembanding dengan data tambahan dipilih setelah melihat hasil awal. Semua interval memakai 5.000 sampel ulang kelompok, seed 42, tanpa koreksi pemilihan eksperimen. Ini analisis eksploratif.

[Selisih berpasangan](results/general/transfer3_paired.csv) · [Per jenis tugas](results/general/transfer3_slices.csv) · [Keputusan langsung](results/general/transfer3_general_decisions.csv) · [Keputusan adaptasi](results/general/transfer3_expanded_decisions.csv) · [Interval pilot tujuh mode](results/general/pilot7_paired.csv) · [Interval pilot tiga mode](results/general/pilot3_paired.csv)

### Cara kerja dan batas keyakinan

[Pelatihan](../../pipeline/week15_learn.py) membagi kelompok sumber secara deterministik: sekitar seperenam untuk kalibrasi konformal, seperenam untuk kalibrasi probabilitas, sisanya untuk melatih tiga prediktor LightGBM. Saat melatih prediktor, profil kemampuan tiap contoh berasal dari dua blok sumber lain, bukan dari hasil contoh itu sendiri. Profil memuat tingkat kelulusan per bentuk permintaan, estimasi biaya, keterpotongan, validitas publik dan latensi arsip bila tersedia. ID model hanya berfungsi sebagai alamat. Prediktor melihat ciri prompt, struktur AST, kemiripan nama dalam prompt dan kode, token serta pemeriksaan publik, bukan tes akhir.

[Router](../../pipeline/week15_general.py) memilih model pertama berdasarkan tingkat kelulusan menurut bentuk permintaan dikurangi penalti biaya. Untuk setiap alternatif, ia memperkirakan peluang mengganti draf salah dengan jawaban benar dan peluang sebaliknya, berdasarkan pasangan pada ulangan yang sama. Dua peluang dinormalisasi bila jumlahnya melebihi satu. Manfaat bersih = peluang perbaikan − peluang kerusakan − 0,001 × estimasi USD per 1.000 panggilan kedua. Prediksi ini mengukur penggantian mentah, bukan jaminan manfaat setelah seleksi. Setelah membeli draf kedua, router membandingkan validitas, sintaks, peringatan, keterpotongan dan risiko. Tidak ada solver atau penyuntingan jawaban.

Kalibrasi logistik mengoreksi probabilitas. Ambang konformal memakai kuantil 90% dari skor terburuk per kelompok untuk model pertama terpilih. `certain` berarti himpunan label hanya berisi satu kemungkinan. Deteksi OOD menandai bentuk permintaan yang tidak dikenal atau jarak maksimum ciri prompt terstandar di atas kuantil 95% per kelompok. Bila keyakinan kurang atau permintaan asing, router mempertahankan jawaban pertama kecuali pemeriksaan publik menandai masalah. Pada kondisi itu model cadangan dipilih dari profil kemampuan. Batas ini tidak menjamin cakupan pada distribusi baru, model yang dipaksa, atau menu yang berubah.

### Uji pemisahan sumber, model, dan soal baru

- [Tujuh dataset dan tujuh konfigurasi yang disisihkan](results/general/stress_summary.csv). Setiap uji dataset membuang juga sumber yang tumpang tindih di dataset lain. Untuk model, prediktor tidak dilatih atau dikalibrasi pada keluaran model yang disisihkan. Riwayatnya dari kelompok latih tetap dipakai untuk membuat profil kemampuan. Ini simulasi penambahan model dengan contoh, bukan *zero-shot*. `held_pinned` memaksa model itu sebagai draf pertama pada 117 keputusan lipatan 0. Dalam `held_free`, lima dari tujuh model yang disisihkan tidak pernah dipanggil. Hasil pilihan bebas saja tidak membuktikan kemampuan memakai model baru.
- [Uji CPU baru](results/general/fresh_summary.csv): 12 soal untuk profil kemampuan dan 16 soal uji dari keluarga berbeda. Prediktor tujuh mode Qwen dibekukan. Dua mode SmolLM2-360M menggunakan instruksi berbeda dan batas 48/88 token pada bobot yang sama. Kedua router lulus 2/16, sama dengan batas atas kandidat. Tidak ada bukti peningkatan pada soal baru. Ini bukan validasi tujuh Qwen. [Spesifikasi dan penilai Monty](../../pipeline/week15_fresh.py) · [Manifest](results/general/fresh_manifest.json) · [56 generasi lokal](results/general/fresh_generations.jsonl).
- Target 81% dan gerbang 93% pada pilot, serta 55% dan gerbang 75% pada transfer belum tercapai. Batas dua panggilan dan ukuran di bawah 5 MB tercapai. [Empat ekspor JSON](results/general/manifest.json) berukuran 40.231–50.148 byte, tidak termasuk bobot LLM atau dependensi Python.

### Menjalankan profil generalisasi

Jalankan dari akar repositori dengan arsip yang sama seperti kebijakan awal. Perintah pertama memakai generasi SmolLM2 tersimpan. Untuk membuat ulang generasi CPU, gunakan perintah `pipeline.week15_smoke` di bagian reproduksi dengan nama modul diganti `pipeline.week15_fresh`.

```sh
uv run --no-project --python 3.12 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 --with lightgbm==4.6.0 python -B -m pipeline.week15_general_replay
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with fastapi --with httpx --with uvicorn python -B -m pipeline.week15_service --general --policy weeks/week15_pure_routing/results/general/expanded.json --config weeks/week15_pure_routing/local.example.json
```

`router.json` dan `router3.json` di `results/general/` dilatih dari pilot. `expanded.json` menggunakan semua kelompok pilot dan transfer sebagai kumpulan pengembangan setelah evaluasi. Jangan menilai ekspor itu pada arsip yang sama sebagai uji independen. `smollm2.json` berisi profil kedua mode lokal. LightGBM hanya diperlukan untuk melatih prediktor, bukan untuk melayani permintaan.

Format JSONL mengikuti bagian kalibrasi di bawah. Tambahkan `group` pada setiap baris untuk menyatukan variasi dari sumber yang sama (default: prompt persis) dan `latency_ms` pada setiap model jika tersedia. Gunakan `python -m pipeline.week15_calibrate observations.jsonl policy.json --general` dengan minimal enam kelompok dan dua model. Enam kelompok cukup untuk menjalankan kode, bukan untuk mengestimasi cakupan dengan baik. Tambahkan ID baru dengan `python -m pipeline.week15_calibrate new.jsonl updated.json --onboard policy.json`. Perintah kedua tidak melatih ulang prediktor atau mengubah ambang. Saat melayani profil baru, tambahkan `--general`. Respons `router` menyertakan `repair`, `harm`, `certain`, `ood`, `distance` dan `second_risk`. Jika router berhenti sebelum menilai alternatif, `repair`, `harm` dan `gain` bernilai nol karena tidak dihitung.

## Eksperimen lanjutan: pemeriksaan draf

**Pilot mencapai 483/600 (80,50%) dengan tujuh konfigurasi Qwen yang sama. Pada transfer, hasilnya justru turun.** Profil ini opsional. Gunakan kebijakan awal untuk tiga model tanpa *thinking*.

| Metrik pilot | Week 15 awal | Dengan pemeriksaan tambahan |
|---|---:|---:|
| Lulus tes akhir | 467 | 483 |
| Lulus tes publik dan akhir | 464 | 480 |
| Akurasi gerbang | 89,17% | 91,50% |
| Cakupan oracle | 94,92% | 98,17% |
| Panggilan model | 725 | 739 |
| Estimasi USD/1.000 | 5,1166 | 5,0782 |

**Perubahan.** [Pemeriksa statis](../../pipeline/week15_review.py) menandai risiko pada struktur kode, misalnya indeks datar ketika pengguna meminta koordinat, atau objek hasil optimisasi ketika pengguna meminta koefisien. Peringatan memicu panggilan kedua. Router mempertahankan draf pertama jika keduanya meragukan. Untuk fungsi koleksi yang gagal tes publik, router mencoba model kecil. Jika draf kedua lulus tes publik, hasil itu lebih kuat daripada peringatan heuristik. Versi pertama yang tidak membedakan keduanya berhenti di 480/600.

**Batas bukti.** Kami menyusun aturan dan memilih model cadangan setelah melihat kegagalan pilot dan alternatif yang lulus. Saat inferensi, router tidak melihat identitas soal, label akhir, atau keluaran model yang tidak dipanggil. Pemisahan lima lipatan hanya melindungi pelatihan statistik, bukan perancangan aturan secara manual. Kenaikan 16 keputusan berasal dari sembilan kelompok sumber: data science +13 dan penulisan fungsi +3. Tidak ada kelulusan yang hilang. Draf pertama tetap lulus 416 kali. Selisih +2,67 poin (IK 95% eksploratif +1,00 hingga +4,64) tidak membuktikan tingkat kelulusan populasi di atas 80%. Dengan syarat tes publik dan akhir sekaligus, hasilnya tepat 80,00%.

**Transfer.** Pada 10.475 keputusan dengan tiga model tanpa *thinking*, pemeriksaan tambahan memperbaiki empat jawaban dan merusak 23. Hasil turun dari 5.500 menjadi 5.481 (52,51% menjadi 52,32%; selisih −0,18 poin, IK 95% −0,39 hingga −0,02). Penulisan fungsi kehilangan 13 kelulusan bersih dan data science enam. Komposisi soal dan pilihan model sama-sama berbeda. Belum ada pengujian pada soal baru dengan tujuh konfigurasi lengkap. Karena itu profil ini tidak mengganti kebijakan awal.

**Reproduksi.** Setelah menyiapkan arsip dan lingkungan di bawah, jalankan `python -B -m pipeline.week15_review_replay`. Skrip memeriksa hash, mereproduksi keputusan awal, dan membandingkan jawaban pada indeks ulangan yang sama. Uji dengan `python -B -m pytest -q pipeline/tests/test_week15_review.py`. Untuk mencoba profil tujuh mode di layanan lokal, gunakan `--policy weeks/week15_pure_routing/results/review/router.json` dan server sesuai mode yang tersedia. API tanpa tes publik terstruktur tidak mengaktifkan jalur kegagalan tes koleksi. Skor pilot bukan hasil API.

[Pilot dan ablasi](results/review/pilot_summary.csv) · [Pemicu](results/review/pilot_triggers.csv) · [Interval](results/review/pilot_paired.csv) · [Keputusan](results/review/pilot_decisions.csv) · [Transfer dan ablasi](results/review/transfer_summary.csv) · [Pemicu transfer](results/review/transfer_triggers.csv) · [Interval transfer](results/review/transfer_paired.csv) · [Keputusan transfer](results/review/transfer_decisions.csv)

## Hasil utama kebijakan awal

| Arsip dan kebijakan | Lulus tes akhir | Akurasi gerbang | Cakupan oracle | Panggilan | Estimasi USD/1.000 |
|---|---:|---:|---:|---:|---:|
| Pilot · Week 13 `guarded_pure` | 466/600 (77,67%) | 88,33% | 94,72% | 720 | 5,0873 |
| Pilot · Week 15 `pure` | 467/600 (77,83%) | 89,17% | 94,92% | 725 | 5,1166 |
| Transfer · Week 12 `v2` | 5.371/10.475 (51,27%) | 54,61% | 85,06% | 11.497 | 0,2770 |
| Transfer · Week 15 `pure` | 5.500/10.475 (52,51%) | 66,81% | 87,11% | 12.431 | 0,2993 |

**Pilot.** Dari 184 draf pertama yang salah, 62 lolos tanpa eskalasi, sebelumnya 67. Tiga draf benar tetap memicu panggilan kedua. Akurasi gerbang naik 0,83 poin persentase (IK 95% 0,00–2,01), sedangkan tingkat kelulusan naik 0,17 poin (0,00–0,50). Sebanyak 464 jawaban lulus tes publik dan akhir. Sasaran kelulusan >80%, gerbang >93%, dan cakupan >97% belum tercapai. Menu awal hanya memiliki jawaban benar pada 492 dari 600 keputusan. Untuk melampaui 80%, router perlu menyelamatkan setidaknya 14 lagi dari 25 peluang yang tersisa tanpa kehilangan jawaban benar.

**Transfer.** Akurasi gerbang naik 12,20 poin (IK 95% 10,72–13,74). Draf salah yang tidak terdeteksi turun dari 4.518 menjadi 3.412; eskalasi draf benar turun dari 237 menjadi 65. Ada 183 perbaikan dan 54 kemunduran pada jawaban akhir: selisih +1,23 poin (IK 95% +0,65 hingga +1,83). Kenaikan berasal dari penalaran kode (+146) dan data science (+23). Penulisan fungsi kehilangan 40 kelulusan bersih. Algoritma dan perbaikan bug tidak berubah. Biaya model simulasi naik 8,05%; hasil ini tidak membuktikan keunggulan pada anggaran sama.

**Definisi.** Akurasi gerbang menghitung apakah model kedua dipanggil ketika jawaban pertama salah, atau tidak dipanggil ketika jawaban pertama benar. Ini bukan akurasi memilih model pertama. Jumlah kelulusan pertama tidak berubah dari pembanding: 416/600 dan 5.172/10.475. Cakupan oracle membagi kelulusan akhir dengan banyaknya keputusan yang memiliki setidaknya satu jawaban benar pada indeks ulangan yang sama (492 dan 6.314). Penyebut oracle tidak digunakan saat inferensi. Gerbang bisa benar walaupun model kedua juga gagal.

[Hasil pilot](results/pilot_summary.csv) · [Transfer](results/transfer_summary.csv) · [Jenis tugas pilot](results/pilot_slices.csv) · [Jenis tugas transfer](results/transfer_slices.csv) · [Jejak pilot](results/pilot_decisions.csv) · [Jejak transfer](results/transfer_decisions.csv)

## Apa yang membantu?

[Penilai pasangan](../../pipeline/week15_policy.py) mengelompokkan permintaan menurut bentuk antarmuka publik, bukan nama dataset. Pada setiap pasangan berurutan, ia menghitung manfaat penggantian yang benar-benar dipilih, termasuk kehilangan jawaban benar, serta estimasi biaya. Untuk penggunaan dengan sedikit data, pasangan acuan dipertahankan kecuali keunggulan utilitas melebihi `1/sqrt(jumlah kelompok sumber)`. Ini aturan konservatif, bukan batas signifikansi. Model baru tanpa acuan menggunakan tabel hasil kalibrasinya sendiri.

Prediktor risiko memakai rata-rata kesalahan menurut model, jenis kontrak, dan kondisi draf, ditambah koreksi ridge berdasarkan sintaks, struktur kode, dan pemakaian token. Arsip tidak mencatat logprob atau entropi token. Jika pemeriksa tidak menemukan kontradiksi, model kedua hanya dipanggil bila risiko setidaknya 0,5 dan estimasi manfaat setelah biaya melebihi 0,06. Untuk dua draf yang sama-sama bersih, perpindahan juga memerlukan penurunan risiko lebih dari 0,06. Risiko bukan probabilitas kebenaran yang dijamin. Kesalahan kalibrasi rata-rata berbobot pada sepuluh rentang risiko: [pilot](results/pilot_calibration.csv) 0,041 dan [transfer](results/transfer_calibration.csv) 0,081.

[Pemeriksa baru](../../pipeline/week15_verify.py) menguji satu usulan `ARGS` terhadap fungsi dan target publik di Monty. Jika soal melarang pemanggilan fungsi, pemeriksa hanya memeriksa bentuk, tipe atau panjang hasil secara statis. Pemeriksa juga menilai tanda tangan fungsi dan kontrak fragmen serta [contoh literal dalam prompt](../../pipeline/week15_examples.py). Eksekusi terbatas berlangsung di interpreter terisolasi, tanpa akses berkas host, jaringan, maupun fungsi eksternal. Kontrak yang tidak didukung tidak dianggap gagal.

- **Ablasi pemeriksa.** Tanpa pemeriksaan tambahan (`no_new_checks`), hasil transfer 5.342. Mengaktifkannya menambah 158 kelulusan bersih (+1,51 poin; IK 95% +1,07 hingga +1,99). Model yang dipanggil tetap satu-satunya sumber jawaban.
- **Ablasi pemeringkatan.** Pemeringkatan bebas (`unconstrained`) hanya lulus 451 kali di pilot dan 5.339 kali di transfer. Versi awal sebelum pemeriksaan contoh publik memberi 454 dan 5.337. Setelah meninjau kegagalan versi awal, kami menambahkan batas pergantian pasangan dan memeriksa contoh publik. Pada hasil akhir, `fixed_start` dan `fixed_pair` menyamai `pure`. Menonaktifkan pemicu berbasis risiko (`hard_only`) menghemat tujuh panggilan transfer tanpa mengubah jumlah kelulusan. Belum ada bukti manfaat tambahan dari pemeringkatan bebas atau prediktor risiko terhadap tingkat kelulusan.
- **Interpretasi.** Ambil pemeriksaan kontrak sebagai perubahan yang paling didukung. Jangan mengganti semua jalur produksi berdasarkan hasil ini. Penulisan fungsi memerlukan pengujian terpisah dan 31 draf data science yang salah di pilot masih lolos tanpa eskalasi.

## Protokol dan keterbatasan

Pilot memuat 200 soal × 3 ulangan, 199 kelompok sumber, tujuh konfigurasi Qwen. Setiap model evaluasi dilatih pada empat lipatan dan diuji pada lipatan tersisa. Semua ulangan dan soal dari sumber yang sama berada di satu lipatan. Ekspor akhir dilatih ulang pada seluruh pilot, bukan dipakai untuk menghitung skor pilot. Pada transfer, tiga konfigurasi tanpa *thinking* (1,7B, 4B, 8B) dikalibrasi dari pilot. Seluruh 1.479 kelompok transfer (2.095 soal × 5 ulangan) berbeda dari kelompok pilot. Pembanding murni transfer adalah V2 yang divalidasi silang pada arsip transfer, karena Week 13 hanya menyimpan jalur hibrida di sana. Ini bukan perbandingan terhadap hasil 63,46% hibrida Week 14.

Interval persentil memakai 5.000 sampel ulang berpasangan menurut kelompok sumber, seed 42. Semua ulangan tetap bersama. Kedua arsip sudah diperiksa pada minggu sebelumnya dan dalam pengembangan ini. Interval tidak mengoreksi pemilihan kebijakan atau perbandingan berganda. Hasil signifikan pada transfer bersifat eksploratif, bukan konfirmasi pada data baru atau klaim SOTA. Tarif Qwen mengikuti skenario Week 12, termasuk kedua draf bila diambil. Angka USD merupakan estimasi, bukan tagihan. Eksperimen tidak memanggil layanan model berbayar.

[Selisih kelulusan pilot](results/pilot_paired.csv) · [Transfer](results/transfer_paired.csv) · [Selisih gerbang pilot](results/pilot_gate_paired.csv) · [Transfer](results/transfer_gate_paired.csv) · [Hash, pemicu, ukuran dan waktu](results/manifest.json)

## Uji terpisah: 50 soal baru di MCI

[Soal dan acuan](../../pipeline/week15_holdout.py) disusun khusus untuk uji ini. Masing-masing kategori mendapat sepuluh soal: algoritma, penulisan fungsi, perbaikan bug, penalaran kode, dan pengolahan data. Soal pengolahan data memakai pustaka standar Python, bukan DS-1000. Soal algoritma memakai `class Solution`. Tidak ada pengambilan sampel acak dari populasi tugas produksi. Pemeriksaan duplikasi mencakup ID kelompok dan kecocokan teks setelah normalisasi terhadap pilot, arsip utama, dan soal SmolLM2. Pemeriksaan ini tidak menyingkirkan kemiripan konsep atau paparan saat prapelatihan.

**Perbandingan utama:** profil `review` yang mencapai 80,50% pada pilot melawan Qwen3-8B Thinking tetap pada soal yang sama. Profil `pure` dan `general` menjadi pembanding tambahan. [Manifest](results/holdout_manifest.json) mengunci tiga kebijakan, kode, soal, dan revisi bobot sebelum inferensi. Tidak ada penyesuaian pada 50 soal ini. Tujuh konfigurasi berasal dari empat checkpoint, bukan tujuh keluarga model. Satu generasi per konfigurasi dan soal, seed 42 ditambah indeks soal, batas 8.192 token langsung atau 16.384 token *thinking*. Setiap kebijakan boleh mengambil paling banyak dua keluaran tanpa mengubah teksnya.

[Runner](../../pipeline/week15_grid.py) menilai jawaban di Docker tanpa jaringan. Tes publik terpisah dari tes akhir. `report.json` memuat hasil per soal, jumlah kelulusan pertama dan akhir, jumlah panggilan, kemenangan dan kekalahan terhadap 8B Thinking, serta batas atas jika selalu memilih jawaban benar yang tersedia. Interval persentil 95% memakai 5.000 sampel ulang berpasangan dalam kategori, seed 42. Satu soal bernilai dua poin persentase. Hasil ini untuk diagnosis, bukan klaim SOTA atau perbandingan biaya setara.

Untuk reproduksi, jalankan `python -B -m pipeline.week15_grid --freeze` dari akar repo dengan arsip lokal, lalu pindahkan `runs/week15/manifest.json` dan berkas di `inputs` ke direktori kerja terpisah di MCI. Gunakan lingkungan Week 11, NumPy dan `pydantic-monty==1.7.0` dengan `monty.exe` pada PATH atau `MONTY_BIN`. Buat direktori `tmp`. Jalankan `--preflight` untuk tes acuan, lalu modul tanpa argumen untuk memulai atau melanjutkan. `runs/week15/PAUSE` meminta proses melepas GPU. Setelah semua 350 keluaran dinilai, `--report` menghitung ulang ringkasan dari hasil tersimpan.

### Eksperimen setelah melihat hasil MCI

[Hasil beku](results/holdout_report.json): pada 50 soal, `review` dan `pure` masing-masing lulus 40. `general` dan 8B Thinking lulus pada 44 soal yang sama. [Cascade](../../pipeline/week15_cascade.py) dibuat **setelah** meninjau kegagalan tersebut. Hasilnya pada grid ini bersifat eksploratif, bukan validasi baru. Profil dan hasil eksperimen awal tidak ditimpa.

Cascade memilih 4B Thinking untuk penalaran literal dan penulisan fungsi dengan tes publik, serta 8B Thinking untuk tugas lain bila tersedia. Jika jawaban terpotong atau kosong, ia memprioritaskan 4B Instruct tanpa *thinking*. Pemeriksa juga menandai risiko irisan `-len(x)` ketika prompt menyebut input kosong: `-0` menjadi `0`. Router mengembalikan jawaban asli dari maksimal dua model. Nilai `risk` dan `gain` kosong karena aturan ini tidak mengestimasi probabilitas.

Jalankan `python -B -m pipeline.week15_cascade_replay` dengan arsip pilot, 350 berkas asli `runs/week15/raw/` dan dependensi layanan Week 15. [Ringkasan](results/cascade/summary.json) membandingkan [pilot](results/cascade/pilot.csv), [grid MCI](results/cascade/grid.csv) dan [simulasi tanpa tes publik](results/cascade/chat.csv). Simulasi memakai keluaran yang sama, bukan permintaan HTTP baru. Interval memakai 5.000 sampel ulang berpasangan menurut kelompok sumber, seed 42, tanpa koreksi pemilihan aturan. Jumlah token keluaran mencakup kedua panggilan bila ada, bukan ukuran langsung biaya GPU.

Untuk layanan, gunakan `python -B -m pipeline.week15_service --cascade --config local.json` sebagai alternatif `--policy`. Petakan `qwen3-8b-think`, `qwen3-4b-original-think` dan `qwen3-4b` ke endpoint lokal yang sesuai. Pemilihan terbatas pada mode yang tersedia. Tanpa tes publik, permintaan fungsi biasa bisa masuk kategori `unknown`.

### Validasi terpisah: 100 soal baru

[Protokol beku](results/pair100_manifest.json) · [100 keputusan dan hasil](results/pair100_report.json) · [Pemeriksaan numerik](results/pair100_native.json)

Cascade lulus **74/100**, dibandingkan **78/100** untuk Qwen3-8B Thinking tetap. Cascade menang sendiri pada 3 soal dan kalah sendiri pada 7 soal. Selisih −4 poin persentase (IK 95% −10 sampai +2; uji McNemar eksak dua sisi, p = 0,344). Hasil ini tidak menunjukkan keunggulan Cascade. Pada penulisan fungsi Cascade tertinggal 12–18, pada penalaran kode unggul 14–12, dan pada tiga kategori lain jumlah kelulusannya sama. Cascade memerlukan 108 panggilan dan 647.639 token keluaran, dibandingkan 100 panggilan dan 581.096 token untuk 8B tetap.

[Validasi](../../pipeline/week15_pair.py) memakai 20 soal per kategori, satu sampel per konfigurasi yang dibutuhkan. Kedua strategi berbagi jawaban 8B yang sama. Dari 145 generasi unik, 100 berasal dari 8B Thinking, 40 dari 4B Thinking dan 5 dari 4B Instruct. Keputusan dikunci sebelum tes privat. Interval memakai 5.000 sampel ulang berpasangan dalam kategori, seed 42. Soal disusun khusus, bukan sampel acak trafik produksi. Tidak ada oracle tujuh mode.

**Perubahan teknis saat pengambilan data:** pemeriksaan CUDA Graph 4B Instruct gagal sebelum model itu menghasilkan jawaban (kemiripan kosinus 0,995717; batas 0,997). [Pemulihan](../../pipeline/week15_pair_native.py) memakai cache dinamis Transformers dan SDPA untuk kelima panggilan tersebut. Seluruh 20 pemeriksaan terhadap inferensi tanpa cache lolos dengan toleransi semula. Hash 140 hasil terdahulu tetap sama sebelum penambahan nilai tes privat. Untuk kondisi ini, jalankan `python -B -m pipeline.week15_pair_native` di direktori Pair100 yang belum dikunci, lalu lanjutkan `python -B -m pipeline.week15_pair`.

### Anchor: 8B sebagai pilihan awal untuk kode

Pada Pair100, Cascade kalah enam soal penulisan fungsi karena langsung memilih 4B Thinking. [Anchor](../../pipeline/week15_anchor.py) memilih 8B Thinking untuk penulisan fungsi, perbaikan, algoritma, potongan kode dan pencarian argumen. Hanya prediksi keluaran dengan format `ANSWER = <value>` yang langsung memakai 4B Thinking. Router meminta jawaban kedua jika pemeriksaan publik menemukan masalah. Jika kedua jawaban bermasalah, router mempertahankan jawaban pertama. Maksimal dua panggilan, tanpa menyunting jawaban atau melatih model tambahan.

| Uji ulang | 8B Thinking | Pilihan pertama Anchor | Anchor akhir | Menang/kalah vs 8B | Panggilan | Perubahan token keluaran vs 8B |
|---|---:|---:|---:|---:|---:|---:|
| [Pilot, 200 soal × 3](results/anchor/pilot.csv) | 447/600 | 446/600 | 473/600 | 27/1 | 690 | +11,40% |
| [MCI, 50 soal](results/anchor/grid.csv) | 44/50 | 45/50 | 47/50 | 3/0 | 53 | +0,85% |
| [Pair100](results/anchor/pair100.csv) | 78/100 | 79/100 | 80/100 | 3/1 | 104 | +3,50% |

Ketiga set sudah dilihat saat merancang Anchor. **Angka 80/100 merupakan hasil uji ulang, bukan pengganti hasil prospektif Cascade 74/100.** Pada Pair100, penulisan fungsi naik dari 12 menjadi 18 dari 20, sama dengan 8B. Seluruh keunggulan bersih atas 8B berasal dari penalaran kode. Selisih +2 poin memiliki interval 95% −2 hingga +6. Pada pilot, jawaban pertama saja masih kalah satu dari 8B. Keuntungan terutama berasal dari pemeriksaan dan panggilan kedua. Token keluaran bukan biaya GPU.

[Ringkasan dan sidik data](results/anchor/summary.json) memakai 5.000 sampel ulang berpasangan per kelompok sumber, seed 42. [Simulasi chat](results/anchor/chat.csv) menghapus akses tes contoh pada 50 soal yang sama. [Kontrol tiga mode](results/anchor/pilot_reduced.csv) meniadakan 4B Thinking. Semua perbandingan tetap menghitung panggilan kedua meskipun jawabannya ditolak.

**Uji transfer arsip.** Dari 50 soal `smoke_think`, 37 kelompok tidak tumpang tindih dengan pilot, grid MCI atau Pair100 setelah penyaringan kelompok sumber dan pencocokan teks tanpa spasi atau perbedaan kapitalisasi. Semuanya pernah muncul di kumpulan 2.433 soal untuk model tanpa *thinking*. Jadi ini uji perpindahan konfigurasi dan batas token, bukan bukti pada soal yang sepenuhnya baru. [Tiga mode](results/anchor/smoke.csv) lulus 27/37; 8B lulus 26/37. Arsip memakai batas 8.192 token untuk *thinking* dan 3.072 untuk jawaban langsung.

Setelah empat panggilan 4B Thinking dilengkapi di MCI, [Anchor empat mode](results/anchor/smoke_full.csv) **seri 26/37** dengan 8B: satu perbaikan pada tugas perbaikan kode dan satu kesalahan baru pada prediksi keluaran. Interval selisih 95% −8,11 hingga +8,11 poin. Jawaban 8B dari arsip dinilai ulang di Docker pada empat soal tersebut dan semua nilainya cocok. Keempat generasi tambahan memakai seed 42 + indeks pada 37 soal, batas 8.192 token dan siklus kerja GPU 60%. Model dijalankan di lingkungan berbeda dari arsip, sehingga waktu inferensi tidak dibandingkan.

**Varian setelah melihat hasil transfer.** [Guarded](../../pipeline/week15_guarded.py) selalu memulai dengan 8B Thinking jika tersedia. Ia tidak langsung menyerahkan prediksi keluaran kepada 4B. Peningkatan hanya berasal dari panggilan kedua ketika pemeriksaan publik menemukan masalah. Semua perbandingan Guarded di bawah bersifat eksploratif.

| Set | Guarded | 8B | Menang/kalah | Panggilan | Tambahan token keluaran |
|---|---:|---:|---:|---:|---:|
| [Pilot](results/anchor/guarded_pilot.csv) | 474/600 | 447/600 | 27/0 | 690 | 12,08% |
| [Grid](results/anchor/guarded_grid.csv) | 46/50 | 44/50 | 2/0 | 53 | 1,07% |
| [Pair100](results/anchor/guarded_pair100.csv) | 79/100 | 78/100 | 1/0 | 105 | 4,47% |
| [Transfer](results/anchor/guarded_smoke.csv) | 27/37 | 26/37 | 1/0 | 47 | 5,43% |

Guarded belum teruji pada kelompok baru setelah kebijakannya ditetapkan. Pada Pair100 dan transfer, mengeluarkan satu soal yang berhasil diperbaiki menghapus seluruh keunggulannya. Untuk mencoba profil ini, ganti `--anchor` dengan `--guarded` pada perintah API di bawah.

**Reproduksi.** Jalankan `python -B -m pipeline.week15_anchor_replay` dengan arsip pilot, grid, Pair100 dan `runs/smoke_think` termasuk `runs_sandbox.jsonl`. [Pemutar ulang](../../pipeline/week15_anchor_replay.py) memeriksa sidik kebijakan dan membuat `runs/week15/anchor37/inputs.json`. Untuk melengkapi empat panggilan 4B Thinking yang tidak ada di arsip, salin berkas itu ke `runs/anchor37/inputs.json` di lingkungan Pair100 MCI. Jalankan `python -B -m pipeline.week15_anchor_transfer` dengan [pekerja transfer](../../pipeline/week15_anchor_transfer.py) dan modul Anchor. Salin `runs/anchor37/supplement.json` ke `runs/week15/anchor37/` di mesin lokal, lalu ulangi perintah pertama. Tanpa berkas tambahan, laporan hanya mencantumkan batas hasil empat mode, bukan perkiraan nilai yang hilang.

**API lokal.** Sesuaikan [konfigurasi empat mode](anchor.example.json) dengan server lokal, lalu jalankan `python -B -m pipeline.week15_service --anchor --config weeks/week15_pure_routing/anchor.example.json --timeout 900`. Profil ini opsional. `--cascade` tetap menjalankan kebijakan asli. API chat tidak menerima tes privat atau menjalankan tes contoh dari arsip.

### Arah riset berikutnya

Pada profil `general`, pemilihan pertama masih memaksimalkan perkiraan kelulusan satu model dikurangi biaya. Profil `pure` sudah memperhitungkan manfaat panggilan kedua. Uji berikutnya: pertahankan gerbang dan bandingkan pemilihan pertama `general` dengan model tetap terbaik dari data latih serta prediksi manfaat **jawaban akhir** setelah eskalasi. Hitung juga kerugian ketika penggantian membuang jawaban yang benar. Gunakan lipatan sumber arsip lama, anggaran setara dan kontrol acak dengan komposisi model yang sama. Jangan gunakan hasil 50 soal ini untuk memilih ambang.

Dasar metode: [Dekoninck dkk., ICML 2025](https://proceedings.mlr.press/v267/dekoninck25a.html) untuk nilai pilihan lanjutan, [Jitkrittum dkk., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract.html) untuk keputusan eskalasi, dan [ContextualRouter, EACL 2026](https://aclanthology.org/2026.eacl-srw.22/) untuk pemilihan berdasarkan riwayat tugas serupa. Ketiganya memberi hipotesis, bukan bukti peningkatan pada VeriDART.

## Menjalankan API lokal

Layanan [Week 15](../../pipeline/week15_service.py) terpisah dari layanan KNN lama. Tidak ada kunci API komersial. Siapkan server model lokal yang menerima `POST /v1/chat/completions` non-streaming dan mengembalikan teks, `finish_reason`, `usage.prompt_tokens` dan `usage.completion_tokens`. Salin [contoh konfigurasi](local.example.json), sesuaikan `serving_id`, port dan opsi *thinking* dengan server yang tersedia. Hapus entri model yang tidak dijalankan. Contoh tidak mengunduh atau menyalakan model. Gunakan server lokal yang tidak meneruskan trafik ke penyedia berbayar.

```sh
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with fastapi --with httpx --with uvicorn python -B -m pipeline.week15_service --policy weeks/week15_pure_routing/results/router_non_thinking.json --config weeks/week15_pure_routing/local.example.json --port 8000
```

Gunakan `http://127.0.0.1:8000/v1` sebagai base URL klien. `GET /health` memeriksa layanan router saja. `GET /v1/models` menampilkan konfigurasi, bukan bukti bahwa setiap server model siap. Kirim JSON berikut ke `POST /v1/chat/completions`:

```json
{"model":"router","messages":[{"role":"user","content":"Write a Python function that adds two integers. Return code only."}],"max_tokens":256,"router":{"allowed_models":["qwen3-4b","qwen3-8b"]}}
```

`model` juga bisa diisi ID logis untuk mengunci satu pilihan. Respons menyertakan `router.calls`, `router.returned`, risiko, alasan, dan total token seluruh panggilan. Hanya alamat loopback numerik yang diterima. Tidak ada pengalihan HTTP, percobaan ulang otomatis, streaming, eksekusi skrip tes dari klien, atau pembelian ketiga. Layanan memakai pesan pengguna terakhir untuk routing dan meneruskan seluruh riwayat ke model. Layanan tidak punya tes publik terstruktur dari arsip, jadi skor luring tidak boleh dikutip sebagai skor API.

[Uji langsung](results/live_smoke.json) memakai satu SmolLM2-360M Q4_K_M di CPU dengan dua batas token (12 dan 64), bukan dua model independen. Empat generasi untuk kalibrasi kecil dan tiga permintaan menghasilkan urutan 2, 2, 1 panggilan. Uji memeriksa kesamaan teks mentah terpilih dan penjumlahan token, bukan kualitas jawaban. Bobot Qwen di MCI tidak diuji langsung. [Ekspor tujuh mode](results/router.json) dan [ekspor tiga mode](results/router_non_thinking.json) masing-masing 134.514 dan 25.514 byte. Waktu pada manifest memakai cache hangat, tanpa latensi generasi atau jaringan.

## Mengganti keluarga model

Jangan mengganti nama model baru menjadi Qwen. Bandingkan model lokal pada permintaan kalibrasi terpisah, dengan menu lengkap yang konsisten per baris. Simpan JSONL dengan `prompt`, `has_tests` dan `models`. Tiap ID di `models` memuat `draft` (`code`, `valid`, `compile_ok`, `truncated`, `prompt_tokens`, `output_tokens`, `reasoning_tokens`), `passed` (0/1 dari penilai terpisah) dan `usd` (biaya per permintaan, nol bila memang tidak dihitung). `valid` hanya dari sintaks dan pemeriksaan publik. Jangan masukkan label tes akhir ke `draft`. Kalibrasi memakai seluruh baris yang diberikan, jadi sisihkan dulu kelompok evaluasi. Cocokkan ID logis pada konfigurasi server dengan kebijakan hasil kalibrasi.

```sh
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 python -B -m pipeline.week15_calibrate observations.jsonl local-policy.json
```

## Reproduksi dari akar repositori

Siapkan [arsip lokal Week 12](../week12_lightweight_routing/README.md#reproduction) dan tabel keputusan Week 13. Berkas generasi mentah tidak seluruhnya didistribusikan di Git. `--pilot-only` melewati transfer. Perintah terakhir memakai bobot dan wheel CPU Windows dari eksperimen Week 13.

```sh
uv run --no-project --python 3.12 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -B -m pipeline.week15
uv run --no-project --python 3.12 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 --with pytest --with fastapi --with httpx --with uvicorn python -B -m pytest -q pipeline/tests/test_week15.py pipeline/tests/test_week15_service.py pipeline/tests/test_week15_verify.py
uv run --no-project --python 3.12 --with numpy --with pydantic-monty==1.7.0 --with fastapi --with httpx --with 'llama-cpp-python @ https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp312-cp312-win_amd64.whl' python -B -m pipeline.week15_smoke
```
