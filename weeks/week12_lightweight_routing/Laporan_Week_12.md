# Week 12 — VeriDART-V2

Replay offline dari hasil yang sudah tersimpan, tanpa generasi baru atau eksekusi jawaban. Waktu replay tercatat: 50,6 detik; ini bukan latensi layanan.

## Pilot lintas model dan mode

200 soal, 199 grup asal, 600 keputusan per kebijakan.

**Target operasional pilot: tidak terpenuhi.**

- Akurasi ≥80%: 77,00% (tidak terpenuhi).
- API ≤5,409 USD/1.000: 4,956 (terpenuhi).
- API tidak lebih mahal dari pembanding terkoreksi (4,788 USD/1.000): tidak terpenuhi.
- Maksimal dua panggilan: 2 (terpenuhi).

Bukti peningkatan terhadap pembanding terkoreksi berlaku pada replay pilot ini.
Penghematan biaya tidak menggantikan target akurasi 80%.

| Kebijakan | Lulus / total | Akurasi | API (USD/1.000) | GPU (USD/1.000) | Panggilan / permintaan | Panggilan kedua |
| --- | --- | --- | --- | --- | --- | --- |
| VeriDART-V2 | 462/600 | 77,00% | 4,956 | 5,976 | 1,220 | 22,0% |
| VeriDART terkoreksi | 440/600 | 73,33% | 4,788 | 5,402 | 1,382 | 38,2% |
| VeriDART historis (γ=0,02) | 458/600 | 76,33% | 5,409 | — | — | — |
| V0 (contract) | 462/600 | 77,00% | 4,888 | 5,821 | 1,177 | 17,7% |
| 8B tetap | 447/600 | 74,50% | 6,906 | 5,807 | 1,000 | 0,0% |
| Model tetap terbaik di data latih | 447/600 | 74,50% | 6,906 | 5,807 | 1,000 | 0,0% |
| Campuran acak dua model | 432,394/600 | 72,07% | 4,785 | 5,424 | 1,000 | 0,0% |
| Ulangan model yang sama | 454/600 | 75,67% | 9,007 | 7,582 | 1,103 | 10,3% |
| Prediksi gagal saja | 462/600 | 77,00% | 4,888 | 5,822 | 1,180 | 18,0% |
| Tiga mode | 462/600 | 77,00% | 4,956 | 5,976 | 1,220 | 22,0% |
| Empat mode | 462/600 | 77,00% | 4,941 | 5,940 | 1,222 | 22,2% |
| Tanpa pola templat awal | 453/600 | 75,50% | 4,971 | 4,486 | 1,350 | 35,0% |
| Tanpa daftar tes MBPP | 450/600 | 75,00% | 5,709 | 6,690 | 1,307 | 30,7% |
| Selalu ganti setelah membeli | 462/600 | 77,00% | 4,900 | 5,851 | 1,180 | 18,0% |
| 4B Original menggantikan Instruct | 457/600 | 76,17% | 5,169 | 6,122 | 1,217 | 21,7% |

| V2 dikurangi pembanding | Δ akurasi (pp) [IK 95%] | Δ API [IK 95%] | Δ GPU [IK 95%] | Δ akurasi terendah saat satu grup dikeluarkan (pp) | Bukti akurasi |
| --- | --- | --- | --- | --- | --- |
| VeriDART terkoreksi | +3,67 [+1,34; +6,17] | +0,168 [-0,534; +0,930] | +0,573 [-0,148; +1,348] | +3,18 (Matplotlib/ds1000/4) | V2 lebih tinggi; IK di atas nol |
| VeriDART historis (γ=0,02) | +0,67 [-1,17; +2,65] | -0,453 [-0,866; -0,055] | — | +0,17 (mbpp_plus/118) | IK memuat nol; belum ada bukti perbedaan (deskriptif; arsip historis) |
| V0 (contract) | +0,00 [+0,00; +0,00] | +0,068 [+0,019; +0,130] | +0,154 [+0,043; +0,292] | +0,00 (Matplotlib/ds1000/140) | IK memuat nol; belum ada bukti perbedaan |
| 8B tetap | +2,50 [+0,17; +5,00] | -1,949 [-2,547; -1,397] | +0,169 [-0,573; +0,919] | +2,01 (cruxeval/723) | V2 lebih tinggi; IK di atas nol |
| Model tetap terbaik di data latih | +2,50 [+0,17; +5,00] | -1,949 [-2,547; -1,397] | +0,169 [-0,573; +0,919] | +2,01 (cruxeval/723) | V2 lebih tinggi; IK di atas nol |
| Campuran acak dua model | +4,93 [+2,45; +7,46] | +0,171 [-0,496; +0,854] | +0,551 [-0,164; +1,346] | +4,55 (mbpp_plus/564) | V2 lebih tinggi; IK di atas nol |
| Ulangan model yang sama | +1,33 [-0,84; +3,67] | -4,051 [-5,037; -3,198] | -1,606 [-2,485; -0,918] | +0,84 (cruxeval/723) | IK memuat nol; belum ada bukti perbedaan |

Tanpa daftar tes MBPP, varian V2 mencapai 75,00%; V2 utama dikurangi varian itu +2,00 [+0,33; +4,00] pp (IK 95%).

### Keputusan draf dan waktu router

| Kebijakan | Draf diterima | Draf salah | Salah dan diterima | Terima \| salah | Salah \| terima | Perbaikan / kerusakan | p50 / p95 (µs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VeriDART-V2 | 468 | 184 | 76 | 41,3% | 16,2% | 46 / 0 | 10,8 / 212,8 |
| VeriDART terkoreksi | 371 | 239 | 74 | 31,0% | 19,9% | 85 / 6 | 4,2 / 11,1 |
| V0 (contract) | 494 | 184 | 81 | 44,0% | 16,4% | 46 / 0 | 0,5 / 0,9 |
| 8B tetap | 600 | 153 | 153 | 100,0% | 25,5% | 0 / 0 | 0,4 / 0,9 |
| Model tetap terbaik di data latih | 600 | 153 | 153 | 100,0% | 25,5% | 0 / 0 | 0,2 / 0,4 |
| Ulangan model yang sama | 538 | 153 | 94 | 61,4% | 17,5% | 7 / 0 | 0,3 / 0,5 |
| Prediksi gagal saja | 492 | 184 | 79 | 42,9% | 16,1% | 46 / 0 | 8,1 / 19,8 |
| Tiga mode | 468 | 184 | 76 | 41,3% | 16,2% | 46 / 0 | 8,0 / 20,3 |
| Empat mode | 467 | 184 | 76 | 41,3% | 16,3% | 46 / 0 | 8,1 / 21,4 |
| Tanpa pola templat awal | 390 | 206 | 88 | 42,7% | 22,6% | 60 / 1 | 10,1 / 88,4 |
| Tanpa daftar tes MBPP | 416 | 187 | 80 | 42,8% | 19,2% | 43 / 6 | 9,6 / 26,3 |
| Selalu ganti setelah membeli | 492 | 184 | 79 | 42,9% | 16,1% | 46 / 0 | 8,1 / 19,9 |
| 4B Original menggantikan Instruct | 470 | 198 | 71 | 35,9% | 15,1% | 55 / 0 | 8,1 / 90,0 |

### Hasil V2 menurut tipe tugas

| Tipe tugas | Soal / keputusan | Akurasi V2 | Δ vs terkoreksi (pp) | API V2 (USD/1.000) | Perbaikan / kerusakan |
| --- | --- | --- | --- | --- | --- |
| algorithm | 40/120 | 64,17% | +7,50 | 12,526 | 5 / 0 |
| bug_fixing | 40/120 | 85,00% | -2,50 | 2,803 | 35 / 0 |
| code_reasoning | 40/120 | 86,67% | +8,33 | 1,927 | 3 / 0 |
| data_science | 40/120 | 69,17% | +5,00 | 4,969 | 0 / 0 |
| function_writing | 40/120 | 80,00% | +0,00 | 2,555 | 3 / 0 |

### Dampak keputusan V2

Dibanding V0, V2 membeli kandidat kedua pada 26 permintaan tambahan dan melewatkannya pada 0 permintaan. Model yang dikembalikan berubah 43 kali. Hasil akhir: 0 salah menjadi benar, 0 benar menjadi salah. Angka ini membandingkan dua kebijakan, bukan jawaban akhir dengan draf pertama.

Pada 120 keputusan data science, V2 meminta kandidat kedua 1 kali. Perubahan biaya API simulasi V2 terhadap arsip historis pada seluruh tipe: -8,37%.

## Transfer non-thinking setelah pembersihan

2095 soal, 1479 grup asal, 10475 keputusan per kebijakan.

Setelah grup asal pilot dikeluarkan, kebijakan yang belajar dilatih ulang dengan validasi silang lima fold menurut grup pada data non-thinking. Ini bukan transfer tanpa pelatihan ulang. Arsip ini pernah dianalisis; hasilnya bukan validasi independen dan tidak dicampur dengan pilot.

| Kebijakan | Lulus / total | Akurasi | API (USD/1.000) | GPU (USD/1.000) | Panggilan / permintaan | Panggilan kedua |
| --- | --- | --- | --- | --- | --- | --- |
| VeriDART-V2 | 5371/10475 | 51,27% | 0,277 | 0,196 | 1,098 | 9,8% |
| VeriDART terkoreksi | 5273/10475 | 50,34% | 0,212 | 0,133 | 1,200 | 20,0% |
| VeriDART historis (γ=0,02) | 5335/10475 | 50,93% | 0,229 | — | — | — |
| V0 (contract) | 5332/10475 | 50,90% | 0,273 | 0,193 | 1,063 | 6,3% |
| 8B tetap | 5134/10475 | 49,01% | 0,262 | 0,168 | 1,000 | 0,0% |
| Model tetap terbaik di data latih | 5134/10475 | 49,01% | 0,262 | 0,168 | 1,000 | 0,0% |
| Campuran acak dua model | 5107,6/10475 | 48,76% | 0,258 | 0,166 | 1,000 | 0,0% |
| Ulangan model yang sama | 5181/10475 | 49,46% | 0,349 | 0,260 | 1,076 | 7,6% |
| Prediksi gagal saja | 5212/10475 | 49,76% | 0,369 | 0,281 | 1,528 | 52,8% |
| Selalu ganti setelah membeli | 5375/10475 | 51,31% | 0,277 | 0,196 | 1,097 | 9,7% |

| V2 dikurangi pembanding | Δ akurasi (pp) [IK 95%] | Δ API [IK 95%] | Δ GPU [IK 95%] | Δ akurasi terendah saat satu grup dikeluarkan (pp) | Bukti akurasi |
| --- | --- | --- | --- | --- | --- |
| VeriDART terkoreksi | +0,94 [+0,49; +1,42] | +0,065 [+0,042; +0,092] | +0,063 [+0,038; +0,093] | +0,87 (Matplotlib/ds1000/94) | V2 lebih tinggi; IK di atas nol |
| VeriDART historis (γ=0,02) | +0,34 [-0,33; +1,00] | +0,047 [+0,027; +0,072] | — | +0,27 (Tensorflow/ds1000/30) | IK memuat nol; belum ada bukti perbedaan (deskriptif; arsip historis) |
| V0 (contract) | +0,37 [+0,07; +0,71] | +0,004 [+0,002; +0,006] | +0,003 [+0,002; +0,006] | +0,32 (humaneval/119) | V2 lebih tinggi; IK di atas nol |
| 8B tetap | +2,26 [+1,46; +3,07] | +0,015 [-0,000; +0,031] | +0,028 [+0,010; +0,046] | +2,17 (humaneval/102) | V2 lebih tinggi; IK di atas nol |
| Model tetap terbaik di data latih | +2,26 [+1,46; +3,07] | +0,015 [-0,000; +0,031] | +0,028 [+0,010; +0,046] | +2,17 (humaneval/102) | V2 lebih tinggi; IK di atas nol |
| Campuran acak dua model | +2,51 [+1,71; +3,32] | +0,019 [+0,003; +0,035] | +0,030 [+0,012; +0,049] | +2,42 (humaneval/102) | V2 lebih tinggi; IK di atas nol |
| Ulangan model yang sama | +1,81 [+1,03; +2,63] | -0,072 [-0,105; -0,041] | -0,064 [-0,104; -0,027] | +1,72 (humaneval/102) | V2 lebih tinggi; IK di atas nol |


### Keputusan draf dan waktu router

| Kebijakan | Draf diterima | Draf salah | Salah dan diterima | Terima \| salah | Salah \| terima | Perbaikan / kerusakan | p50 / p95 (µs) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VeriDART-V2 | 9453 | 5303 | 4518 | 85,2% | 47,8% | 212 / 13 | 9,9 / 99,9 |
| VeriDART terkoreksi | 8375 | 5582 | 3832 | 68,6% | 45,8% | 482 / 102 | 0,4 / 9,2 |
| V0 (contract) | 9817 | 5303 | 4652 | 87,7% | 47,4% | 160 / 0 | 0,5 / 0,8 |
| 8B tetap | 10475 | 5341 | 5341 | 100,0% | 51,0% | 0 / 0 | 0,3 / 0,8 |
| Model tetap terbaik di data latih | 10475 | 5341 | 5341 | 100,0% | 51,0% | 0 / 0 | 0,2 / 0,4 |
| Ulangan model yang sama | 9679 | 5341 | 4559 | 85,4% | 47,1% | 48 / 1 | 0,3 / 0,5 |
| Prediksi gagal saja | 4944 | 5303 | 1405 | 26,5% | 28,4% | 337 / 297 | 18,7 / 60,3 |
| Selalu ganti setelah membeli | 9456 | 5303 | 4518 | 85,2% | 47,8% | 216 / 13 | 8,3 / 19,5 |

### Hasil V2 menurut tipe tugas

| Tipe tugas | Soal / keputusan | Akurasi V2 | Δ vs terkoreksi (pp) | API V2 (USD/1.000) | Perbaikan / kerusakan |
| --- | --- | --- | --- | --- | --- |
| algorithm | 93/465 | 37,20% | +10,32 | 2,288 | 26 / 0 |
| bug_fixing | 110/550 | 69,82% | -0,55 | 0,143 | 53 / 0 |
| code_reasoning | 739/3695 | 41,49% | +0,00 | 0,131 | 0 / 0 |
| data_science | 692/3460 | 41,47% | +1,24 | 0,266 | 0 / 0 |
| function_writing | 461/2305 | 80,09% | +0,43 | 0,153 | 133 / 13 |

### Dampak keputusan V2

Dibanding V0, V2 membeli kandidat kedua pada 364 permintaan tambahan dan melewatkannya pada 0 permintaan. Model yang dikembalikan berubah 569 kali. Hasil akhir: 55 salah menjadi benar, 16 benar menjadi salah. Angka ini membandingkan dua kebijakan, bukan jawaban akhir dengan draf pertama.

Pada 3460 keputusan data science, V2 meminta kandidat kedua 12 kali. Perubahan biaya API simulasi V2 terhadap arsip historis pada seluruh tipe: +20,70%.

## Cara membaca hasil

- Jalankan `python -B -m pipeline.week12` dari root proyek. Sumber: arsip Week 10 dan pool non-thinking, bukan generasi Week 11. V2 memakai Ridge untuk pemilihan akhir serta regresi manfaat bersih setelah keputusan pemilih diprediksi silang. Hanya draf yang dibeli dapat diperiksa. Tanpa dry-run lama, pesan error gabungan, atau tes akhir saat routing.
- Lima fold luar per grup. Satu fold dalam memilih menu dan penalti dari 0, 0,02, 0,06. Jika tak ada yang sesuai anggaran validasi, gunakan yang termurah. Campuran acak memakai ekspektasi harga latih dengan target biaya validasi V2; harga aktual di fold luar bisa berbeda. Pembanding terkoreksi mengestimasi ulang kebijakan direct/cascade dua panggilan dengan verifier satu draf, kalibrasi grup terpisah, prior kontrak publik dan Ridge residual. Ini rekonstruksi terbatas, bukan salinan identik router lama.
- Varian tanpa templat menonaktifkan klasifikasi awal berbasis frasa. Sinyal kontrak variabel eksplisit tetap tersedia. Pencatatan CPU dimulai setelah pembacaan log dan pembuatan kontrak; analisis sintaks dapat memakai cache, dan pembanding terkoreksi memprakomputasi rencana prompt. Jangan membandingkan angka itu sebagai latensi produksi.
- IK persentil 95% dari 5.000 bootstrap grup asal berpasangan (seed 42). Setiap penarikan membawa seluruh soal dan ulangan dalam grup, lalu menghitung rerata per permintaan. Penarikan yang sama dipakai untuk semua pembanding dalam tiap kumpulan. IK per pembanding tidak dikoreksi untuk perbandingan berganda dan tidak mencakup pengulangan pelatihan.
- Biaya API simulasi dan catatan biaya GPU dilaporkan terpisah dalam USD per 1.000 permintaan. Arsip historis dan campuran acak memakai nilai rerata atau ekspektasi, bukan verdict biner per ulangan. Skor historis berasal dari fold arsip; penandingan soal tidak menyamakan protokol pemisahan atau akuntansi. Biaya GPU, jejak panggilan, draf, dan waktu CPU historis tidak diketahui.
- “Diterima” berarti draf pertama dikembalikan tanpa membeli draf kedua. Dua rasio mikro membagi jumlah draf salah yang diterima dengan seluruh draf salah atau seluruh draf yang diterima. Perbaikan/kerusakan berarti hasil akhir mengubah verdict draf pertama dari salah ke benar atau sebaliknya. P50/p95 hanya mengukur CPU router pada replay.
- Kedua arsip pernah dilihat. Hasil tidak mengukur generalisasi ke soal baru, perbaikan repositori lintas berkas, atau dampak biaya dan latensi layanan nyata.

[Ringkasan kebijakan](results_v2/summary.csv) · [Pasangan dan pengaruh grup](results_v2/paired.csv) · [Irisan tipe tugas](results_v2/slices.csv)

[Sensitivitas biaya rata-rata, tes publik dan pasangan](results_v2/sensitivity.csv) · [Seluruh pasangan per soal](results_v2/pairings.csv) · [Pilihan per fold](results_v2/selection.csv) · [Manifest](results_v2/manifest.json)

[Keputusan pilot](results_v2/pilot_decisions.csv) · [Keputusan transfer](results_v2/transfer_decisions.csv) · [Bobot V2 untuk inferensi](results_v2/router.json). Ekspor dilatih ulang pada seluruh pilot dengan konfigurasi paling sering dipilih; skor laporan selalu dari fold luar, bukan model ekspor.
