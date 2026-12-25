# Laporan Week 11: Batas Token dan Kinerja pada GPU yang Sama

## Rancangan eksperimen

Eksperimen membandingkan tiga varian Qwen3 dalam mode *thinking* pada batas 16.384 dan 24.576 token keluaran. Sampel mencakup 40 soal algoritma LiveCodeBench dari `runs/week9/pilot_200x3x7/tasks.jsonl`, dengan tiga pengulangan per soal dan model. Setiap kombinasi model dan batas token memiliki 120 hasil penilaian.

Inferensi memakai RTX 5090 yang sama, BF16, ukuran batch 1, dan Transformers 4.57.6. Setiap pengulangan memakai satu generasi hingga 24.576 token. Jika generasi melampaui 16.384 token, keluaran pada batas rendah dinilai dari prefiks tersebut, dengan durasi dan puncak VRAM yang dicatat saat mencapai batas. Jika EOS tercapai pada atau sebelum batas rendah, kedua batas memakai hasil dan pengukuran yang sama.

## Hasil per konfigurasi

| Model | Batas token | Lulus semua tes | Terpotong | Token/detik aktif | Token/detik wall | GPU-detik/lulus | Puncak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-1.7b-think` | 16.384 | 48/120 (40,00%) | 44/120 (36,67%) | 96,01 | 57,53 | 268,69 | 6850,00 |
| `qwen3-1.7b-think` | 24.576 | 49/120 (40,83%) | 10/120 (8,33%) | 96,05 | 57,56 | 307,87 | 6850,00 |
| `qwen3-4b-original-think` | 16.384 | 74/120 (61,67%) | 39/120 (32,50%) | 63,24 | 37,93 | 247,73 | 12446,00 |
| `qwen3-4b-original-think` | 24.576 | 77/120 (64,17%) | 17/120 (14,17%) | 63,26 | 37,95 | 284,98 | 12446,00 |
| `qwen3-8b-think` | 16.384 | 71/120 (59,17%) | 43/120 (35,83%) | 50,12 | 30,07 | 330,96 | 20704,00 |
| `qwen3-8b-think` | 24.576 | 76/120 (63,33%) | 15/120 (12,50%) | 50,14 | 30,08 | 373,33 | 20704,00 |

**Definisi metrik.** Akurasi adalah proporsi percobaan yang lulus seluruh tes. Keluaran terpotong bila generasi berhenti karena batas token (`length`), bukan karena EOS (`stop`). Laju token memakai total token keluaran, termasuk token penalaran, dibagi total durasi pada konfigurasi tersebut. Durasi aktif mencakup *prefill* dan generasi tanpa jeda yang disengaja; durasi *wall* mencakup jeda tersebut. GPU-detik per jawaban lulus memakai total durasi aktif semua percobaan, termasuk yang gagal, dibagi jumlah kelulusan. Nilai ini adalah proksi waktu komputasi, bukan pengukuran utilisasi GPU, energi, atau biaya. Tanda `—` berarti nilai tidak terdefinisi atau interval tidak dapat dihitung. Kolom `full_test_accuracy` dan `truncation_rate` pada CSV ringkasan memakai skala 0–1.

## Selisih berpasangan dan interval kepercayaan 95%

IK persentil dihitung dari 5.000 sampel *bootstrap* (seed 42). Setiap sampel menarik 40 soal dengan pengembalian. Ketiga pengulangan dan seluruh konfigurasi tiap soal tetap bersama; rasio dihitung ulang dari total pada setiap sampel. IK GPU-detik/lulus tidak dihitung jika salah satu konfigurasi tidak memiliki kelulusan pada setidaknya satu sampel ulang. Interval bersifat eksploratif dan tidak dikoreksi untuk perbandingan berganda.

Selisih batas token adalah 24.576 dikurangi 16.384 pada model yang sama. Selisih antarmodel adalah model kedua dikurangi model pertama pada batas yang sama. Akurasi dan keterpotongan dinyatakan dalam poin persentase (pp). Nilai positif berarti metrik meningkat, termasuk untuk keterpotongan dan GPU-detik/lulus, yang lebih baik jika menurun.

| Perbandingan | Δ akurasi (pp) | Δ terpotong (pp) | Δ token/detik aktif | Δ token/detik wall | Δ GPU-detik/lulus |
|---|---:|---:|---:|---:|---:|
| `qwen3-1.7b-think`: 16.384 → 24.576 | +0,83 [+0,00; +2,50] | -28,33 [-40,83; -17,50] | +0,04 [+0,03; +0,05] | +0,02 [+0,02; +0,03] | +39,18 [+17,45; +79,55] |
| `qwen3-4b-original-think`: 16.384 → 24.576 | +2,50 [+0,00; +6,67] | -18,33 [-27,50; -9,17] | +0,03 [+0,02; +0,03] | +0,02 [+0,01; +0,02] | +37,25 [+14,03; +74,69] |
| `qwen3-8b-think`: 16.384 → 24.576 | +4,17 [+0,83; +8,33] | -23,33 [-34,17; -13,33] | +0,02 [+0,01; +0,02] | +0,01 [+0,01; +0,01] | +42,37 [+9,79; +84,50] |
| `qwen3-1.7b-think` → `qwen3-4b-original-think` (16.384) | +21,67 [+10,83; +34,17] | -4,17 [-16,67; +8,33] | -32,78 [-32,80; -32,74] | -19,60 [-19,62; -19,58] | -20,96 [-167,47; +44,26] |
| `qwen3-1.7b-think` → `qwen3-8b-think` (16.384) | +19,17 [+8,33; +31,67] | -0,83 [-13,33; +11,67] | -45,89 [-45,91; -45,87] | -27,46 [-27,47; -27,44] | +62,26 [-73,75; +148,57] |
| `qwen3-4b-original-think` → `qwen3-8b-think` (16.384) | -2,50 [-6,67; +0,83] | +3,33 [-0,83; +8,33] | -13,12 [-13,13; -13,10] | -7,86 [-7,87; -7,85] | +83,23 [+48,30; +142,34] |
| `qwen3-1.7b-think` → `qwen3-4b-original-think` (24.576) | +23,33 [+11,67; +35,83] | +5,83 [-3,33; +15,00] | -32,79 [-32,82; -32,76] | -19,61 [-19,63; -19,59] | -22,90 [-188,02; +63,23] |
| `qwen3-1.7b-think` → `qwen3-8b-think` (24.576) | +22,50 [+10,83; +35,83] | +4,17 [-3,33; +11,67] | -45,91 [-45,94; -45,88] | -27,47 [-27,49; -27,45] | +65,46 [-90,37; +170,53] |
| `qwen3-4b-original-think` → `qwen3-8b-think` (24.576) | -0,83 [-5,00; +4,17] | -1,67 [-9,17; +5,00] | -13,12 [-13,14; -13,11] | -7,86 [-7,87; -7,85] | +88,35 [+47,78; +148,48] |

## Implikasi praktis

- **`qwen3-1.7b-think`**: dari 16.384 ke 24.576, percobaan yang terpotong berubah dari 44 menjadi 10. Batas 24.576 menghasilkan 1 kelulusan lebih banyak dari 120 percobaan. IK 95% mencakup nol; hasil ini tidak menunjukkan bahwa kedua batas setara. Rata-rata waktu aktif per percobaan: 107,48 → 125,71 detik.
- **`qwen3-4b-original-think`**: dari 16.384 ke 24.576, percobaan yang terpotong berubah dari 39 menjadi 17. Batas 24.576 menghasilkan 3 kelulusan lebih banyak dari 120 percobaan. IK 95% mencakup nol; hasil ini tidak menunjukkan bahwa kedua batas setara. Rata-rata waktu aktif per percobaan: 152,77 → 182,86 detik.
- **`qwen3-8b-think`**: dari 16.384 ke 24.576, percobaan yang terpotong berubah dari 43 menjadi 15. Batas 24.576 menghasilkan 5 kelulusan lebih banyak dari 120 percobaan. IK 95% mendukung kenaikan akurasi. Rata-rata waktu aktif per percobaan: 195,82 → 236,44 detik.

Peringkat berikut berdasarkan estimasi titik pada sampel ini, bukan bukti keunggulan di luar sampel.

- **16.384 token**: akurasi tertinggi (persen) `qwen3-4b-original-think` (61,67); laju aktif tertinggi `qwen3-1.7b-think` (96,01); laju *wall* tertinggi `qwen3-1.7b-think` (57,53); GPU-detik/lulus terendah `qwen3-4b-original-think` (247,73).
- **24.576 token**: akurasi tertinggi (persen) `qwen3-4b-original-think` (64,17); laju aktif tertinggi `qwen3-1.7b-think` (96,05); laju *wall* tertinggi `qwen3-1.7b-think` (57,56); GPU-detik/lulus terendah `qwen3-4b-original-think` (284,98).

Pilih batas yang lebih tinggi berdasarkan tambahan jawaban lulus dan waktu yang dibutuhkan, bukan penurunan keterpotongan saja. Untuk kapasitas pada mesin bersama, bandingkan laju *wall*; untuk efisiensi per jawaban benar, bandingkan GPU-detik/lulus beserta IK selisihnya.

## Batas interpretasi

- Hasil terbatas pada 40 soal algoritma ini. Tiga pengulangan tidak menambah jumlah soal independen; IK yang sempit tidak menunjukkan bahwa hasil berlaku pada dataset lain.
- Batas rendah diukur saat prefiks dihasilkan, bukan dari proses terpisah yang berhenti pada batas rendah. Total durasi kedua batas tidak dapat dijumlahkan sebagai waktu eksperimen.
- Mesin dipakai bersama dan proses dibatasi. Durasi di sini bukan latensi layanan ujung ke ujung dan tidak dibandingkan langsung dengan Modal. Eksperimen ini tidak mengukur energi, tarif, atau biaya uang.

## Bukti

- [Hasil tiap percobaan](per_run.csv): ID soal, pengulangan, seed, versi model, token, alasan berhenti, hasil tes, durasi, dan puncak VRAM.
- [Ringkasan per konfigurasi](summary.csv): agregat dan penyebut untuk metrik di laporan.
