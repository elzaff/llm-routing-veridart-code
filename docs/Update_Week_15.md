# Week 15 · Pemilihan jawaban asli model

**Pada pilot, 484 dari 600 jawaban pilihan Adaptive (80,67%) lulus tes akhir. Jika semua soal dijawab oleh Qwen3-8B Thinking, 447 jawaban (74,50%) lulus.** Estimasi biaya GPU yang dialokasikan untuk pemrosesan kelompok turun 34,21%. Hasil ini mengukur kelulusan jawaban akhir, bukan ketepatan setiap keputusan untuk memanggil model kedua.

## Cara memilih draf

Router memilih konfigurasi pertama berdasarkan permintaan. Jika draf pertama terpotong atau gagal dalam pemeriksaan publik, router dapat meminta draf kedua dari konfigurasi berbeda. Model kedua dapat berukuran lebih kecil. Router mengembalikan salah satu draf tanpa menyunting kode, mencari argumen pengganti, atau menggunakan spesialis eksternal. Batas token asli dipertahankan.

Tabel 1 membandingkan Adaptive dengan penggunaan tetap Qwen3-8B Thinking pada soal yang sama. Pilot mencakup 200 soal dengan tiga ulangan. Grid mencakup 50 soal dengan tujuh konfigurasi. Pada Pair100, hanya sebagian konfigurasi yang tersedia untuk setiap soal.

**Tabel 1.** Jumlah jawaban yang lulus tes akhir dan penghematan relatif terhadap 8B Thinking. Satuan penghematan berbeda antararsip.

| Arsip | 8B | Adaptive | Penghematan |
|:--|--:|--:|--:|
| Pilot, 600 keputusan | 447 | 484 | 34,21% biaya GPU |
| Grid, 50 soal | 44 | 47 | 52,84% waktu dekode |
| Grid tanpa tes terstruktur | 44 | 46 | 15,14% waktu dekode |
| Pair100, 100 soal | 78 | 84 | 16,21% waktu dekode |
| Transfer, 37 soal | 26 | 27 | 29,35% token keluaran |

Kedua baris Grid memakai jawaban yang sama. Uji transfer terbatas pada tiga konfigurasi yang tersedia bersama. Waktu dekode aktif mencakup kedua panggilan, termasuk draf yang ditolak, tetapi tidak mencakup pemuatan model atau pemeriksaan kode. Persentase pada kolom terakhir tidak dapat dirata-ratakan sebagai penghematan biaya layanan.

# Batas bukti pada soal baru

Gambar 1 membandingkan hasil uji ulang dengan 8B Thinking. Pada pilot, Adaptive menang pada 40 keputusan dan kalah pada tiga keputusan. Selisih terhadap profil Review terdahulu jauh lebih kecil: enam kemenangan dan lima kekalahan, atau satu kelulusan tambahan dari 600 keputusan. Uji tanda berpasangan per kelompok menghasilkan p = 1 untuk perbandingan dengan Review.

![Keunggulan Adaptive atas 8B Thinking sebesar 6,17 poin pada pilot dan 6,00 poin pada Grid serta Pair100. Interval Grid mencapai nol.](../weeks/week15_pure_routing/figures/routing.png)

**Gambar 1.** Selisih tingkat kelulusan terhadap 8B Thinking. Garis mendatar menunjukkan interval kepercayaan 95% dan garis putus-putus menandai nol. Interval persentil memakai 5.000 sampel ulang berpasangan dengan nilai awal acak 42 atas 199 kelompok sumber pada pilot, 50 pada Grid, dan 100 pada Pair100. Interval tidak memperhitungkan pemilihan aturan.

## Mengapa Pair100 berhenti pada 84?

Sebanyak 75 dari 100 permintaan dimulai dengan model 4B. Draf pertama lulus pada 54 soal. Setelah 43 panggilan tambahan, jumlahnya mencapai 84. Dari 200 draf tersimpan, tidak ada jawaban benar untuk 16 soal tersisa. Batas ini hanya berlaku untuk draf yang tersedia. Penghematan waktu dekode sebesar 16,21% masih di bawah sasaran 30%.

## Hasil prospektif dan langkah berikutnya

Sebelum arsip digunakan untuk menyusun Adaptive, Cascade lulus pada 74 dari 100 soal, sedangkan 8B Thinking lulus pada 78 soal. Pada 24 soal baru yang terpisah, Economy lulus pada 17 soal dan 8B Thinking pada 18 soal. Adaptive belum diuji pada kelompok 24 soal itu. Aturan perlu dibekukan sebelum pengujian pada kelompok sumber baru. Layanan lokal tetap memakai kebijakan sebelumnya secara bawaan.

**Sumber data:** [Metode dan arsip Week 15](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week15_pure_routing) · [Hasil Adaptive](https://github.com/elzaff/llm-routing-veridart-code/blob/main/weeks/week15_pure_routing/results/adaptive/summary.json).

Penyusunan laporan dan grafik merujuk pada Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). arXiv:2609.00065.
