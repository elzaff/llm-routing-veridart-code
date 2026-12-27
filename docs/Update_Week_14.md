# Week 14 · Pemilihan kasus untuk spesialis

**Sistem hibrida lulus pada 521 dari 600 keputusan (86,83%), naik dari 503 (83,83%) pada Week 13.** Seluruh kenaikan bersih berasal dari soal algoritma. Jumlah panggilan spesialis meningkat dari 52 menjadi 93. Perbandingan ini belum menunjukkan bahwa sistem lebih baik pada biaya yang sama.

## Kegagalan mana yang perlu diteruskan?

Pada soal algoritma, router memeriksa apakah jawaban terpotong atau gagal menjalankan contoh publik. Dari 41 panggilan spesialis tambahan, 38 dipicu oleh jawaban terpotong dan tiga oleh kegagalan pada contoh publik. Untuk soal yang meminta argumen fungsi, alat lokal dapat mencari masukan yang menghasilkan keluaran target. Tes akhir tidak digunakan untuk menentukan tindakan.

Uji ulang luring mencakup tujuh konfigurasi Qwen dan jawaban spesialis yang tersimpan. Pilot mencakup 200 soal dengan tiga ulangan per soal. Tabel 1 memisahkan pengaruh pemeringkatan kasus dari pengaruh penambahan jumlah panggilan.

**Tabel 1.** Kelulusan tes akhir untuk 600 keputusan pada pilot. Kuota 5% membatasi penggunaan spesialis hingga 30 panggilan.

| Kebijakan | Lulus | Persentase | Panggilan spesialis |
|:--|--:|--:|--:|
| Week 13 dengan spesialis | 503 | 83,83% | 52 |
| Week 14, alat lokal saja | 494 | 82,33% | 0 |
| Kuota tanpa pemeringkatan | 500 | 83,33% | 30 |
| Kuota dengan pemeringkatan | 508 | 84,67% | 30 |
| Tanpa kuota | 521 | 86,83% | 93 |

## Perubahan pada jawaban individual

Tanpa kuota, sistem memperbaiki 22 jawaban yang sebelumnya gagal dan kehilangan empat kelulusan. Pada soal algoritma, jumlah kelulusan meningkat dari 77 menjadi 95 dari 120 keputusan. Jika kelulusan tes publik juga diwajibkan, 518 dari 600 jawaban memenuhi kedua kriteria.

# Pengaruh kuota dan alat lokal

Dengan kuota yang sama, pemeringkatan menghasilkan delapan kelulusan tambahan. Selisihnya 1,33 poin persentase dengan interval kepercayaan (IK) 95% dari −0,33 hingga +3,33. Data masih sesuai dengan kemungkinan tidak ada perbedaan. Gambar 1 memakai pembanding lain, yaitu kebijakan Week 13 yang memanggil spesialis pada semua kasus yang layak.

![Terhadap Week 13, selisih dengan kuota sebesar +0,83 poin dengan interval yang mencakup nol. Tanpa kuota, selisihnya +3,00 poin dengan interval positif.](../weeks/week14_failure_routing/figures/routing.png)

**Gambar 1.** Selisih tingkat kelulusan terhadap Week 13. Garis mendatar menunjukkan IK 95% dan garis putus-putus menandai nol. Interval persentil dihitung dari 5.000 sampel ulang berpasangan atas 199 kelompok sumber dengan nilai awal acak 42. Semua ulangan dalam satu kelompok diambil bersama. Interval tidak dikoreksi untuk pemilihan aturan atau perbandingan berganda.

## Sumber kenaikan pada uji transfer

Pada 2.095 soal di luar pilot, lima ulangan per soal menghasilkan 10.475 keputusan. Uji transfer hanya mencakup tiga konfigurasi Qwen tanpa penalaran panjang. Jumlah kelulusan meningkat dari 5.982 menjadi 6.647 (63,46%). Pencarian argumen lokal menyumbang 552 dari 665 kelulusan tambahan. Spesialis algoritma menyumbang 113 sisanya. Kuota tidak membatasi hasil karena hanya 414 kasus yang memenuhi syarat untuk diteruskan.

## Batas penilaian

Dalam analisis terpisah setelah percobaan, pelonggaran batas eksekusi penilai membuat 16 dari 18 jawaban yang semula terhenti lulus. Skor 537/600 (89,50%) memakai kondisi penilaian berbeda sehingga tidak menggantikan hasil utama. Kedua arsip sudah ditinjau saat pengembangan. Tarif spesialis belum diketahui.

**Sumber data:** [Metode dan arsip Week 14](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week14_failure_routing) · [Perbandingan berpasangan](https://github.com/elzaff/llm-routing-veridart-code/blob/main/weeks/week14_failure_routing/results/pilot_paired.csv).

Penyusunan laporan dan grafik merujuk pada Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). arXiv:2609.00065.
