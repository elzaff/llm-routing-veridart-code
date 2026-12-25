# Week 12 · Apa yang membuat skor melewati 80%?

**Router hibrida lulus 481 dari 600 keputusan (80,17%). Tanpa alat bantu, router lulus 465 kali (77,50%).** Pengujian ini memakai kembali arsip Week 10 yang berisi 200 soal, tiga ulangan, dan tujuh pilihan model atau mode. Tidak ada generasi LLM baru. Hasil Week 11 tidak masuk ke perhitungan ini.

| Kebijakan | Lulus | Akurasi | USD per 1.000 permintaan |
|:---|---:|---:|---:|
| VeriDART Week 10 | 458 | 76,33% | 5,409 |
| VeriDART V2 | 462 | 77,00% | 4,956 |
| Router murni revisi | 465 | 77,50% | 5,086 |
| Router hibrida | 481 | 80,17% | 4,820 |

Biaya API merupakan simulasi harga token. Perhitungan mencakup semua panggilan model, termasuk draf yang tidak dipilih, tetapi tidak mencakup waktu CPU alat lokal. Router hibrida memakai rata-rata 1,10 panggilan LLM per permintaan dan paling banyak dua.

## Dari mana tambahan 19 jawaban benar berasal?

V2 meminta 26 kandidat lebih banyak daripada aturan awal V0, tanpa tambahan kelulusan. Revisi pemilihan model untuk perbaikan bug dan pemeriksaan variabel keluaran pada tugas data science memberi tambahan bersih dua dan satu kelulusan. Sisanya, 16 kelulusan, berasal dari penalaran kode. Hasil algoritma dan penulisan fungsi tidak berubah.

![Selisih akurasi terhadap V2. Interval router murni melintasi nol, sedangkan interval hibrida berada di atas nol.](../weeks/week12_lightweight_routing/figures/routing.png)

**Gambar 1.** Selisih akurasi terhadap V2 pada 199 grup asal. Titik menunjukkan estimasi, garis menunjukkan interval kepercayaan (IK) 95%. Interval dihitung dengan metode persentil dari 5.000 sampel ulang berpasangan (seed 42) tanpa koreksi untuk perbandingan berganda.

Alat lokal menghitung keluaran atau mencari masukan dari potongan kode publik. Alat menjawab 17 dari 40 soal penalaran dan menyerahkan 23 lainnya kepada model. Penilai terpisah memeriksa setiap jawaban alat. Satu jawaban deterministik dipakai untuk ketiga ulangan soal yang sama.

# Batas hasil dan langkah berikutnya

## Seberapa kuat angka 80,17%?

Skor hibrida hanya satu kelulusan di atas 80%. IK 95% untuk akurasi absolutnya membentang dari 75,04% hingga 85,26%. Tanpa daftar tes publik MBPP, hasil turun menjadi 475 dari 600 (79,17%). Aturan hibrida disusun setelah kegagalan pada sampel ini diperiksa. Interval tersebut tidak memperhitungkan proses pemilihan aturan.

Dibandingkan dengan V2, 20 keputusan berubah dari salah menjadi benar dan satu berubah sebaliknya. Selisih bersihnya +3,17 poin persentase (IK 95% +1,00 sampai +5,78). Untuk router murni, selisihnya hanya +0,50 poin (IK 95% −0,34 sampai +1,68). Bukti peningkatan pada sampel ini terutama berasal dari alat bantu, bukan pemilihan model.

Dibandingkan dengan arsip Week 10, estimasi biaya API hibrida turun 10,90%. Namun, terhadap V2, IK selisih biaya masih mencakup nol. Angka ini tidak menunjukkan penghematan tagihan aktual.

## Pemeriksaan pada soal lain

Setelah mengeluarkan grup yang sama dengan pilot, tersisa 2.095 soal tanpa mode *thinking*. Pada 10.475 keputusan, penambahan alat saja ke V2 menaikkan jumlah kelulusan dari 5.371 (51,27%) menjadi 5.841 (55,76%). Seluruh tambahan berasal dari penalaran kode. Pemeriksaan ini tidak menguji semua aturan hibrida dan arsipnya pernah dianalisis sebelumnya.

## Rencana validasi

Bekukan aturan sebelum menguji grup soal baru. Bandingkan V2, router murni, dan hibrida pada soal yang sama, baik dengan maupun tanpa tes publik. Ukur waktu alat, biaya model, dan latensi layanan secara terpisah. Sampai pengujian itu selesai, layanan tetap memakai kebijakan yang sudah ada.

## Data dan perangkat lunak

[Hasil dan metode Week 12](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week12_lightweight_routing) · [Kode eksperimen](https://github.com/elzaff/llm-routing-veridart-code/tree/main/pipeline) · [Tabel selisih dan interval](https://github.com/elzaff/llm-routing-veridart-code/blob/main/weeks/week12_lightweight_routing/results_hybrid/paired.csv)

Penyusunan laporan dan grafik merujuk pada Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). arXiv:2609.00065.
