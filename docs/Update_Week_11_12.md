# Week 11 · Apakah tambahan token membantu?

**Batas token yang lebih tinggi mengurangi jumlah jawaban terpotong, tetapi tambahan jawaban benar jauh lebih sedikit.** Pada Qwen3-4B Original, misalnya, jumlah keluaran terpotong turun dari 39 menjadi 17. Jumlah jawaban yang lulus seluruh tes hanya bertambah tiga.

## Rancangan pengujian

Ketiga model Qwen3 memakai mode *thinking* pada satu RTX 5090 dengan presisi BF16 dan ukuran batch 1. Masing-masing mengerjakan 40 soal algoritma LiveCodeBench sebanyak tiga kali. Kami menilai setiap keluaran saat mencapai 16.384 token dan setelah berlanjut hingga 24.576 token. Jika model sudah selesai sebelum batas pertama, kedua penilaian memakai jawaban yang sama. Jadi, 720 penilaian berasal dari 360 generasi.

| Model | Lulus dari 120 | Terpotong dari 120 | Detik GPU per kelulusan |
|:---|---:|---:|---:|
| 1,7B | 48 → 49 | 44 → 10 | 268,69 → 307,87 |
| 4B Original | 74 → 77 | 39 → 17 | 247,73 → 284,98 |
| 8B | 71 → 76 | 43 → 15 | 330,96 → 373,33 |

Setiap panah menunjukkan perubahan dari 16.384 ke 24.576 token. Waktu per kelulusan mencakup waktu aktif semua percobaan, termasuk yang gagal, tetapi tidak mencakup jeda pada mesin bersama.

![Perubahan akurasi menurut model. Hanya interval 8B yang seluruhnya di atas nol.](../weeks/week11_thinking_budget/figures/budget.png)

**Gambar 1.** Selisih akurasi pada batas tinggi dan rendah. Titik menunjukkan estimasi, garis menunjukkan interval kepercayaan (IK) 95%. Setiap sampel ulang mempertahankan tiga ulangan dan semua konfigurasi dari soal yang sama.

## Implikasi bagi pemilihan model

Pada batas tinggi, 4B lulus 77 kali dan 8B lulus 76 kali. Selisih 8B terhadap 4B sebesar −0,83 poin persentase (IK 95% −5,00 sampai +4,17). Selisih satu jawaban belum cukup untuk menyatakan 4B lebih akurat. Namun, 4B membutuhkan waktu aktif lebih sedikit per kelulusan pada kedua batas. Hasil ini terbatas pada 40 soal algoritma, bukan estimasi biaya layanan.

[Sumber Week 11: pengukuran, metode, dan interval berpasangan](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week11_thinking_budget)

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

**Gambar 2.** Perubahan terhadap V2 pada 199 grup asal. Kedua grafik memakai IK persentil 95% dari 5.000 sampel ulang berpasangan dengan seed 42, tanpa koreksi untuk perbandingan berganda.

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
