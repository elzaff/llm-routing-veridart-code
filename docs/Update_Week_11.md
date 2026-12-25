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

**Gambar 1.** Selisih akurasi pada batas tinggi dan rendah. Titik menunjukkan estimasi, garis menunjukkan interval kepercayaan (IK) 95%. Interval dihitung dari 5.000 sampel ulang berpasangan (seed 42) tanpa koreksi untuk perbandingan berganda. Setiap sampel ulang mempertahankan tiga ulangan dan semua konfigurasi dari soal yang sama.

## Implikasi bagi pemilihan model

Pada batas tinggi, 4B lulus 77 kali dan 8B lulus 76 kali. Selisih 8B terhadap 4B sebesar −0,83 poin persentase (IK 95% −5,00 sampai +4,17). Selisih satu jawaban belum cukup untuk menyatakan 4B lebih akurat. Namun, 4B membutuhkan waktu aktif lebih sedikit per kelulusan pada kedua batas. Hasil ini terbatas pada 40 soal algoritma, bukan estimasi biaya layanan.

[Sumber Week 11: pengukuran, metode, dan interval berpasangan](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week11_thinking_budget)

Penyusunan laporan dan grafik merujuk pada Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). arXiv:2609.00065.
