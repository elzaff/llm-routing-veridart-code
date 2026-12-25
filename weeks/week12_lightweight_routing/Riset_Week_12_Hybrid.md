# Week 12 lanjutan: apakah router bisa melewati 80%?

**Ya pada pilot dengan bantuan alat: 481/600 (80,17%). Pemilihan model saja mencapai 465/600 (77,50%).** Ini eksperimen lanjutan setelah melihat kegagalan pada pilot, bukan pengujian buta atau pengganti hasil [V2](Laporan_Week_12.md). Tidak ada generasi LLM baru atau perubahan layanan.

## Mengapa menambah alat?

Pada 16 keputusan penalaran kode yang gagal di V2, hanya dua punya jawaban benar di antara ketujuh keluaran pada indeks ulangan yang sama. Agar melewati 80%, perlu tambahan bersih 19 jawaban benar dari 462. Menaikkan ambang eskalasi ke satu model yang sama tidak memecahkan keterbatasan kandidat itu.

- [CRUXEval, Gu dkk. (ICML 2024)](https://proceedings.mlr.press/v235/gu24c.html) membedakan prediksi keluaran dari pencarian masukan. Untuk prediksi keluaran, alat menghitung nilai dari struktur sintaks program publik. Untuk pencarian masukan, alat mencoba paling banyak 128 kombinasi pendek dan memeriksa hasil terhadap nilai yang **tertulis dalam permintaan**. Ini bantuan alat, bukan skor kemampuan penalaran LLM tanpa alat.
- [PAL, Gao dkk. (ICML 2023)](https://proceedings.mlr.press/v202/gao23f.html) memisahkan pemodelan bahasa dan perhitungan. Di sini tidak ada program buatan LLM yang dijalankan. [Alat lokal](../../pipeline/week12_literal.py) menangani sebagian operasi Python dengan batas ukuran dan langkah. Permintaan yang tidak didukung kembali ke model.
- [DS-1000, Lai dkk. (ICML 2023)](https://proceedings.mlr.press/v202/lai23b.html) menilai perilaku dan batasan kode. [Router](../../pipeline/week12_contract.py) hanya memeriksa kontrak publik: apakah kode mengisi variabel yang diminta, termasuk perubahan di tempat. Jika tidak, router membeli keluaran 8B non-thinking dan memeriksa targetnya. Terpenuhinya kontrak tidak menjamin hasil tes akhir.

## Hasil dan atribusi

200 soal, 199 grup asal, tiga ulangan. Biaya API simulasi dalam USD per 1.000 permintaan. Batas dua panggilan **LLM** tetap berlaku. Alat lokal tidak dihitung sebagai panggilan LLM; biaya CPU alat tidak masuk tarif API atau biaya GPU.

| Varian | Benar | Akurasi | API |
|---|---:|---:|---:|
| VeriDART historis | 458 | 76,33% | 5,409 |
| V2 | 462 | 77,00% | 4,956 |
| V0 | 462 | 77,00% | 4,888 |
| V0 + 4B Original untuk perbaikan bug dengan tes publik | 464 | 77,33% | 5,085 |
| V0 + pemeriksaan variabel hasil | 463 | 77,17% | 4,889 |
| Router murni: dua perubahan pada V0 | 465 | 77,50% | 5,086 |
| V2 + alat saja | 478 | 79,67% | 4,690 |
| Router murni + alat | 481 | 80,17% | 4,820 |
| Hibrida tanpa `test_list` MBPP | 475 | 79,17% | 5,260 |

Terhadap V2, 20 keputusan membaik dan satu memburuk. Secara bersih: penalaran kode +16, perbaikan bug +2, data science +1, algoritma dan penulisan fungsi tidak berubah. Delapan soal membaik dan satu memburuk. Alat menjawab 17 dari 40 soal penalaran, semuanya lolos. Satu jawaban deterministik per soal dipakai pada tiga ulangan, bukan tiga bukti independen. Waktu rata-rata percobaan alat 124 µs per soal penalaran pada run ini, tidak termasuk penilaian. Rata-rata 1,102 panggilan LLM per permintaan.

[Penilai offline](../../pipeline/week12_hybrid.py) membandingkan 13 keluaran dengan literal acuan. Untuk empat soal invers, penilai mengirim fungsi asli dari arsip beku dan argumen berupa data ke [Monty 1.7.0](https://pydantic.dev/docs/monty/concepts/resource-limits), tanpa akses berkas atau fungsi host. Penilai tidak menjalankan sumber jawaban. Kegagalan penilaian dihitung salah, bukan alasan mencoba model lagi. Ini replikasi kontrak literal, bukan eksekusi ulang seluruh harness CPython. Keputusan model lain memakai nilai tes akhir arsip setelah pemilihan.

## Seberapa kuat bukti 80%?

Bootstrap berpasangan, 5.000 pengambilan ulang grup asal, seed 42. Kenaikan hibrida terhadap V2 +3,17 poin persentase (IK 95% +1,00 sampai +5,78); terhadap historis +3,83 (+1,00 sampai +7,00). Untuk router murni terhadap V2, +0,50 (−0,34 sampai +1,68). Selisih biaya hibrida terhadap historis −$0,589 (−$1,187 sampai −$0,053); terhadap V2 −$0,136 (−$0,556 sampai +$0,213).

**IK 95% akurasi absolut hibrida: 75,04–85,26%.** Interval deskriptif ini tidak memperhitungkan pemilihan aturan setelah melihat pilot. Angka 80,17% hanya satu kelulusan di atas 80%. Tiga rotasi sampel kedua memberi 481, 483, dan 481 kelulusan. Tanpa daftar tes MBPP, hasil di bawah 80%. Jangan menyimpulkan bahwa akurasi populasi sudah pasti di atas 80% atau bahwa peningkatan ini berlaku umum untuk SWE.

## Pemeriksaan terpisah

Arsip non-thinking: 2.095 soal, 1.479 grup di luar pilot, 10.475 keputusan. Karena mode Original dan Thinking tidak tersedia, percobaan ini hanya menambahkan alat di atas jejak V2. Alat menjawab 163 dari 739 soal penalaran, semuanya lolos penilaian terpisah. V2 naik dari 5.371 menjadi 5.841 benar (51,27% ke 55,76%; +4,49 poin, IK 95% +3,56 sampai +5,44). Semua 470 tambahan berasal dari penalaran kode. Ini menguji manfaat alat, bukan seluruh router baru. Arsip sudah pernah dianalisis.

## Reproduksi

Dari akar proyek, dengan cache lokal dan [hasil V2](results_v2/manifest.json) tersedia:

```sh
uv run --no-project --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -B -m pipeline.week12_hybrid
```

[Ringkasan](results_hybrid/summary.csv) · [Bootstrap](results_hybrid/paired.csv) · [Rotasi](results_hybrid/pairings.csv) · [Tipe tugas](results_hybrid/slices.csv) · [Keputusan pilot](results_hybrid/pilot_decisions.csv) · [Jawaban alat](results_hybrid/pilot_tools.csv) · [Keputusan transfer](results_hybrid/transfer_decisions.csv) · [Alat pada transfer](results_hybrid/transfer_tools.csv)
