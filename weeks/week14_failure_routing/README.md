# Week 14 · Kapan router perlu mengganti model?

[Laporan Week 14](../../docs/Update_Week_14.md) · [Word](Update_LLM_Routing_Week14.docx) · [Data grafik](figures/provenance.json)

**Pada pilot, sistem dengan spesialis untuk semua kegagalan yang memenuhi syarat lulus 521/600 (86,83%).** Pembanding terkuat Week 13 lulus 503/600 (83,83%). Kenaikan 3,00 poin persentase (IK 95% +0,67 hingga +5,64) berasal dari penyelesaian soal algoritma. Jumlah panggilan spesialis juga naik, dari 52 menjadi 93. Perbandingan ini mengukur paket perubahan sistem, bukan keunggulan router pada biaya yang sama.

## Pilot: hasil utama dan batas penggunaan spesialis

| Kebijakan | Lulus tes lengkap | Lulus publik dan lengkap | Panggilan spesialis | USD Qwen/1.000 |
|---|---:|---:|---:|---:|
| Week 13 lokal | 494/600 | 491 | 0 | 4,821 |
| Week 13 dengan spesialis | 503/600 | 500 | 52 | 4,126 |
| Week 14 lokal, pencarian argumen | 494/600 | 491 | 0 | 4,795 |
| Kuota 5%, urutan acak | 500/600 | 497 | 30 | 4,149 |
| Kuota 5%, berdasarkan kegagalan | 508/600 | 505 | 30 | 3,589 |
| Spesialis algoritma saja | 512/600 | 509 | 41 | 3,177 |
| Semua pemicu yang memenuhi syarat | 521/600 | 518 | 93 | 2,482 |

**Kuota 5%** memberi 84,67%, naik 2,33 poin dibanding Week 13 lokal (IK 95% +0,33 hingga +4,69). Dibanding Week 13 dengan spesialis, ada lima kelulusan tambahan dengan 22 panggilan spesialis lebih sedikit, tetapi interval selisihnya mencakup nol (+0,83 poin; IK 95% −1,83 hingga +3,67). Dibanding urutan acak dengan kuota identik, prioritas berdasarkan kegagalan memberi delapan kelulusan tambahan (+1,33 poin; IK 95% −0,33 hingga +3,33). Data belum membuktikan keunggulan aturan prioritas itu sendiri.

**Tanpa kuota 5%**, sistem memperbaiki 22 keputusan dan merusak empat dibanding spesialis Week 13. Hasil algoritma naik dari 77 menjadi 95 dari 120. Dari 41 pemicu algoritma, 38 draf terpotong dan tiga gagal pada contoh publik. Spesialis meluluskan 20 keputusan yang tidak dapat dijawab satu pun dari tujuh konfigurasi Qwen pada ulangan yang sama. Tidak ada tambahan kelulusan pada empat jenis tugas lain. Pada kedua minggu, hasil lokal masih memuat tiga ulangan [soal dengan rumus yang diperdebatkan](../week13_adaptive_routing/README.md#perbaikan-draf-dan-keputusan-berhenti-lebih-awal).

**Biaya:** agar biaya model tidak melebihi 5 USD per 1.000 permintaan pilot, harga rata-rata spesialis harus paling tinggi 0,02822 USD per panggilan untuk `quota` atau 0,01625 USD untuk `max`. Nilai ini batas harga, bukan tagihan yang terukur.

[Ringkasan](results/pilot_summary.csv) · [Interval berpasangan](results/pilot_paired.csv) · [Jenis tugas](results/pilot_slices.csv) · [Keputusan](results/pilot_decisions.csv) · [Jejak program](results/pilot_program.csv)

## Transfer: sebagian besar kenaikan berasal dari alat lokal

| Kebijakan | Lulus tes lengkap | Persentase | Panggilan spesialis |
|---|---:|---:|---:|
| Week 13 lokal | 5.895/10.475 | 56,28% | 0 |
| Week 13 dengan spesialis | 5.982/10.475 | 57,11% | 181 |
| Week 14 lokal | 6.447/10.475 | 61,55% | 0 |
| Week 14 tanpa pencarian argumen, dengan spesialis | 6.095/10.475 | 58,19% | 414 |
| Week 14 dengan pencarian argumen dan spesialis | 6.647/10.475 | 63,46% | 414 |

Dibanding Week 13 dengan spesialis, sistem memperbaiki **665 keputusan dari 158 kelompok sumber**, tanpa kehilangan kelulusan (selisih +6,35 poin; IK 95% +5,36 hingga +7,35). Sebanyak 414 keputusan memenuhi syarat eskalasi (3,95%), kurang dari kuota 523. `quota`, `unranked`, dan `max` mengambil keputusan yang sama. Transfer tidak menguji urutan prioritas pada kondisi kuota habis.

- **Pencarian argumen lokal** menyumbang 552 kelulusan tambahan dari 124 kelompok (+5,27 poin; IK 95% +4,35 hingga +6,24). Hasil penalaran kode naik dari 2.003 menjadi 2.555 dari 3.695. Jumlah panggilan dan estimasi biaya Qwen sama dengan Week 13 lokal. Di pilot, penalaran kode sudah mencapai 120/120 sehingga alat ini tidak menambah kelulusan.
- **Spesialis algoritma** menyumbang 113 kelulusan tambahan dari 34 kelompok (+1,08 poin; IK 95% +0,70 hingga +1,50). Hasil algoritma naik dari 173 menjadi 286 dari 465. Perbaikan kode, penulisan fungsi, dan data science tidak berubah dibanding Week 13 dengan spesialis.
- **Implikasi:** gunakan pencarian argumen untuk permintaan yang menyediakan fungsi dan target publik. Tidak ada bukti bahwa kenaikan sebesar ini berlaku pada tugas tanpa kontrak yang dapat dijalankan. Untuk menyatakan keunggulan router pada biaya setara, diperlukan pengujian prospektif dengan model dan harga spesialis yang diketahui, serta lingkungan eksekusi yang sama untuk semua jawaban.

[Ringkasan](results/transfer_summary.csv) · [Interval berpasangan](results/transfer_paired.csv) · [Jenis tugas](results/transfer_slices.csv) · [Keputusan](results/transfer_decisions.csv) · [Pencarian argumen](results/transfer_witness.csv) · [Jejak program](results/transfer_program.csv)

## Pengaruh batas eksekusi penilai

Penilai CPython/WASI memproses tes LiveCodeBench tanpa memberikan jawaban acuan kepada program. Host membandingkan token keluaran atau nilai JSON. Setiap penilaian dibatasi memori 256 MiB, volume masukan dan keluaran, serta kuota instruksi. Pemeriksaan waktu terjadi saat I/O dan ketika program selesai. Jika proses terhenti, skor utama tetap nol. Batas ini tidak sama dengan waktu eksekusi CPython asli.

Pada pilot, 18 dari 41 keputusan spesialis program berhenti akibat batas sandbox. Saat lima jawaban acuan yang lulus di arsip diuji kembali, kelimanya juga terhenti. Skor acuan lama tetap dipertahankan. Karena itu, **setelah melihat masalah penilai**, kami menguji ulang semua `trap` dengan kuota tetap 48 miliar unit *fuel* dan ambang waktu 30 detik, dibanding ambang 12 detik dan kuota bergantung ukuran sebelumnya. Tidak ada perubahan jawaban, model, kuota spesialis, atau keputusan router.

Sebanyak 16 dari 18 jawaban spesialis yang terhenti kemudian lulus. Hanya satu dari lima jawaban acuan yang terhenti berhasil diverifikasi ulang. Hasil tambahan `max_extended` **537/600 (89,50%)**, atau 534/600 bila kedua tes wajib lulus. `quota_extended` mencapai **519/600 (86,50%)**. Angka ini uji sensitivitas, bukan hasil utama atau bukti bahwa router membaik saat model tidak berubah.

Pada transfer, 54 keputusan spesialis terhenti pada batas awal. Uji tambahan meluluskan 36, menolak satu dan masih menghentikan 17. Hasilnya 6.683/10.475 (63,80%). Dari 26 jawaban acuan yang lulus di arsip, 24 lolos pada batas awal dan dua lainnya lolos pada batas tambahan.

## Akurasi router murni

[Audit pemilih Qwen](results/pilot_gate.csv) memakai gerbang `guarded_pure` Week 13 yang tidak dilatih ulang. Draf pertama benar 416/600 kali. Router melewatkan 67 draf salah dan mengeskalasi tiga draf benar. Akurasi keputusan berhenti atau lanjut **530/600 (88,33%)**. Jawaban akhir murni lulus 466/600 (77,67%), atau 466/492 (94,72%) dari keputusan dengan setidaknya satu Qwen yang benar. Sisa 108 keputusan tidak punya jawaban benar dalam menu itu pada ulangan yang sama. Hasil hibrida di atas tidak menaikkan angka akurasi gerbang tersebut.

## Apa yang diukur?

Satu keputusan mencakup paling banyak dua panggilan model. **Tingkat kelulusan** adalah proporsi jawaban akhir yang lulus tes lengkap. `joint_passed` juga mewajibkan tes fungsional publik bila tersedia. Skor ini menilai seluruh sistem, termasuk alat bantu. **Akurasi gerbang eskalasi** mengukur hal berbeda: apakah router memanggil model kedua saat draf pertama salah dan berhenti saat draf pertama benar. Hasil tes lengkap hanya dipakai untuk menilai keputusan.

- **Pilot:** 200 soal × 3 ulangan, 199 kelompok sumber, tujuh konfigurasi Qwen. **Transfer:** 2.095 soal × 5 ulangan, 1.479 kelompok sumber di luar pilot, hanya 1,7B, 4B dan 8B tanpa *thinking*. Keduanya sudah pernah dianalisis. Hasil tidak mewakili masalah repositori baru atau pengukuran layanan produksi.
- **Pembanding:** hasil `draft_after` dan `specialist_all` [Week 13](../week13_adaptive_routing/README.md), bukan versi awal yang lebih lemah. `always_fast` memakai Qwen3-4B, `always_strong` memakai 8B *thinking* di pilot dan 8B biasa di transfer. `public_cascade` beralih dari 4B ke model kuat jika draf tidak valid. Pembanding tersebut tidak memakai alat pencari jawaban atau spesialis. Ini bukan implementasi ulang RouteLLM, PaT, atau FrugalGPT.
- **Ketidakpastian:** 5.000 sampel ulang berpasangan, seed 42, persentil 2,5 dan 97,5. Semua ulangan dan tugas dengan sumber sama ikut terambil bersama. Selisih dalam poin persentase, kebijakan dikurangi pembanding. Interval eksploratif tanpa koreksi pemilihan aturan atau perbandingan berganda. Jumlah `fixes` dan `harms` menghitung keputusan, bukan soal unik.

## Aturan yang bisa dipakai saat inferensi

1. Pertahankan tahap pertama Week 13. Jika pengguna meminta argumen yang menghasilkan nilai tertentu, [pencari argumen](../../pipeline/week14_witness.py) menguji nilai literal usulan model, variasi sederhana, serta nilai dari kontrak publik. Batasnya 96 usulan dalam kelompok 16, dengan batas memori, waktu dan rekursi di Monty. Alat tidak menjalankan jawaban model sebagai program. Jika tidak menemukan argumen, router mengikuti jalur lama. Alat tidak menjalankan soal prediksi keluaran yang melarang pemanggilan fungsi. Pemeriksa terpisah menilai argumen terpilih dalam sesi baru.
2. Pada draf yang gagal dan memiliki tes publik yang didukung, [pengklasifikasi](../../pipeline/week14_policy.py) membedakan keluaran terpotong, kesalahan sintaks, dan kegagalan contoh publik. Gagal contoh tidak cukup untuk menyimpulkan bahwa model kekurangan pengetahuan. Draf yang lulus tetap bisa salah pada kasus lain.
3. `quota` menyisihkan paling banyak `floor(N/20)` panggilan spesialis per kelompok permintaan yang diproses sekaligus. Prioritas: program sebelum perbaikan fungsi, lalu keluaran terpotong, sintaks, kegagalan publik lain, jumlah token keluaran menurun, hash permintaan dan posisi. `unranked` mengacak prioritas secara deterministik dengan hash posisi dan seed 42. Batas ini berlaku per kelompok, bukan jaminan untuk setiap jendela lalu lintas daring.
4. Pada permintaan terpilih, spesialis **menggantikan** panggilan kedua. Perbaikan fungsi memakai hasil spesialis yang dibekukan pada Week 13. Untuk program, satu jawaban dibuat secara terpisah per deskripsi dan tanda tangan publik yang unik (19 pilot, 63 transfer). Spesialis tidak melihat keluaran Qwen kedua atau jawaban tes akhir. Jika program tidak lolos pemeriksaan publik, router mempertahankan draf pertama dan tetap menghitung dua panggilan. `program_only` tidak menggunakan spesialis perbaikan fungsi. `max` mencakup semua pemicu yang memenuhi syarat; `max_no_witness` menonaktifkan pencarian argumen.

[Jawaban program](answers/algorithm.json) menyimpan instruksi, hash permintaan dan jawaban mentah. `smol` adalah nama tingkat layanan, bukan identitas atau versi model yang terverifikasi. Satu jawaban dipakai ulang untuk pengulangan soal yang sama, tetapi setiap pemakaian dihitung sebagai panggilan dalam simulasi. Variasi antarjawaban spesialis untuk soal yang sama tidak diukur. Estimasi API Qwen mengikuti Week 12. Harga spesialis, waktu CPU untuk verifikasi, dan biaya perpindahan model tidak termasuk. Kolom biaya total sengaja kosong jika harga spesialis belum diketahui.

## Anggaran token

[Uji Week 11](results/budget_protocol.json) mencakup 40 soal algoritma × 3 ulangan × 3 model. Batas 16.384 dan 24.576 token berasal dari 360 generasi berpasangan, bukan 720 generasi independen. Rekaman awal tersedia untuk 1,7B dan 4B, tidak untuk 8B. Uji utama memulai dari 1,7B dan beralih ke 4B pada 62 dari 120 keputusan. `second_model_budget` memberi 24.576 token pada model kedua setelah pemotongan, 16.384 pada kegagalan lain. Model kedua menerima soal yang sama tanpa umpan balik baru.

| Batas model kedua | Lulus | Detik GPU aktif per permintaan |
|---|---:|---:|
| 16.384 | 72/120 | 219,03 |
| Adaptif | 75/120 | 239,56 |
| 24.576 | 75/120 | 245,86 |

Dibanding batas tinggi, aturan adaptif menghemat 6,29 detik per permintaan (IK 95% 1,08–13,03) pada jumlah kelulusan yang sama. Dibanding campuran acak batas rendah dan tinggi dengan waktu aktif setara, selisih +0,59 poin (IK 95% 0,00–1,64) belum meyakinkan. Waktu berasal dari rekaman GPU lama, bukan pengukuran latensi baru. [Ringkasan](results/budget_summary.csv) · [Selisih](results/budget_paired.csv) · [Keputusan](results/budget_per_run.csv)

Uji tambahan `checkpoint16`, `adaptive`, `checkpoint24` mengganti cadangan algoritma pilot dengan rekaman 8B Week 11 pada soal, tes dan indeks ulangan yang cocok. Generasi ini berbeda dari cadangan Week 13. Karena itu pengaruh batas token dinilai terhadap `checkpoint16`, bukan langsung terhadap Week 13. Hasil adaptif 497/600 dibanding 494/600 (+0,50 poin; IK 95% 0,00–1,34) sama dengan batas tinggi tetap. Biaya Qwen naik menjadi 5,243 USD per 1.000 permintaan. Rekaman tersebut tidak menyediakan kelulusan publik 8B sehingga skor gabungan tidak diisi. Hasil ini tidak ditambahkan ke hasil spesialis.

## Reproduksi

Jalankan di akar repositori. Siapkan [arsip Week 12](../week12_lightweight_routing/README.md#reproduction), data mentah Week 11 di `runs/week11/`, hasil Week 13 serta CPython 3.12 WASI yang dipakai Week 13. Berkas mentah tidak semuanya dilacak Git. `pipeline.week14` memeriksa hash pembanding dan jawaban spesialis, tanpa meminta generasi baru. `--pilot-only` melewati transfer. `--local-only` melewati penilaian spesialis program dan menulis ulang tabel ringkasan dengan pilihan lokal dan pembanding. Untuk mengembalikan laporan lengkap, jalankan tanpa opsi.

```sh
uv run --no-project --python 3.12 --with wasmtime==51.0.0 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 python -B -m pipeline.week14
uv run --no-project --python 3.12 --with wasmtime==51.0.0 --with numpy python -B -m pipeline.week14_budget
uv run --no-project --python 3.12 --with wasmtime==51.0.0 --with numpy --with scikit-learn --with pydantic-monty==1.7.0 --with pytest python -B -m pytest -q pipeline/tests/test_week14.py pipeline/tests/test_week14_budget.py pipeline/tests/test_week14_program.py
```

[Evaluator](../../pipeline/week14.py) · [Penilai program](../../pipeline/week14_program.py) · [Aturan anggaran](../../pipeline/week14_budget.py) · [Manifest pilot](results/pilot_manifest.json) · [Manifest transfer](results/transfer_manifest.json)

Tabel `*_decisions.csv` menyimpan dua pembanding Week 13 lengkap. Baris kebijakan lain yang sama dengan `w13_local` tidak diulang. Gunakan kunci `(task_id, run_id)` untuk menggabungkannya. Kolom `first` mencatat model awal jalur referensi Week 13, bukan model awal pembanding tetap. `*_witness.csv` mencatat jumlah usulan yang dikirim ke interpreter, termasuk sisa kelompok ketika pencarian berhenti lebih awal.
