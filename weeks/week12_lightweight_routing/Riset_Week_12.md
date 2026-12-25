# Week 12 | Studi awal V0: kapan jawaban 4B layak diganti?

Nama *Lite* di catatan awal ini merujuk pada V0, bukan V2 atau [router hibrida](Riset_Week_12_Hybrid.md).

**Rekomendasi: uji keputusan eskalasi dengan keluaran yang sudah tersedia. Jangan tambah sesi generasi GPU dulu.** Kandidat sederhana mencapai 462/600 jawaban benar, empat lebih banyak daripada VeriDART Week 10 pada skenario harga API seimbang. Selisihnya belum cukup untuk menyimpulkan bahwa router baru lebih akurat. Temuan yang lebih berguna: kita bisa menguji hipotesis ini dalam hitungan detik, dan kita tahu jenis soal yang masih rugi.

## 1. Apa yang sudah terukur

Saya memakai 200 soal Week 10, masing-masing tiga pengulangan dan tujuh pilihan model/mode. Setiap keputusan mengembalikan **satu** jawaban. Router tidak memilih jawaban berdasarkan hasil tes akhir. Semua panggilan yang dilakukan kandidat, termasuk draf yang dibuang, masuk biaya. Tidak ada generasi baru, pelatihan LLM, atau eksekusi kode dari model.

| Kebijakan | Benar / 600 | Akurasi tes akhir | Estimasi USD / 1.000 permintaan | Panggilan |
|---|---:|---:|---:|---:|
| Selalu 8B Think | 447 | 74,50% | 6,906 | 600 |
| VeriDART pure γ=0,02, arsip API | 458 | 76,33% | 5,409 | Tidak dihitung ulang |
| 4B Instruct bila ada tes, 8B Think jika gagal atau tak ada tes | 453 | 75,50% | 4,667 | 707 |
| Lite tanpa eskalasi | 416 | 69,33% | 2,398 | 600 |
| **Lite dengan eskalasi** | **462** | **77,00%** | **4,888** | **706** |

Harga hipotetis `api_scale_1x_3x_10x` mengikuti [Week 10](../../pipeline/week10_eval_thinking.py). Untuk model 4B dan 8B, tarif input/output per sejuta token masing-masing $0,15/$0,45 dan $0,50/$1,50. Token reasoning sudah termasuk output. Biaya Lite **9,64% di bawah angka arsip VeriDART** dan 29,22% di bawah 8B Think. Ini bukan tagihan penyedia API dan belum mencakup biaya menjalankan tes.

**Untuk GPU sendiri, kesimpulannya berbeda.** Dengan harga dan throughput batch Modal yang terekam, Lite $5,821/1.000, sedikit lebih mahal dari selalu 8B Think ($5,807) dan hanya 0,74% di bawah VeriDART γ=0,02 versi GPU ($5,865; 75,00%). Sebagian model memakai A10, sedangkan 8B Think memakai L40S. Angka ini tidak mengukur penghematan RTX 5090 di MCI. Router ringan juga tidak berarti ketiga model muat sekaligus di VRAM.

### Seberapa yakin kita?

| Pembanding, dihitung berpasangan | Selisih akurasi Lite | Interval bootstrap 95% (poin persentase) |
|---|---:|---:|
| Selalu 8B Think | +2,50 | +0,17 s.d. +5,00 |
| VeriDART γ=0,02 API seimbang | +0,67 | −1,30 s.d. +2,63 |
| VeriDART γ=0,02 GPU | +2,00 | −0,17 s.d. +4,36 |

Saya memasangkan skor per soal dari `kaggle_200only_out` dengan hasil Lite. Ekspor `kaggle_200only_v4` punya nama berkas serupa tetapi tidak mereproduksi tabel yang diterbitkan. Skrip memeriksa jumlah soal, jumlah benar, dan biaya dua skenario sebelum membandingkan. Bootstrap mengambil ulang 199 grup sumber sebanyak 5.000 kali (seed 42), mempertahankan tiga ulangan dan soal yang berbagi sumber. **Bukan 600 soal independen.** Saya memilih aturan setelah mengeksplorasi beberapa alternatif pada kumpulan yang sama. Interval ini deskriptif, tidak mengoreksi pemilihan kandidat. Bahkan interval positif terhadap 8B belum menjadi bukti konfirmatori.

### Dari mana empat jawaban tambahan itu berasal?

| Kelompok, 120 jawaban per baris | VeriDART API | Lite | Selisih benar |
|---|---:|---:|---:|
| Algoritma | 77 | 77 | 0 |
| Perbaikan bug | 100 | 102 | +2 |
| Penalaran kode | 102 | 104 | +2 |
| Data science | 87 | 83 | −4 |
| Penulisan fungsi | 92 | 96 | +4 |

**Prioritas berikutnya: pulihkan empat kehilangan di data science tanpa merusak fungsi dan perbaikan bug.** Untuk masalah yang hanya punya pemeriksaan format, coba prediksi manfaat 4B vs 8B dari ciri permintaan sebelum membayar draf. Jangan menyimpulkan semua tugas data science cocok untuk 4B dari agregat ini. Pada 840 keluaran DS-1000, 836 berhasil dikompilasi, tetapi 494 dari yang lolos pemeriksaan awal tetap salah di tes akhir. Lolos format bukan bukti bahwa programnya benar.

## 2. Aturan yang menghasilkan 77,00%

1. Jika permintaan secara eksplisit meminta literal Python `ARGS = <value>` atau `ANSWER = <value>`, gunakan Qwen3-4B Think. Periksa formatnya saja. Jika tidak valid, panggil 8B Think. Jangan panggil fungsi dari soal untuk memperoleh jawabannya.
2. Jika ada tes fungsional yang tersedia, gunakan 4B Think untuk program stdin/stdout atau antarmuka kelas `Solution`; gunakan Qwen3-4B-Instruct-2507 untuk yang lain. Kompilasi atau tes contoh gagal → panggil 8B Think sekali. Jika lolos, kembalikan draf.
3. Selain itu, langsung 8B Think. Total paling banyak dua panggilan. Model kedua menjawab permintaan asli, bukan memperbaiki draf dengan pesan error. Log lama tidak berisi percobaan perbaikan seperti itu.

Sebanyak 213 permintaan mulai di 4B Instruct, 240 di 4B Think, dan 147 langsung di 8B Think. Dari 453 draf 4B, 106 dilanjutkan ke 8B. Dibandingkan selalu memakai 8B, ada 22 hasil yang berubah dari salah ke benar dan 7 dari benar ke salah. Angka tersebut membandingkan **kebijakan akhir** dengan 8B. Dibandingkan draf pertama Lite sendiri, eskalasi memberi tambahan bersih 46 jawaban benar.

### Apa yang bisa membuat hasil menghilang?

- **Tes yang terlihat.** Ada 40 `public_tests`, 40 `example_test`, 29 `test_list` dan 2 `docstring`. Sembilan `first_inputs` diabaikan karena berasal dari input dasar benchmark, bukan contoh yang dijamin tersedia. Ada 80 `format_only`. Untuk MBPP, [adapter](../../pipeline/adapters.py) menampilkan satu contoh ke model tetapi memberi pemeriksa seluruh `test_list`. Jika daftar itu tidak tersedia, hasil turun ke **76,00%** ($5,328). Ini simulasi tanpa akses ke daftar, bukan simulasi dengan persis satu tes. Bila `first_inputs` ikut dipakai, skor justru 76,33%.
- **Ketergantungan pada templat.** Pola literal menandai tepat 40 soal penalaran, dan pola program menandai tepat 40 soal algoritma di sini. Meski kode tidak membaca nama dataset atau jenis soal, pola itu bisa menjadi pengganti label. Tanpa cabang literal, hasil **76,33%** ($5,332), sama dengan akurasi VeriDART. Untuk produksi, pakai kontrak keluaran dari klien atau fitur umum dan uji permintaan yang diparafrasekan.
- **Pasangan pengulangan.** Memutar indeks keluaran 8B saat eskalasi sebanyak 1 dan 2 posisi memberi 77,33% dan 77,00%. Itu uji sensitivitas, bukan data baru.
- **Transfer.** Pada 2.433 soal non-thinking, aturan sederhana 4B Instruct bila ada tes lalu 8B non-thinking bila gagal, selainnya langsung 8B, mencapai 52,30% dengan biaya simulasi $0,305/1.000. VeriDART lama mencapai 52,13% pada $0,248. Jadi aturan sederhana itu lebih mahal. Ini pemeriksaan terpisah memakai 36.495 keluaran, bukan validasi aturan 77%: model berbeda, seluruh 200 soal pilot juga ada di kumpulan ini. Jangan menjumlahkan ukuran kedua benchmark seolah semuanya independen.

## 3. Pelajaran dari paper dan produk

### Pekerjaan yang paling dekat dengan coding dan SWE

| Sumber dan tingkat bukti | Cara kerja | Keputusan untuk Week 12 |
|---|---|---|
| [Berlanga, A Contextual Bandit for Cheap-vs-Expensive Code Generation](https://cs224r.stanford.edu/projects/pdfs/Mauricio%20Berlanga%20Carrillo%20submission_416263800/final.pdf), laporan kuliah Stanford | Belajar dari pasangan keluaran murah/mahal yang tersimpan. Gunakan hasil tes terlihat dan error setelah draf untuk memutuskan eskalasi. | Pembanding terdekat. Pisahkan tes yang betul-betul diberikan pengguna dari tes dasar benchmark. Jangan anggap model lokal gratis. |
| [Chen dkk., Model Cascading for Code](https://arxiv.org/abs/2405.15842) | Model membuat solusi dan tes, lalu mengukur kecocokan lewat eksekusi silang. Naik model bila skor rendah. | Penghematan rata-rata 26% yang dilaporkan dibanding satu model **dengan self-testing**, bukan dengan satu jawaban biasa. Pakai tes yang sudah ada; jangan menambah generasi tes sekarang. |
| [LEVER, ICML 2023](https://proceedings.mlr.press/v202/ni23b.html) dan [SRank, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.220/) | LEVER menilai program bersama hasil eksekusi. SRank memanfaatkan kemiripan perilaku program. | Bila kelak menyimpan keluaran per tes, bandingkan perilaku draf, bukan hanya kemiripan teks. Boolean agregat saat ini tidak cukup untuk merekonstruksi keluaran per tes. |
| [S*, Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.865/) | Membuat masukan yang membedakan kandidat ketika solusi bersaing. | Menarik untuk kasus ambigu, tetapi memerlukan kandidat dan pengujian baru. Di luar anggaran utama. |
| [Routesplain, COLM 2026](https://proceedings.colm.cc/paper_files/paper/2026/file/7b1152f0646c35d9dffed261978a58cd-Paper-Conference.pdf) | Merutekan prompt lewat karakteristik yang dapat ditafsirkan, termasuk kompleksitas. | Bandingkan fitur kontrak dengan TF-IDF. Kompleksitas dari tingkat gagal model adalah label pelatihan, bukan masukan yang tersedia saat prediksi. |
| [SWE-Router](https://arxiv.org/abs/2607.00053), prapublikasi | Agen murah menjelajah repositori beberapa langkah. Prediktor menilai peluang berhasil dari jejak parsial sebelum pindah agen. | Draf pertama dan hasil tes menjadi observasi murah versi satu putaran. Semua langkah eksplorasi tetap dibayar. Benchmark kita belum mengukur perbaikan repositori multi-berkas. |
| [CodeRescue](https://arxiv.org/abs/2607.19338), prapublikasi | Setelah gagal, pilih upaya pemulihan murah atau eskalasi sesuai masukan eksekusi dan anggaran. | Angka 35% di paper merujuk biaya **pemulihan**, bukan total pekerjaan. Log kita mendukung sampel independen, bukan replanning atau perbaikan berbasis stderr. |
| [Timeout Cascades untuk coding agents](https://arxiv.org/abs/2611.24324), prapublikasi | Agen murah lebih dulu, lalu pindah saat batas waktu tercapai. | Ukur batas waktu sebagai sinyal gagal. Jangan menyamakan timeout agen SWE dengan batas token jawaban tunggal. |
| [CodeRouteBench](https://arxiv.org/abs/2612.10245), prapublikasi | Menilai substitusi model pada permintaan coding perusahaan dengan rubrik khusus tugas. | Fitur terstruktur layak diuji sebelum menambah encoder. Skor rubrik tidak setara dengan lolos tes kode. |

### Dari prediksi kesalahan ke prediksi manfaat

[RouteLLM](https://arxiv.org/abs/2406.18665) memilih satu model sebelum generasi. [FrugalGPT](https://arxiv.org/abs/2305.05176) memakai urutan model dan ambang kualitas. [Language Model Cascades, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/11f5520daf9132775e8604e89f53925a-Paper-Conference.pdf) membedakan kasus ketika model besar memperbaiki kegagalan model kecil. [Cascade Routing, ICML 2025](https://proceedings.mlr.press/v267/dekoninck25a.html) menggabungkan pemilihan model awal dengan keputusan melanjutkan. [GenGate, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2071/) menilai dulu apakah informasi dari draf sepadan dengan biayanya, kemudian menilai jawaban yang dihasilkan. Kita bisa menguji struktur keputusan ini tanpa meniru fine-tuning mereka.

[Signed Rescue Routing](https://arxiv.org/abs/2609.07786) paling dekat dengan tujuan matematis di bawah. Prapublikasi ini memakai dua prediktor untuk membedakan perbaikan dan kerusakan. Abstrak arXiv v1 masih memuat angka `TBD`; jangan jadikan besaran efeknya sebagai bukti. Ini juga bukan studi coding. **Jangan mengklaim penemu pertama signed gain, verifikasi eksekusi, atau eskalasi untuk kode.** Pertanyaan kita lebih sempit: apakah bukti eksekusi yang sungguh tersedia meningkatkan manfaat bersih eskalasi pada biaya yang sama?

### Produk yang relevan

| Dokumentasi resmi | Yang didokumentasikan | Yang layak diambil |
|---|---|---|
| [GitHub Copilot Auto](https://docs.github.com/en/copilot/concepts/models/auto-model-selection) | Pemilihan dipengaruhi ketersediaan, kesehatan layanan, dan pada klien tertentu karakteristik tugas. | Saring model yang tidak siap dahulu. Beban GPU bersama adalah batas operasional, bukan sinyal kebenaran kode. |
| [AWS Bedrock Intelligent Prompt Routing](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-routing.html) | Membandingkan prediksi selisih kualitas dengan model acuan dalam satu keluarga. | Ambang terhadap selisih kualitas, bukan sekadar kepercayaan model kecil. |
| [Microsoft Foundry Model Router](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-router-how-it-works) | Menyaring model yang memenuhi syarat, menilai kualitas, lalu mempertimbangkan harga di antara kandidat yang berdekatan. | Jika kualitas hampir sama, pilih opsi yang lebih murah sesuai profil API atau GPU. |
| [OpenRouter Auto](https://openrouter.ai/docs/guides/routing/routers/auto-router) dan [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection) | Memisahkan pilihan model/penalaran dari pemilihan penyedia berdasarkan biaya, latensi, dan ketersediaan. | Bedakan kebutuhan reasoning, kegagalan tes, dan kegagalan infrastruktur. Jangan menghitung retry akibat server sebagai perbaikan algoritme. |

Dokumentasi produk menjelaskan perilaku yang dipublikasikan, bukan bobot model internal atau bukti bahwa produknya mengalahkan VeriDART. Referensi arXiv menggunakan metadata dan naskah publik sesuai [ketentuan akses](https://info.arxiv.org/help/api/index.html); hak cipta dan lisensi masing-masing naskah tetap berlaku.

## 4. Masalah pembandingan yang perlu dibereskan dahulu

1. **Informasi draf kedua belum selalu dibayar.** [VeriDART](../../pipeline/week9_veridart.py) baris 298–318 menautkan jawaban pengulangan berikutnya; 361–368 menyertakan sinyal partner dalam verifier. Cabang `cas1` dan `cas3` membebankan biaya draf yang dilalui, bukan semua partner yang dilihat verifier. Pada arsip API, 89 soal memakai `cas1` dan 83 `cas3`. Ini masalah ketersediaan informasi, bukan bukti bahwa tes rahasia dibaca. Untuk perbandingan setara, latih ulang verifier satu draf tanpa fitur partner. Jika dua draf memang diminta, bayar keduanya.
2. **Draf kedua bisa terbuang.** Cabang `dart2` membayar dua draf tetapi memilih draf pertama atau model terkuat. Uji tindakan memilih draf kedua bila draf pertama gagal dan yang kedua lolos. Jangan membeli draf kedua secara rutin: pada aturan 4B Instruct untuk tes publik, satu retry sebelum 8B menaikkan panggilan dari 707 ke 801 tanpa menambah jumlah benar (453).
3. **Kalibrasi perlu terpisah per grup.** Baris 389–422 memisahkan baris kalibrasi lalu melatih ulang verifier. Pertahankan semua ulangan satu soal dalam satu grup; bekukan model saat kalibrasi. Jika data terlalu sedikit atau satu kelas, hitung nilai cadangan hanya dari data latih. Jangan menjanjikan jaminan conformal tanpa memenuhi asumsi.
4. **Replay berbeda dari layanan.** [Layanan](../../pipeline/service.py) memakai keputusan dan pemeriksaan yang berbeda dari evaluasi offline. Replay ini tidak mengubah endpoint. Eksekusi kode untuk produksi memerlukan isolasi, batas sumber daya, dan pengukuran waktu yang terpisah. Jangan menjalankan kode tak tepercaya langsung di mesin bersama.

## 5. Eksperimen Week 12 yang direkomendasikan

**Batas kerja komputasi:** CPU lokal, maksimum dua thread, anggaran 60 menit untuk eksperimen utama setelah implementasi; tanpa GPU, API berbayar, unduhan bobot, atau generasi baru. Ini batas yang diusulkan, bukan estimasi durasi pengembangan. Replay aturan yang sudah tersedia termasuk pembacaan data, tiga bootstrap dan penulisan CSV memakan 0,409 detik pada pengukuran lokal. Pemilihan model awal rata-rata sekitar 24 mikrodetik per permintaan pada batch median, di luar inferensi dan tes.

### Model yang diuji: VeriDART-Lite + prediksi manfaat eskalasi

Sebelum menghasilkan jawaban, pilih langsung 8B atau salah satu dari dua mode 4B. Setelah draf, hitung untuk tindakan alternatif `a`:

`gain(a) = P(draf salah, a benar | z) − P(draf benar, a salah | z)`

`nilai(a) = gain(a) − λ × estimasi biaya tambahan(a | z)`

`z` hanya memuat ciri yang sudah terlihat: bentuk keluaran, panjang prompt, ketersediaan dan jenis pemeriksaan, model dan panjang draf, kegagalan sintaks, hasil tes publik, dan tanda terpotong. Tidak ada nama dataset, label jenis soal, hasil tes akhir, biaya aktual jawaban masa depan, atau fitur draf kedua yang belum dibeli. Gunakan biaya tambahan untuk keputusan berikutnya, tetapi jumlahkan seluruh panggilan untuk laporan. Ketika tak ada tindakan bernilai positif, pertahankan draf yang layak; jika draf tidak valid, gunakan jalur pemulihan yang masih tersedia dalam batas dua panggilan.

Mulai dengan regresi Ridge pada target `benar_alternatif − benar_draf` bernilai −1, 0, +1. Bandingkan dengan prediksi gagal saja, prediksi perbaikan saja, dan dua regresi logistik teratur untuk perbaikan dan kerusakan. Keduanya benar atau keduanya salah berarti nol manfaat akurasi. Dua Ridge atas hasil terpisah dengan fitur, baris dan regularisasi identik secara aljabar setara dengan satu Ridge pada selisih. Nilai tambah harus berasal dari informasi setelah draf atau pilihan tindakan, bukan nama baru untuk target yang setara.

| Jatah CPU | Pekerjaan dan batas berhenti |
|---|---|
| 0–15 menit | Bekukan grup dan profil biaya, reproduksi arsip, bentuk pembanding tanpa partner gratis. Bila hitungan tidak cocok, hentikan klaim perbandingan. |
| 15–40 menit | Lima fold luar berdasarkan grup; gunakan fold dalam untuk memilih λ dan kalibrasi. Uji aturan tetap, verifier gagal, Ridge selisih, dan dua prediktor. Semua transformasi dan prediksi bertingkat dibuat hanya dari data latih terkait. |
| 40–50 menit | Uji sensitivitas tanpa daftar MBPP, tanpa pola literal, tanpa fitur draf, serta pilihan draf kedua yang benar-benar dibayar. Pisahkan skenario API dan GPU. |
| 50–60 menit | Simpan putusan per soal, interval berpasangan, biaya, kesalahan per jenis tugas, panggilan, serta p50/p95 router CPU. Hentikan pencarian konfigurasi. |

**Gerbang keputusan sebelum eksperimen:** target utama +1 poin persentase pada biaya tidak lebih tinggi dari VeriDART terkoreksi. Alternatif efisiensi: biaya turun ≥15% dengan batas bawah interval selisih akurasi di atas −1 poin. Laporkan ketidakpastian dan kerugian per kelompok. Jangan mengklaim keunggulan akurasi jika interval mencakup nol. Kandidat 77% belum memenuhi target utama maupun alternatif terhadap arsip API.

Pisahkan 200 soal pilot sebagai data pengembangan yang sudah dilihat. Pada 2.433 soal non-thinking, keluarkan grup yang tumpang tindih sebelum uji transfer; ini hanya menguji mekanisme pada pilihan model lain. Untuk klaim final tentang model thinking, butuh soal baru yang belum dipakai memilih aturan. Tidak perlu menjalankan generasi itu pada Week 12. Hasil Week 11 untuk 40 soal algoritma dapat dianalisis terpisah, bukan digabung seolah hasil generasi, perangkat keras, dan anggaran token sama.

## 6. Reproduksi

Dari root proyek, dengan data dan arsip lokal yang disebut di atas:

```console
python -B -m pipeline.week12_replay
```

[Skrip](../../pipeline/week12_replay.py) hanya menggunakan pustaka standar Python. Hasil: [tabel replay](results/replay.csv), [600 keputusan](results/decisions.csv), [interval berpasangan](results/paired.csv). Angka pembanding berasal dari [tabel Week 10](../week09_10_veridart_and_200x3x7/results/week10_leaderboard_200x3x7.csv) dan [tabel non-thinking](../week09_10_veridart_and_200x3x7/results/week10_leaderboard_2433.csv). Pemeriksaan transfer non-thinking dan retry adalah analisis tambahan, tidak termasuk keluaran skrip pilot. Skrip ini tidak melatih model prediksi manfaat atau mengganti layanan yang dipakai sekarang.
