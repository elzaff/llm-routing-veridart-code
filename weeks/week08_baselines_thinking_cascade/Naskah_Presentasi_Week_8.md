# Naskah Presentasi Update Week 8: Evaluasi Baseline, Grid Thinking 7 Opsi, Fitur Coding, dan Cascade

Naskah ini mengikuti gaya `Naskah_Presentasi.md` dan alur [Update_LLM_Routing_Week8.docx](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/Update_LLM_Routing_Week8.docx). Teks di dalam kotak kutipan adalah kalimat lisan yang santai dan mudah diikuti; file lampiran di luar kotak dibuka jika audiens meminta rincian di luar tabel laporan Word.

Perkiraan durasi: **7 sampai 8 menit**.

---

## Bagian 1. Pembuka dan Ruang Lingkup Week 8 (±30 detik)

**Di layar:** [Update_LLM_Routing_Week8.docx](file:///C:/Users/ender/OneDrive%20-%20Institut%20Teknologi%20Sepuluh%20Nopember/Non%20Academic/KP/LLM%20Routing/Update_LLM_Routing_Week8.docx) Bagian 1 (Ringkasan).

> Selamat pagi, Mas Kurnia, Bapak, dan Ibu. Pada update Week 8 ini, saya menyelesaikan seluruh tindak lanjut masukan Week 7 dalam empat tahap. Fokusnya tetap memilih model atau rantai model dengan pass rate setinggi mungkin dan biaya paling hemat untuk soal coding. Perhitungan biaya dipisah menjadi dua skenario nyata, yaitu GPU sewa mandiri di Modal dan harga API publik Featherless per 11 November 2026.

---

## Bagian 2. Tahap 1: Kinerja Model, Alasan Harga Terlihat Aneh, dan Baseline (±1,5 menit)

**Di layar:** Bagian 3 DOCX (Tabel Model & Tabel Kebijakan Tahap 1).  
**Lampiran pendukung (jika perlu lihat detail di luar ringkasan DOCX):**
- `runs/week8/stage1/stage1_model_by_type.csv`: rincian lengkap 15 baris seluruh model dan jenis tugas
- `runs/week8/stage1/stage1_policies_summary.csv`: skor masing-masing dari 7 dataset pada uji dataset baru (leave-one-dataset-out)

> Di tahap pertama, saya mengevaluasi ulang seluruh data utama sebanyak 2.433 task memakai tiga model tanpa mode thinking. Tiap model menjawab setiap soal lima kali, lalu datanya diuji dengan pembagian lima kelompok lipatan serta uji ke satu dataset tersembunyi (leave-one-dataset-out).
>
> Dari hasil full test, Qwen3-8B mendapat pass rate tertinggi di 50,05%, lalu Qwen3-4B-Instruct di 43,45%, dan Qwen3-1.7B di 30,10%.
>
> Kolom biaya pada tabel pertama memperlihatkan dua hal yang perlu dijelaskan sejak awal. Di GPU sewa mandiri, biaya Qwen3-4B-Instruct ($0,1959) hampir sama dengan Qwen3-8B ($0,1964 per 1.000 task) karena model 4B menulis jawaban rata-rata 3,4 kali lebih panjang dibanding Qwen3-8B (364 token vs 107 token), sehingga waktu GPU terpakai habis. Sementara di API Featherless tanggal 11 November, tarif per token Qwen3-1.7B dan 4B dipatok penyedia lebih mahal daripada Qwen3-8B. Akibatnya pada skenario API itu, mengirim semua soal ke Qwen3-8B ($0,0780 per 1.000 task) sudah menjadi pilihan paling murah sekaligus paling akurat.
>
> Di skenario GPU, memilih model terbaik berdasarkan tebakan jenis tugas dari prompt mencapai pass rate 50,67%, unggul 0,62 poin dari Qwen3-8B dan menghemat 18,9% biaya GPU. Hasilnya persis sama dengan memakai label jenis tugas asli karena tebakan jenis tugas dari prompt sudah sangat tepat.

---

## Bagian 3. Router Pembanding Luar dan Penyebab Oracle Gap (±1,5 menit)

**Di layar:** Gambar 1 & Gambar 2 pada DOCX.  
**Lampiran pendukung (jika ditanya kurva angka lengkap):**
- `runs/week8/stage1/stage1_routellm_2model.csv`: kurva ambang dua model RouteLLM vs router kita

> Selanjutnya saya menguji tiga router pembanding dari penelitian luar pada data dan lipatan yang persis sama, seperti terlihat di Gambar 1.
>
> Pembanding pertama adalah AvengersPro versi resmi yang mengelompokkan soal berdasarkan kemiripan makna kalimat. Di GPU, AvengersPro versi resmi mencapai pass rate 50,47% dengan biaya $0,1609, sedikit lebih tinggi dari tiruan lokal sebelumnya (50,13%) dan dari router tuned kita (49,93%), tetapi masih di bawah kebijakan tebakan jenis tugas terbaik (50,67%). Pembanding kedua, RouterDC, berada di 47,21%. Pembanding ketiga adalah RouteLLM untuk pilihan dua model. Saat dibatasi ke Qwen3-1.7B vs Qwen3-8B di GPU, router penalti lambda kita unggul cukup jauh dari RouteLLM pemfaktoran matriks: di biaya $0,1104 pass rate kita 48,57%, sedangkan RouteLLM di biaya lebih mahal ($0,1544) hanya 46,34%.
>
> Mengapa semua router yang langsung memilih satu model belum bisa melampaui batas jenis tugas? Gambar 2 menjawabnya dengan memecah jarak menuju batas atas Oracle. Dari total celah 10,80 poin menuju Oracle (50,05% ke 60,85%), sebesar 10,18 poin atau 94% berada di dalam jenis tugas yang sama, terutama pada perbaikan bug (+17,5 poin) dan penalaran kode (+11,4 poin). Tebakan jenis tugas dari luar saja belum cukup menangkap soal mana yang sulit secara individual.

---

## Bagian 4. Tahap 2: Kontrol Versi 4B dan Uji Mode Thinking 7 Opsi (±1,5 menit)

**Di layar:** Bagian 4 DOCX (Tabel 7 Opsi & Gambar 3).  
**Lampiran pendukung (yang diringkas di DOCX):**
- `runs/week8/pilot_50x3x7/stage2_model_by_type.csv`: rincian token penalaran, token jawaban, dan waktu batch per jenis tugas
- `pipeline/modal_batch.py`: daftar versi bobot model Hugging Face dan setelan sampling

> Untuk memisahkan pengaruh versi Qwen3-4B sekaligus menguji mode thinking dalam satu perbandingan yang adil, pada tahap kedua saya menjalankan tujuh opsi secara paralel di Modal: Qwen3-1.7B, Qwen3-4B versi asli, dan Qwen3-8B masing-masing dalam mode thinking mati dan thinking nyala, ditambah Qwen3-4B-Instruct-2507.
>
> Setelah uji coba awal 25 task memastikan soal di luar algoritma sudah nol persen terpotong pada batas 16.384 token, serta memindahkan Qwen3-8B mode thinking ke GPU L40S 48 GB agar muat di memori, saya menjalankan pilot seimbang 50 task kali tiga ulangan, total 1.050 keluaran.
>
> Gambar 3 memperlihatkan perbedaan yang lebar antar opsi. Menyalakan thinking menaikkan pass rate Qwen3-8B dari 62,67% menjadi 80,00%, dan Qwen3-4B versi asli dari 50,67% ke 71,33%. Tiap model juga punya keunggulan spesifik. Di penalaran kode, Qwen3-1.7B mode thinking menyamai Qwen3-8B mode thinking di angka 90,00% dengan biaya GPU tiga kali lebih murah ($1,73 vs $5,32). Sebaliknya di sains data, Qwen3-8B tanpa thinking menang di 80,00% ($0,11 per 1.000 task), sedangkan versi thinking-nya turun ke 73,33% dan biayanya 40 kali lipat lebih mahal ($4,39) karena panjang berpikir.
>
> Pada tahap ini muncul dua temuan negatif. Pertama, angka keluaran terpotong (truncation) di bawah 3% baru tercapai pada model tanpa thinking (1,33% di 4B asli dan 2,00% di 8B), sedangkan varian thinking masih di 7,33% hingga 9,33% karena soal algoritma. Kedua, router bawaan belum lolos syarat awal penghematan 10% tanpa turun kualitas pada sampel 50 task ini.

---

## Bagian 5. Tahap 3: Router Fitur Coding Sebelum Inferensi (±1 menit)

**Di layar:** Bagian 5 DOCX (Tabel Fitur Coding & Ablasi).  
**Lampiran pendukung:**
- `runs/week8/stage3/stage3_summary.csv`: skor lengkap tiap dataset tersembunyi dan uji waktu ke depan LiveCodeBench
- `pipeline/week8_stage3.py`: daftar ciri coding dan aturan cadangan (*fallback*)

> Di tahap ketiga, saya melatih router ringan yang membaca ciri teknis soal kode sebelum model berjalan: keyakinan jenis tugas, panjang deskripsi soal dan fungsi, jumlah contoh uji dan assert, penanda kerumitan seperti batas angka besar atau modulo, daftar library seperti numpy dan pandas, serta penanda galat traceback, lengkap dengan pengaman untuk kembali ke model jenis tugas terbaik jika soal terasa asing.
>
> Pada pool 2.433 task non-thinking, router fitur coding berbasis pohon keputusan LightGBM meraih pass rate tertinggi di antara router langsung sebesar 50,65% (+0,60 poin di atas 8B), dan menaikkan nilai di soal tersembunyi HumanEval+ dari 77,79% ke 82,09%.
>
> Hasil di grid 7 opsi jauh lebih kuat. Memakai regresi linear Ridge, router fitur coding bekerja lebih stabil daripada pohon keputusan pada data 50 task. Pass rate tetap di **80,00%** seperti Qwen3-8B mode thinking, sambil memotong biaya GPU sebesar **25,1%** dari $8,12 menjadi $6,08 per 1.000 task karena soal sains data dan soal mudah dialihkan ke opsi tanpa thinking. Pada penalti biaya lebih tinggi, penghematan GPU mencapai **56,5%** ($3,53) dengan pass rate 79,33%, dan biaya API turun 30,8%.

---

## Bagian 6. Tahap 4: Cascade, Biaya Sample Test, Kesimpulan, dan Pertanyaan (±1,5 menit)

**Di layar:** Bagian 6 & Bagian 7 DOCX (Tabel Cascade & Pertanyaan).  
**Lampiran pendukung:**
- `runs/week8/stage4/stage4_joint_summary_gpu.csv`: porsi pilihan tiap rantai dan kurva penalti cascade GPU
- `runs/week8/stage4/stage4_sample_test_cost_gpu.csv`: rincian waktu dan biaya sample test per jenis tugas

> Terakhir di tahap keempat, saya menguji gabungan antara pilih langsung satu model dan cascade berbasis sample test. Tes contoh ini hanya dipakai pada penulisan fungsi, perbaikan bug, dan algoritma, karena sample test CRUXEval dan DS-1000 cuma memeriksa format jawaban.
>
> Hasil simulasi menunjukkan cascade menaikkan kurva kualitas terhadap biaya **khusus pada skenario GPU 2.433 task**: pass rate naik menjadi **50,80%** (+0,75 poin di atas 8B) dengan biaya turun 34,0% menjadi $0,1297 per 1.000 task (sekitar 29% trafik memakai rantai eskalasi). Saat saya ukur langsung di sandbox Modal pada 300 jawaban, menjalankan sample test hanya butuh waktu tengah 32,6 milidetik dan menambah biaya CPU $0,0010 per 1.000 request, kurang dari 0,8% total biaya. Di API Featherless dan pilot 7 opsi berukuran 50 task, cascade belum mengalahkan pemilihan langsung.
>
> Jadi kesimpulannya: untuk model tanpa thinking di GPU, gabungan direct dan cascade menghemat 34,0% biaya sekaligus menaikkan akurasi; sedangkan saat opsi thinking masuk di 7 opsi, router fitur coding berbasis Regresi Ridge menghemat 25,1% hingga 56,5% biaya GPU. Seluruh uji Modal kali ini menghabiskan $18,28 dari kredit gratis delapan profil, tersisa sekitar $68,08.
>
> Sebelum ditutup, ada **tiga pertanyaan untuk Mas Kurnia** terkait langkah Week 9:
>
> Pertama, pada grid 7 opsi berukuran 50 task, router fitur coding Regresi Ridge sudah lolos syarat awal di penalti biaya 0 (hemat 25,1%, pass rate 80,00%), namun sampel 50 task masih kecil dan angka terpotong (truncation) mode thinking pada soal algoritma masih 7 hingga 9%. Apakah langkah berikutnya lebih baik memperbesar sampel grid 7 opsi (misalnya 250 sampai 500 task) terlebih dulu, atau membatasi panjang penalaran thinking ke 24k sampai 28k token khusus soal algoritma agar truncation di bawah 3%?
>
> Kedua, di API Featherless tanggal 11 November, harga 1.7B dan 4B lebih mahal per token dibanding 8B. Apakah evaluasi API cukup dilaporkan apa adanya sebagai kondisi katalog penyedia tersebut, atau perlu ditambah satu tabel simulasi harga API di mana model kecil diskalakan lebih murah daripada model besar?
>
> Ketiga, melihat 94% celah ke Oracle ada di dalam jenis tugas yang sama, sementara fitur statis prompt cepat jenuh pada tiga model non-thinking, apakah untuk Week 9 kita sebaiknya memfokuskan penggalian router pada grid 7 opsi thinking yang sebaran biaya dan akurasinya jauh lebih lebar?
>
> Terima kasih, Mas Kurnia, Bapak, dan Ibu. Saya siap menerima masukan.
