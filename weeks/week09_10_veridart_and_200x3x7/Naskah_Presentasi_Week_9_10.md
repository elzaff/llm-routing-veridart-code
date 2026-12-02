# Script Demo Week 9 dan Week 10 ke Mas Kurnia

Durasi: sekitar 5 menit.
Fokus layar: dokumen Word Update_LLM_Routing_Week9_Week10.docx (cukup scroll pelan dari Bagian 1 sampai Bagian 6), lalu pindah tab satu kali saja di akhir ke repo GitHub.

---

## 1. Pembuka dan Fokus Kerja Week 9-10 (45 detik)

Navigasi: Buka Update_LLM_Routing_Week9_Week10.docx di Bagian 1 (Ringkasan Eksekutif).

> Halo Mas Kurnia, selamat pagi. Hari ini saya mau update hasil Week 9 dan Week 10.
>
> Di akhir Week 8 kemarin ada tiga PR utama yang masih gantung. Pertama, 94% Oracle gap di 2.433 task itu ada di dalam task_type yang sama, jadi pre-inference router yang cuma baca prompt di awal mentok di sekitar 50,6%. Kedua, grid thinking mode 7 opsi kita baru 50 task, jadi sampelnya masih terlalu kecil. Ketiga, harga API Featherless kemarin kebalik, model kecil malah lebih mahal dari 8B.
>
> Di Week 9 dan 10 ini saya bereskan tiga hal itu. Semua training dan evaluasi saya jalankan di Kaggle CPU jadi nol rupiah, sedangkan tambahan data GPU tetap pakai kredit gratis Modal. Semua kode dan 69 unit test juga sudah hijau.

---

## 2. Alasan Nama VeriDART dan Cara Kerjanya (1 menit)

Navigasi: Scroll ke Bagian 2 (Tabel Metode dan Komponen).

> Sebelum masuk angka, saya jelaskan sebentar soal penamaan ya Mas. Sistem router baru yang saya susun ini sementara saya beri nama VeriDART-Code biar gampang disebut di laporan dan nanti kalau lanjut ke paper.
>
> Namanya datang dari tiga bagian intinya. Veri itu dari Verified, karena kita pakai execution verification seperti public sample test dan DS-1000 dry-run. DART itu dari Draft-Agreement Routing, yaitu ide mengecek apakah dua draft murah sepakat sebelum kita eskalasi ke model besar. Code itu karena fiturnya khusus coding, termasuk Python AST features dan opsi thinking mode. Kalau nanti Mas Kurnia punya usulan nama lain buat publikasi, gampang banget diganti.
>
> Sebagai baseline pembanding, dari survei 114 paper routing di awal Week 9, saya juga pasang empat pre-inference router modern di fold yang sama: IRT-Router, FLARE, EquiRouter, dan CP-Router. Khusus ablasi CRUXEval-I inverse-exec, pelaporannya saya pisahkan dari VeriDART pure supaya klaim utamanya tetap bersih.

---

## 3. Hasil di Pool Utama 2.433 Task (1 menit)

Navigasi: Scroll ke Bagian 3 (Tabel 2.433 Task), lalu berhenti sebentar di Gambar 1 dan Gambar 2 panel kiri.

> Sekarang kita lihat hasilnya di pool utama 2.433 task pada skenario GPU self-hosted.
>
> Keempat pre-inference router tadi ternyata mengonfirmasi temuan Week 8: tanpa melihat draft jawaban dulu, pass rate-nya tetap mentok di 49,6 sampai 50,3%.
>
> Begitu pakai VeriDART pure, di Gambar 1 garis merahnya langsung naik di atas semua baseline. Pass rate naik dari 50,05% di always Qwen3-8B menjadi 52,12%, selisih +2,07 pp dengan 95% CI semuanya positif di +1,22 sampai +2,98. Itu menutup 19,2% Oracle gap sambil hemat biaya GPU 22,2%.
>
> Kalau mau lebih irit lagi, di titik g=0,05 pass rate-nya 51,53% dengan saving GPU 43,4%. Bahkan di titik paling hemat, pass rate masih 50,91% dengan biaya setengahnya Qwen3-8B dan false accept turun ke 12,9%, sudah melewati cascade Week 8 baik di akurasi maupun biaya. Lonjakan terbesarnya ada di bug_fixing yang naik dari 61,5% ke 71,75%.
>
> Lalu kalau ablasi CRUXEval-I dinyalakan, pass rate naik lagi ke 53,87%, menutup 35,3% Oracle gap. Di 7-dataset LODO, VeriDART pure juga jadi yang tertinggi di 48,20%.

---

## 4. Ekspansi Grid Thinking 200x3x7 dan Penyesuaian Harga API (1,5 menit)

Navigasi: Scroll ke Bagian 4 (Tabel 7 Opsi dan Tabel Router 200x3x7), berhenti di Gambar 3, lalu scroll singkat ke Bagian 5 (Gambar 4).

> Lanjut ke grid thinking 7 opsi di Bagian 4. Saya tambah 150 task baru yang tidak overlap sama sekali dengan 50 task Week 8, jadi total sekarang 200 task kali 3 run kali 7 opsi, atau 4.200 output di Modal dengan protokol bfloat16 yang sama persis.
>
> Begitu sampel naik empat kali lipat, acuan Qwen3-8B-think terkoreksi dari 80% di pilot kemarin menjadi 74,50%. Menariknya, di 200 task ini semua pre-inference router dan bahkan task_type_best turun ke bawah 74,50%. Hanya VeriDART yang bisa melewati 74,50% di semua skenario harga, seperti terlihat di Gambar 3.
>
> Nah, untuk harga API di Gambar 4, kemarin saya sesuaikan skenario API utamanya supaya seimbang dan makin besar model makin mahal. Saya pakai skala balanced 1x, 3x, 10x yang mengacu kisaran pasar Alibaba DashScope dan OpenRouter: 1.7B di $0,05/$0,15, 4B di $0,15/$0,45, dan 8B di $0,50/$1,50 per 1 juta token. Data Featherless yang kebalik kemarin tetap saya simpan sebagai catatan legacy anomaly saja.
>
> Dengan tarif balanced API ini, di 200 task VeriDART pure tembus 76,33% sambil saving 21,7% dan gate pass, atau 74,67% sambil saving 48,5%. Di 2.433 task juga sama, pass rate 51,43% dengan saving API 36,2%.
>
> Kenapa di GPU 200 task saving-nya baru 15,4% (di pass rate 74,33%) sementara di API bisa 48%? Setelah saya cek datanya, di Modal kartu A10 untuk 4B-think biayanya $4,96 per 1.000 task, hampir semahal 8B-think di L40S yang $5,81. Padahal di balanced API, 4B harganya sepertiga 8B. Jadi selisihnya memang datang dari kelas GPU yang berbeda.

---

## 5. Update Online Service, Biaya, dan Repo GitHub untuk Publikasi (1 menit)

Navigasi: Scroll ke Bagian 6 di Word, lalu pindah tab satu kali ke browser yang sudah membuka https://github.com/elzaff/llm-routing-veridart-code (tunjukkan sekilas README dan folder weeks/, tidak perlu buka dalam-dalam kecuali Mas Kurnia minta).

> Terakhir di Bagian 6, online service di pipeline/service.py sudah saya perbarui supaya meneruskan multi-turn chat history, menjalankan live cascade dan DART loop, dan punya endpoint /metrics untuk pantau escalation rate, latency, serta cost. Untuk komputasi, Kaggle CPU habis nol rupiah, sedangkan 150 task tambahan di Modal GPU estimasinya sekitar $14,50 sampai $16,50 dari sisa kredit gratis kita.
>
> Oh ya Mas, ini saya pindah sebentar ke browser. Semua kode, CSV hasil tiap tahap, grafik, laporan Word, sampai catatan dari Week 3 sampai Week 10 sudah saya rapikan dan simpan di repo GitHub ini, github.com/elzaff/llm-routing-veridart-code.
>
> Tiap minggu sudah saya pisah foldernya di dalam folder weeks, lengkap dengan hasil, notes, dan next-week plan-nya. Di situ juga sudah saya siapkan draf rencana publikasi di next_week_publication_plan.md biar nanti Mas Kurnia gampang cek kapan saja kalau mau review buat paper.
>
> Mungkin dari saya itu dulu, Mas. Kira-kira dari hasil ini, bagian mana yang menurut Mas paling perlu kita perkuat dulu buat arah publikasi, misalnya batas token algorithm 24k, penyamaan kelas GPU L40S, atau nambah component ablation?

---

## Ringkasan Alur Pindah Layar (Cukup 2 Tab)

1. Tab 1 (utama, 90% durasi): Update_LLM_Routing_Week9_Week10.docx, cukup scroll lurus Bagian 1 -> Bagian 2 -> Bagian 3 (Gambar 1-2) -> Bagian 4 (Gambar 3) -> Bagian 5 (Gambar 4) -> Bagian 6.
2. Tab 2 (sekali saja di penutup): https://github.com/elzaff/llm-routing-veridart-code (tunjukkan halaman depan README dan daftar folder weeks/).
