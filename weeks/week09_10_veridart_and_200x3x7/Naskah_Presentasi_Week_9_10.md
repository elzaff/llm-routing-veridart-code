# Naskah Presentasi Update Week 9 dan Week 10: VeriDART-Code, Grid Mode Berpikir 200x3x7, dan Sensitivitas Harga API

Naskah ini mengikuti alur [Update_LLM_Routing_Week9_Week10.docx](Update_LLM_Routing_Week9_Week10.docx) dan [Laporan_Week_9_10.md](Laporan_Week_9_10.md). Teks dalam kotak kutipan adalah kalimat lisan untuk dipaparkan langsung; berkas lampiran dibuka bila audiens meminta rincian di luar tabel ringkasan.

Perkiraan durasi: 8 sampai 9 menit.

## Bagian 1. Pembuka dan Tiga Masalah Week 8 yang Diselesaikan (±45 detik)

Di layar: Bagian 1 DOCX (Ringkasan Eksekutif).

> Selamat pagi, Mas Kurnia, Bapak, dan Ibu. Pada update Week 9 dan Week 10 ini, saya menyelesaikan tiga tindak lanjut utama dari Week 8 sekaligus meningkatkan arsitektur router kita ke level mutakhir.
>
> Ingat tiga catatan utama di akhir Week 8: pertama, 94% ruang perbaikan menuju Oracle pada 2.433 soal berada di dalam jenis tugas yang sama sehingga router yang hanya membaca prompt sebelum inferensi cepat jenuh di kisaran 50,6%; kedua, sampel grid mode berpikir 7 opsi baru 50 soal sehingga selang kepercayaannya masih lebar; ketiga, harga API Featherless per 11 November 2026 terbalik (model kecil dipatok lebih mahal dari 8B) sehingga kita perlu uji sensitivitas harga proporsional.
>
> Untuk menjaga biaya tetap hemat, seluruh pelatihan dan evaluasi router dijalankan di Kaggle CPU tanpa biaya, sementara ekspansi grid 7 opsi dari 50 menjadi 200 soal dijalankan paralel di 7 profil akun kredit gratis Modal. Seluruh 69 uji unit pada 10 berkas uji juga sudah lolos seluruhnya.

## Bagian 2. Survei Literatur dan Arsitektur VeriDART-Code (±1,5 menit)

Di layar: Bagian 2 DOCX (Tabel Metode dan Komponen).
Lampiran pendukung:
- [week9_pre_routers.py](../../pipeline/week9_pre_routers.py)
- [week9_veridart.py](../../pipeline/week9_veridart.py)

> Di awal Week 9, saya memetakan 114 sistem routing LLM ke dalam 10 rumpun literatur. Dari situ, saya mengimplementasikan empat router pra-inferensi pembanding mutakhir pada lipatan data yang persis sama, semuanya dilengkapi fitur pohon sintaksis AST Python: IRT-Router untuk memodelkan tingkat kesulitan soal laten, FLARE untuk memprediksi panjang token keluaran dan risiko terpotong, EquiRouter untuk menekan Routing Collapse Index atau RCI, serta CP-Router berbasis kendali risiko konformal.
>
> Untuk benar-benar menembus celah dalam jenis tugas yang sama, saya membangun arsitektur baru bernama VeriDART-Code. Cara kerjanya menggabungkan sinyal sebelum dan sesudah draf awal: kita memanfaatkan uji contoh resmi pada penulisan fungsi, perbaikan bug, dan algoritma; uji jalan kering tanpa kebocoran untuk DS-1000 yang hanya menjalankan setup prompt dan jawaban kandidat tanpa menyentuh assertion rahasia; serta kesepakatan dua draf murah gaya DART (pencocokan literal pada CRUXEval serta perbandingan AST dan token Jaccard pada kode). Di atasnya, pemverifikasi pasca-draf dengan ambang konformal memutuskan apakah draf langsung diterima atau dieskalasikan ke model lebih kuat atau mode berpikir.
>
> Demi kejujuran metodologi, ablasi yang mengaktifkan eksekusi balik CRUXEval-I (mengecek f(*ARGS) == target) saya laporkan terpisah dari VeriDART-Code murni.

## Bagian 3. Terobosan pada Pool Utama 2.433 Soal (±2 menit)

Di layar: Bagian 3 DOCX (Tabel 2.433 Soal GPU, Gambar 1, dan Gambar 2 panel kiri).
Lampiran pendukung:
- [week10_leaderboard_2433.csv](results/week10_leaderboard_2433.csv)

> Mari kita lihat hasil di pool utama 2.433 soal pada skenario GPU sewa mandiri di Gambar 1 dan Tabel Bagian 3.
>
> Keempat router pra-inferensi pembanding (IRT, FLARE, EquiRouter, CP-Router) mengonfirmasi temuan Week 8: tanpa melihat draf keluaran, akurasi mentok di 49,6% sampai 50,3%, meskipun EquiRouter dan CP-Router efektif menurunkan RCI dominasi dari 84,5% menjadi 56,0% sampai 70,7%.
>
> Begitu VeriDART-Code murni masuk, kurva Pareto bergeser jauh ke kiri atas. Pada titik kualitas tinggi (g=0,02), kelulusan naik dari 50,05% (selalu Qwen3-8B) menjadi 52,12%, unggul +2,07 poin persentase dengan selang kepercayaan 95% sepenuhnya positif di [+1,22; +2,98]. Ini menutup 19,18% celah Oracle sambil tetap menghemat 22,2% biaya GPU ($0,1528 dibanding $0,1964 per 1.000 soal) dan lolos gerbang kualitas-biaya.
>
> Pada titik hemat biaya (g=0,05), kelulusan 51,53% (+1,48 pp) tercapai dengan penghematan biaya GPU 43,4% ($0,1112). Bahkan pada g=0,2, kelulusan masih 50,91% dengan biaya $0,0990 (hemat 49,6% dan false accept turun ke 12,87%), mengungguli kaskade Week 8 (50,80% di $0,1297) baik di akurasi maupun biaya. Lonjakan terbesar datang dari perbaikan bug yang naik dari 61,50% menjadi 71,75% dengan false accept hanya 10,38%, serta penulisan fungsi yang naik dari 73,85% menjadi 79,48%.
>
> Jika ablasi eksekusi balik CRUXEval-I diaktifkan, kelulusan melompat lagi ke 53,87% (+3,81 pp), menutup 35,31% celah Oracle dengan hemat biaya 22,1%. Pada uji lintas 7 dataset tersembunyi (LODO), VeriDART-Code murni juga mencatat rata-rata tertinggi (48,20% murni; 49,08% ablasi), melampaui keempat pre-router.

## Bagian 4. Ekspansi Grid Mode Berpikir 7 Opsi: 50 ke 200 Soal (±2 menit)

Di layar: Bagian 4 DOCX (Tabel 7 Opsi, Tabel Router 200x3x7, dan Gambar 3).
Lampiran pendukung:
- [stage2_model_by_type_200x3x7.csv](results/stage2_model_by_type_200x3x7.csv)
- [week10_leaderboard_200x3x7.csv](results/week10_leaderboard_200x3x7.csv)

> Selanjutnya pada grid mode berpikir 7 opsi, saya menambahkan 150 soal baru berstratifikasi yang sepenuhnya terpisah dari 50 soal Week 8, dijalankan dalam 15 shard paralel di Modal GPU dengan protokol bfloat16 yang sama, menghasilkan 4.200 keluaran penuh (200 soal x 3 ulangan x 7 opsi).
>
> Penambahan sampel 4 kali lipat memberi koreksi statistik yang sangat berguna: acuan Qwen3-8B mode berpikir turun dari 80,00% di pilot 50 soal menjadi 74,50% ($5,81 per 1.000 soal GPU; $2,09 API Featherless), dengan batas atas Oracle 81,17%. Spesialisasi antarmodel tetap tajam: Qwen3-4B asli mode berpikir mengalahkan 8B mode berpikir di penalaran kode (84,2% vs 83,3%) dan penulisan fungsi (75,0% vs 74,2%), sedangkan 1.7B mode berpikir mencapai 80,0% di penalaran kode dengan biaya GPU separuh 8B mode berpikir.
>
> Pada 200 soal ini, semua router pra-inferensi dan bahkan baseline label jenis tugas asli (73,17%) tertinggal di bawah 74,50%. Hanya VeriDART-Code yang konsisten mengalahkan Qwen3-8B mode berpikir di keempat skenario biaya: 75,50% di GPU (tutup 15% celah Oracle; 74,33% pada hemat 15,4%), 76,00% di API Featherless (tutup 22,5% celah Oracle), 76,33% di API proporsional 1x/3x/10x dengan hemat 21,7% dan lolos gerbang ketat (serta 74,67% pada hemat 48,5%), dan 75,17% di API proporsional 1x/5x/20x dengan hemat 52,8%.
>
> Ada satu temuan perangkat keras yang menarik untuk menjelaskan mengapa hemat biaya di GPU 200x3x7 (+15% sampai +22%) lebih kecil dibanding API proporsional (+48% sampai +53%): di Modal, Qwen3-4B mode berpikir berjalan di kartu A10 sehingga biaya per 1.000 soalnya $4,96, yaitu 85,5% dari biaya Qwen3-8B mode berpikir di L40S ($5,81). Padahal di struktur harga API proporsional, 4B berharga 3,3 hingga 4 kali lebih murah dari 8B. Di luar itu, pada GPU 200x3x7, uji jalan kering DS-1000 mencatat false accept 0,00% di sains data dan menaikkan bug fixing ke 87,50% pada separuh biaya 8B mode berpikir.

## Bagian 5. Sensitivitas Harga API, Layanan Daring, dan Rekomendasi (±1,5 menit)

Di layar: Bagian 5 & Bagian 6 DOCX (Gambar 4 dan Rekomendasi).
Lampiran pendukung:
- [service.py](../../pipeline/service.py)

> Gambar 4 merangkum tarif API seimbang monotonik yang kini menjadi acuan API utama kita di `pipeline/configs/models_balanced_api.yaml` — di mana model lebih besar selalu lebih mahal secara proporsional: 1.7B $0,05/$0,15, 4B $0,15/$0,45, dan 8B $0,50/$1,50 per juta token, selaras dengan kisaran pasar Alibaba DashScope dan OpenRouter. Dengan tarif yang sehat ini, VeriDART-Code murni menghemat 36% sampai 49% di pool 2.433 soal dan 48% sampai 53% di grid 200x3x7 sambil tetap menaikkan akurasi, sedangkan katalog Featherless 11 November yang terbalik cukup kita catat sebagai anomali historis pembanding.
>
> Dari sisi rekayasa sistem, layanan daring di pipeline/service.py sudah saya perbarui agar meneruskan seluruh riwayat percakapan multi-giliran, menjalankan loop eskalasi daring mode cascade dan dart di endpoint chat completions, serta menyediakan endpoint GET /metrics untuk memantau rasio eskalasi, distribusi aksi, latensi, dan biaya.
>
> Dari sisi biaya komputasi, seluruh pelatihan dan evaluasi CPU di Kaggle berbiaya $0, sedangkan 15 shard ekspansi 150x3x7 di Modal GPU diperkirakan memakai $14,50 sampai $16,50 dari sisa kredit gratis ~$68,08.
>
> Sebagai penutup, ada tiga rekomendasi lanjutan jika riset diteruskan: pertama, uji batas token 24.576 khusus soal algoritma agar truncation mode berpikir (saat ini 28% sampai 38% di algoritma) turun di bawah 5%; kedua, samakan kelas GPU L40S FP8 untuk opsi 4B dan 8B mode berpikir agar efisiensi biaya perangkat keras mendekati simulasi proporsional 40-50%; ketiga, perluas sampel grid 7 opsi ke 400-500 soal bila dibutuhkan selang kepercayaan 95% GPU di bawah plus-minus 1,5 poin persentase.
>
> Terima kasih, Mas Kurnia, Bapak, dan Ibu. Saya siap menjawab pertanyaan dan menerima masukan.
