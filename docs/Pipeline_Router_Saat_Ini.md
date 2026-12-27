# Pipeline router saat ini

> Tujuan dokumen ini: menjelaskan alur router di kode sekarang dengan bahasa sederhana, sekaligus membedakan bagian yang sudah bisa dipakai di service dari bagian yang masih berupa evaluasi eksperimen.

## Ringkasnya

[Week 15](../weeks/week15_pure_routing/README.md) menyediakan layanan lokal terpisah melalui `pipeline.week15_service`. Router memilih satu atau dua konfigurasi, lalu mengembalikan salah satu jawaban tanpa mengubahnya. Panduan Week 15 mencakup kalibrasi model baru, konfigurasi endpoint dan batas pengujian langsung.

[Laporan Week 13](Update_Week_13.md) memisahkan perbaikan lokal dari penggunaan spesialis. [Laporan Week 14](Update_Week_14.md) membandingkan kebijakan dengan dan tanpa kuota spesialis. Kedua sistem dapat menghasilkan jawaban di luar draf Qwen. [Laporan Week 15](Update_Week_15.md) menilai pemilihan jawaban asli. Hasil Adaptive (484 dari 600 keputusan) berasal dari uji ulang luring. Layanan lokal tidak mengaktifkan Adaptive secara bawaan.

Bagian berikut menjelaskan layanan KNN lama (`pipeline.service`). Layanan ini memilih model berdasarkan hasil soal serupa. Dalam mode proksi, klien dapat meminta satu jawaban, verifikasi bertahap (*cascade*), atau pemeriksaan kesepakatan dua draf (*DART*). Skor 80,17% di [laporan Week 12](Update_Week_12.md) bukan kinerja endpoint.

## Gambaran alur

```mermaid
flowchart TD
    A[Task dan prompt] --> B[Rapikan prompt dengan template]
    B --> C[Ubah prompt menjadi vektor TF-IDF]
    C --> D[Cari task pelatihan paling mirip]
    D --> E[Perkirakan kualitas, biaya, dan latensi tiap model]
    E --> F{Aturan pemilihan}
    F --> G[Pilih model awal]
    G --> H[Kembalikan keputusan untuk route]
    G --> I[Chat dengan proksi aktif]
    I -->|direct| J[Kembalikan jawaban]
    I -->|cascade atau DART| K[Periksa draf]
    K -->|Lolos| J
    K -->|Gagal dan ada model lain| L[Panggil model cadangan]
    L --> J
```

## 1. Membuat data pengalaman router

Sebelum router memilih model, pipeline menjalankan benchmark untuk mengumpulkan contoh. Setiap task dikirim ke beberapa model beberapa kali. Untuk setiap keluaran, pipeline menyimpan teks jawaban, jumlah token, waktu, biaya, dan hasil pemeriksaan kode: apakah berhasil dikompilasi, lolos sample test, dan lolos full test. Hasil mentah masuk ke `runs.jsonl`.

Lalu `aggregate_runs` merangkum pengulangan **per pasangan task dan model**. Contohnya, lima keluaran Qwen 4B untuk satu task dirata-ratakan menjadi satu catatan: pass rate full test, pass rate sample test, biaya rata-rata, latensi rata-rata, dan token rata-rata. Jadi router belajar dari ringkasan per task-model, bukan menganggap setiap pengulangan sebagai task baru.

Pada eksperimen utama yang tercatat saat dokumen ini dibuat, ada 2.433 task × 3 model × 5 pengulangan = 36.495 keluaran. Modelnya Qwen3 1.7B, Qwen3 4B Instruct-2507, dan Qwen3 8B; evaluasinya memakai 5 fold. Sumber harga model adalah katalog Featherless. Tanggalnya belum konsisten: `models.yaml` mencatat snapshot 11 November 2026, sedangkan `experiment.yaml` mencatat 10 November 2026. Angka harga adalah masukan estimasi biaya; biaya Modal aktual tetap perlu dicocokkan dengan billing.

## 2. Mencegah router melihat jawaban task uji

Evaluasi memakai cross-validation. Task dibagi menjadi beberapa fold. Pada tiap putaran, router dibuat hanya dari task fold pelatihan, lalu memilih model untuk task fold uji. Hasil model pada task uji dipakai untuk menilai pilihan setelah prediksi selesai.

Fold dibuat dengan menjaga jenis task tetap terwakili. Jika metadata menandai beberapa task berasal dari masalah sumber yang sama, task-task itu dijaga agar tidak tersebar antara data latih dan data uji. Saat membuat prediksi, task dengan ID yang sama juga dikeluarkan dari daftar tetangga.

## 3. Cara router memperkirakan hasil tiap model

`RoutingTable` menyimpan prompt, jenis dan dataset task, serta matriks kualitas, biaya, latensi, dan token untuk setiap model. Prompt diubah menjadi vektor; pilihan default-nya adalah TF-IDF. Implementasi juga menyediakan hashing dan sentence-transformer untuk eksperimen lain.

Saat menerima task baru, router:

1. Merender prompt dengan format standar agar perbandingan teks konsisten.
2. Menghitung kemiripan prompt dengan prompt task pelatihan menggunakan cosine similarity.
3. Mengambil sampai lima tetangga terdekat yang punya kemiripan positif (`k=5` pada konfigurasi utama).
4. Memperkirakan pass rate, biaya, dan latensi tiap model dari rata-rata tetangga yang dibobot menurut kemiripannya.
5. Mencampur perkiraan tetangga dengan rata-rata prior untuk jenis task. Parameter `kappa=4` mengatur seberapa kuat prior dipakai saat bukti tetangga sedikit.

Pada evaluasi utama, jenis task tidak diberikan sebagai label pasti (`given_task_type: false`), sehingga router memakai klasifikasi jenis task dari teks untuk membentuk prior. Di service, klien boleh memberi `task_type`; jika diberikan, konfigurasi router service memperlakukannya sebagai informasi yang diketahui.

Jika harga dan spesifikasi model tersedia, perkiraan biaya dapat dihitung dari harga token: token prompt yang diperkirakan ditambah token keluaran dan reasoning yang diperkirakan dari tetangga. Jika tidak, router memakai biaya historis dari tetangga/prior. Batas `allowed_models`, `max_cost`, dan `max_latency_ms` dapat menyaring pilihan.

## 4. Aturan memilih model langsung

Router memiliki dua aturan pemilihan:

- **Aturan ambang (`tau`)**: pilih model termurah di antara model yang perkiraan kualitasnya mencapai ambang. Jika tak ada yang mencapai ambang, pilih model dengan perkiraan kualitas tertinggi di antara kandidat yang memenuhi batas biaya dan latensi.
- **Aturan nilai kualitas-biaya (`Q − λC`)**: pilih model dengan skor perkiraan kualitas dikurangi lambda kali perkiraan biaya terbesar. Lambda menentukan seberapa besar biaya memengaruhi pilihan.

Konfigurasi utama menyimpan `tau=0,75`. Pada service, `build_router_from_aggregate` tidak mengisi lambda; jadi endpoint memakai aturan ambang secara default. Kelas router mendukung lambda, dan analisis offline menggunakannya untuk membandingkan kebijakan kualitas-biaya.

## 5. Apa arti cascade di eksperimen

Untuk task yang punya sample test, pipeline membuat kandidat seperti `model kecil → model kuat`. Replay mencoba hasil model kecil lebih dulu. Jika hasilnya berhasil dikompilasi dan lolos sample test, replay berhenti di sana. Jika gagal, biayanya ditambahkan dan replay beralih ke model berikutnya. Keberhasilan akhir tetap dinilai dengan full test.

Penting: ini **replay offline atas keluaran yang sudah tersimpan**. Keluaran model kecil dan model kuat sudah dibuat pada eksperimen; replay mensimulasikan keputusan eskalasi dan menjumlahkan biayanya. Evaluasi kebijakan gabungan memprediksi kualitas dan biaya opsi model/rantai dari task tetangga, lalu memilih opsi dengan `Q − λC`. Opsi rantai hanya ditawarkan untuk jenis task yang memiliki sample test.

Pada [Week 11](../weeks/week11_thinking_budget/README.md), eksperimen mengukur pengaruh batas token pada satu GPU. [Week 12](../weeks/week12_lightweight_routing/README.md) memakai ulang keluaran Week 10. V2 memprediksi manfaat membeli draf kedua. Router hibrida memakai aturan pemilihan model yang direvisi dari V0 dan mencoba menyelesaikan sebagian permintaan literal secara lokal. Jika alat tidak menghasilkan jawaban, router beralih ke model. Tes akhir tidak dipakai untuk memilih jawaban.

## 6. Jalur service yang tersedia

Perintah `serve` memuat file agregat, daftar model, dan konfigurasi, lalu membangun router:

- `POST /route`: mengembalikan model terpilih, alasan, perkiraan tiap model, dan penanda jika prediksi dekat dengan ambang.
- `POST /v1/chat/completions`: memilih model. Jika service dijalankan dengan `--proxy`, backend memanggil model terpilih dan mengembalikan jawabannya. Tanpa proxy, endpoint mengembalikan stub keputusan tanpa generasi model.

- `GET /metrics`: menampilkan penghitung layanan, termasuk eskalasi.

Endpoint chat meneruskan riwayat percakapan ke backend. Secara bawaan, `cascade` dan `dart` tidak aktif. Dengan `router.cascade`, kegagalan pemeriksaan draf dapat memicu panggilan ke model cadangan. Dengan `router.dart`, layanan meminta draf kedua dari model yang sama jika draf pertama lolos. Jika verifikasi atau kesepakatan gagal, layanan dapat memanggil model lain. Jadi, DART daring bisa memakai tiga panggilan. Batas dua panggilan hanya berlaku untuk eksperimen Week 12.

## 7. File kode yang membentuk alur ini

- [Pengumpulan data](../pipeline/run.py) dan [evaluasi](../pipeline/evaluate.py): keluaran per ulangan, agregasi, pembagian data, dan metrik.
- [Router kNN](../pipeline/router.py) dan [simulasi cascade](../pipeline/extra_experiments.py): estimasi kualitas serta biaya.
- [Layanan](../pipeline/service.py) dan [CLI](../pipeline/cli.py): pemilihan model, verifikasi, dan eskalasi daring.
- [V2](../pipeline/week12_policy.py), [aturan hibrida](../pipeline/week12_contract.py), dan [alat literal](../pipeline/week12_literal.py): kebijakan luring Week 12.

## Batas penggunaan

Tanpa tes fungsional, keberhasilan kompilasi belum membuktikan bahwa jawaban benar. Biaya API pada laporan merupakan simulasi harga token, bukan tagihan. Pengukuran latensi ujung ke ujung perlu dilakukan terpisah sebelum mengubah layanan.
