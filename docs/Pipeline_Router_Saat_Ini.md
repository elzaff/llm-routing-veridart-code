# Pipeline router saat ini

> Tujuan dokumen ini: menjelaskan alur router di kode sekarang dengan bahasa sederhana, sekaligus membedakan bagian yang sudah bisa dipakai di service dari bagian yang masih berupa evaluasi eksperimen.

## Ringkasnya

Router belajar dari hasil benchmark sebelumnya. Untuk sebuah prompt baru, router mencari task lama yang mirip, memperkirakan peluang tiap model lolos full test dan biayanya, lalu memilih model yang paling sesuai dengan aturan kualitas-biaya. Di service, pilihan saat ini **satu model langsung**. Pilihan **direct atau cascade** sudah diuji lewat replay offline, tetapi belum dijalankan berurutan oleh endpoint service.

## Gambaran alur

```mermaid
flowchart TD
    A[Task dan prompt] --> B[Rapikan prompt dengan template]
    B --> C[Ubah prompt menjadi vektor TF-IDF]
    C --> D[Cari task pelatihan paling mirip]
    D --> E[Perkirakan kualitas, biaya, dan latensi tiap model]
    E --> F{Aturan pemilihan}
    F -->|Service saat ini| G[Pilih satu model langsung]
    G --> H[/route mengembalikan keputusan]
    G --> I[/v1/chat/completions memanggil model jika proxy aktif]
    E -. evaluasi offline .-> J[Bandingkan opsi model langsung dan rantai cascade]
    J --> K[Replay hasil model yang sudah tersimpan]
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

`ExecutionVerifier` juga menyediakan fungsi pemeriksaan kandidat, tetapi alur itu belum disambungkan ke endpoint chat sebagai loop generate–test–escalate.

## 6. Jalur service yang tersedia

Perintah `serve` memuat file agregat, daftar model, dan konfigurasi, lalu membangun router:

- `POST /route`: mengembalikan model terpilih, alasan, perkiraan tiap model, dan penanda jika prediksi dekat dengan ambang.
- `POST /v1/chat/completions`: memilih model. Jika service dijalankan dengan `--proxy`, backend memanggil model terpilih dan mengembalikan jawabannya. Tanpa proxy, endpoint mengembalikan stub keputusan tanpa generasi model.

Service ini belum menjalankan cascade. Selain itu, endpoint chat saat ini mengambil isi **pesan terakhir** sebagai prompt; ia tidak meneruskan seluruh riwayat percakapan ke backend. Untuk integrasi chat multi-turn, perilaku ini perlu diperbaiki sebelum dipakai.

## 7. File kode yang membentuk alur ini

- [`pipeline/run.py`](pipeline/run.py): menjalankan matriks task × model × pengulangan dan merekam hasil.
- [`pipeline/evaluate.py`](pipeline/evaluate.py): merata-ratakan run, membagi fold, memilih model untuk task uji, dan menghitung metrik.
- [`pipeline/router.py`](pipeline/router.py): embedding, tetangga, perkiraan kualitas/biaya/latensi, aturan pemilihan, dan verifier.
- [`pipeline/extra_experiments.py`](pipeline/extra_experiments.py): replay cascade dan perbandingan kebijakan model langsung/cascade.
- [`pipeline/service.py`](pipeline/service.py) dan [`pipeline/cli.py`](pipeline/cli.py): endpoint dan perintah untuk menjalankan service.

## Status dan batasan sekarang

- **Sudah ada:** router kNN untuk memilih satu model, estimasi kualitas dan biaya, evaluasi cross-validation, serta simulasi offline cascade.
- **Belum menjadi jalur service:** cascade online yang benar-benar memanggil model kecil, menjalankan sample test, lalu memanggil model besar bila perlu.
- **Belum sama dengan integrasi baseline upstream:** baseline lokal ada di proyek, tetapi integrasi resmi LLMRouterBench masih merupakan pekerjaan terpisah.
- **Perlu diingat:** perkiraan kualitas dan biaya bergantung pada kemiripan prompt serta cakupan data pelatihan. Prompt yang jauh dari contoh atau task tanpa sample test membuat cascade tidak tersedia.
