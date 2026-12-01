# Hasil Tindak Lanjut Feedback Mas Kurnia

Semua angka di bawah berasal dari `runs/full2` (774 task, 5 model, 5 run). Run ini masih memakai setelan lama, jadi bagian truncation menunjukkan masalahnya, belum perbaikannya.

## 1. Thinking dan sampling

Setelan lama: temperature 0.2, top_p 0.95, max_tokens 1024 (3072 untuk soal algoritma).

- Temperature 0.2 memang tidak sesuai saran. Ini yang perlu diganti.
- `enable_thinking` sudah di-set `False` secara eksplisit untuk 1.7B, 8B, dan 27B.
- Qwen3-4B-Instruct tidak punya `enable_thinking` di chat template-nya. Phi-4-mini juga tidak punya mode ini. Jadi hanya 3 model yang bisa punya dua pilihan.
- Saran temperature 0.6 berlaku untuk Qwen3. Qwen3.8-27B punya setelan sendiri di `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20.

Setelan baru di [modal_batch.py](pipeline/modal_batch.py):

| Model | Thinking | Temperature | top_p | top_k | max_tokens |
|---|---|---:|---:|---:|---:|
| 1.7B, 8B | mati | 0.7 | 0.8 | 20 | 3072 |
| 4B-Instruct | tidak ada | 0.7 | 0.8 | 20 | 3072 |
| Phi-4-mini | tidak ada | 0.7 | 0.8 | 20 | 3072 |
| 27B | mati | 1.0 | 0.95 | 20 | 3072 |
| 1.7B, 8B | nyala | 0.6 | 0.95 | 20 | 8192 |
| 27B | nyala | 1.0 | 0.95 | 20 | 8192 |

Phi-4-mini tidak punya setelan bawaan, jadi memakai nilai yang sama dengan model tanpa thinking. Ini pilihan saya, bukan saran dari model card.

Thinking nyala menjadi pilihan terpisah di pool: `qwen3-1.7b-think`, `qwen3-8b-think`, `qwen3.8-27b-think`. Teks di dalam thinking dibuang sebelum kode dites, dan jumlah tokennya dicatat di `reasoning_tokens`. Kode ini sudah lolos unit test, tetapi belum pernah dijalankan dengan model sungguhan.

## 2. Truncation

Persentase jawaban yang terpotong (detail di `runs/full2/truncation.csv`):

| Jenis tugas | Phi | 1.7B | 4B | 8B | 27B | Semua |
|---|---:|---:|---:|---:|---:|---:|
| Soal algoritma | 1,9 | 10,3 | 31,3 | 13,6 | 49,7 | 21,4 |
| Memperbaiki kode | 21,1 | 2,8 | 0,0 | 0,0 | 1,0 | 5,0 |
| Menalar kode | 0,6 | 0,0 | 9,8 | 0,1 | 1,4 | 2,4 |
| Data science | 0,2 | 0,8 | 0,4 | 0,9 | 0,0 | 0,4 |
| Menulis fungsi | 0,4 | 0,1 | 0,2 | 0,1 | 11,2 | 2,4 |
| Semua | 5,0 | 2,5 | 7,6 | 2,6 | 11,4 | 5,8 |

Bias ke bawah pada soal algoritma terkonfirmasi. Jawaban terpotong hampir selalu gagal.

| Model | Terpotong | Pass rate | Pass rate jawaban selesai | Penyebab utama |
|---|---:|---:|---:|---|
| 27B | 49,7% | .475 | .893 | 80% belum sampai menulis kode |
| 4B | 31,3% | .319 | .465 | 94% jawaban panjang |
| 8B | 13,6% | .318 | .368 | 99% mengulang teks |
| 1.7B | 10,3% | .224 | .250 | 100% mengulang teks |
| Phi | 1,9% | .194 | .198 | 85% mengulang teks |

Catatan:

- Penyebabnya berbeda per model. Pengulangan pada 1.7B dan 8B cocok dengan peringatan model card tentang temperature rendah. 27B lain lagi: walau thinking mati, ia menalar panjang sebagai teks biasa dan kehabisan token sebelum menulis kode.
- Pass rate jawaban selesai adalah batas atas, bukan tebakan hasil baru. Soal yang selesai cenderung lebih mudah. Angka sebenarnya baru diketahui setelah rerun.
- Penyebab dihitung dengan aturan sederhana dari teks jawaban, jadi anggap sebagai perkiraan.

## 3. Dua versi biaya

Rumus GPU detik per request:

GPU detik = `generate_seconds` satu batch × token output jawaban ini / total token output batch

Waktu load model tidak dihitung. Biaya versi GPU = GPU detik × harga GPU per detik. Biaya versi API = (token input × harga input + token output × harga output) / 1.000.000.

| Model | GPU detik per request | GPU, $ per 1k request | API, $ per 1k request | Harga API, input/output per 1M token |
|---|---:|---:|---:|---|
| 1.7B | 0,085 | 0,026 | 0,054 | $0,075/$0,20 (proksi) |
| Phi | 0,134 | 0,041 | 0,067 | $0,075/$0,30 Azure |
| 4B | 0,501 | 0,117 | 0,122 | $0,20/$0,20 PricePerToken |
| 8B | 0,496 | 0,152 | 0,087 | $0,20/$0,20 Artificial Analysis |
| 27B | 0,650 | 0,451 | 1,213 | $0,20/$2,50 DeepInfra |

Detail per jenis tugas ada di `runs/full2/gpu_seconds.csv`.

- Mas Kurnia benar soal batching. 8B butuh 1,06 GPU detik per 1.000 token pada batch pertama, tetapi 3,92 pada batch soal algoritma. Model dan GPU-nya sama, yang beda hanya isi batch.
- Urutan harga berubah. 8B lebih mahal dari 4B versi GPU, tetapi lebih murah versi API.
- Rasio biaya 27B dibanding 4B naik dari 3,9× ke 9,9×.
- Biaya GPU di sini hanya waktu GPU. Tagihan Modal juga mencakup CPU dan memori, sekitar ×1,3 sampai ×1,4 kalau tagihan mengikuti sumber daya yang dipesan.
- Harga 1.7B tidak ditemukan. Saya pakai tarif terendah model kecil lain sebagai proksi.
- Harga 8B masih beda antar sumber. Artificial Analysis $0,20/$0,20, eesel $0,18/$0,70. Saya pakai yang pertama.
- 27B memakai harga daftar DeepInfra, sebelum diskon promo 25%. Saya menyimpulkan ini dari angkanya, karena halaman itu tidak menyebut mana harga daftar.

Hasil kebijakan pada dua versi biaya:

| Kebijakan | Pass rate | Biaya versi GPU | Biaya versi API |
|---|---:|---:|---:|
| 27B saja | .681 | 1,00× | 1,00× |
| Router λ (nested) | .675 / .677 | 0,84× | 0,91× |
| Cascade typed (nested) | .689 | 0,91× | 0,75× |

Kesimpulan cascade berubah: hematnya naik dari 9% ke 25% pada versi API. Jadi hasil lama "hemat hanya 9%" sangat bergantung pada cara menghitung biaya.

## 4. Kurva biaya vs kualitas

Gambar: `runs/full2/cost_vs_quality.png`. Data: `lambda_sweep.csv` dan `sweep_summary.csv` di `runs/full2` dan `runs/full2_api`.

| Ringkasan | Versi GPU | Versi API |
|---|---:|---:|
| APGR, sumbu panggilan ke 27B | .762 | .788 |
| APGR, sumbu biaya | .893 | .908 |
| CPT(50%) | 9,4% | 4,8% |
| CPT(80%) | 49,3% | 45,3% |
| CPT(90%) | 74,6% | 71,3% |

Router bisa menjangkau .629 pada 0,26× biaya versi GPU, turun 5 poin dari 27B. Di atas titik itu, kenaikan biaya memberi sedikit kualitas: .644 pada 0,40× dan .666 pada 0,72×.

- Sumbu RouteLLM dipakai untuk dua model. Di sini ada tiga model menengah, sehingga PGR sudah .33 tanpa memanggil 27B. Jadi angka APGR kita tidak bisa dibandingkan langsung dengan angka di paper RouteLLM, dan garis acak .5 tidak berlaku tepat di sini.
- Kurva ini menggambarkan semua nilai λ pada fold uji, bukan cara memilih λ. Pemilihan λ tetap lewat nested validation.

## 5. Sandbox

Eksekusi kode sudah bisa dipindah ke Modal lewat [modal_exec.py](pipeline/modal_exec.py). Setiap container memakai 1 CPU tanpa akses jaringan, dengan pandas 1.5.3 dan numpy 1.26.4. Docker tidak dipilih karena tetap berjalan di laptop, dan time limit tetap bergantung kondisi laptop.

Label di bagian 1 sampai 4 masih berasal dari eksekusi di laptop. Sandbox sudah diuji pada smoke test di bawah: 40 dari 40 jawaban referensi lolos. Biaya eksekusinya kecil, $0,004 untuk 400 jawaban pada percobaan pertama.

## 6. Smoke test

50 task (10 per jenis), 1 run, 8 pilihan, setelan baru, label dari sandbox. Sampel ini kecil, jadi angkanya hanya untuk mengecek alur dan biaya, bukan kesimpulan.

| Model | Pass rate | Terpotong | Token output rata-rata |
|---|---:|---:|---:|
| Phi | .28 | 0% | 135 |
| 1.7B | .28 | 2% | 175 |
| 1.7B thinking | .28 | 28% | 4.283 |
| 4B | .48 | 6% | 416 |
| 8B | .44 | 0% | 111 |
| 8B thinking | .64 | 20% | 4.039 |
| 27B | .52 | 18% | 781 |
| 27B thinking | .68 | 26% | 3.309 |

- Thinking terlihat membantu 8B (McNemar p .006) dan mungkin 27B (p .057), tanpa koreksi uji berganda. 1.7B tidak berubah (p 1,0).
- Batas 8192 token masih kurang. 36 jawaban terpotong saat masih thinking, sehingga tidak ada kode untuk dites.
- 27B dengan temperature 1.0 menulis lebih panjang (781 token) dan terpotong 18%. Pada setelan lama, 50 task ini lolos .62, jadi setelan baru belum tentu lebih baik untuk 27B tanpa thinking. Ini perlu dilihat lagi dengan sampel lebih besar.
- 8B thinking lambat: sekitar 99 token per detik, padahal 1.7B thinking 787 dan 27B thinking 414. Dugaan saya A10G kekurangan memori untuk jawaban panjang, tetapi ini belum diuji.

`runs/smoke_think/runs.jsonl` dan tabel di folder itu tidak valid, karena percobaan pertama gagal menjalankan kode. Label yang benar ada di `runs_sandbox.jsonl`.

## Biaya

Tagihan smoke test $2,93, hampir 3× perkiraan awal di bawah $1. Penyebabnya load model dan 8B thinking. Perkiraan versi hemat $6 juga terlalu rendah. Perkiraan baru dari biaya smoke test:

| Versi | Perkiraan |
|---|---:|
| 200 task, 3 run, 8 pilihan, 8B thinking tetap di A10G | $22 |
| 200 task, 3 run, tanpa 1.7B thinking, 8B thinking pindah ke A100 | $16 |
| 200 task, 3 run, tanpa 1.7B thinking dan 8B thinking | $9 |
| 100 task, 3 run, tanpa 1.7B thinking, 8B thinking pindah ke A100 | $9 |

Baris dengan A100 bergantung pada dugaan bahwa 8B berjalan secepat 27B thinking di sana. Eksekusi ulang 19.350 jawaban lama di sandbox tetap murah, perkiraan di bawah $1.
