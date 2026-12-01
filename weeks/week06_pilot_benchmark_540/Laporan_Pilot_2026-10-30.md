# Laporan Pilot Routing LLM untuk Tugas Coding (30 Oktober 2026)

Pilot pertama dengan model sungguhan. Semua angka berasal dari `runs/pilot/` dan bisa dihitung ulang dengan `python -m pipeline.cli evaluate`.

## Setup

- **Task:** 300 soal, 75 per jenis tugas, dipilih acak (seed 42) dari 3.221 task yang sudah diverifikasi.
  - function_writing: HumanEval+ 29, MBPP+ 46
  - code_reasoning: CRUXEval-O 39, CRUXEval-I 36
  - bug_fixing: HumanEvalFix 75
  - data_science: DS-1000 75
- **Model** (self-host di Modal, vLLM 0.21 mode batch, GPU A10G karena L4 penuh):
  - Qwen3-1.7B, Qwen3-4B-Instruct-2507, Qwen3-8B (thinking dimatikan)
  - Phi-4-mini-instruct
- **Generate:** 3 run per pasangan soal–model, temperature 0.2, top_p 0.95, max 1.024 token. Total 3.600 jawaban.
- **Label:** eksekusi test penuh, bukan LLM judge.
- **Biaya:** waktu GPU batch dibagi ke tiap jawaban sesuai jumlah token output, dikali harga A10G $0,000306/detik.
- **Evaluasi:** 5-fold dikelompokkan per soal asal, plus leave-one-dataset-out, cluster bootstrap per task, dan paired test dengan koreksi Holm.
- **Biaya Modal yang dipakai:** $0,87 hari itu. Sekitar $0,31 di antaranya terbuang karena koneksi putus di percobaan pertama, sisanya untuk smoke test dan pilot.

## 1. Kualitas model (pass rate test penuh)

| Model | Bug fixing | Code reasoning | Data science | Function writing | Semua | Biaya / 1.000 request |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0,218 | 0,231 | 0,151 | 0,569 | 0,292 | $0,0126 |
| Phi-4-mini | 0,191 | 0,347 | 0,227 | 0,564 | 0,332 | $0,0349 |
| Qwen3-4B | 0,564 | 0,253 | 0,364 | **0,760** | 0,486 | $0,0266 |
| Qwen3-8B | **0,591** | **0,453** | **0,391** | 0,698 | **0,533** | $0,0270 |

- **Phi-4-mini didominasi:** lebih mahal daripada Qwen3-8B, tapi kualitasnya jauh di bawah.
- **Qwen3-8B hampir sama murahnya dengan 4B**, karena jawabannya lebih pendek (rata-rata 50 token, dibanding 130 token pada 4B).
- **Model kecil tidak selalu kalah:** Qwen3-4B lebih baik daripada 8B di function writing.

## 2. Variasi antar run

Dari semua pasangan soal–model:
- 55,7% gagal di ketiga run;
- 37,8% lolos di ketiga run;
- **6,6% hasilnya campuran** (1 atau 2 dari 3 run lolos).

Artinya, kalau hanya memakai satu run, sekitar 7% label bisa salah karena kebetulan, padahal temperature-nya cuma 0.2. Ini mendukung keputusan memakai 3–5 run.

## 3. Router vs baseline (5-fold CV, τ = 0,75)

| Policy | Kualitas [95% CI] | Biaya / 1.000 request |
|---|---|---|
| Selalu termurah (Qwen3-1.7B) | 0,292 [0,241–0,344] | $0,0126 |
| Acak | 0,414 [0,363–0,467] | $0,0260 |
| Acak dengan biaya disamakan | 0,481 [0,429–0,536] | $0,0291 |
| **Router (kNN + prior + biaya)** | **0,504 [0,450–0,558]** | **$0,0230** |
| Satu model per jenis tugas | 0,517 [0,460–0,569] | $0,0236 |
| Best single / terkuat (Qwen3-8B) | 0,533 [0,481–0,587] | $0,0270 |
| Oracle (batas atas) | 0,647 [0,596–0,696] | $0,0122 |

Uji berpasangan (router dikurangi baseline, p-value terkoreksi Holm):
- **vs terkuat:** kualitas −0,029 [−0,062; 0,000], McNemar p = 0,31 (tidak signifikan), biaya **−15%** (Wilcoxon p < 0,001).
- **vs satu model per jenis tugas:** −0,012, tidak signifikan.
- **vs acak dan termurah:** router lebih baik dengan signifikan (+0,09 dan +0,21).

APGR (CV) = 0,688. CPT@PGR 90% = 0,444.

**Cara membaca:**
- Dengan model pool ini, router menghemat sekitar 15% biaya dengan penurunan kualitas yang tidak signifikan.
- Router belum mengalahkan baseline "satu model per jenis tugas". Ini sejalan dengan hipotesis Lee (2026), yaitu RQ3.
- Jarak ke oracle sekitar 14 poin. Artinya ada potensi dari sifat model yang saling melengkapi, tapi router sederhana belum menangkapnya.

## 3b. τ dipilih lewat validasi bersarang dan verifier

Di dalam setiap fold latih ada 3 sub-fold untuk menilai τ dari 0,2 sampai 0,8, tanpa melihat data uji. Dari τ yang kualitas validasinya berjarak maksimal 1 poin dari yang terbaik, dipilih yang paling murah. τ terpilih di 5 fold: 0,5; 0,6; 0,7; 0,5; 0,6.

| Policy | Kualitas [95% CI] | Biaya / 1.000 request |
|---|---|---|
| Router τ = 0,75 (tetap) | 0,504 [0,450–0,558] | $0,0230 |
| Router τ terpilih | 0,491 [0,433–0,542] | $0,0213 |
| Terkuat (Qwen3-8B) | 0,533 [0,481–0,587] | $0,0270 |

Router τ terpilih dibanding model terkuat: biaya **−21%**, kualitas **−4,2 poin** [−7,8; −1,3]. Selisih kualitas ini signifikan menurut Wilcoxon (p = 0,034), tapi tidak menurut McNemar (p = 0,085). Dibanding τ = 0,75, kualitasnya −1,3 poin (tidak signifikan) dan biayanya sekitar 7% lebih murah. Jadi menyetel τ hanya menggeser titik di kurva biaya–kualitas, bukan memperbaiki router.

Verifier sekarang aktif (τ terpilih):

| Mode | Kualitas | Biaya / 1.000 request | Dicek | Eskalasi | False accept | False reject |
|---|---|---|---|---|---|---|
| Tanpa verifier | 0,492 | $0,0213 | 0% | 0% | – | – |
| Hanya saat ragu | 0,496 | $0,0219 | 8% | 2% | 22% | 33% |
| Selalu | 0,507 | $0,0230 | 15% | 5% | 20% | 33% |

- **Efeknya kecil:** mode "selalu" menambah 1,5 poin kualitas dengan biaya 8% lebih mahal. Hasilnya hampir sama dengan router τ = 0,75 tanpa verifier (0,504 pada biaya yang sama), jadi verifier belum memberi nilai tambah yang jelas.
- **Sample test kurang tajam:** sekitar 1 dari 5 jawaban yang diterima ternyata gagal test penuh. Di CRUXEval dan DS-1000 sample test-nya memang hanya cek format. Dugaan saya ini penyebab utamanya, tapi belum dihitung per jenis tugas.
- **Cek jarang terjadi:** model yang sudah punya p̂ tertinggi tidak punya tempat eskalasi, jadi tidak dicek.

## 4. Aturan keputusan dan biaya (RQ2)

| Varian | Kualitas | Biaya vs terkuat | Keputusan berubah |
|---|---|---|---|
| Aturan τ (base) | 0,505 | 0,85× | – |
| Aturan λ, g = 0,2 | 0,513 | **0,62×** | – |
| Aturan λ, g = 0,5 | 0,482 | 0,54× | – |
| λ g=0,2, rasio harga 5× | 0,491 | 0,53× | 13% |
| λ g=0,2, rasio harga 100× | 0,293 | 0,08× | 95% |

- **Tabel di atas memakai g tetap yang dibandingkan langsung pada data uji, jadi terlalu optimistis.** Angka yang adil ada di bagian 4b. Keuntungan besar g = 0,2 (biaya 0,62×) tidak bertahan setelah g dipilih lewat validasi.
- **Rasio harga mengubah keputusan, tapi hanya dengan aturan λ.** Dengan aturan τ, keputusan tidak berubah. Ini pertanyaan inti RQ2.

## 4b. Perbandingan adil: τ dan g sama-sama dipilih lewat validasi bersarang

g dipilih dengan aturan yang sama seperti τ, dari grid 0,02–0,5. g terpilih di 5 fold: 0,05; 0,02; 0,1; 0,2; 0,05.

| Policy | Kualitas [95% CI] | Biaya / 1.000 request | Biaya vs terkuat |
|---|---|---|---|
| Satu model per jenis tugas | 0,517 [0,460–0,569] | $0,0236 | 0,87× |
| Router aturan λ (g terpilih) | 0,497 [0,441–0,549] | $0,0205 | 0,76× |
| Router aturan τ (τ terpilih) | 0,491 [0,433–0,542] | $0,0213 | 0,79× |
| Terkuat (Qwen3-8B) | 0,533 [0,481–0,587] | $0,0270 | 1,00× |

Router λ dikurangi pembanding:
- **vs terkuat:** biaya **−24%** (p < 0,001), kualitas −3,7 poin [−7,3; −0,3]. Setelah koreksi Holm, uji Wilcoxon (p = 0,32) dan McNemar (p = 0,52) tidak signifikan, walaupun CI bootstrap sedikit di bawah nol.
- **vs satu model per jenis tugas:** biaya −13% (p < 0,001), kualitas −2,0 poin [−4,3; +0,4], tidak signifikan.
- **vs aturan τ:** kualitas +0,6 poin dan biaya lebih murah sedikit, keduanya tidak signifikan.

**Cara membaca:**
- Setelah perbandingannya adil, **aturan λ dan aturan τ setara**. Keunggulan λ di bagian 4 sebagian besar berasal dari memilih g di data uji.
- Router tetap menghemat biaya, tapi menukarnya dengan sedikit kualitas. Router tidak mendominasi baseline satu model per jenis tugas: baseline itu kualitasnya sedikit lebih tinggi, router biayanya lebih rendah.
- Satu model per jenis tugas adalah baseline yang sangat kuat untuk model pool ini, sejalan dengan hipotesis Lee (2026).

## 4c. Pengaruh embedding

Data run sama, tanpa generate ulang. Hasil ada di `runs/pilot/` (TF-IDF), `runs/pilot_minilm/` dan `runs/pilot_e5/`. Router memakai aturan λ dengan g terpilih.

| Embedding | Kualitas [95% CI] | Biaya / 1.000 request | Biaya vs terkuat | APGR CV | MAPE biaya |
|---|---|---|---|---|---|
| TF-IDF | 0,497 [0,441–0,549] | $0,0205 | 0,76× | 0,688 | 84% |
| all-MiniLM-L6-v2 | 0,512 [0,454–0,567] | $0,0184 | 0,68× | 0,745 | 125% |
| multilingual-e5-small | 0,499 [0,446–0,550] | $0,0197 | 0,73× | 0,732 | 127% |

- **MiniLM terlihat paling baik:** dibanding satu model per jenis tugas ($0,0236), kualitasnya hanya −0,4 poin [−3,7; +3,0] dengan biaya 22% lebih murah (Wilcoxon biaya p < 0,001).
- **Tapi selisih antar embedding belum signifikan:** MiniLM dibanding TF-IDF +1,6 poin (p = 0,52), E5 dibanding TF-IDF +0,2 poin (p = 0,94). Memilih pemenang dari tiga kandidat di data uji juga optimistis, sama seperti kasus g pada bagian 4. Jadi ini petunjuk, belum kesimpulan.
- **Generalisasi tidak membaik:** APGR LODO tetap rendah di CRUXEval-O (0,09–0,14) dan DS-1000 (sekitar 0,21). Di HumanEval+, HumanEvalFix dan MBPP+, TF-IDF malah lebih tinggi.
- **Prediksi biaya memburuk** pada embedding semantik (MAPE naik dari 84% ke sekitar 125%), karena tetangga yang mirip maknanya belum tentu mirip panjang jawabannya.
- **Verifier mode "selalu" dengan MiniLM:** kualitas 0,525, false accept 6%. Ini lebih baik daripada TF-IDF (0,507; 20%), tapi jumlah cek kecil, jadi perlu dikonfirmasi.

## 5. Ablasi

| Varian | Kualitas | Catatan |
|---|---|---|
| base (soft prior + shrinkage) | 0,505 | |
| tanpa shrinkage (kNN saja) | 0,489 | shrinkage membantu sekitar 1,6 poin |
| filter keras jenis tugas | 0,517 | sedikit lebih baik di pilot ini; perlu dicek dengan data lebih besar |
| jenis tugas diberi label asli | 0,504 | classifier jenis tugas sudah cukup akurat |

- **Prediksi biaya per request masih buruk:** MAPE 84%, galat panjang output rata-rata 66 token. Prediktor panjang ala FLARE layak diuji.

## 6. Generalisasi ke dataset baru (LODO, APGR)

| Dataset yang tidak dilihat saat training | APGR |
|---|---|
| MBPP+ | 0,96 |
| HumanEval+ | 0,93 |
| HumanEvalFix | 0,69 |
| CRUXEval-I | 0,50 |
| DS-1000 | 0,21 |
| CRUXEval-O | 0,14 |

Router hanya bertahan pada dataset yang mirip dengan data latihnya (HumanEval+ dan MBPP+, keduanya function writing). Pada format soal yang benar-benar baru (DS-1000, CRUXEval-O), kualitasnya jatuh. Ini jawaban awal untuk RQ4.

## 7. Run besar: 5 model × 640 task × 5 run

Data di `runs/full1/`, 16.000 jawaban, TF-IDF. Ditambah Qwen3.8-27B di A100-80GB, jauh lebih kuat dan lebih mahal. Harga A100 $0,000694/detik berasal dari ingatan daftar harga dan belum diverifikasi ulang.

| Model | Bug fixing | Code reasoning | Data science | Function writing | Semua | Biaya / 1.000 request |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0,301 | 0,225 | 0,184 | 0,548 | 0,314 | $0,0088 |
| Phi-4-mini | 0,200 | 0,282 | 0,279 | 0,572 | 0,333 | $0,0296 |
| Qwen3-4B | 0,615 | 0,212 | 0,368 | 0,774 | 0,492 | $0,0238 |
| Qwen3-8B | 0,620 | 0,444 | 0,410 | 0,710 | 0,546 | $0,0170 |
| Qwen3.8-27B | **0,761** | **0,686** | **0,632** | **0,819** | **0,725** | $0,1728 |

Rentang harga sekarang sekitar 20×. Sebanyak 9,7% pasangan soal–model hasilnya campuran di 5 run.

| Policy (5-fold) | Kualitas [95% CI] | Biaya / 1.000 request | Biaya vs terkuat |
|---|---|---|---|
| Termurah | 0,314 [0,283–0,349] | $0,0088 | 0,05× |
| Acak dengan biaya disamakan | 0,707 [0,673–0,739] | $0,1592 | 0,92× |
| **Router λ (k, κ, g terpilih)** | **0,723 [0,691–0,756]** | **$0,1303** | **0,75×** |
| Router τ (k, κ, τ terpilih) | 0,720 [0,688–0,752] | $0,1458 | 0,84× |
| Terkuat = satu model per jenis tugas | 0,725 [0,692–0,757] | $0,1728 | 1,00× |
| Oracle | 0,798 [0,768–0,826] | $0,0479 | 0,28× |

- **Router menghemat 25% biaya dengan kualitas sama:** selisih −0,1 poin [−1,1; +0,8], tidak signifikan, biaya signifikan (Wilcoxon p < 0,001). Semua parameter dipilih lewat validasi bersarang, dan embedding-nya TF-IDF, jadi hasil ini tidak terkena masalah memilih embedding di data uji.
- **Baseline satu model per jenis tugas kehilangan nilainya di pool ini:** 27B terbaik di semua jenis tugas, sehingga baseline itu sama dengan selalu memakai 27B. Temuan Lee (2026) bergantung pada susunan model pool.
- **Shrinkage ternyata sangat penting:** tanpa shrinkage, kualitas turun ke 0,609, dibanding 0,726 dengan shrinkage.
- **Potensi masih besar:** oracle 7,4 poin lebih tinggi dengan biaya 0,28×.
- **Router masih sangat hati-hati:** 88% soal tetap dikirim ke 27B.
- **g tetap 0,2 (dipilih di data uji, jadi optimistis):** kualitas 0,699 dengan biaya 0,43×. Ini menunjukkan ada titik yang jauh lebih hemat kalau mau menukar sedikit kualitas.
- **Generalisasi (LODO):** router tidak pernah lebih baik daripada 27B dari sisi kualitas, tapi biayanya turun di beberapa dataset, misalnya MBPP+ (0,736 vs 0,780, biaya 0,42×).
- **Verifier:** efeknya kecil (0,720 ke 0,724), karena router sudah memilih 27B di sebagian besar soal, sehingga jarang ada tempat eskalasi.
- **Prediksi biaya masih buruk:** MAPE sekitar 111%.

Biaya Modal seluruh Oktober di `riset-kp`: $26,76.

## Batasan pilot

- **Ukuran kecil:** 300 soal dan 4 model open-weight kecil di GPU yang sama. Selisih biaya antar model hanya sekitar 2,8×, padahal model API frontier bisa puluhan kali lebih mahal. Belum ada model API di pool.
- **Ablasi harga dan grid g memakai model pool kecil**, jadi kesimpulan aturan λ vs τ perlu diuji ulang dengan rentang harga yang lebih lebar.
- **TTFT tidak terukur**, karena generate memakai mode batch offline.
- **Risiko kontaminasi** tinggi untuk HumanEval+, MBPP+ dan CRUXEval.
- **Versi library:** DS-1000 dijalankan dengan pandas 3.0. Soal yang solusi resminya gagal di versi ini sudah dikeluarkan sebelumnya.

## Langkah berikutnya

1. Pilih embedding lewat validasi bersarang pada data yang lebih besar, bukan dari hasil data uji di bagian 4c.
2. Tambah satu model API yang jauh lebih mahal, supaya rentang harga realistis dan RQ2 teruji.
3. Tambah LiveCodeBench pasca-cutoff, untuk jenis tugas algoritma dan bukti yang tahan kontaminasi.
4. Uji prediktor panjang output.
5. Perbesar ukuran: 4–6 model × sekitar 1.000 soal × 5 run.
