# Week 13 · Pemulihan jawaban yang gagal

**Dengan bantuan alat lokal, 494 dari 600 jawaban (82,33%) lulus tes akhir.** Tiga kelulusan tambahan berasal dari ulangan satu soal yang kunci jawabannya perlu diperiksa. Jika jawaban juga harus lulus tes publik yang tersedia, jumlahnya menjadi 491 (81,83%).

## Kapan draf perlu diperbaiki?

Evaluasi luring memakai kembali jawaban tujuh konfigurasi Qwen untuk 200 soal, masing-masing dengan tiga ulangan. Router menggunakan permintaan dan hasil pemeriksaan publik untuk memilih tindakan. Tes akhir hanya digunakan untuk menilai jawaban terpilih. Satu keputusan dapat melibatkan paling banyak dua panggilan model.

Sistem mula-mula mencoba menyelesaikan soal dengan aturan lokal setelah draf gagal. Varian berikutnya juga menguji perubahan satu operator pada kode. Perubahan diterima jika hanya satu usulan yang memenuhi sedikitnya tiga contoh publik. Tabel 1 membedakan hasil pemulihan lokal dari hasil yang memakai jawaban spesialis eksternal dalam arsip.

**Tabel 1.** Kelulusan pada tes akhir dan jumlah panggilan spesialis dalam simulasi untuk 600 keputusan.

| Kebijakan | Lulus | Persentase | Panggilan spesialis |
|:--|--:|--:|--:|
| Hibrida dengan pengaman | 482 | 80,33% | 0 |
| Pemulihan lokal | 491 | 81,83% | 0 |
| Perbaikan operator | 494 | 82,33% | 0 |
| Spesialis selektif | 500 | 83,33% | 31 |
| Semua kasus yang layak | 503 | 83,83% | 52 |

## Pengaruh satu soal terhadap hasil

Ketiga perbaikan operator yang mengubah hasil tes akhir terjadi pada `mbpp_plus/430`. Untuk masukan (5, 3, 2), penilai mengharapkan −198, sedangkan rumus garis arah parabola menghasilkan 1,5. Skor utama tetap mengikuti penilai arsip. Jika soal itu dikeluarkan beserta ketiga ulangannya, hasilnya 491/597 (82,24%). Keunggulan perbaikan operator atas pemulihan lokal pun hilang.

# Biaya dan manfaat pemanggilan spesialis

Kebijakan selektif mengurangi panggilan spesialis dari 52 menjadi 31 (40,38%) dengan konsekuensi tiga jawaban lebih sedikit yang lulus. Gambar 1 membandingkan kebijakan selektif dengan tiga alternatif pada keputusan yang sama. Nilai positif menunjukkan lebih banyak jawaban yang lulus melalui kebijakan selektif.

![Selisih kelulusan spesialis selektif: +3,00 poin terhadap hibrida, +1,00 terhadap kesepakatan lokal dan −0,50 terhadap semua kasus yang layak.](../weeks/week13_adaptive_routing/figures/routing.png)

**Gambar 1.** Titik menunjukkan selisih tingkat kelulusan dan garis mendatar menunjukkan interval kepercayaan (IK) 95%. Garis putus-putus menandai nol. Interval persentil dihitung dari 5.000 sampel ulang berpasangan atas 199 kelompok sumber dengan nilai awal acak 42. Ulangan dari sumber yang sama selalu disertakan bersama.

## Alternatif tanpa spesialis

Sistem dapat berhenti jika dua usulan lokal lulus tes publik. Varian ini tetap lulus 494 kali dan menurunkan estimasi biaya Qwen per 1.000 permintaan dari 4,821 menjadi 4,456 dolar AS. Kedua usulan bisa identik sehingga hasil pemeriksaannya tidak independen. Simulasi tidak mencakup waktu pemrosesan lokal. Tarif spesialis tidak diketahui sehingga penghematan biaya total antarsistem belum dapat dihitung.

## Uji transfer dan batas kesimpulan

Pada 2.095 soal di luar pilot dengan lima ulangan dan tiga konfigurasi tanpa penalaran panjang, perbaikan operator menghasilkan 5.895 kelulusan dari 10.475 keputusan. Spesialis selektif menghasilkan 5.974 kelulusan, sedangkan penggunaan spesialis untuk semua kasus yang layak menghasilkan 5.982. Kedua arsip telah ditinjau saat pengembangan. Interval tidak memperhitungkan proses pemilihan aturan.

**Sumber data:** [Metode dan arsip Week 13](https://github.com/elzaff/llm-routing-veridart-code/tree/main/weeks/week13_adaptive_routing) · [Perbandingan berpasangan](https://github.com/elzaff/llm-routing-veridart-code/blob/main/weeks/week13_adaptive_routing/results_selective/pilot_contrasts.csv).

Penyusunan laporan dan grafik merujuk pada Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). arXiv:2609.00065.
