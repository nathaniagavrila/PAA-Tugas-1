# Roadmap Tugas 1 PAA: Deteksi Anomali AgriFood

| | |
|---|---|
| **Anggota 1** | Rafa Rizki Aira Swala (5054251017), disebut **Rafa** |
| **Anggota 2** | Kadek Nathania Gavrila Astika (5054251050), disebut **Kadek** |
| **Deadline resmi** | Senin, 21 Desember 2026, 21.00 WIB |
| **Target kumpul kelompok** | Senin, 21 Desember 2026, 19.00 WIB |
| **Roadmap dibuat** | Sabtu, 19 Desember 2026 |

Cara pakai: baca bagian 1 dan 2 bersama, cek tugas masing-masing di bagian 4, ikuti jadwal di bagian 5, lalu centang progres di bagian 10. Detail cara mengerjakan tiap tugas ada di bagian 3.

Penanda yang dipakai di dokumen ini:

- **[Dosen]**: ketentuan resmi dari `Tugas 1.md`.
- **[Kelompok]**: rekomendasi teknis kita sendiri, boleh diubah kalau berdua sepakat.
- **TODO**: belum pasti dan harus diverifikasi.

### Empat hal yang harus diketahui sebelum mulai

1. **Baseline dosen kemungkinan punya bug.** `baseline/main.py` baris 38 memakai `axis=0`, sehingga yang dihitung adalah norm per fitur, bukan jarak ke setiap data train. KNN seharusnya memakai `axis=1`. Ini perlu ditanyakan ke dosen (TODO-1).
2. **Baseline tidak realistis dijalankan penuh berulang kali.** Setiap data test memindai seluruh data train (43,2 MB). Untuk 900.000 data test, totalnya sekitar 39 TB pembacaan memori. Rencananya: ukur pada subset, lalu ekstrapolasi.
3. **Label test tidak boleh dipakai untuk memilih algoritma, parameter, atau threshold.** Semua keputusan itu diambil dari data train saja.
4. **Waktu tersisa sekitar dua hari.** Roadmap ini sengaja membatasi eksplorasi hanya pada dua prototipe.

---

## 1. Project Overview

**Nama tugas:** Tugas 1
**Mata kuliah:** Perancangan dan Analisis Algoritma (PAA)

**Tujuan [Dosen]:**

- Mampu menggunakan paradigma divide and conquer dan/atau greedy untuk menyelesaikan problem kompleks di dunia nyata.
- Mampu melakukan analisis algoritma secara empiris.

**Problem:** menentukan apakah setiap data test normal atau anomali, dengan hanya belajar dari data train yang seluruhnya dianggap normal. Ide dasarnya: semakin jauh sebuah data test dari data normal, semakin besar kemungkinan data itu anomali.

Baseline membandingkan setiap data test dengan **semua** data train, sehingga biayanya O(M × N × d). Tantangan kita adalah mengurangi jumlah perbandingan tanpa banyak menurunkan kualitas deteksi.

**Dataset** (shape dan tipe data dibaca dari header file, isinya belum dieksplorasi):

| File di `data/` | Shape | Tipe | Ukuran | Isi | Kapan boleh dipakai |
|---|---|---|---|---|---|
| `our_AgriFood_memory_bank.npy` | (337500, 32) | float32 | 43,2 MB | Fitur train, semuanya dianggap normal | Kapan saja |
| `our_AgriFoodall_features.npy` | (900000, 32) | float32 | 115,2 MB | Fitur test | Testing saja |
| `AgriFood_labels.npy` | (1000, 900) | uint8 | 0,9 MB | Label test, 0 normal dan 1 anomali | Evaluasi akhir saja |

Simbol yang dipakai: N = 337.500 data train, M = 900.000 data test, d = 32 fitur.

**Output yang dikumpulkan [Dosen]:**

1. Kode solusi.
2. Laporan berisi desain dan perbandingan dengan baseline (performa dan waktu).

### Hasil pemeriksaan repository

| File | Fungsi | Catatan |
|---|---|---|
| `Tugas 1.md` | Ketentuan tugas | Satu-satunya dokumen ketentuan di repo |
| `baseline/main.py` | Baseline KNN dari dosen | Hanya path dataset yang sudah disesuaikan |
| `baseline/mask.png` | Gambar hasil deteksi bawaan dosen | Belum jelas dibuat dengan versi kode yang mana |
| `data/README.md` | Petunjuk mengambil dataset | **Link Drive belum diisi** |
| `.gitignore` | Mengabaikan `.npy`, `__pycache__/`, dan `/mask.png` | Dataset tidak ikut saat `git clone` |

File ZIP tidak ditemukan di repo. File dari folder dosen sudah berada langsung di `baseline/` dan `data/`.

**Environment laptop Kadek** (laptop Rafa belum diperiksa, TODO-4):

| Komponen | Kondisi |
|---|---|
| CPU | Intel Core i3-10110U, 2 core, 4 thread |
| RAM | 8 GB, hanya sekitar 0,8 GB yang kosong saat diperiksa |
| GPU | Intel UHD Graphics, tanpa GPU NVIDIA |
| Python | 3.13.0 |
| Sudah ada | numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.0, matplotlib 3.11.2, pandas, psutil, threadpoolctl, pytest |
| Belum ada | **torch** (di-import `main.py`), faiss, numba |

Rencana default kita adalah **CPU untuk solusi dan baseline**.

### Cara kerja baseline dan hal yang perlu diperhatikan

Alurnya: muat data, hitung skor jarak terkecil untuk setiap data test, hitung ROC-AUC dan PR-AUC, hitung F1 dan akurasi pada TNR 95%, lalu simpan `mask.png`.

| Temuan di `main.py` | Dampak | Yang kita lakukan |
|---|---|---|
| `axis=0` pada perhitungan jarak (baris 38) | Skor bukan jarak KNN | Tanya dosen, siapkan dua versi (lihat Phase 5) |
| `import torch`, tetapi tidak dipakai | Program langsung error kalau torch belum terpasang | Pasang torch untuk menjalankan file asli. Salinan benchmark tidak membutuhkannya |
| `print("i", i)` di dalam bagian yang diukur waktunya | Waktu baseline membengkak karena mencetak 900.000 baris | Hilangkan di salinan benchmark dan catat di laporan |
| Waktu dan metrik dihitung, tetapi tidak dicetak | Hasil tidak terlihat | Cetak dan simpan dari kode benchmark kita |
| Tidak ada `if __name__ == "__main__"` | Meng-import file ini langsung menjalankan semuanya | Salin fungsinya, jangan di-import |
| Threshold TNR 95% dicari memakai label test | Boleh sebagai metrik evaluasi, bukan sebagai threshold solusi | Solusi kita memakai threshold dari data train |
| Komentar "Spatial smoothing", tetapi tidak ada prosesnya | Bisa membingungkan | Jangan diklaim ada di laporan |
| Ada opsi `H=100`, `W=90` yang dikomentari | Petunjuk ukuran subset 9.000 data | Bisa dipakai untuk uji cepat |

### Daftar TODO verifikasi

| ID | Yang harus dipastikan | PIC | Batas | Kalau belum ada jawaban |
|---|---|---|---|---|
| TODO-1 | Apakah `axis=0` disengaja atau seharusnya `axis=1`? | Kadek | Sab 16.00 ditanyakan | Laporkan keduanya, `axis=1` sebagai pembanding utama |
| TODO-2 | Apakah baseline boleh diukur pada subset lalu diekstrapolasi? | Kadek | Sab 16.00 ditanyakan | Pakai subset dan tulis metodenya secara terbuka |
| TODO-3 | Tempat pengumpulan, format laporan, format nama file, batas halaman | Rafa | Sab 16.00 ditanyakan | Siapkan PDF dan ZIP kode |
| TODO-4 | Spesifikasi laptop Rafa: CPU, RAM, GPU, versi Python | Rafa | Sab 16.00 | Laptop Kadek menjadi mesin benchmark |
| TODO-5 | Link Drive dataset di `data/README.md` | Kadek | Sab 15.30 | Kirim file langsung ke Rafa |
| TODO-6 | Apakah fungsi siap pakai seperti `sklearn.KMeans` boleh digunakan? | Rafa | Sab 16.00 ditanyakan | Tulis sendiri bagian inti dengan numpy |
| TODO-7 | Jadwal kosong kedua anggota, terutama hari Senin | Berdua | Sab 15.30 | Geser jadwal di bagian 5 |

---

## 2. Requirement Checklist

### 2.1 Functional requirements

- [ ] [Dosen] Menentukan normal atau anomali untuk data di data test.
- [ ] [Dosen] Data train diperlakukan sebagai data normal tanpa label.
- [ ] [Kelompok] Menghasilkan skor anomali dan prediksi 0/1 untuk seluruh 900.000 data.
- [ ] [Kelompok] Program bisa dijalankan dengan satu perintah dari root repo.

### 2.2 Algorithm requirements

- [ ] [Dosen] Menggunakan paradigma divide and conquer dan/atau greedy.
- [ ] [Kelompok] Bagian divide, conquer, combine, atau pilihan greedy bisa ditunjuk jelas di kode.
- [ ] [Kelompok] Ada pseudocode serta analisis kompleksitas waktu dan ruang.
- [ ] [Kelompok] Bagian inti algoritma ditulis sendiri (menunggu TODO-6).

### 2.3 Experimental requirements

- [ ] [Dosen] Dibandingkan dengan baseline KNN di `main.py`.
- [ ] [Dosen] Yang dibandingkan terutama kecepatan algoritma.
- [ ] [Dosen] Kalau solusi memakai GPU, KNN juga harus memakai GPU.
- [ ] [Dosen] Data test dan label test hanya dipakai saat testing.
- [ ] [Kelompok] Mesin, jumlah thread, tipe data, dan data test sama untuk semua metode.
- [ ] [Kelompok] Setiap pengukuran waktu diulang minimal 3 kali dan dilaporkan mediannya.
- [ ] [Kelompok] Random seed ditetapkan dan dicatat.

### 2.4 Evaluation requirements

- [ ] [Dosen] Melaporkan perbandingan performa dan waktu.
- [ ] [Kelompok] Memakai metrik yang sama dengan `main.py`: ROC-AUC, PR-AUC, serta F1 dan akurasi pada TNR 95%.
- [ ] [Kelompok] Melaporkan juga F1, precision, dan recall pada threshold dari data train.
- [ ] [Kelompok] Analisis empiris: waktu terhadap ukuran data, dibandingkan dengan teori.

### 2.5 Submission requirements

- [ ] [Dosen] Kode solusi.
- [ ] [Dosen] Laporan desain dan perbandingan dengan baseline.
- [ ] [Dosen] Maksimal 2 orang per kelompok.
- [ ] [Dosen] Dikumpulkan sebelum 21 Desember 2026, 21.00 WIB.
- [ ] TODO-3: tempat dan format pengumpulan.

---

## 3. Project Workflow

Urutan ketergantungan:

```
Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 -> Phase 6 -> Phase 7 -> Phase 8
    \______________________________-> Phase 5 ---^
```

Phase 5 bisa mulai disiapkan setelah Phase 1, sejajar dengan Phase 4.

### Phase 1: Project Understanding

**Objective:** kedua anggota punya pemahaman, data, dan environment yang sama.

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 1.1 | Upload 3 file `.npy` ke Drive dan isi link di `data/README.md` | Kadek |
| 1.2 | Clone repo, taruh dataset di `data/`, pastikan ukuran file sama dengan tabel di bagian 1 | Rafa |
| 1.3 | Kirim pertanyaan TODO-1 dan TODO-2 ke dosen | Kadek |
| 1.4 | Kirim pertanyaan TODO-3 dan TODO-6 ke dosen. Gabungkan dengan 1.3 menjadi satu pesan | Rafa |
| 1.5 | Baca `Tugas 1.md` dan `main.py`, lalu saling menjelaskan alurnya selama 10 menit | Berdua |
| 1.6 | Catat spesifikasi laptop, pilih **satu mesin benchmark** untuk semua angka waktu di laporan | Berdua |
| 1.7 | Buat `requirements.txt` dan pastikan bisa dipasang di kedua laptop | Rafa |

**PIC:** Kadek (akses data dan baseline), Rafa (environment).
**Deliverables:** `requirements.txt`, link dataset, catatan spesifikasi, pertanyaan terkirim.
**Definition of Done:** kedua laptop bisa membaca ketiga file, dan masing-masing anggota bisa menjelaskan mengapa baseline lambat.
**Dependencies:** tidak ada.

### Phase 2: Dataset Exploration

**Objective:** mengetahui sifat data train yang memengaruhi desain, tanpa membocorkan informasi test.

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 2.1 | Data train: cek NaN/Inf, min, max, rata-rata, dan simpangan baku tiap fitur | Rafa |
| 2.2 | Data train: cek duplikat, norm tiap vektor, dan jumlah komponen PCA yang menjelaskan 95% varians | Rafa |
| 2.3 | Data test: cek **struktur saja**, yaitu shape, tipe data, dan NaN/Inf | Kadek |
| 2.4 | Label: cek **struktur saja**, yaitu shape dan nilai uniknya hanya 0 dan 1. Pastikan `ravel()` menghasilkan 900.000 nilai | Kadek |
| 2.5 | Bagi data train menjadi *build* 80% dan *validasi* 20% | Kadek |
| 2.6 | Putuskan preprocessing. Default: tanpa normalisasi agar jaraknya sama dengan baseline | Berdua |

**Cara mengerjakan 2.5:** gunakan blok berurutan, bukan acak per baris. Data yang berdekatan mungkin berasal dari bagian gambar yang sama, sehingga pembagian acak membuat jarak validasi terlihat terlalu kecil. Dugaan ini perlu dicek.

**Jangan lakukan:** menghitung proporsi anomali, membuat plot berdasarkan label, atau membandingkan distribusi train dan test untuk memilih parameter.

**PIC:** Rafa (data train), Kadek (struktur test dan pembagian validasi).
**Deliverables:** `eksperimen/eda_train.ipynb`, fungsi pemuat dan pembagi data di `solusi/data.py`, ringkasan 5 sampai 10 poin.
**Definition of Done:** tidak ada pertanyaan terbuka soal bentuk data, dan keputusan preprocessing tertulis beserta alasannya.
**Dependencies:** Phase 1.

### Phase 3: Algorithm Research and Design

**Objective:** memilih dua kandidat untuk dibuat prototipenya, lengkap dengan pseudocode dan kompleksitas.

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 3.1 | Pelajari kandidat berbasis partisi (K1, K2, K3 di bagian 6) | Rafa |
| 3.2 | Pelajari kandidat greedy dan ANN (K4, K5 di bagian 6) | Kadek |
| 3.3 | Saling presentasi 10 menit, lalu pilih dua kandidat | Berdua |
| 3.4 | Tulis pseudocode dan kompleksitas kandidat divide and conquer | Rafa |
| 3.5 | Tulis pseudocode dan kompleksitas kandidat greedy | Kadek |
| 3.6 | Tukar hasil 3.4 dan 3.5, lalu turunkan ulang kompleksitas punya teman | Berdua |
| 3.7 | Sepakati interface kode di Phase 4 | Berdua |

**PIC:** Rafa (divide and conquer), Kadek (greedy).
**Deliverables:** `laporan/desain.md` berisi dua pseudocode, tabel kompleksitas, dan alasan pemilihan.
**Definition of Done:** kedua anggota bisa menjelaskan **kedua** kandidat tanpa membaca catatan.
**Dependencies:** Phase 2.

### Phase 4: Implementation

**Objective:** menghasilkan solusi final yang benar, rapi, dan bisa dijalankan pada seluruh data.

**Interface bersama:**

```python
class Detector:
    def fit(self, X_train): ...          # membangun struktur, waktunya diukur terpisah
    def score(self, X_test): ...         # mengembalikan array (M,) float, makin besar makin anomali

def threshold_from_train(scores_val, tnr=0.95): ...   # mengembalikan float
```

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 4.1 | Prototipe kandidat divide and conquer: pembagian data dan pencarian di partisi | Rafa |
| 4.2 | Prototipe kandidat greedy: pemilihan wakil dan pencarian ke wakil | Kadek |
| 4.3 | KNN exact versi batch sebagai acuan kebenaran (`solusi/exact.py`) | Kadek |
| 4.4 | Uji prototipe pada subset kecil **data train** dan bandingkan dengan 4.3 | Berdua |
| 4.5 | **Gate keputusan Minggu 11.00:** pilih algoritma final memakai kriteria di bagian 6 | Berdua |
| 4.6 | Integrasi dan optimasi solusi final, termasuk `run.py` | Rafa |
| 4.7 | Threshold dari skor data validasi dan unit test | Kadek |
| 4.8 | Review silang kode lewat pull request | Berdua |

**Catatan teknis:**

- Batasi ukuran batch pada KNN exact. Batch 200 data × 337.500 float32 membutuhkan sekitar 270 MB, sedangkan batch 1.000 membutuhkan sekitar 1,35 GB.
- Rumus cepat jarak kuadrat `|a|² + |b|² − 2ab` bisa menghasilkan angka negatif kecil. Gunakan `np.maximum(nilai, 0)` sebelum akar.
- Unit test minimal: hasil KNN exact sama dengan loop sederhana, jumlah anggota semua partisi sama dengan N, dan data yang ada di train mendapat skor mendekati 0 pada KNN exact.
- Prototipe yang kalah tidak dibuang. Hasilnya menjadi pembanding di laporan.

**PIC:** Rafa (struktur partisi dan integrasi), Kadek (greedy, acuan exact, threshold, dan test).
**Deliverables:** paket `solusi/`, `run.py`, `tests/`.
**Definition of Done:** semua test lolos, program jalan pada subset dan seluruh data tanpa kehabisan memori, dan kode sudah direview anggota lain.
**Dependencies:** Phase 3.

### Phase 5: Baseline Benchmarking

**Objective:** mendapatkan waktu baseline yang adil dan bisa dipertanggungjawabkan.

**Versi baseline yang diukur:**

| Kode | Isi | Fungsi |
|---|---|---|
| B0 | Loop asli dosen dengan `axis=0` | Catatan kondisi asli |
| B1 | Loop yang sama dengan `axis=1` | **Pembanding utama**, kecuali dosen menjawab lain |
| B2 | KNN exact versi batch (tugas 4.3) | Pembanding yang lebih kuat dan sumber skor exact untuk seluruh data |

B2 penting untuk kejujuran hasil: tanpa B2, percepatan dari operasi matriks bisa keliru dianggap sebagai percepatan dari algoritma kita.

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 5.1 | Salin loop baseline ke `benchmark/baseline_knn.py` tanpa `print` per iterasi. `main.py` tidak diubah | Kadek |
| 5.2 | Buat alat ukur waktu dan memori yang dipakai semua metode (`benchmark/timer.py`) | Rafa |
| 5.3 | Ukur B0 dan B1 pada 100, 500, dan 1.000 data test, masing-masing 3 kali | Kadek |
| 5.4 | Periksa apakah waktunya naik linear, lalu ekstrapolasi ke 900.000 data | Kadek |
| 5.5 | Jalankan B2 pada seluruh data test satu kali, simpan skor dan waktunya | Kadek |
| 5.6 | Ukur solusi final dengan alat yang sama | Rafa |

**Aturan benchmark yang adil:**

- Semua angka diambil dari satu mesin, dengan laptop dicolok ke listrik dan aplikasi lain ditutup.
- Gunakan `time.perf_counter()` dan lakukan satu kali pemanasan sebelum pengukuran.
- Samakan jumlah thread dengan `threadpoolctl`. Laporkan hasil 1 thread sebagai perbandingan algoritma, dan hasil semua thread sebagai tambahan.
- Waktu muat file dan waktu evaluasi tidak dihitung.
- Laporkan **waktu fit**, **waktu score**, dan totalnya secara terpisah.
- Beri label jelas pada angka hasil ekstrapolasi, jangan ditulis seolah hasil pengukuran langsung.

**PIC:** Kadek (baseline), Rafa (alat ukur dan pengukuran solusi).
**Deliverables:** kode `benchmark/` dan `hasil/waktu.csv`.
**Definition of Done:** setiap angka punya catatan mesin, thread, jumlah data, dan jumlah pengulangan.
**Dependencies:** Phase 1 untuk 5.1 sampai 5.4, tugas 4.3 untuk 5.5, tugas 4.6 untuk 5.6.

### Phase 6: Evaluation and Empirical Analysis

**Objective:** mengukur kualitas deteksi dan membuktikan kompleksitas secara empiris.

**Aturan label:** sebelum label dibuka, algoritma, parameter, dan threshold harus sudah di-commit. Sesudahnya, parameter tidak boleh disetel lagi. Kalau ada bug, perbaiki dan catat di laporan.

**Detailed tasks:**

| No | Tugas | PIC |
|---|---|---|
| 6.1 | Buat `evaluasi/metrik.py`, dengan metrik yang sama seperti `main.py` | Kadek |
| 6.2 | Hitung ROC-AUC, PR-AUC, F1, dan akurasi untuk solusi serta B2 pada data yang sama | Kadek |
| 6.3 | Uji skala N: ukur waktu pada N = 10rb, 30rb, 100rb, dan 337.500 | Rafa |
| 6.4 | Uji skala M: ukur waktu pada M = 1rb, 10rb, 100rb, dan 900rb | Rafa |
| 6.5 | Hitung kemiringan garis pada grafik log-log, lalu bandingkan dengan teori | Rafa |
| 6.6 | Uji pengaruh parameter terhadap waktu dan kemiripan skor dengan KNN exact, memakai data validasi | Rafa |
| 6.7 | Buat kurva ROC/PR dan gambar mask 1000 × 900: label, B2, dan solusi | Kadek |
| 6.8 | Diskusikan hasil dan tulis 5 temuan utama | Berdua |

Contoh membaca 6.5: kemiringan sekitar 1 terhadap N berarti waktunya linear. Kemiringan yang lebih kecil dari 1 menunjukkan pencarian tidak memeriksa semua data train.

**PIC:** Rafa (analisis skala dan parameter), Kadek (kualitas deteksi dan visual).
**Deliverables:** `hasil/metrik.csv`, `hasil/skala.csv`, dan semua gambar di `hasil/gambar/`.
**Definition of Done:** semua tabel dan gambar laporan bisa dibuat ulang dari skrip, dan kedua anggota sepakat atas 5 temuan.
**Dependencies:** Phase 4 dan Phase 5.

### Phase 7: Reporting and Documentation

**Objective:** menulis laporan yang menjawab permintaan dosen, yaitu desain dan perbandingan dengan baseline.

| No | Bagian laporan | Penulis | Reviewer |
|---|---|---|---|
| 7.1 | Pendahuluan, problem, dan dataset | Kadek | Rafa |
| 7.2 | Desain algoritma, pseudocode, dan hubungannya dengan paradigma | Rafa | Kadek |
| 7.3 | Kompleksitas kandidat divide and conquer | Rafa | Kadek |
| 7.4 | Kompleksitas kandidat greedy | Kadek | Rafa |
| 7.5 | Metode benchmark dan catatan tentang baseline | Kadek | Rafa |
| 7.6 | Hasil waktu dan analisis skala | Rafa | Kadek |
| 7.7 | Hasil kualitas deteksi | Kadek | Rafa |
| 7.8 | Kelebihan, keterbatasan, dan kesimpulan | Berdua | Berdua |
| 7.9 | `README.md` root: cara memasang dan menjalankan | Rafa | Kadek |

**PIC:** sesuai tabel.
**Deliverables:** laporan PDF (format menunggu TODO-3) dan `README.md`.
**Definition of Done:** setiap angka di laporan cocok dengan file di `hasil/`, setiap gambar dibahas di teks, dan semua bagian sudah direview.
**Dependencies:** bagian 7.1 sampai 7.4 bisa mulai setelah Phase 4. Bagian lain menunggu Phase 6.

### Phase 8: Final Review and Submission

**Objective:** memastikan hasil bisa direproduksi dan terkumpul tepat waktu.

| No | Tugas | PIC |
|---|---|---|
| 8.1 | Clone repo ke folder baru, ikuti README, lalu jalankan solusi | Kadek |
| 8.2 | Cocokkan semua angka laporan dengan `hasil/` | Rafa |
| 8.3 | Hapus kode mati dan file sementara | Rafa |
| 8.4 | Cek nama, NIM, dan format file | Kadek |
| 8.5 | Saling tanya jawab tentang seluruh isi tugas selama 20 menit | Berdua |
| 8.6 | Kumpulkan | Kadek |
| 8.7 | Cek hasil pengumpulan: unduh lagi dan buka filenya | Rafa |

**PIC:** Kadek (reproduksi dan pengumpulan), Rafa (konsistensi dan verifikasi).
**Deliverables:** file final dan bukti pengumpulan.
**Definition of Done:** file yang sudah dikumpulkan bisa dibuka, isinya benar, dan bukti tersimpan oleh kedua anggota.
**Dependencies:** Phase 7.

---

## 4. Individual Workload Distribution

Prinsipnya: setiap anggota memiliki satu kandidat algoritma, satu bagian benchmark, satu bagian analisis, dan setengah laporan. Siapa pun yang kandidatnya terpilih, kontribusi teknis keduanya tetap ada.

### 4.1 Rafa Rizki Aira Swala (5054251017)

**Main responsibilities:** kandidat divide and conquer, integrasi solusi final, alat ukur, dan analisis skala.

**Detailed tasks:** 1.2, 1.4, 1.7, 2.1, 2.2, 3.1, 3.4, 4.1, 4.6, 5.2, 5.6, 6.3 sampai 6.6, 7.2, 7.3, 7.6, 7.9, 8.2, 8.3, 8.7, ditambah semua tugas bertanda "Berdua".

**Expected outputs:** modul partisi, `run.py`, `benchmark/timer.py`, `hasil/skala.csv`, grafik log-log, dan bagian laporannya.

**Estimated workload:** 17,5 jam.

**Dependencies:** butuh dataset (1.1), data validasi (2.5), dan KNN exact (4.3) dari Kadek.

### 4.2 Kadek Nathania Gavrila Astika (5054251050)

**Main responsibilities:** kandidat greedy, KNN exact, benchmark baseline, threshold, dan evaluasi kualitas.

**Detailed tasks:** 1.1, 1.3, 2.3 sampai 2.5, 3.2, 3.5, 4.2, 4.3, 4.7, 5.1, 5.3 sampai 5.5, 6.1, 6.2, 6.7, 7.1, 7.4, 7.5, 7.7, 8.1, 8.4, 8.6, ditambah semua tugas bertanda "Berdua".

**Expected outputs:** modul greedy, `solusi/exact.py`, `benchmark/baseline_knn.py`, `evaluasi/metrik.py`, `hasil/waktu.csv`, `hasil/metrik.csv`, gambar mask, dan bagian laporannya.

**Estimated workload:** 17,5 jam.

**Dependencies:** butuh alat ukur (5.2) dan solusi terintegrasi (4.6) dari Rafa.

### 4.3 Pembagian per phase

Angka jam adalah estimasi kerja aktif, belum termasuk buffer.

| Phase | Rafa | Jam | Kadek | Jam |
|---|---|---:|---|---:|
| 1 | Environment | 1,0 | Akses data dan pertanyaan baseline | 1,0 |
| 2 | Analisis data train | 1,0 | Struktur test dan pembagian validasi | 1,0 |
| 3 | Desain divide and conquer | 2,0 | Desain greedy | 2,0 |
| 4 | Prototipe D&C dan integrasi | 5,0 | Prototipe greedy, exact, threshold, dan test | 4,0 |
| 5 | Alat ukur dan waktu solusi | 1,5 | Benchmark B0, B1, dan B2 | 3,0 |
| 6 | Skala dan parameter | 3,0 | Metrik dan visual | 2,5 |
| 7 | Desain dan hasil waktu | 3,0 | Baseline dan kualitas | 3,0 |
| 8 | Konsistensi dan verifikasi | 1,0 | Reproduksi dan pengumpulan | 1,0 |
| **Total** | | **17,5** | | **17,5** |

### 4.4 Menjaga pembagian tetap 50:50

- Kalau **algoritma greedy** yang terpilih, tugas 4.6 pindah ke Kadek, dan tugas 4.7 serta 5.5 pindah ke Rafa.
- Kalau **gabungan keduanya** yang terpilih, Rafa memegang partisi dan Kadek memegang pemilihan wakil. Tugas 4.6 dikerjakan bersama.
- Kalau estimasi meleset lebih dari 1,5 jam, pindahkan tugas pada check-in berikutnya.
- Setiap anggota melakukan commit dari akun Git masing-masing.

### 4.5 Cara kerja bersama

- Buat branch per tugas, misalnya `rafa/partisi` atau `kadek/exact-knn`, lalu gabungkan ke `main` lewat pull request yang direview anggota lain.
- Jalankan `git pull` sebelum mulai bekerja.
- Check-in 10 menit pada waktu milestone: apa yang selesai, apa yang macet, apa berikutnya.
- Kalau macet lebih dari 45 menit, langsung kabari teman.

---

## 5. Timeline and Milestones

Jadwal ini mengasumsikan kedua anggota tersedia pada jam yang tertulis (TODO-7). Semua jam dalam WIB.

### Sabtu, 19 Desember 2026

| Jam | Rafa | Kadek |
|---|---|---|
| 15.00–16.00 | Phase 1 | Phase 1 |
| 16.00–17.00 | Phase 2: data train | Phase 2: struktur test dan validasi |
| 17.00–18.00 | Phase 3: riset K1 sampai K3 | Phase 3: riset K4 dan K5 |
| 18.00–19.00 | Istirahat | Istirahat |
| 19.00–20.00 | Phase 3: pilih dua kandidat, pseudocode | Phase 3: pilih dua kandidat, pseudocode |
| 20.00–21.30 | Phase 4: prototipe D&C | Phase 4: KNN exact |

**Milestone 1 (20.00):** dua kandidat, pseudocode, dan interface disepakati.
**Milestone 2 (21.30):** KNN exact benar pada subset kecil, prototipe D&C sudah mulai jalan.

### Minggu, 20 Desember 2026

| Jam | Rafa | Kadek |
|---|---|---|
| 09.00–11.00 | Phase 4: selesaikan prototipe D&C | Phase 4: prototipe greedy |
| 11.00 | **Gate: pilih algoritma final** | **Gate: pilih algoritma final** |
| 11.00–12.30 | Phase 4: integrasi | Phase 4: threshold dan test (0,5 jam), Phase 5: salinan baseline (1 jam) |
| 12.30–13.30 | Istirahat | Istirahat |
| 13.30–15.00 | Phase 5: alat ukur dan waktu solusi | Phase 5: ukur B0 dan B1 |
| 15.00–15.30 | Phase 6: siapkan uji skala | Phase 5: siapkan B2 untuk seluruh data |
| 15.30–18.00 | Phase 6: skala dan parameter | Phase 6: metrik dan visual |
| 18.00–19.00 | Istirahat | Istirahat |
| 19.00–20.00 | Phase 7: mulai 7.2 dan 7.3 | Phase 7: mulai 7.1 dan 7.4 |
| 20.00–22.00 | **Buffer debugging dan eksperimen ulang** | **Buffer debugging dan eksperimen ulang** |
| 22.00–pagi | Proses panjang di mesin benchmark kalau masih perlu | Proses panjang di mesin benchmark kalau masih perlu |

Pengukuran waktu tidak boleh berjalan bersamaan di mesin yang sama. Kalau mesin benchmark sedang dipakai mengukur, kerjakan tugas lain di laptop satunya.

**Milestone 3 (12.30):** solusi final jalan dari awal sampai akhir pada subset.
**Milestone 4 (15.30):** konfigurasi dan threshold sudah di-commit, label boleh dibuka.
**Milestone 5 (22.00):** semua angka utama tersedia.

### Senin, 21 Desember 2026

| Jam | Kegiatan | PIC |
|---|---|---|
| 09.00–11.00 | Phase 7: selesaikan laporan | Berdua |
| 11.00–13.00 | **Buffer** laporan dan eksperimen ulang | Berdua |
| 13.00–14.00 | Phase 8: reproduksi dan pengecekan angka | Berdua |
| 14.00–17.00 | **Buffer** perbaikan hasil review | Berdua |
| 17.00 | **Freeze:** tidak ada perubahan kode atau angka | Berdua |
| 17.00–18.30 | Baca ulang laporan dan siapkan file | Berdua |
| **19.00** | **Kumpulkan** | Kadek |
| 19.15 | Verifikasi hasil pengumpulan | Rafa |
| 21.00 | Deadline resmi | |

**Milestone 6 (11.00):** draf laporan lengkap.
**Milestone 7 (17.00):** semua file final.
**Milestone 8 (19.15):** terkumpul dan terverifikasi.

### Kalau terlambat, potong dengan urutan ini

1. Uji parameter (6.6) cukup 3 nilai.
2. Uji skala cukup terhadap N.
3. Prototipe yang kalah cukup dibahas di desain, tanpa hasil lengkap.
4. Hasil semua thread tidak dilaporkan, cukup 1 thread.

Jangan potong: perbandingan waktu dengan baseline, metrik kualitas, pseudocode, dan analisis kompleksitas.

---

## 6. Algorithm Design Plan

Algoritma final **belum ditentukan**. Di bawah ini adalah kandidat yang diteliti pada Phase 3. Simbol tambahan: k = jumlah partisi, p = jumlah partisi yang diperiksa, m = jumlah wakil, T = jumlah iterasi.

### K1. Clustering dengan pencarian di partisi terdekat

- **Ide:** bagi data train menjadi k cluster. Untuk setiap data test, cari p cluster terdekat, lalu hitung jarak ke anggota cluster itu saja.
- **Paradigma:** divide (membuat cluster), conquer (mencari minimum di tiap cluster), combine (mengambil minimum terkecil).
- **Perkiraan biaya:** fit O(T·N·k·d), score sekitar O(k·d + p·(N/k)·d) per data kalau ukuran cluster seimbang.
- **Kelebihan:** sesuai contoh dosen, mudah dijelaskan, dan p mengatur keseimbangan cepat dan akurat.
- **Kekurangan:** hasil bisa meleset kalau tetangga terdekat berada di cluster yang tidak diperiksa. Cluster bisa tidak seimbang.
- **Yang diuji:** nilai k dan p, ukuran cluster, dan kemiripan skor dengan KNN exact.
- **Pengembangan:** dengan pertidaksamaan segitiga, cluster yang pasti lebih jauh bisa dilewati tanpa mengubah hasil, sehingga skornya tetap exact.

### K2. Hierarchical clustering dari atas ke bawah

- **Ide:** bagi data menjadi dua secara berulang sampai kelompoknya kecil, lalu telusuri pohonnya saat mencari.
- **Paradigma:** divide and conquer rekursif, paling mirip bentuk klasiknya.
- **Perkiraan biaya:** fit sekitar O(T·N·d·log k) kalau pembagiannya seimbang. Penelusuran satu jalur O(d·log k), ditambah pemeriksaan daun.
- **Kelebihan:** relasi rekurensinya jelas, misalnya T(N) = 2T(N/2) + O(N·d).
- **Kekurangan:** salah jalur di atas membuat hasil meleset. Penelusuran per data lambat di Python.
- **Yang diuji:** ukuran daun, keseimbangan pohon, dan jumlah jalur yang ditelusuri.
- **Peringatan:** versi dari bawah ke atas (agglomerative) umumnya membutuhkan matriks jarak. Untuk 337.500 data, ukurannya sekitar 228 GB, jadi tidak bisa dipakai langsung.

### K3. Partitioning dengan KD-tree atau ball tree

- **Ide:** bagi ruang berdasarkan nilai fitur atau bola, lalu lewati bagian yang tidak mungkin lebih dekat.
- **Paradigma:** divide and conquer dengan pruning.
- **Perkiraan biaya:** fit sekitar O(N·d·log N). Pencarian bisa mendekati O(d·log N), tetapi terburuknya O(N·d).
- **Kelebihan:** hasilnya exact.
- **Kekurangan:** pada 32 dimensi, pruning sering kurang efektif.
- **Yang diuji:** persentase data yang benar-benar diperiksa per query. Hasil PCA dari 2.2 membantu memperkirakannya.

### K4. Pemilihan wakil secara greedy (k-center)

- **Ide:** pilih wakil satu per satu, setiap kali mengambil data train yang paling jauh dari semua wakil terpilih. Data test hanya dibandingkan dengan m wakil.
- **Paradigma:** greedy. Pilihan lokalnya adalah titik terjauh saat ini. Algoritma ini dikenal memberi hasil maksimal 2 kali radius optimal.
- **Perkiraan biaya:** fit O(N·m·d), score O(m·d) per data.
- **Kelebihan:** sederhana, hemat memori, punya jaminan teori, dan mudah dijalankan dengan operasi matriks.
- **Kekurangan:** sensitif terhadap outlier di data train. Waktu fit besar kalau m besar. Skor tidak sama dengan jarak KNN exact.
- **Yang diuji:** m = 1%, 3%, dan 10% dari N, serta proyeksi ke dimensi lebih kecil untuk mempercepat pemilihan.

### K5. Approximate Nearest Neighbor (LSH atau HNSW)

- **Ide:** LSH mengelompokkan data dengan fungsi hash. HNSW membuat graf tetangga dan bergerak ke tetangga yang lebih dekat.
- **Paradigma:** LSH dekat dengan partitioning, sedangkan pencarian di HNSW bersifat greedy.
- **Kelebihan:** bisa sangat cepat, terutama lewat library.
- **Kekurangan:** sulit ditulis sendiri dalam dua hari. Kalau memakai library, kontribusi algoritma kita kecil dan perbandingan dengan loop Python menjadi kurang adil.
- **Yang diuji:** cukup sebagai bahan bacaan, kecuali K1 sampai K4 gagal.

### Usulan awal untuk didiskusikan

Bandingkan **satu kandidat divide and conquer** (K1 atau K2) dengan **satu kandidat greedy** (K4). Keduanya juga bisa digabung: greedy memilih pusat cluster, lalu divide and conquer mencari di dalamnya. Ini usulan, bukan keputusan. Keputusan dibuat pada gate Minggu 11.00.

### Kriteria pemilihan algoritma final

Semua kriteria dinilai memakai data *build* dan *validasi* dari data train, **tanpa label test**.

| Kriteria | Cara mengukur | Bobot |
|---|---|---:|
| Kecepatan | Waktu fit + score dibanding B1 dan B2 | 35% |
| Kemiripan dengan KNN exact | Korelasi Spearman antara skor kandidat dan B2 | 25% |
| Kejelasan paradigma PAA | Apakah divide/conquer/combine atau greedy-nya jelas | 20% |
| Kemudahan implementasi | Bisa selesai dan benar sebelum Minggu 12.30 | 15% |
| Memori | Puncak RAM, harus muat di laptop 8 GB | 5% |

Syarat minimal: lebih cepat dari B1, korelasi minimal 0,90, dan tidak kehabisan memori. Angka 0,90 adalah target awal kelompok, boleh diubah sebelum melihat hasil. Kalau seri, pilih yang lebih mudah dijelaskan.

---

## 7. Proposed Repository Structure

File bertanda (ada) sudah tersedia dan tidak dipindah. Sisanya dibuat saat dibutuhkan.

```
PAA-Tugas-1/
├── Tugas 1.md               (ada)
├── roadmap.md               (dokumen ini)
├── .gitignore               (ada)
├── README.md                cara memasang dan menjalankan
├── requirements.txt
├── run.py                   menjalankan solusi pada seluruh data
├── baseline/
│   ├── main.py              (ada) kode dosen, jangan diubah
│   └── mask.png             (ada)
├── data/
│   ├── README.md            (ada)
│   └── *.npy                (ada, tidak masuk Git)
├── solusi/
│   ├── data.py              memuat dan membagi data
│   ├── exact.py             KNN exact versi batch
│   ├── partisi.py           kandidat divide and conquer
│   ├── greedy.py            kandidat greedy
│   └── threshold.py
├── benchmark/
│   ├── baseline_knn.py      B0 dan B1
│   ├── timer.py
│   └── uji_skala.py
├── evaluasi/
│   ├── metrik.py
│   └── visual.py
├── eksperimen/
│   └── eda_train.ipynb
├── tests/
├── hasil/
│   ├── waktu.csv
│   ├── metrik.csv
│   ├── skala.csv
│   └── gambar/
└── laporan/
    ├── desain.md
    └── laporan.pdf
```

- Semua program dijalankan dari root repo, karena path dataset relatif terhadap root.
- File skor hasil eksperimen yang besar (`.npy`) tidak perlu masuk Git. Tambahkan `hasil/*.npy` ke `.gitignore` saat folder itu dibuat.

---

## 8. Final Deliverables Checklist

**Source code solusi**

- [ ] Modul algoritma final di `solusi/`
- [ ] `run.py`
- [ ] Kode benchmark dan evaluasi
- [ ] Unit test lolos

**File pendukung**

- [ ] `requirements.txt` dengan versi library
- [ ] `baseline/main.py` dari dosen
- [ ] Link dataset yang bisa dibuka

**Laporan desain algoritma**

- [ ] Nama dan NIM kedua anggota
- [ ] Penjelasan problem dan dataset
- [ ] Pseudocode dan hubungan dengan paradigma
- [ ] Analisis kompleksitas waktu dan ruang
- [ ] Alasan pemilihan algoritma

**Hasil perbandingan baseline**

- [ ] Tabel waktu B0, B1, B2, dan solusi
- [ ] Tabel kualitas B2 dan solusi
- [ ] Spesifikasi mesin dan jumlah thread
- [ ] Penjelasan soal `axis` dan angka ekstrapolasi

**Visualisasi**

- [ ] Grafik batang waktu
- [ ] Grafik log-log waktu terhadap ukuran data
- [ ] Grafik parameter: waktu dan kemiripan skor
- [ ] Kurva ROC dan PR
- [ ] Mask label, baseline, dan solusi

**Dokumentasi reproduksi**

- [ ] Langkah instalasi dan perintah menjalankan di `README.md`
- [ ] Random seed dan parameter final
- [ ] Sudah dicoba dari hasil clone baru

---

## 9. Risks and Mitigation

| Risiko | Peluang | Mitigasi |
|---|---|---|
| RAM tidak cukup | Tinggi | Tutup aplikasi lain, pakai `np.load(..., mmap_mode="r")`, proses per batch, pertahankan float32 |
| Out of memory saat menghitung jarak | Tinggi | Mulai dari batch 200, dan jangan membuat matriks M × N sekaligus |
| GPU tidak tersedia | Sudah pasti di laptop Kadek | Pakai CPU untuk semua metode. Hal ini sesuai ketentuan dosen |
| Baseline terlalu lambat | Hampir pasti | Ukur subset, cek linearitas, ekstrapolasi, dan pakai B2 untuk skor penuh |
| B2 pada seluruh data juga lambat | Sedang | Ukur dulu pada 10.000 data. Kalau perkiraannya terlalu lama, jalankan Minggu malam atau pakai sampel acak 100.000 data test yang sama untuk semua metode |
| Dosen belum menjawab soal `axis` | Tinggi | Laporkan B0 dan B1 secara terpisah |
| `main.py` gagal karena torch | Pasti kalau torch belum dipasang | Pasang torch, atau pakai salinan di `benchmark/` |
| Bentuk label tidak cocok | Rendah | Ratakan dengan `ravel()` seperti `main.py`, lalu pastikan panjangnya sama dengan skor |
| Urutan piksel salah | Rendah | Bandingkan mask solusi dengan gambar label pada Phase 6. Objeknya harus berada di posisi yang sama |
| Subset test hanya berisi satu kelas | Sedang | Subset dipakai untuk waktu saja. ROC-AUC tidak bisa dihitung kalau hanya ada satu kelas |
| Threshold salah atau bocor dari label | Sedang | Pakai persentil 95 skor validasi. F1 pada TNR 95% dari label dilaporkan terpisah sebagai metrik evaluasi |
| Waktu eksperimen tidak konsisten | Sedang | Ulangi minimal 3 kali, pakai median, samakan thread, colok listrik, tetapkan seed |
| Solusi cepat hanya karena operasi matriks | Sedang | Bandingkan juga dengan B2 dan pada 1 thread |
| Kualitas solusi lebih rendah dari KNN | Sedang | Laporkan apa adanya sebagai pertukaran antara kecepatan dan kualitas |
| Integrasi terlambat | Sedang | Interface disepakati Sabtu, integrasi dimulai Minggu 11.00, pull request kecil |
| Salah satu anggota berhalangan | Sedang | Push setiap selesai sesi, kedua anggota memahami semua bagian |
| Gagal upload menjelang deadline | Rendah | Kumpulkan pukul 19.00, sisakan 2 jam cadangan |

---

## 10. Progress Tracking

Format: `- [ ]` belum dikerjakan, `- [x]` sudah selesai. Centang hanya kalau Definition of Done terpenuhi.

**Persiapan**

- [x] Ketentuan tugas masuk ke repo
- [x] Struktur awal repo dan baseline masuk ke repo
- [x] `roadmap.md` dibuat
- [ ] Roadmap dibaca dan disetujui Rafa
- [ ] Roadmap dibaca dan disetujui Kadek

**Phase 1: Project Understanding**

- [ ] 1.1 Link dataset diisi (Kadek)
- [ ] 1.2 Dataset siap di laptop Rafa (Rafa)
- [ ] 1.3 Pertanyaan baseline terkirim ke dosen (Kadek)
- [ ] 1.4 Pertanyaan format dan library terkirim ke dosen (Rafa)
- [ ] 1.5 Keduanya bisa menjelaskan baseline (Berdua)
- [ ] 1.6 Mesin benchmark dipilih (Berdua)
- [ ] 1.7 `requirements.txt` dibuat (Rafa)

**Phase 2: Dataset Exploration**

- [ ] 2.1 Statistik data train (Rafa)
- [ ] 2.2 Duplikat, norm, dan PCA data train (Rafa)
- [ ] 2.3 Struktur data test (Kadek)
- [ ] 2.4 Struktur label (Kadek)
- [ ] 2.5 Data build dan validasi (Kadek)
- [ ] 2.6 Keputusan preprocessing (Berdua)

**Phase 3: Algorithm Research and Design**

- [ ] 3.1 Riset K1 sampai K3 (Rafa)
- [ ] 3.2 Riset K4 dan K5 (Kadek)
- [ ] 3.3 Dua kandidat dipilih (Berdua)
- [ ] 3.4 Pseudocode dan kompleksitas D&C (Rafa)
- [ ] 3.5 Pseudocode dan kompleksitas greedy (Kadek)
- [ ] 3.6 Review silang kompleksitas (Berdua)
- [ ] 3.7 Interface disepakati (Berdua)

**Phase 4: Implementation**

- [ ] 4.1 Prototipe D&C (Rafa)
- [ ] 4.2 Prototipe greedy (Kadek)
- [ ] 4.3 KNN exact versi batch (Kadek)
- [ ] 4.4 Uji pada subset data train (Berdua)
- [ ] 4.5 Algoritma final dipilih (Berdua)
- [ ] 4.6 Integrasi dan `run.py` (Rafa)
- [ ] 4.7 Threshold dan unit test (Kadek)
- [ ] 4.8 Review silang kode (Berdua)

**Phase 5: Baseline Benchmarking**

- [ ] 5.1 Salinan baseline untuk benchmark (Kadek)
- [ ] 5.2 Alat ukur waktu dan memori (Rafa)
- [ ] 5.3 Waktu B0 dan B1 pada subset (Kadek)
- [ ] 5.4 Cek linearitas dan ekstrapolasi (Kadek)
- [ ] 5.5 B2 pada seluruh data (Kadek)
- [ ] 5.6 Waktu solusi final (Rafa)

**Phase 6: Evaluation and Empirical Analysis**

- [ ] Konfigurasi final di-commit sebelum label dibuka (Berdua)
- [ ] 6.1 Kode metrik (Kadek)
- [ ] 6.2 Metrik solusi dan B2 (Kadek)
- [ ] 6.3 Uji skala N (Rafa)
- [ ] 6.4 Uji skala M (Rafa)
- [ ] 6.5 Kompleksitas empiris dibandingkan dengan teori (Rafa)
- [ ] 6.6 Uji parameter (Rafa)
- [ ] 6.7 Kurva dan mask (Kadek)
- [ ] 6.8 Lima temuan utama (Berdua)

**Phase 7: Reporting and Documentation**

- [ ] 7.1 Pendahuluan dan dataset (Kadek)
- [ ] 7.2 Desain algoritma (Rafa)
- [ ] 7.3 Kompleksitas D&C (Rafa)
- [ ] 7.4 Kompleksitas greedy (Kadek)
- [ ] 7.5 Metode benchmark (Kadek)
- [ ] 7.6 Hasil waktu dan skala (Rafa)
- [ ] 7.7 Hasil kualitas (Kadek)
- [ ] 7.8 Kesimpulan (Berdua)
- [ ] 7.9 `README.md` root (Rafa)
- [ ] Semua bagian direview silang (Berdua)

**Phase 8: Final Review and Submission**

- [ ] 8.1 Reproduksi dari clone baru (Kadek)
- [ ] 8.2 Angka laporan cocok dengan `hasil/` (Rafa)
- [ ] 8.3 Repo dirapikan (Rafa)
- [ ] 8.4 Nama, NIM, dan format dicek (Kadek)
- [ ] 8.5 Tanya jawab internal (Berdua)
- [ ] 8.6 Tugas dikumpulkan (Kadek)
- [ ] 8.7 Hasil pengumpulan diverifikasi dan bukti disimpan (Rafa)
