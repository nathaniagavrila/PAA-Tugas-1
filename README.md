# Deteksi Anomali AgriFood dengan Partisi (Divide and Conquer)

Tugas 1 Perancangan dan Analisis Algoritma.

Proyek ini menentukan apakah setiap data test normal atau anomali berdasarkan jaraknya ke data train terdekat. Baseline KNN membandingkan setiap data test dengan seluruh 337.500 data train. Solusi ini membagi data train menjadi 512 cluster dan hanya mencari di 8 cluster terdekat.

**Hasil utama:** 900.000 data test diproses dalam **8,1 detik** dengan CPU 1 thread, dan kualitas deteksinya setara dengan KNN exact.

## 1. Anggota

- Rafa Rizki Aira Swala (5054251017)
- Kadek Nathania Gavrila Astika (5054251050)

## 2. Hasil

| Metode | Total waktu | Partisi final lebih cepat | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| B0: loop dari dosen (`axis=0`) | 28.219 detik* | 3.468 kali | - | - |
| B1: loop per data train (`axis=1`) | 27.972 detik* | 3.438 kali | - | - |
| B2: KNN exact per batch | 2.174 detik* | 267 kali | 0,8411 | 0,5405 |
| Greedy k-center | 38,6 detik | 4,7 kali | 0,8037 | 0,5270 |
| **Partisi final** | **8,1 detik** | - | **0,8410** | **0,5403** |

\* Ekstrapolasi linear dari pengukuran pada 100, 500, dan 1.000 data test. Waktu lainnya diukur langsung.

Semua waktu diukur dengan CPU 1 thread pada Intel Core i5-13450HX dan RAM 16 GB, dengan median 3 ulangan. Waktu memakai seluruh data train, sedangkan kualitas dihitung dengan 270.000 data train karena sisanya dipakai untuk menentukan threshold.

![Perbandingan waktu](hasil/gambar/waktu.png)

![Mask label dan hasil deteksi](hasil/final/gambar/mask.png)

## 3. Cara kerja

1. **Divide:** K-means membagi data train menjadi 512 cluster. Centroid dihitung dari 50.000 sampel, lalu semua data dimasukkan ke cluster terdekat.
2. **Conquer:** untuk setiap data test, cari data train terdekat di 8 cluster yang centroid-nya paling dekat.
3. **Combine:** jarak terkecil dari 8 cluster menjadi skor anomali.
4. **Threshold:** data dianggap anomali jika skornya sama dengan atau di atas persentil 95 skor data validasi. Data validasi diambil dari data train, jadi label test tidak dipakai.

Hasilnya bersifat pendekatan, karena data terdekat bisa berada di cluster yang tidak diperiksa. Pada data test, keputusan normal atau anomali sama dengan KNN exact untuk 99,92% data.

## 4. Instalasi

Membutuhkan Python 3.11 atau lebih baru.

```
git clone https://github.com/nathaniagavrila/PAA-Tugas-1.git
cd PAA-Tugas-1
python -m pip install -r requirements.txt
```

Taruh tiga file dataset di folder `data/`. File ini tidak disertakan di repository karena ukurannya besar.

| File | Ukuran | Isi |
|---|---|---|
| `our_AgriFood_memory_bank.npy` | 337.500 × 32 | Data train, semuanya dianggap normal |
| `our_AgriFoodall_features.npy` | 900.000 × 32 | Data test |
| `AgriFood_labels.npy` | 1000 × 900 | Label test, 0 normal dan 1 anomali |

Pastikan dataset terbaca dengan benar:

```
python -m solusi.data
```

## 5. Menjalankan

Jalankan semua perintah dari folder utama repository.

### 5.1 Hitung skor dan threshold

```
python hitung_skor.py final
```

Skor disimpan di `hasil/skor_final.npy`, sedangkan threshold dan parameter di `hasil/skor_final.json`. Baris terakhir output menampilkan argumen untuk langkah berikutnya.

Ganti `final` dengan `greedy`, `exact`, atau `partisi` (versi awal) untuk metode lain. Metode `exact` bisa memakan waktu sekitar 30 menit atau lebih.

### 5.2 Evaluasi dengan label test

```
python -m evaluasi.jalankan --metode Final hasil/skor_final.npy 0.0010402433555643977 --output-dir hasil/final
```

Perintah ini membuat tabel metrik, kurva ROC dan PR, serta gambar mask, dan **menimpa** isi `hasil/final`. Ulangi `--metode NAMA FILE THRESHOLD` untuk membandingkan sampai tiga metode.

### 5.3 Ukur waktu

```
python -m benchmark.ukur_baseline --mesin NAMA
python -m benchmark.ukur_greedy --mesin NAMA
python -m benchmark.ukur_final --mesin NAMA
python -m evaluasi.grafik_waktu
```

Tiga perintah pertama menimpa file waktu di `hasil/`. Perintah terakhir membuat grafik dari file tersebut.

### 5.4 Tes

```
python -m pytest -q
```

Satu tes dilewati jika PyTorch tidak terpasang. PyTorch tidak diperlukan oleh solusi final.

### 5.5 Program asli dari dosen

`baseline/main.py` memproses seluruh data test dengan loop, sehingga bisa berjalan berjam-jam. Program ini juga membutuhkan PyTorch. Untuk mengukur kecepatannya, gunakan `benchmark.ukur_baseline`.

## 6. Struktur folder

```text
PAA-Tugas-1/
├── baseline/              # Program KNN dari dosen
├── benchmark/             # Pengukuran waktu
├── data/                  # Tempat file dataset (.npy tidak disertakan)
├── eksperimen/            # Eksplorasi data dan uji parameter
├── evaluasi/              # Metrik, kurva, mask, dan grafik waktu
├── hasil/                 # Tabel dan gambar hasil
│   ├── final/             # Evaluasi solusi final
│   └── gambar/            # Grafik waktu, serta kurva dan mask versi awal
├── laporan/               # Catatan desain algoritma
├── solusi/                # Algoritma dan pemuatan data
│   ├── partisi_maks.py    # Solusi final
│   ├── partisi_cepat.py   # Dasar solusi final (K-means dengan sampel)
│   ├── partisi.py         # Partisi versi awal
│   ├── greedy.py          # Greedy k-center
│   ├── exact.py           # KNN exact per batch (B2)
│   ├── threshold.py       # Penentuan threshold
│   └── data.py            # Pemuatan dan pembagian data
├── tests/                 # Tes otomatis
├── hitung_skor.py         # Menghitung skor dan threshold
├── run.py                 # Menjalankan partisi versi awal
└── requirements.txt       # Daftar library Python
```

`hasil/metrik.csv`, `hasil/skala.csv`, serta kurva dan mask di `hasil/gambar/` berasal dari partisi versi awal.
