# Desain Solusi Divide and Conquer

> Bagian ini menjelaskan partisi versi awal (`solusi/partisi.py`). Algoritma final memakai ide yang sama dengan 512 cluster, 8 cluster diperiksa, dan implementasi yang dioptimasi di `solusi/partisi_maks.py`. Waktunya ada di `hasil/waktu_final.csv`.

## Problem

Data train berisi 337.500 vektor float32 berdimensi 32 yang dianggap normal. Solusi menghitung jarak Euclidean dari setiap data test ke data train terdekat.

## Pendekatan K1

Solusi membagi data train menjadi `k` partisi memakai K-means. Untuk sebuah data test `x`, algoritma:

1. Hitung jarak `x` ke semua centroid.
2. Pilih `p` centroid terdekat.
3. Hitung jarak `x` ke setiap data dalam `p` partisi tersebut.
4. Ambil jarak minimum sebagai skor anomali.

Skor makin besar berarti makin jauh dari data normal.

## Pseudocode

```text
FIT(X, k, iter):
    pilih k titik acak sebagai centroid awal
    ulang iter kali:
        untuk setiap titik x di X:
            assignment[x] = indeks centroid terdekat
        untuk setiap cluster c:
            centroid[c] = rata-rata titik di cluster c
    simpan anggota cluster

SCORE(x, p):
    jarak_centroid = jarak(x, semua centroid)
    kandidat = p indeks dengan jarak_centroid terkecil
    skor = infinity
    untuk setiap c di kandidat:
        untuk setiap titik z di cluster[c]:
            skor = min(skor, jarak(x, z))
    kembalikan skor
```

## Kompleksitas

Dengan `N` data train, `M` data test, `d=32`, `k` cluster, `p` cluster diperiksa, dan `T` iterasi:

- Fit: `O(T * N * k * d)`.
- Score per batch: `O(M * k * d + M * p * (N/k) * d)` untuk partisi berukuran seimbang.
- Ruang: `O(N*d + k*d)`.

Jika `k` dan `p` tetap, fit mendekati linear terhadap `N`, sedangkan pencarian mendekati `O(M*N*d/k)` dibandingkan KNN exact `O(M*N*d)`. Hasil bersifat approximate karena tetangga exact mungkin berada pada cluster yang tidak diperiksa.

## Verifikasi presisi dan lingkungan

Perhitungan jarak pada data anggota cluster memakai float64. Pada 1.000 sampel validasi dari `split_train` (seed 42), dengan seluruh 270.000 data build:

- Spearman partisi terhadap `ExactKNN`: **0,99967082**.
- Semua 1.000 skor partisi bukan nol.
- Label test tidak dimuat atau digunakan.

Benchmark memakai satu thread. Spesifikasi mesin `rog`:

| Komponen | Spesifikasi |
|---|---|
| CPU | Intel Core i5-13450HX, 10 core / 16 logical processor |
| RAM | 16 GB |
| GPU | Intel UHD Graphics; NVIDIA GeForce RTX 4050 Laptop GPU |
| Python | 3.11.9 |
| NumPy | 2.4.6 |

Waktu baseline ada di `hasil/waktu.csv`; waktu fit dan score partisi pada skala N/M ada di `hasil/skala.csv`.

## Parameter

Parameter final awal: `k=128`, `p=4`, lima iterasi Lloyd, batch 5000. Parameter dipilih untuk membatasi memori sekaligus menjaga pencarian hanya pada sekitar 4/128 dari data train. Semua pilihan parameter memakai data train/validasi, bukan label test.

---

# Desain Kandidat Greedy (k-center)

## Ide

Data test tidak dibandingkan dengan semua data train, tetapi hanya dengan `m` wakil. Wakil dipilih satu per satu dengan metode farthest-first.

- **Pilihan greedy:** ambil data yang paling jauh dari semua wakil yang sudah terpilih. Pilihan ini tidak pernah diubah lagi.
- **Tujuan:** memperkecil radius, yaitu jarak terjauh dari data train mana pun ke wakil terdekatnya.
- **Jaminan:** radius hasil greedy paling besar 2 kali radius optimal.

## Pseudocode

```text
FIT(X, m):
    wakil = [data pertama]
    jarak[x] = jarak(x, wakil pertama) untuk setiap x di X
    ulang sampai ada m wakil:
        w = data dengan jarak[w] terbesar          # pilihan greedy
        tambahkan w ke wakil
        untuk setiap x di X:
            jarak[x] = min(jarak[x], jarak(x, w))
    radius = nilai terbesar di jarak

SCORE(q):
    kembalikan min(jarak(q, w) untuk setiap w di wakil)
```

## Batas skor

`skor exact <= skor greedy <= skor exact + radius`

- Batas bawah: wakil adalah bagian dari data train, sehingga jarak minimumnya tidak mungkin lebih kecil dari KNN exact.
- Batas atas: misalkan `x` tetangga terdekat `q`. Ada wakil `w` yang berjarak paling jauh `radius` dari `x`. Dengan pertidaksamaan segitiga, `jarak(q, w) <= jarak(q, x) + radius`.

## Kompleksitas

| | KNN exact | Greedy |
|---|---|---|
| Fit | `O(N*d)` | `O(N*m*d)` |
| Score `M` data | `O(M*N*d)` | `O(M*m*d)` |
| Ruang | `O(N*d)` | `O(N*d)` saat fit, `O(m*d)` setelahnya |

Fit membutuhkan `m` langkah, dan setiap langkah menghitung jarak `N` data ke satu wakil baru. Dibandingkan KNN exact, jumlah perbandingan saat score berkurang `N/m` kali.

## Hasil uji awal

Memakai 270.000 data build dan 5.000 data validasi dari data train, tanpa data test. Sebagai kontrol, jumlah wakil yang sama juga dipilih secara acak. Waktu diukur di laptop i3-10110U dan belum menjadi angka final. Data lengkap ada di `hasil/greedy_m.csv`.

| `m` | Fit greedy (detik) | Score greedy (detik) | Radius | Spearman greedy | Spearman acak |
|---:|---:|---:|---:|---:|---:|
| 2.700 (1%) | 16,6 | 0,08 | 0,00178 | 0,39 | 0,89 |
| 8.100 (3%) | 51,2 | 0,37 | 0,00144 | 0,44 | 0,90 |
| 27.000 (10%) | 227,4 | 2,57 | 0,00114 | 0,62 | 0,93 |

KNN exact membutuhkan 7,04 detik untuk data yang sama, dengan median skor 0,00064. Spearman mengukur kemiripan urutan skor dengan KNN exact.

Temuan:

1. Score greedy lebih cepat dari KNN exact, tetapi urutan skornya kurang mirip. Semua nilai `m` yang diuji berada di bawah target kelompok, yaitu 0,90.
2. Radius masih lebih besar dari median skor exact, bahkan pada `m` = 10%. Batas atas skor menjadi terlalu longgar untuk membedakan data normal yang berdekatan.
3. Wakil acak lebih mirip KNN exact daripada wakil greedy. Kemungkinan penyebabnya: greedy mengejar data di pinggir sebaran, sehingga daerah padat hanya mendapat sedikit wakil.

Keterbatasan: data validasi hanya berisi data normal, jadi uji ini tidak mengukur langsung kemampuan mendeteksi anomali.
