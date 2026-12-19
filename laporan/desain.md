# Desain Solusi Divide and Conquer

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

## Parameter

Parameter final awal: `k=128`, `p=4`, lima iterasi Lloyd, batch 5000. Parameter dipilih untuk membatasi memori sekaligus menjaga pencarian hanya pada sekitar 4/128 dari data train. Semua pilihan parameter memakai data train/validasi, bukan label test.
