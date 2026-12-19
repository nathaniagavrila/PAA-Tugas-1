# PAA Tugas 1 - Deteksi Anomali AgriFood

Solusi final memakai partisi k-means (divide and conquer): data train dibagi menjadi 512 cluster, lalu setiap data test dicari pada 8 cluster terdekat. Kodenya ada di `solusi/partisi_maks.py`.

## Instalasi

```powershell
python -m pip install -r requirements.txt
```

Dataset harus berada di `data/`:

- `our_AgriFood_memory_bank.npy`
- `our_AgriFoodall_features.npy`
- `AgriFood_labels.npy`

## Eksekusi

```powershell
python hitung_skor.py final
python -m benchmark.ukur_final --mesin NAMA
python -m pytest -q
python eksperimen/eda_train.py
```

`hitung_skor.py` menyimpan skor ke `hasil/skor_final.npy` serta threshold dan parameter ke `hasil/skor_final.json`. Threshold diturunkan dari data validasi train tanpa memakai label test.

`run.py` menjalankan partisi versi awal (128 cluster, 4 diperiksa).
