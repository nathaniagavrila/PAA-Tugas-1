# PAA Tugas 1 - Deteksi Anomali AgriFood

Solusi memakai partisi k-means: data train dibagi menjadi 128 cluster, lalu setiap data test dicari pada 4 cluster terdekat.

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
python run.py
python run.py --test-limit 1000
python -m pytest -q
python eksperimen/eda_train.py
```

Output disimpan ke `hasil/scores.npy` dan `hasil/predictions.npy`. Threshold diturunkan dari data validasi train tanpa memakai label test.
