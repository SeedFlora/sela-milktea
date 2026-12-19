# Sela v2 — Eksperimen Sederhana (1.131 Ulasan, 4 Aspek, 11 Model)

Folder ini menyimpan kode dan tabel hasil agregat versi terbaru:
- **Aturan pelabelan:** *majority vote* sederhana (minimal 2 dari 3 anotator sepakat).
- **Penyaringan:** menghapus ulasan di luar cakupan, sentimen netral/campuran/tanpa mayoritas, duplikat, aspek *akses* & *kemasan*, serta label minoritas `< 20` ulasan (*harga negatif* 8, *tempat negatif* 10, *rasa negatif* 18).
- **Data akhir:** **1.131 ulasan** pada 4 aspek inti (*rasa_produk*, *harga_nilai*, *pelayanan*, *tempat_suasana*) dengan **1.592 label aspek–sentimen**.
- **Catatan training:** kelas `TIDAK_DISEBUT` tetap dimasukkan saat *training* agar model belajar membedakan aspek yang dibahas vs. tidak, tetapi tidak dihitung sebagai *TP* pada evaluasi `F1`.

## Ringkasan Hasil Terbaik (5-Fold CV)
| Model | Metode ketimpangan terbaik | F1 |
|---|---|---:|
| M11 IndoBERT P2 + AspectGate | Random Oversampling | **0,9499** |
| M10 IndoBERT P2 FT | Koreksi Logit | 0,9438 |
| M01 TF-IDF + LR | Class Weighting | 0,9226 |
| M02 TF-IDF + SVM | Class Weighting | 0,9223 |
| M05 TF-IDF + Extra Trees | SMOTE | 0,9190 |
| M03 TF-IDF + Ridge | Class Weighting | 0,9023 |
| M09 IndoBERT P2 + LR | Tanpa | 0,8878 |
| M07 XLM-R + LR | Random Oversampling | 0,8849 |
| M08 IndoBERTweet + LR | SMOTE | 0,8767 |
| M06 mBERT + LR | Tanpa | 0,8354 |
| M04 TF-IDF + CNB | Tanpa | 0,8093 |

## Analisis Kesalahan (M11 AspectGate + Oversampling)
- 66 label terlewat, 74 salah deteksi, 10 salah polaritas (seluruhnya pada *pelayanan*).
- Ulasan sepakat bulat (3/3 suara sama, n=376): **17 ulasan salah (4,5%)**.
- Ulasan beda pendapat (ada aspek 2/3 suara sama, n=755): **119 ulasan salah (15,8%)**.

## Menjalankan dengan Docker
Letakkan CSV anotasi di `./data/data_anotasi_gabungan.csv` (tidak ikut disimpan di Git) dan bobot *encoder* HuggingFace di `./hf_models/`.

```bash
# Model klasik M01-M09 (CPU)
docker compose -f v2/compose.yaml up --build sela-v2-cpu

# Fine-tuning M10-M11 (GPU NVIDIA)
docker compose -f v2/compose.yaml --profile gpu up --build sela-v2-gpu
```

Berkas teks ulasan per baris, naskah skripsi (`.tex`, `.pdf`, `.docx`), dan prediksi privat sengaja tidak dipublikasikan di repositori ini.
