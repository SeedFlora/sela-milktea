# Sela v2 — Eksperimen 11 Model & Dashboard Web Interaktif (1.131 Ulasan, 4 Aspek)

Folder ini menyimpan kode eksperimen, *dashboard* web **Sela v2**, konfigurasi Docker, dan hasil agregat terbaru:
- **Aturan pelabelan:** *majority vote* sederhana (minimal 2 dari 3 anotator sepakat).
- **Penyaringan:** menghapus ulasan di luar cakupan, sentimen netral/campuran/tanpa mayoritas, duplikat, aspek *akses* & *kemasan*, serta label minoritas `< 20` ulasan (*harga negatif* 8, *tempat negatif* 10, *rasa negatif* 18).
- **Data akhir:** **1.131 ulasan** pada 4 aspek inti (*rasa_produk*, *harga_nilai*, *pelayanan*, *tempat_suasana*) dengan **1.592 label aspek–sentimen** dan **2.932 tidak disebut**.
- **Catatan training:** kelas `TIDAK_DISEBUT` tetap dimasukkan saat *training* agar model belajar membedakan aspek yang dibahas vs. tidak, tetapi tidak dihitung sebagai *TP* pada evaluasi `F1-Score`.

## Ringkasan Hasil Terbaik (5-Fold CV)
| Model | Metode ketimpangan terbaik | F1-Score |
|---|---|---:|
| *IndoBERT P2 + AspectGate* | *Random Oversampling* | **0,9499** |
| *Standard IndoBERT* | Koreksi *logit* | 0,9438 |
| *TF-IDF + Logistic Regression* | *Class Weighting* | 0,9226 |
| *TF-IDF + Linear SVM* | *Class Weighting* | 0,9223 |
| *TF-IDF + Extra Trees* | *SMOTE* | 0,9190 |
| *TF-IDF + Ridge Classifier* | *Class Weighting* | 0,9023 |
| *IndoBERT P2 + Logistic Regression* | Tanpa | 0,8878 |
| *XLM-R + Logistic Regression* | *Random Oversampling* | 0,8849 |
| *IndoBERTweet + Logistic Regression* | *SMOTE* | 0,8767 |
| *mBERT + Logistic Regression* | Tanpa | 0,8354 |
| *TF-IDF + Complement NB* | Tanpa | 0,8093 |

## Analisis Kesalahan (*IndoBERT P2 + AspectGate*)
- 66 label terlewat, 74 salah deteksi, 10 salah polaritas (seluruhnya pada *pelayanan*).
- Ulasan sepakat bulat (3/3 suara sama, `n = 376`): **17 ulasan salah (4,5%)**.
- Ulasan beda pendapat (ada aspek 2/3 suara sama, `n = 755`): **119 ulasan salah (15,8%)**.

## Menjalankan Dashboard Web Sela v2 & Pelatihan dengan Docker
```bash
# Menjalankan Dashboard Web Sela v2 di http://localhost:8897
docker compose -f v2/compose.yaml up --build sela-v2-web

# Pelatihan ulang model klasik & frozen encoder (CPU)
docker compose -f v2/compose.yaml --profile train-cpu up --build sela-v2-cpu

# Fine-tuning Standard IndoBERT & AspectGate (GPU NVIDIA)
docker compose -f v2/compose.yaml --profile gpu up --build sela-v2-gpu
```

Berkas teks ulasan per baris, bobot model besar (`.pt`), dan naskah skripsi (`.tex`, `.pdf`, `.docx`) sengaja tidak dipublikasikan di repositori ini.
