# Sela v2 — Eksperimen 11 Model & Dashboard Web Interaktif (1.131 Ulasan, 4 Aspek)

Folder `v2/` memuat kode eksperimen terbaru, **Dashboard Web Sela v2**, konfigurasi Docker multi-target (`web`, `cpu`, `gpu`), serta hasil evaluasi agregat lima *fold*:

- **Aturan pelabelan:** *majority vote* sederhana (minimal 2 dari 3 anotator sepakat).
- **Penyaringan data:** mengeluarkan ulasan di luar cakupan, sentimen netral, sentimen campuran, aspek tanpa suara mayoritas, duplikat, aspek dengan contoh sangat sedikit (*akses* dan *kemasan*), serta pasangan aspek–sentimen minoritas `< 20` ulasan (*harga negatif* = 8, *tempat negatif* = 10, *rasa negatif* = 18).
- **Data akhir:** **1.131 ulasan bersih** pada 4 aspek inti (`rasa_produk`, `harga_nilai`, `pelayanan`, `tempat_suasana`) dengan **1.592 label aspek–sentimen aktif** (`1.497` positif dan `95` negatif) serta **2.932 tidak disebut**.
- **Perlakuan `TIDAK_DISEBUT`:** tetap disertakan saat *training* agar model belajar mengenali kapan suatu aspek tidak dibahas pelanggan, tetapi tidak dihitung sebagai *true positive* pada evaluasi `F1-Score`.

---

## Fitur Dashboard Web Sela v2 (`v2/dashboard/`)

Dashboard Web **Sela v2** berjalan secara lokal di `http://127.0.0.1:8897/` tanpa menyimpan teks masukan pengguna ke basis data maupun mengirimnya ke luar perangkat:

| Bagian / Tab | Fungsi Utama |
|---|---|
| **Uji ulasan (`/predict`)** | Menganalisis satu teks ulasan baru (1–3.000 karakter) secara lokal menggunakan model pemenang ***IndoBERT P2 + AspectGate* (*Random Oversampling*)** hasil pelatihan ulang pada 1.131 ulasan untuk keempat aspek utama (*Positif*, *Negatif*, atau *Tidak disebut*). |
| **Kinerja** | Peringkat *F1-Score* kesebelas model pada strategi ketimpangan terbaik masing-masing beserta grafik kestabilan skor pada 5 *fold* uji. |
| **Ketimpangan data** | Perbandingan langsung lima strategi penanganan ketimpangan data (*Tanpa*, *Class Weighting*, *Random Oversampling*, *SMOTE*, dan Koreksi *logit*). |
| **Peta sentimen** | Matriks interaktif 4 aspek utama beserta perbandingan jumlah acuan, jumlah prediksi, dan prediksi benar. |
| **Analisis kesalahan** | Rincian label terlewat (`66`), salah deteksi (`74`), dan salah polaritas (`10`), dilengkapi grafik perbandingan tingkat kesalahan menurut kesepakatan anotator (`3/3` bulat vs. `2/3` beda pendapat). |
| **Biaya komputasi** | Diagram pencar logaritmik dan tabel perbandingan waktu pelatihan (detik/*fold*) serta waktu prediksi (milidetik/ulasan) terhadap *F1-Score*. |
| **Unduh CSV** | Mengekspor tabel analitik yang sedang ditampilkan ke berkas CSV UTF-8. |

---

## Cara Menjalankan Dashboard Web Sela v2

### 1. Melalui Docker Compose (Direkomendasikan)
Dari akar repositori, jalankan layanan `sela-v2-web` (otomatis membangun bundel grafik ECharts/Three.js, memverifikasi SHA-256 aset visual, dan membuka peladen di `http://127.0.0.1:8897/`):

```bash
docker compose -f v2/compose.yaml up --build sela-v2-web
```

Buka **http://127.0.0.1:8897/** di peramban. Seluruh lima tab perbandingan 11 model langsung dapat dijelajahi tanpa berkas CSV mentah maupun bobot model. Agar fitur **Analisis ulasan** (`/predict`) aktif secara lokal, pastikan bobot hasil pelatihan ulang tersedia di `v2/results/checkpoint_v2/aspectgate_v2.pt` dan model dasar `indobert-base-p2` dipasang ke `./v2/hf_models/indobert-base-p2`.

### 2. Melalui Python Lokal
Pastikan Python 3.12+ dan Node.js 22+ tersedia untuk membangun bundel grafik pertama kali:

```powershell
# 1. Siapkan aset visual & bundel grafik ECharts
python v2/dashboard/prepare_assets.py

# 2. (Opsional, bila memiliki CSV anotasi & cache IndoBERT P2) latih ulang bobot lokal AspectGate
$env:SELA_CSV = "D:\lokasi\data_anotasi_gabungan.csv"
$env:SELA_MODELS_CACHE = "D:\ml-cache\models"
python v2/code/refit_and_export_dashboard.py

# 3. Jalankan peladen lokal Dashboard Sela v2
python v2/dashboard/server_v2.py --host 127.0.0.1 --port 8897
```

### 3. Memanggil Endpoint API Lokal
- `GET http://127.0.0.1:8897/health` — memeriksa status layanan.
- `GET http://127.0.0.1:8897/api/results` — mengambil ringkasan JSON agregat 11 model (`aggregate_v2.json`).
- `POST http://127.0.0.1:8897/predict` — memprediksi sentimen empat aspek dari satu teks ulasan:

```powershell
$body = @{ text = "Teh susu enak, harganya murah tapi kasirnya kurang ramah dan antreannya lama." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8897/predict -ContentType "application/json" -Body $body
```

---

## Ringkasan Hasil Terbaik 11 Model (5-Fold CV)

| Model | Metode ketimpangan terbaik | F1-Score | Simp. baku | Latih (s) | Prediksi (ms) |
|---|---|---:|---:|---:|---:|
| *IndoBERT P2 + AspectGate* | *Random Oversampling* | **0,9499** | 0,0039 | 31,26 | 2,823 |
| *Standard IndoBERT* | Koreksi *logit* | 0,9438 | 0,0085 | 21,10 | 2,353 |
| *TF-IDF + Logistic Regression* | *Class Weighting* | 0,9226 | 0,0136 | 0,83 | 0,125 |
| *TF-IDF + Linear SVM* | *Class Weighting* | 0,9223 | 0,0102 | 0,20 | 0,128 |
| *TF-IDF + Extra Trees* | *SMOTE* | 0,9190 | 0,0163 | 1,14 | 0,580 |
| *TF-IDF + Ridge Classifier* | *Class Weighting* | 0,9023 | 0,0155 | 0,26 | 0,125 |
| *IndoBERT P2 + Logistic Regression* | Tanpa | 0,8878 | 0,0094 | 2,31 | 2,278 |
| *XLM-R + Logistic Regression* | *Random Oversampling* | 0,8849 | 0,0158 | 2,44 | 2,266 |
| *IndoBERTweet + Logistic Regression* | *SMOTE* | 0,8767 | 0,0031 | 2,68 | 2,417 |
| *mBERT + Logistic Regression* | Tanpa | 0,8354 | 0,0148 | 2,82 | 2,855 |
| *TF-IDF + Complement NB* | Tanpa | 0,8093 | 0,0027 | 0,14 | 0,123 |

## Ringkasan Analisis Kesalahan (*IndoBERT P2 + AspectGate*)
- **Kesalahan tingkat label (dari 1.592 label aktif):** `66` terlewat (*false negative*), `74` salah deteksi (*false positive*), dan `10` salah polaritas (seluruhnya pada aspek *pelayanan*; `86` dari `95` keluhan pelayanan berhasil dikenali).
- **Dampak ketidaksepakatan anotator:**
  - Ulasan sepakat bulat (`3/3` suara sama pada keempat aspek, `n = 376`): **17 ulasan salah (4,5%)** — ketepatan tingkat ulasan **95,5%**.
  - Ulasan beda pendapat (ada aspek `2/3` suara sama, `n = 755`): **119 ulasan salah (15,8%)** — sekitar **3,5 kali lebih tinggi**.

---

## Reproduksi Pelatihan 11 Model dengan Docker

Letakkan CSV anotasi berizin di `./v2/data/data_anotasi_gabungan.csv` dan *encoder* Hugging Face lokal di `./v2/hf_models/`:

```bash
# Pelatihan ulang 9 model berbasis fitur: TF-IDF & Frozen Encoder (CPU)
docker compose -f v2/compose.yaml --profile train-cpu up --build sela-v2-cpu

# Pelatihan ulang 2 model Fine-Tuning: Standard IndoBERT & AspectGate (GPU NVIDIA)
docker compose -f v2/compose.yaml --profile gpu up --build sela-v2-gpu
```

Berkas teks ulasan per baris, bobot model besar (`.pt`), dan berkas naskah sengaja tidak disertakan di repositori publik.
