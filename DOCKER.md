# Menjalankan Sela di Docker

## Versi Terbaru (`v2/`): Dashboard Web Sela v2 & Pelatihan 11 Model

Konfigurasi Docker untuk eksperimen 4 aspek inti (1.131 ulasan bersih) dan **Dashboard Web Sela v2** berada di [`v2/compose.yaml`](v2/compose.yaml) dan [`v2/Dockerfile`](v2/Dockerfile):

```sh
# 1. Jalankan Dashboard Web Sela v2 di http://127.0.0.1:8897/
docker compose -f v2/compose.yaml up --build sela-v2-web

# 2. Latih ulang model klasik & frozen encoder di CPU
docker compose -f v2/compose.yaml --profile train-cpu up --build sela-v2-cpu

# 3. Latih ulang fine-tuning Standard IndoBERT & AspectGate di GPU NVIDIA
docker compose -f v2/compose.yaml --profile gpu up --build sela-v2-gpu
```

Kontainer `sela-v2-web` membangun modul grafik ECharts/Three.js secara multi-tahap dan memverifikasi SHA-256 aset visual secara otomatis sehingga kelima tab analitik (*Kinerja*, *Ketimpangan data*, *Peta sentimen*, *Analisis kesalahan*, dan *Biaya komputasi*) langsung dapat dibuka di `http://127.0.0.1:8897/`. Lihat rincian lengkap pada [`v2/README.md`](v2/README.md).

---

## Arsip Versi Awal (`compose.yaml` di akar repositori)

Jalankan perintah dari direktori yang berisi `compose.yaml` menggunakan Docker Compose dan kontainer Linux. Setiap anggota tim dapat membangun lingkungan sendiri. Gunakan layanan `sela` untuk mencoba M02 dengan data sintetis atau melatih M01–M05. Pilih `full` untuk memakai seluruh M01–M11 pada CPU.

## Jika model tim sudah tersedia

Ambil kode dan masuk ke folder proyek.

~~~sh
git clone https://github.com/SeedFlora/sela-milktea.git
cd sela-milktea
~~~

Ikuti langkah 1. Tempatkan hanya hasil pelatihan tepercaya yang diizinkan untuk Anda di `private/models`. Contohnya, M02 memiliki `private/models/M02/index.txt` dan `private/models/M02/model.joblib`. M11 memiliki `index.txt`, folder `encoder` dan `head.safetensors` di bawah `private/models/M11`. Bobot ini tersimpan terpisah dari GitHub. CSV tidak diperlukan untuk prediksi.

~~~sh
docker compose up --build full
~~~

Buka [Sela lokal](http://127.0.0.1:8893/), pilih **Semua model siap**, lalu tekan **Bandingkan model**. M06–M09 akan mengambil pengode pralatih saat cache masih kosong. M10 dan M11 memuat pengode dari folder masing-masing. Untuk memakai M01–M05 saja, gunakan `docker compose up --build sela`.

## 1. Siapkan folder lokal

Di PowerShell, buat dua direktori di dalam proyek.

```powershell
New-Item -ItemType Directory -Force -Path data,private | Out-Null
```

Di Linux atau macOS, buat direktori tersebut sebagai pemilik berkas. Sesuaikan pengguna kontainer dengan akun lokal supaya hasil pelatihan bisa ditulis dan dibuka lagi.

```sh
mkdir -p data private
export SELA_UID="$(id -u)" SELA_GID="$(id -g)"
```

Jika memakai Windows, pastikan lokasi proyek dan penyimpanan disk Docker Desktop berada di drive dengan ruang cukup. Penyimpanan image dan cache build Docker diatur terpisah dari lokasi proyek.

## 2. Coba M02 tanpa data penelitian

```sh
docker compose build sela
docker compose run --rm sela list
docker compose run --rm sela demo
```

Demo memeriksa alur klasifikasi dengan contoh sintetis. Nilai hasil penelitian berasal dari validasi silang pada data anotasi.

## 3. Latih dan uji satu model

Simpan salinan CSV anotasi gabungan yang sah sebagai `data/anotasi.csv`. Format kolom mengikuti [README](README.md). Mount `/data` hanya dapat dibaca.

```sh
docker compose run --rm sela train M02 --csv /data/anotasi.csv
docker compose run --rm sela predict M02 "Tehnya enak tapi pelayanannya lama."
docker compose up sela
```

Buka [Sela lokal](http://127.0.0.1:8893/) di komputer yang menjalankan Docker. Masukkan ulasan, lalu pilih satu model atau bandingkan semua model yang siap. Sela menjalankan model secara bergiliran. Jika Anda menghentikan perbandingan, hasil yang sudah muncul tetap terlihat. Compose membatasi port ke alamat lokal komputer tersebut. Tekan Ctrl+C untuk berhenti. Gunakan satu layanan pada port 8893 dalam satu waktu.

## 4. Jalankan seluruh 11 model di CPU

Profil `full` memasang PyTorch 2.11.0 dari [indeks CPU resmi](https://download.pytorch.org/whl/cpu/). [Compose mengaktifkan profil ketika layanan disebut langsung](https://docs.docker.com/compose/how-tos/profiles/). Untuk memeriksa satu model terlebih dahulu, ganti `all` dengan kode model, misalnya `M09`.

```sh
docker compose --profile full build full
docker compose run --rm full train all --csv /data/anotasi.csv
docker compose run --rm full predict M11 "Teh susunya harum, tetapi tutup gelasnya bocor."
docker compose up full
```

M06–M11 memerlukan bobot dasar yang diunduh saat pertama digunakan. Sediakan internet serta beberapa gigabita ruang untuk image, cache, dan model tersimpan. Pelatihan M10 dan M11 pada CPU dapat memakan waktu lama. Gunakan layanan `full` juga saat memuat ulang model Transformer.

## Memanggil model dari aplikasi lain

Saat layanan berjalan, `GET /models` menampilkan sebelas model. Pilih model dengan `trained` dan `supported` bernilai `true`. Contoh PowerShell ini mengembalikan satu label untuk setiap aspek.

~~~powershell
$body = @{model='M02'; text='Tehnya harum tapi antreannya lama.'} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8893/predict -ContentType application/json -Body $body
~~~

Kolom `text` menerima 1–3.000 karakter. Layanan hanya membuka antarmuka lokal. Keluaran per ulasan tidak disimpan oleh server.

## Penyimpanan dan pemeriksaan

| Folder komputer | Lokasi kontainer | Fungsi |
|---|---|---|
| `./data` | `/data` | CSV masukan, hanya baca |
| `./private/models` | `/app/private/models` | Model hasil pelatihan, diatur oleh `SELA_MODELS` |
| `./private/hf` | `/app/private/hf` | Cache model dasar, diatur oleh `HF_HOME` |

`--rm` menghapus kontainer setelah proses selesai. Dua direktori di bawah `private` tetap tersedia untuk kedua layanan. Hindari pelatihan serentak ke folder model yang sama. Gunakan hanya berkas model dari sumber tepercaya, terutama berkas Joblib.

Konteks build hanya mengizinkan lima skrip Python, `local.html`, dan `requirements.txt` sebagai masukan aplikasi. Compose tidak meneruskan token Hugging Face dari akun komputer. Simpan data, kredensial dan model di luar berkas yang dibagikan melalui Git.

Untuk memeriksa definisi kedua layanan tanpa melatih model, jalankan `docker compose --profile full config --quiet`. Jika muncul kesalahan izin pada Linux, periksa pemilik direktori `private` dan nilai `SELA_UID` serta `SELA_GID`. Bila kode atau dependensi berubah, bangun ulang layanan terkait.
