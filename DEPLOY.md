# Sela di Vercel

Panduan ini mendeskripsikan instalasi lengkap. Repositori publik hanya memuat sumber dan hasil agregat. Siapkan modul visual dan aset sesuai README terlebih dahulu. Jika ingin menyediakan M02, ekspor model dari data milik Anda ke site/assets/svm.json sebelum deployment. Semua berkas di site akan tersedia untuk pengunjung. Jangan menempatkan berkas privat di folder itu.

Sela menampilkan hasil evaluasi sebelas model. Prediksi interaktif pada versi web memakai M02, yaitu SVM linear dengan TF-IDF yang dijalankan di peramban. Pengunjung dapat mengunduh model ringan `site/assets/svm.json` seperti aset situs lainnya. Fungsi Node.js `GET /api/results` hanya menyajikan angka agregat. Berkas anotasi tetap lokal. Pilihan M11 daring dilayani melalui fungsi perantara dan Space privat yang terpisah.

## Memilih direktori proyek

Gunakan direktori yang berisi **ketiga** entri berikut sebagai akar proyek Vercel.

| Entri | Fungsi |
|---|---|
| `site/` | HTML, CSS, modul JavaScript, font, grafik, model 3D, model SVM, dan hasil agregat statis |
| `api/` | Fungsi results.js, infer.js, dan salinan cadangan `_data/aggregate.json` |
| `vercel.json` | Folder keluaran, pengemasan data fungsi dan tipe konten aset |

Untuk paket ZIP situs, ekstrak dahulu ke direktori kosong pada D:. Pastikan tiga entri tersebut berada langsung di akar direktori. Arahkan Vercel ke direktori itu agar fungsi ikut terpasang. Paket ini sudah memuat aset yang diperlukan untuk tayang dan dapat digunakan tanpa akun Supabase.

Untuk sumber Git, gunakan folder `milktea-multilabel` sebagai akar. Periksa `git ls-files` sebelum membagikan repositori. File `.vercelignore` membatasi isi yang dikirim lewat Vercel CLI. Arsip situs yang bersih lebih mudah diperiksa jika direktori penelitian masih memuat berkas privat. Hindari menyertakan data anotasi, kredensial, naskah, model lengkap, atau berkas yang namanya memuat rangkaian huruf `codex` tanpa membedakan kapitalisasi.

## Menyiapkan pratinjau

1. Buka terminal di akar proyek. Untuk memeriksa tampilan statis tanpa mengirim apa pun, jalankan `python -m http.server 8080 --bind 127.0.0.1 --directory site`, lalu buka [halaman lokal](http://127.0.0.1:8080/). Server ini hanya menyajikan isi folder situs. Gunakan pratinjau Vercel untuk memeriksa fungsi dan sumber basis data.
2. Di Vercel, pilih preset **Other** dengan **Output Directory** bernilai `site`. Perintah instalasi dan build dibiarkan kosong. Setelan ini sudah terdapat dalam [konfigurasi](vercel.json). Pilih [Node.js 24.x](https://vercel.com/docs/functions/runtimes/node-js/node-js-versions) untuk fungsi. Versi web tidak memerlukan Python, CUDA, instalasi paket npm, atau proses pelatihan pada server.
3. Untuk jalur Git, impor repositori yang telah diperiksa melalui **Add New → Project**. Periksa tim, direktori akar, dan pengaturan proyek. Impor dapat membuat deployment produksi. Gunakan jalur CLI berikut untuk membuat pratinjau terlebih dahulu.
4. Untuk jalur CLI, gunakan Vercel CLI yang telah terpasang dan terautentikasi. Setelah siap mengunggah paket, jalankan perintah berikut dari direktori yang berisi `vercel.json`. Saat memilih proyek, pastikan nama dan akun tujuan benar.

~~~powershell
vercel link
vercel deploy
~~~

Buka URL pratinjau yang diberikan CLI. Setelah hasilnya diperiksa dan penerbitan disetujui, gunakan `vercel deploy --prod` dari direktori yang sama untuk menerbitkan versi produksi.

## Mengaktifkan Supabase bila diperlukan

Tanpa konfigurasi basis data, endpoint mengembalikan `source = bundled`. Tabel ini hanya memuat angka dan kategori agregat. Pengisian data memakai repositori lengkap karena skrip dan migrasi tidak termasuk dalam paket situs.

1. Pada proyek Supabase tujuan, jalankan [migrasi agregat](supabase/migrations/20261212000000_aggregate_results.sql) di **SQL Editor**. Pastikan Data API melayani skema `public`. Migrasi mengaktifkan kebijakan akses per baris atau RLS. Peran anonim hanya dapat membaca baris `milktea-v1` pada tabel `public.milktea_results`.
2. Dari akar repositori lengkap, jalankan `python scripts/seed_results.py` untuk memeriksa sepuluh tabel CSV agregat dan membangun salinan JSON. Kedua salinan JSON diperbarui otomatis. Perbarui pula salinan dalam paket tayang sebelum penerbitan berikutnya.
3. Untuk mengisi tabel, atur `SUPABASE_URL` dan `SUPABASE_SECRET_KEY` melalui pengelola rahasia pada sesi administrasi tepercaya. Periksa kembali proyek tujuan. Perintah `python scripts/seed_results.py --push` menulis satu baris agregat atau mengganti isi baris yang sama. Pisahkan sesi administrasi ini dari sesi deployment. Simpan kunci rahasia maupun kunci lama `service_role` di luar Vercel dan riwayat Git.
4. Di Vercel, buka **Settings → Environment Variables**. Isi hanya dua nilai untuk fungsi pembaca berikut.

| Variabel Vercel | Nilai |
|---|---|
| `SUPABASE_URL` | URL proyek berbentuk `https://<project-ref>.supabase.co` tanpa akhiran `/rest/v1` |
| `SUPABASE_PUBLISHABLE_KEY` | Kunci baca proyek yang dimulai dengan `sb_publishable_` |

Pilih lingkungan **Preview** atau **Production** sesuai tujuan. Buat deployment baru setelah mengganti nilai. Lihat [panduan penyimpanan hasil](supabase/README.md) untuk rincian struktur tabel serta dukungan kunci lama.

## Koneksi Hugging Face ZeroGPU

Paket Gradio J berasal dari pelatihan ulang penuh. Pada Space privat dengan perangkat ZeroGPU, unggah README.md, app.py, requirements.txt, head.safetensors, model.safetensors, config.json, tokenizer.json, dan tokenizer_config.json dari paket private/space_j. Aplikasi menerima struktur checkpoint/encoder atau kedelapan berkas langsung di direktori utama Space. Pastikan Space berstatus Running dan menerima satu contoh sintetis. Tidak ada berkas ulasan yang dibutuhkan.

Atur variabel berikut pada peladen Vercel produksi. Simpan kredensial sebagai rahasia dan jangan pakai awalan publik.

| Nama | Nilai |
|---|---|
| SELA_VARIANT | J untuk model pengayaan terarah |
| SELA_SPACE | Origin HTTPS resmi dari aplikasi Gradio dengan akhiran .hf.space tanpa jalur |
| SELA_PRIVATE | 1 agar opsi daring tetap tersembunyi saat kunci belum tersedia |
| HF_SPACE_READ_TOKEN | Akses baca terbatas hanya ke Space ini |

Setelah deployment, GET /api/infer memeriksa kelengkapan konfigurasi. Lakukan pula uji prediksi dari formulir karena konfigurasi lengkap belum menjamin ketersediaan GPU. Tombol M11 daring memerlukan persetujuan untuk setiap pengiriman. POST /api/infer menerima teks dan persetujuan, memanggil /gradio_api/call/predict dan memeriksa enam keadaan dalam hasil. Jika antrean gagal, gunakan M02 secara manual. Statistik tambahan berasal dari site/extensions.json. Akses ke Supabase tetap terpisah.

## Memeriksa hasil

- Buka halaman utama dan uji kalimat “Tehnya enak, tetapi pelayanannya lambat.” Pastikan enam aspek muncul dan halaman perbandingan memuat sebelas model. Pada mode M02, periksa bahwa teks masukan tidak dikirim dalam permintaan.
- Buka `/api/results`. Respons yang sesuai berstatus 200, berisi 11 baris `summary` dan 66 baris `aspects`. Nilai `source = supabase` memastikan pembacaan basis data berhasil. Nilai `bundled` berarti aplikasi menyajikan salinan bawaan, termasuk ketika permintaan ke Supabase gagal, melebihi 3,5 detik, atau mengembalikan data yang tidak sesuai. Periksa alamat, kunci, RLS, dan isi baris bila mengharapkan data Supabase. Cache bersama untuk respons Supabase berlaku hingga 60 detik.
- Bila halaman terbuka tetapi API menghasilkan 404, periksa ulang direktori akar dan keberadaan `api/results.js`. Bila grafik, prediksi, atau gelas 3D tidak muncul, periksa respons untuk `/app.js`, `/svm.mjs`, `/assets/svm.json`, dan `/assets/sela.glb`. Berkas tersebut harus berasal dari situs yang sama.
- Bila versi baru bermasalah, pilih deployment terakhir yang sudah diperiksa di Vercel. Pemulihan situs tidak mengubah isi Supabase. Untuk mengembalikan angka sebelumnya, gunakan salinan CSV agregat yang sesuai dan ulangi pengisian pada proyek yang benar.

## Dokumentasi resmi

Setelan situs mengikuti [konfigurasi Vercel](https://vercel.com/docs/project-configuration/vercel-json), [aplikasi statis tanpa build](https://vercel.com/docs/builds), [fungsi Node.js](https://vercel.com/docs/functions/runtimes/node-js), [pengecualian berkas](https://vercel.com/docs/deployments/vercel-ignore), [alur CLI](https://vercel.com/docs/projects/deploy-from-cli), dan [variabel lingkungan](https://vercel.com/docs/environment-variables/managing-environment-variables). Akses basis data mengikuti [jenis kunci Supabase](https://supabase.com/docs/guides/getting-started/api-keys) dan [Row Level Security](https://supabase.com/docs/guides/database/postgres/row-level-security).
