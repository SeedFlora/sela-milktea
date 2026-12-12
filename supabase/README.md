# Hasil agregat untuk dasbor

`GET /api/results` mengembalikan JSON berisi `source` dan sepuluh larik. Nama larik mengikuti nama CSV, yaitu `summary`, `aspects`, `ablation`, `polarity`, `agreement`, `bootstrap`, `classes`, `folds`, `sensitivity` dan `subsets`. Setiap baris mempertahankan nama kolom asal. Metrik dan jumlah berupa angka.

Jika `source` bernilai `supabase`, fungsi membaca basis data. Nilai `bundled` berarti fungsi menyajikan hasil yang dikemas bersama aplikasi. Salinan ini juga dipakai jika konfigurasi kosong, layanan gagal merespons dalam 3,5 detik atau bentuk data tidak sesuai. Metode selain GET menghasilkan HTTP 405. Rute ini hanya menyajikan evaluasi agregat.

## Membangun salinan lokal

Dari akar repositori, jalankan perintah berikut dengan Python 3.10 atau lebih baru.

```sh
python scripts/seed_results.py
```

Perintah ini hanya membaca sepuluh CSV yang diizinkan di `results/`. Skrip memeriksa kolom, kategori, angka, jumlah baris dan kunci duplikat sebelum menulis `api/_data/aggregate.json`. Rancangan eksperimen ini menghasilkan 584 baris agregat. Jika skema eksperimen berubah, sesuaikan pemeriksaan di skrip, migrasi dan API bersama-sama. Skrip juga memperbarui salinan statis di site/aggregate.json.

## Mengaktifkan pembacaan Supabase

1. Terapkan [migrasi](migrations/20261212000000_aggregate_results.sql) melalui SQL Editor pada proyek Supabase tujuan. Aktifkan Data API untuk skema `public`. Tabel `public.milktea_results` menyimpan satu baris dengan ID `milktea-v1`. Kebijakan RLS memberi peran `anon` akses baca ke baris tersebut. Peran `anon` dan `authenticated` tidak memperoleh akses tulis.
2. Di lingkungan tepercaya untuk pengisian data, siapkan `SUPABASE_URL` seperti `https://<project-ref>.supabase.co` dan `SUPABASE_SECRET_KEY` atau kunci lama `SUPABASE_SERVICE_ROLE_KEY` melalui pengelola rahasia. Jangan menaruh kunci tersebut di repositori, aplikasi peramban, atau konfigurasi Vercel. Jalankan `python scripts/seed_results.py --push` setelah memeriksa proyek tujuan dan hasil yang akan dipublikasikan. Pengulangan mengganti isi baris yang sama dalam satu operasi.
3. Di Vercel, gunakan akar repositori sebagai direktori proyek agar `api/results.js` dan `api/_data/aggregate.json` ikut dikemas. Fungsi Node.js CommonJS ini menggunakan `fetch` bawaan. Atur hanya `SUPABASE_URL` dan `SUPABASE_PUBLISHABLE_KEY` atau kunci lama `SUPABASE_ANON_KEY` untuk pembacaan, lalu lakukan deployment. Pastikan berkas mentah, bobot IndoBERT, dan direktori privat tidak disertakan.
4. Buka `/api/results` sesudah deployment. Periksa `source`, 11 baris `summary` dan 66 baris `aspects`. Jika `source` masih `bundled`, cek alamat proyek, kunci baca, kebijakan RLS, status Data API dan keberadaan baris `milktea-v1`. Hasil dari Supabase dapat tersimpan di cache bersama selama 60 detik.

Referensi teknis mencakup [jenis kunci Supabase](https://supabase.com/docs/guides/getting-started/api-keys), [Row Level Security](https://supabase.com/docs/guides/database/postgres/row-level-security), [upsert PostgREST](https://docs.postgrest.org/en/stable/references/api/tables_views.html#upsert) serta [fungsi Node.js di Vercel](https://vercel.com/docs/functions/runtimes/node-js).
