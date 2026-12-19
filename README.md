# Sentimen Multilabel pada Ulasan Teh Susu Indonesia (Sela)

Repositori ini menyediakan kode eksperimen validasi silang 11 model klasifikasi, evaluasi penanganan ketimpangan data, analisis kesalahan berdasarkan kesepakatan anotator, konfigurasi Docker, serta **Dashboard Web Interaktif Sela**.

---

## Pembaruan Utama (`v2/`): 1.131 Ulasan Bersih, 4 Aspek Inti & Dashboard Web Sela v2

Direktori **[`v2/`](v2/README.md)** memuat alur eksperimen terbaru yang telah disederhanakan beserta **Dashboard Web Sela v2** ([`v2/dashboard/`](v2/dashboard/)):

- **Penyaringan *Majority Vote* Sederhana ($\ge 2$ dari 3 anotator):** dari 2.000 ulasan awal, disaring ulasan relevan tanpa sentimen netral/campuran/tanpa mayoritas, tanpa duplikat, tanpa aspek jarang (*akses* dan *kemasan*), serta tanpa pasangan aspek–sentimen minoritas `< 20` ulasan hingga diperoleh **1.131 ulasan bersih** pada 4 aspek utama (`rasa_produk`, `harga_nilai`, `pelayanan`, `tempat_suasana`) dengan **1.592 label aktif** (`1.497` positif, `95` negatif) dan **2.932 tidak disebut**.
- **Perlakuan Kelas `TIDAK_DISEBUT`:** disertakan saat pelatihan (*training*) agar model belajar mengenali aspek yang tidak dibahas, namun dikecualikan dari *true positive* pada evaluasi satu metrik utama `F1-Score`.
- **11 Model & 5 Strategi Ketimpangan Data (5-Fold Multilabel Stratified CV):** membandingkan *Tanpa penanganan*, *Class Weighting*, *Random Oversampling*, *SMOTE* (model berbasis fitur), dan Koreksi *logit* (model *fine-tuning*).
- **Pemenang Utama:** ***IndoBERT P2 + AspectGate* + *Random Oversampling*** meraih **F1-Score = 0,9499** (simpangan baku `0,0039`, unggul di 4 dari 5 *fold*), diikuti *Standard IndoBERT* (`0,9438`, Koreksi *logit*), *TF-IDF + Logistic Regression* (`0,9226`, *Class Weighting*), dan *TF-IDF + Linear SVM* (`0,9223`, `0,20 s` latih, `0,128 ms`/ulasan di CPU).
- **Analisis Kesalahan & Suara Anotator:** tercatat `66` label terlewat, `74` salah deteksi, dan `10` salah polaritas (pada *pelayanan*). Ulasan dengan kesepakatan bulat `3/3` anotator (`n = 376`) hanya memiliki tingkat kesalahan **4,5%**, sedangkan ulasan dengan suara terbelah `2/3` (`n = 755`) mencapai **15,8%** (3,5 kali lebih tinggi).

### Menjalankan Dashboard Web Sela v2 (`http://127.0.0.1:8897/`)

Dashboard Web **Sela v2** menyediakan:
1. **Uji Ulasan Lokal (`POST /predict`)** — prediksi langsung 4 aspek utama menggunakan model pemenang *IndoBERT P2 + AspectGate* di perangkat lokal tanpa menyimpan teks masukan.
2. **Lima Tab Analitik Interaktif** — **Kinerja** (peringkat 11 model & grafik 5 *fold*), **Ketimpangan data** (perbandingan 5 strategi penyeimbangan), **Peta sentimen** (matriks 4 aspek), **Analisis kesalahan** (rincian error per aspek & perbandingan `3/3` sepakat vs. `2/3` beda pendapat), dan **Biaya komputasi** (waktu latih & inferensi vs. *F1-Score*), lengkap dengan fitur **Unduh CSV**.

**Menjalankan dengan Docker Compose:**
```bash
docker compose -f v2/compose.yaml up --build sela-v2-web
```

**Menjalankan langsung dengan Python lokal:**
```powershell
python v2/dashboard/prepare_assets.py
python v2/dashboard/server_v2.py --host 127.0.0.1 --port 8897
```
> Untuk mengaktifkan prediksi ulasan baru secara lokal (`/predict`), jalankan `python v2/code/refit_and_export_dashboard.py` terlebih dahulu dengan berkas CSV anotasi berizin dan *cache* lokal `indobert-base-p2`. Tanpa bobot lokal, kelima tab visualisasi perbandingan 11 model tetap berjalan penuh dari [`v2/dashboard/site/aggregate_v2.json`](v2/dashboard/site/aggregate_v2.json). Panduan lengkap tersedia di **[`v2/README.md`](v2/README.md)**.

---

## Dokumentasi Versi Awal (6 Aspek, 1.726 Ulasan)

Repositori ini juga menyimpan eksperimen enam keadaan awal, ringkasan agregat, pengujian, dan dasbor daring. Satu teks menghasilkan enam keadaan. Setiap aspek yang hadir memiliki satu polaritas. Pasangan aspek dan polaritas membentuk 24 indikator yang saling eksklusif di dalam setiap aspek.

[Buka dasbor Sela](https://sela-aspectgate.vercel.app/) · [Hasil 11 model](results/summary.csv) · [Eksperimen lanjutan](results/extensions.csv) · [Hasil menurut frekuensi label](results/support_groups.csv)

## Menelusuri AspectGate dari ulasan sampai prediksi

[Buka berkas animasi](Animasi%20AspectGate.html), klik **Download raw file** di GitHub, lalu buka HTML yang sudah diunduh di Chrome atau Edge. Setelah diunduh, animasi berjalan tanpa internet, Python, atau Docker.

1. Pilih ulasan **Antrean lama** dan aspek **Pelayanan**, lalu tekan **Putar**. Ikuti perubahan teks menjadi token hingga model menghasilkan enam label.
2. Pada langkah **Gate**, pilih fitur 2. Di [baris 129–130](net.py#L129-L130), sigmoid mengubah skor 1,8635 menjadi bobot lokal 0,8657. Sisa bobot 0,1343 dipakai untuk ringkasan global. Proporsi ini hanya berlaku untuk fitur tersebut.
3. Pilih **Bobot seragam** untuk melihat efek penggunaan satu nilai yang sama pada 192 fitur. Kembali ke **Adaptif** untuk melihat bobot asli. Tab **Baca net.py** memuat penjelasan tiap baris kode.
4. Buka tab **Rumus** untuk menjelajahi 24 topik matematika. Pilih **10 · Sigmoid** dan tekan **Putar hitungan**. Geser skor ke 0 dan periksa apakah porsi lokal dan global masing-masing menjadi 50%. Tekan **Atur ulang** untuk kembali ke angka awal.

Animasi menggunakan hasil perhitungan AspectGate M11 E pada empat ulasan rekaan. Perubahan skor dalam simulasi ini belum menunjukkan pengaruh gate terhadap F1. Untuk memprediksi ulasan baru, gunakan layanan di bawah.

## Mencoba model

| Tujuan | Cara |
| --- | --- |
| Mencoba satu ulasan tanpa instalasi | Buka [Sela](https://sela-aspectgate.vercel.app/) dan pilih M02, TF-IDF + SVM. Tabel kinerja mencakup 11 model. |
| Memeriksa instalasi tanpa data | Ikuti [panduan Docker](DOCKER.md) dan jalankan `docker compose run --rm --build sela demo`. Contohnya sintetis. |
| Membandingkan jawaban 11 model untuk ulasan yang sama | Gunakan [layanan Docker full](DOCKER.md#4-jalankan-seluruh-11-model-di-cpu) atau Python di bawah. Siapkan CSV berizin untuk pelatihan pertama atau gunakan hasil pelatihan lokal yang tepercaya. |

GitHub hanya memuat kode dan hasil agregat. Docker menyiapkan pustaka untuk menjalankan model. Hasil pelatihan disimpan di `private/models/M01` sampai `M11` dan bisa dipakai kembali tanpa CSV. Pengode dasar M06–M09 tetap dibutuhkan di cache atau diunduh dari Hugging Face. Jangan membagikan folder privat melalui Git.

**Sudah punya hasil pelatihan tim?** Ikuti [panduan pemakaian model](DOCKER.md#jika-model-tim-sudah-tersedia), lalu jalankan `docker compose up --build full` dan buka [Sela lokal](http://127.0.0.1:8893/).

Jika Python dan dependensi [requirements.txt](requirements.txt) sudah terpasang, jalankan perintah berikut dari direktori proyek. Python dapat memakai GPU CUDA yang tersedia. Ganti lokasi CSV sesuai komputer Anda.

~~~shell
python sela.py train all --csv "data/anotasi.csv"
python sela.py list
python sela.py serve
~~~

Buka [halaman perbandingan lokal](http://127.0.0.1:8893/) dan masukkan ulasan. Untuk melatih satu model, ganti `all` dengan kodenya, misalnya `M11`. Pilihan `classic` melatih M01–M05. Untuk prediksi lewat terminal gunakan `python sela.py predict M11 "Tehnya harum tapi tutup gelasnya bocor."`

Perintah `train` melatih model untuk penggunaan langsung pada semua ulasan yang lolos penyaringan. M11 menggunakan setelan E. Hasil lama dengan kode model dan sidik jari CSV yang sama dipakai kembali. Jika data atau konfigurasi berubah, atur `SELA_MODELS` ke folder baru sebelum melatih dan saat menjalankan layanan. Pengukuran F1 memakai validasi silang tersendiri sesuai bagian [Reproduksi](#reproduksi).

## Ringkasan untuk diskusi

Validasi silang lima lipatan mencakup 1.726 ulasan, 9.745 keputusan aspek dengan suara mayoritas dan 2.644 pasangan aktif. Pada 11 model utama, IndoBERT M10 mencatat F1 mikro tertinggi (0,7708), sedangkan AspectGate M11 mencatat F1 makro tertinggi (0,4125). Keduanya mengukur pasangan aspek dan sentimen yang tepat.

Pada delapan jenis pasangan dengan kurang dari 20 contoh, M11 mengenali 7 dari 65 kemunculan. Varian J dengan pengayaan teks mengenali 14 dari 65 kemunculan dan mencapai F1 makro 0,4379. Hasil J bersifat eksploratif. Interval 95% perubahan F1 makro terhadap acuan C masih mencakup nol. Varian L memakai usulan sementara hanya pada data latih. Semua hasil uji mengabaikan 611 sel tanpa mayoritas.

Untuk memeriksa temuan tersebut, buka **Eksperimen M11** di dasbor dan pilih **F–L · Eksplorasi**. Model yang dipakai untuk mencoba ulasan ditampilkan di kolom **Model prediksi**. Angka evaluasi berasal dari prediksi di luar data latih masing-masing lipatan.

## Melihat hasil

Unduhan publik berisi kode, dependensi terkunci untuk modul visual, dan hasil agregat. Data anotasi, teks ulasan, bobot model, aset biner, serta naskah disimpan terpisah. Gunakan Python 3.13 untuk memeriksa hasil. Pemeriksaan angka berikut dapat dijalankan tanpa data sumber, GPU, atau pelatihan.

~~~shell
python scripts/verify_results.py
~~~

Untuk menjalankan dasbor lokal, gunakan Node.js 24 untuk membangun modul grafik dan animasi. Skrip prepare_visuals.py mengambil empat aset visual dari dasbor Sela dan memeriksa SHA-256 sebelum menyimpannya. Skrip tersebut tidak mengunduh model. Di Windows, arahkan cache npm ke D: sebelum membangun.

~~~powershell
$env:npm_config_cache = 'D:\cache\npm'
npm ci --prefix client
npm run build --prefix client
python scripts/prepare_visuals.py
~~~

Mulai layanan dari direktori ini.

~~~shell
python dashboard.py --open --port 0
~~~

Tabel dan grafik memerlukan pustaka standar Python serta berkas results. Untuk prediksi M02 di peramban lokal, buat bobot dari data berizin dengan scripts/export_svm.py. Grafik evaluasi dapat digunakan tanpa bobot. Untuk mencoba prediksi tanpa data lokal, buka dasbor daring melalui tautan di atas. Pilihan IndoBERT muncul bila hasil pelatihan ulang tersedia di komputer lokal bersama pustaka ML. Alamat server dibatasi ke 127.0.0.1. Hentikan dengan Ctrl+C. Jangan memuat berkas model dari sumber yang tidak tepercaya.

## Data lokal

Pemilik data menyediakan CSV UTF-8 yang memuat review_id unik, fase (PILOT atau UTAMA), teks_ulasan_asli serta tiga kelompok kolom berakhiran pengenal penilai yang konsisten. Untuk setiap akhiran X, sediakan scope_X beserta enam kolom aspek berakhiran _X. Nama dasar aspek tercantum pada ASPECTS di dataset.py. Kolom urutan boleh disertakan. Ulasan pada berkas asli harus tetap dalam urutan yang sama saat mereproduksi hasil.

Cakupan memakai product_confirmed, shop_context_only, uncertain, dan out_of_scope. Keadaan memakai TIDAK_DISEBUT, POSITIF, NEGATIF, NETRAL, CAMPURAN, atau sel kosong. Mayoritas minimal dua suara sah. Sel tanpa mayoritas ditandai -1 dan diabaikan. Fase percontohan tidak ikut pelatihan. Teks dideduplikasi sebelum stratifikasi multilabel. Nama penilai, bintang, dan metadata gerai tidak menjadi masukan model.

## Reproduksi

Gunakan lingkungan Python yang sudah memiliki PyTorch sesuai perangkat. Versi uji memakai Python 3.13, PyTorch 2.11.0 CUDA 12.8 dan satu GPU 8 GiB. Jika memakai Windows, arahkan cache model dan sementara ke volume dengan ruang cukup. Model pralatih memakai revisi yang dikunci di net.py. Cache kosong memerlukan unduhan model dan ruang beberapa GB. Tanpa GPU, pelatihan berjalan pada CPU dan membutuhkan waktu lebih panjang.

~~~powershell
$env:HF_HOME = 'D:\ml-cache\huggingface'
$env:TEMP = 'D:\tmp'
$env:TMP = $env:TEMP
python -m pip install --no-cache-dir -r requirements.txt
python -m unittest -v test_protocol.py test_extensions.py test_sela.py
python run.py --csv "D:\data\anotasi.csv"
python run.py --csv "D:\data\anotasi.csv" --refit
python dashboard.py --open --port 0
~~~

Ganti lokasi CSV sesuai data yang dimiliki. Perintah pertama run.py menghasilkan ulang ringkasan di results dan keluaran per ulasan di private. Opsi --aggregate hanya menghitung ulang ringkasan dari prediksi privat yang sudah lengkap. Opsi --refit melatih ulang pemenang F1 mikro utama dan model usulan dengan dan tanpa bobot latih untuk demonstrasi. Untuk eksperimen lain gunakan --private dan --results dengan folder baru. Untuk meninjau folder alternatif gunakan dashboard.py --results dan setel MILKTEA_PRIVATE ke direktori privat terkait.

## Cara membaca berkas

| Berkas di results | Isi |
| --- | --- |
| summary.csv | 11 konfigurasi utama, metrik dari seluruh prediksi uji gabungan, waktu dan indeks biaya |
| folds.csv | 55 baris pengujian pada lima lipatan |
| aspects.csv | Dukungan, F1 deteksi, F1 pasangan dan tiga jenis kesalahan pada enam aspek |
| classes.csv | Rincian 30 keadaan per model termasuk tidak disebut |
| subsets.csv | Produk, gerai, enam sel sah, dan ulasan dengan sedikitnya dua aspek aktif |
| bootstrap.csv | Interval 95% mikro dari 5.000 sampel berpasangan, selisih M11 dikurangi tiap pembanding |
| agreement.csv | Alfa nominal dan interval dari 2.000 pengambilan ulang sebelum seleksi suara |
| ablation.csv | Lima setelan internal M11, kolom control menentukan pembanding selisih |
| polarity.csv | Prediksi per polaritas dengan syarat aspek juga benar |
| sensitivity.csv | Interval eksploratif tambahan dengan resampling multinomial dan 24 posisi makro tetap |

M01–M05 memakai TF-IDF kata dan karakter. M06–M09 menggunakan pengode beku dan regresi logistik. M10 menyetel IndoBERT P2 dengan enam keluaran langsung. M11 menambahkan kueri tiap aspek dan gerbang lokal serta global. Dalam tabel utama M11 menggunakan E.

| Kode | Penanda aspek | Bobot latih | Koreksi polaritas |
| --- | --- | --- | --- |
| A | Tidak | Tidak | Tidak |
| B | Ya | Tidak | Tidak |
| C | Ya | Tidak | Ya |
| D | Ya | Ya | Tidak |
| E | Ya | Ya | Ya |

B dan C berbagi parameter, demikian pula D dan E. Seluruh frekuensi dihitung hanya dari target sah data latih pada tiap lipatan. Skor makro utama adalah rata-rata F1 pasangan dengan dukungan acuan. Dalam pemeriksaan tambahan macro24, pasangan tanpa acuan dan tanpa prediksi pada ulangan dihitung nol. Selisih kecil antarinterval mikro dapat terjadi karena urutan sampel ulang berbeda. Pemilihan varian setelah evaluasi bersifat eksploratif. Pembagian dilakukan per ulasan dan tidak menjamin pemisahan gerai atau waktu.

Waktu latih mencakup pembentukan fitur tanpa waktu muat awal. Waktu inferensi adalah median tiga pemrosesan seluruh data uji dibagi jumlah ulasan, dirata-ratakan antarlipatan. RAM adalah RSS proses, GPU adalah puncak alokasi tensor. CBI memakai bobot F1 mikro 0,7 ditambah tiga efisiensi berbobot 0,1 berdasarkan min–maks log(1+biaya). Komponen memori memakai jumlah puncak RAM dan GPU. Indeks berubah sesuai perangkat dan kumpulan pembanding. Variasi numerik GPU dan waktu eksekusi dapat terjadi.

## Menjelajahi dasbor Sela

Ketik ulasan atau pilih contoh, lalu gunakan tombol Analisis ulasan. M02 dijalankan di peramban. Pada komputer penelitian, M10 dan M11 dapat dipanggil dari layanan loopback Python. Setelan awal dasbor adalah M02. M11 di tabel peringkat menggunakan E. Angka evaluasi berasal dari data uji pada lima lipatan yang sama. Contoh pada formulir hanya untuk demonstrasi.

Tombol Aduk boba menggerakkan isi gelas. Klik gelas atau Putar 360° untuk melihat seluruh sisinya. Geser secara mendatar untuk memutar gelas. Ketika tombol putar mendapat fokus, panah kiri dan kanan memutar gelas dan Home mengembalikannya ke depan. Gerak berhenti saat bagian ini tidak terlihat atau pengguna mengaktifkan pengurangan gerak. Jika WebGL 2 tidak tersedia, halaman memakai gambar hasil render Blender.

| Tampilan | Cara menelusuri hasil |
|---|---|
| Kinerja | Pilih cakupan dan ukuran. Klik batang untuk melihat kelima lipatan atau jumlah kesalahan pada subkelompok. |
| Peta sentimen | Pilih satu dari 24 sel, lalu bandingkan jumlah acuan, prediksi, dan prediksi benar. |
| Pola kesalahan | Bandingkan model untuk aspek yang sama. Klik batang di sebelahnya untuk mengganti aspek. |
| Biaya komputasi | Bandingkan biaya dan F1, lalu ubah bobot F1 mikro dalam indeks CBI. |
| Eksperimen M11 | Periksa perubahan lima varian dan konsekuensinya pada kelas campuran. |
| Anotasi | Bandingkan alfa dengan proporsi tiga penilai yang sepakat penuh. |

Unduh CSV menyalin tabel yang sedang tampil sesuai penyaringan dan urutan. Teks yang diketik tidak dimasukkan ke berkas unduhan.

## Memperbarui dan menguji situs

Setelah langkah persiapan, halaman dilayani dari folder site. [Panduan Vercel](DEPLOY.md) dan [panduan Supabase](supabase/README.md) memuat cara menyiapkan layanan, migrasi, dan hak akses. Untuk memperbarui salinan angka dan bobot ringan, jalankan dari akar repositori dengan Node.js 24 dan pustaka Python penelitian.

~~~powershell
python scripts/seed_results.py
python scripts/verify_results.py
python scripts/export_svm.py "D:\data\anotasi.csv" --check
python scripts/test_site.py
~~~

Opsi --check membandingkan seluruh keputusan Python dengan JavaScript melalui aliran masukan lokal ke Node.js. Pada korpus ini 10.356 keputusan identik termasuk sel yang tidak dipakai pada evaluasi. Uji kesetaraan tersebut berbeda dari validasi silang. Skrip pengisian basis data hanya mengirim ringkasan jika dipanggil dengan --push dan variabel lingkungan terkait.

Untuk mengubah tampilan, sunting site/index.html, site/style.css, atau site/app.js. Kode sumber Three.js dan Apache ECharts ada di client. Bundel terkompilasi serta font DM Sans dan Fraunces dilayani dari situs sendiri. Lisensi aset ada di site/assets. Jalankan langkah berikut hanya untuk membangun ulang modul visual.

~~~powershell
$env:npm_config_cache = 'D:\cache\npm'
npm ci --prefix client
npm run build --prefix client
~~~

Blender 5.1 dapat meregenerasi objek dengan perintah berikut dari akar repositori. Ganti nama program dengan lokasi Blender jika diperlukan.

~~~powershell
blender -b --factory-startup -P scene/build_sela.py
Copy-Item -LiteralPath scene/sela.glb -Destination site/assets/sela.glb
~~~

## Eksperimen F hingga L

Analisis tambahan mengikuti lima lipatan utama. F menambahkan kontras label pada C, G memakai kerugian asimetris pada deteksi aspek, H memakai prototipe dari F, I menaksir ambang per pasangan dari validasi internal FI, J melatih F pada variasi bahasa untuk pasangan langka, dan K merata-ratakan logit F, G, dan J. L memakai usulan label sementara hanya pada data latih. Evaluasi setiap varian memakai 9.745 sel asli. Peringkat utama tetap sebelas model.

Jalankan eksperimen dasar lebih dahulu agar prediksi C dan E tersedia. Kode berikut memakai lokasi contoh. Salin berkas usulan yang telah divalidasi ke private/review.csv hanya di lingkungan penelitian. Berkas privat memuat review_id, aspect, proposed, evidence, reason, confidence, vote1, vote2, vote3, dan candidate. Untuk memvalidasi kembali, jalankan review_data.py dengan satu atau lebih CSV usulan. Jangan memasukkan CSV peninjauan atau keluaran per ulasan ke Git.

~~~powershell
$csv = 'D:\data\anotasi.csv'
python extend.py --csv $csv F G FI J
python extension_results.py --csv $csv --partial
python review_data.py --csv $csv 'D:\data\usulan.csv'
python extend.py --csv $csv L
python extension_results.py --csv $csv
python refit_extended.py --variant J --csv $csv
~~~

Untuk pengukuran baru, pilih folder penelitian yang bersih. Hasil per lipatan yang sudah ada dapat dipakai ulang untuk sumber yang sama. Opsi --partial hanya mencetak ringkasan varian yang tersedia. Pemrosesan lengkap memperbarui results/extensions.csv, results/extension_folds.csv, results/thresholds.csv, results/support_groups.csv, dan site/extensions.json. Interval 95% atas perubahan F1 makro memakai 5.000 sampel ulang berpasangan dari ulasan dan tidak mengoreksi pemilihan varian. Skor label langka memakai delapan pasangan dengan kurang dari 20 kemunculan. Berkas private/space_j memuat hasil pelatihan ulang penuh, terpisah dari pengukuran validasi silang.

## Batas distribusi

Data dan bobot pelatihan tidak disertakan. Jangan melakukan commit atas hasil inferensi per ulasan atau berkas dari folder private. Arsip publik menyertakan laporan agregat untuk pemeriksaan skor. Reproduksi pelatihan memerlukan data berizin dengan skema yang dijelaskan di atas.
