---
title: Sela AspectGate C
emoji: 🧋
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12"
short_description: Analisis sentimen enam aspek ulasan teh susu Indonesia
---

# Sela AspectGate C

Model menerima satu ulasan berbahasa Indonesia sepanjang 1 sampai 3.000 karakter. Model membaca hingga 128 token ulasan dan memprediksi keadaan enam aspek. Satu ulasan dapat menyebut lebih dari satu aspek.

Fungsi Gradio `/predict` menerima satu argumen teks dan menghasilkan objek JSON yang memuat `model` serta `predictions`. Status tiap aspek adalah `POSITIF`, `NEGATIF`, `NETRAL`, `CAMPURAN` atau `TIDAK_DISEBUT`. Hasil merupakan prediksi otomatis dan perlu ditinjau terutama pada label langka.

Gunakan contoh tanpa informasi pribadi. Aplikasi tidak mencatat isi ulasan ke berkas atau mengaktifkan umpan balik.
