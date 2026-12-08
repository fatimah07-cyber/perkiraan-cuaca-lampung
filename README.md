# Perkiraan Cuaca Lampung Selatan dan Bandar Lampung

Aplikasi analisis meteorologi komputasional berbasis **Python & Streamlit** yang mengolah data prakiraan dari API Terbuka BMKG menjadi parameter meteorologi turunan menggunakan paradigma **Object-Oriented Programming (OOP)** serta pustaka `numpy`, `scipy`, `matplotlib`, dan `pandas`.

## Fitur Utama
- **Prakiraan Per Jam & Ikon Visual:** Rekonstruksi kurva kontinu per jam menggunakan `scipy.interpolate.CubicSpline` lengkap dengan indikator visual cuaca.
- **Smart Weather Notes:** Rekomendasi otomatis terkait jadwal hujan/payung, perbandingan suhu terasa (*Heat Index*) vs suhu aktual, serta jendela sinar matahari optimal.
- **Analisis Musim Hujan & Radiasi:** Klasifikasi intensitas hujan, estimasi probabilitas hujan, estimasi Indeks UV berbasis elevasi surya & faktor awan Kasten-Czeplak, serta integrasi numerik (`scipy.integrate.trapezoid`).
- **Komparasi 8 Titik Wilayah:** Mencakup 4 titik di Lampung Selatan (Area ITERA/Way Huwi, Kalianda, Natar, Bakauheni) dan 4 titik di Bandar Lampung (Korpri Raya, Tanjung Senang, Perumnas Way Halim, Kedaton).

## Cara Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py