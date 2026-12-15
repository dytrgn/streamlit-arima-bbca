# Aplikasi Peramalan Saham BBCA dengan ARIMA (Box-Jenkins)

Aplikasi web interaktif berbasis **Streamlit** untuk menganalisis dan meramalkan harga penutupan saham BBCA menggunakan metode **Box-Jenkins ARIMA**. Seluruh perhitungan statistik dilakukan oleh modul murni Python `arima_core.py` secara dinamis dari data tanpa nilai yang di-hardcode.

> **Disclaimer:** Aplikasi ini dibuat untuk tujuan akademis dan edukasi, **bukan** merupakan rekomendasi atau saran investasi. Harga saham secara empiris mendekati proses *random walk*.

## Struktur Repositori

```text
.
├── app.py                     # Aplikasi utama Streamlit
├── arima_core.py              # Modul perhitungan Box-Jenkins ARIMA (salinan utuh)
├── data/
│   └── BBCA_Saham.xlsx        # Dataset bawaan saham BBCA
├── .streamlit/
│   └── config.toml            # Pengaturan tema & server
├── .python-version            # Target versi Python (3.11)
├── .gitignore
├── requirements.txt           # Dependensi aplikasi
└── README.md
```

## Menjalankan Secara Lokal

1. Pastikan Python **3.11** sudah terpasang.
2. Buat dan aktifkan virtual environment (disarankan):
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Pasang seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

## Langkah Deploy ke Streamlit Community Cloud

1. **Push ke GitHub**: Buat repositori baru di GitHub dan unggah seluruh isi folder proyek ini (termasuk folder `data/` dan `.streamlit/`).
2. **Buka Streamlit Community Cloud**: Kunjungi [share.streamlit.io](https://share.streamlit.io) lalu masuk menggunakan akun GitHub Anda.
3. **Buat Aplikasi Baru**: Klik **New app**, pilih repositori dan branch (misalnya `main`).
4. **Atur Main File Path**: Isi **Main file path** dengan `app.py`.
5. **Atur Versi Python**: Buka **Advanced settings** dan pilih **Python version = 3.11**.
6. **Deploy**: Klik tombol **Deploy!** dan tunggu proses instalasi dependensi selesai.

## Cara Memperbarui Aplikasi

Cukup lakukan perubahan pada kode secara lokal, lalu `git add`, `git commit`, dan `git push` ke branch yang terhubung. Streamlit Community Cloud akan otomatis mendeteksi commit terbaru dan memuat ulang aplikasi.

## Mengatasi Error Umum

- **`ModuleNotFoundError: No module named 'openpyxl'`**: Pastikan `openpyxl` tercantum di `requirements.txt` dan lakukan *Reboot app* dari menu Manage app.
- **File Excel gagal dibaca**: Pastikan file unggahan berformat `.xlsx` (bukan `.xls` atau `.csv`) dan memiliki kolom `Date` serta `Close` pada sheet pertama.
- **Performa / Memori**: Pipeline di-cache dengan `@st.cache_data` sehingga hanya dihitung ulang ketika data atau parameter `Config` berubah. Seluruh komputasi selesai dalam sekitar 1–2 detik, jauh di bawah batas 30 detik dan hemat memori di bawah batas 1 GB Community Cloud.
