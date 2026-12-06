# CarRisk Dashboard — Deploy Gratis

Dashboard Streamlit untuk penelitian klasifikasi tingkat risiko mobil bekas.

## Fitur
- Ringkasan penelitian dan metrik utama.
- Eksplorasi dataset: audit, distribusi label, dan pembagian data.
- Evaluasi lima model: Decision Tree, Random Forest, BiLSTM, IndoBERT Full Fine-Tuning, dan IndoBERT + LoRA.
- Prediksi teks iklan secara langsung menggunakan Random Forest.
- Model dimuat satu kali di server menggunakan `st.cache_resource`; pengunjung tidak perlu menjalankan notebook atau mengunggah model setiap kali membuka dashboard.

## Struktur repository

```text
CarRisk_Dashboard_GitHub/
├── app.py
├── requirements.txt
├── README.md
└── models/
    ├── README.md
    └── best_RandomForest.joblib   # tambahkan file model sebelum prediksi online aktif
```

## Penting: file model belum disertakan

Folder sumber yang tersedia saat pembuatan paket belum berisi `best_RandomForest.joblib` dan dataset Excel. Karena itu:
- halaman Ringkasan, Eksplorasi Data, Evaluasi Model, dan Tentang dapat langsung berjalan;
- halaman Prediksi Risiko akan aktif setelah file `models/best_RandomForest.joblib` ditambahkan.

Model harus merupakan pipeline yang sesuai dengan eksperimen Random Forest: normalisasi teks, CountVectorizer N-Gram (1–2), dan RandomForestClassifier. Gunakan model hasil training yang benar, jangan membuat file model kosong atau placeholder.

### Membuat file model

1. Siapkan dataset `Dataset 13000 Mobil Bekas Labeling.xlsx`.
2. Jalankan skrip training Random Forest dari paket penelitian dengan environment Python yang sesuai.
3. Ambil file `models/best_RandomForest.joblib` hasil training.
4. Letakkan file tersebut ke folder `models/` pada repository ini.

Jangan mengunggah dataset mentah ke repository publik jika tidak memiliki izin untuk membagikannya.

## Deploy ke Streamlit Community Cloud (gratis)

1. Buat repository GitHub. Untuk demo publik, repository boleh dibuat public; Streamlit Community Cloud juga mendukung private repository yang diotorisasi.
2. Upload `app.py`, `requirements.txt`, `README.md`, dan folder `models/` (termasuk model jika sudah tersedia).
3. Buka https://share.streamlit.io/ dan masuk menggunakan akun GitHub.
4. Pilih **Create app**.
5. Pilih repository, branch `main`, dan file utama `app.py`.
6. Klik **Deploy**. Setelah proses selesai, Streamlit memberikan URL `*.streamlit.app`.
7. Bagikan URL itu. Pengunjung cukup membuka browser; mereka tidak perlu menginstal Python, menjalankan notebook, atau menjalankan perintah `streamlit run`.

Setiap perubahan yang di-push ke GitHub akan memicu pembaruan aplikasi secara otomatis.

## Catatan paket gratis

- Streamlit Community Cloud gratis, tetapi aplikasi yang tidak mendapat traffic selama 12 jam akan tidur. Pengunjung dapat membangunkannya kembali saat membuka link.
- Server gratis memiliki batas CPU/RAM. Pipeline Random Forest dipilih untuk prediksi langsung karena lebih ringan dibanding memuat IndoBERT + LoRA sebagai model inference.
- Notebook training tidak dijalankan saat pengunjung membuka dashboard. Training dilakukan satu kali sebelumnya; server hanya memuat file model yang sudah jadi.
- Versi `scikit-learn` dan `joblib` saat menyimpan model sebaiknya sama dengan versi di `requirements.txt`. Jika berbeda, lakukan training ulang di environment yang cocok atau sesuaikan dependency deployment.

## Sumber angka
- Dataset dan hasil evaluasi model: Laporan_Klasifikasi_Risiko_Mobil_Bekas_Revisi_Final.
- Hasil IndoBERT + LoRA: output notebook eksperimen LoRA, test set 2.236 data.
