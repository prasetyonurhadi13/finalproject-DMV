# Dashboard Segmentasi Nasabah Kartu Kredit

Dashboard Streamlit untuk Final Project Data Mining dan Visualisasi (K-Means, K=4).

## Isi repository

    app.py
    requirements.txt
    .streamlit/config.toml
    README.md

Dataset tidak perlu diunggah. Aplikasi mengambilnya otomatis dari salinan publik
(github.com/CSML1000-Winter2021-GroupA/credit-card-clustering, commit tetap).
Jika ada `DATASET_FP_DMV.csv` di folder yang sama, file itu yang dipakai.

## Deploy ke Streamlit Community Cloud

1. Buat repository baru di GitHub, unggah semua file di atas.
2. Buka https://share.streamlit.io, masuk dengan GitHub, pilih **Create app**.
3. Pilih repository, branch `main`, main file `app.py`.
4. Di **Advanced settings**, pilih Python 3.12 atau lebih baru.
5. Klik **Deploy**.

## Menjalankan di komputer

    pip install -r requirements.txt
    streamlit run app.py
