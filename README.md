# Prediksi Risiko Kematian Neonatal Menggunakan Machine Learning

## Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning untuk menganalisis dan memprediksi risiko kematian neonatal berdasarkan karakteristik ibu dan bayi.

Penelitian ini menggunakan pendekatan **Supervised Learning** untuk memprediksi luaran neonatal dan **Unsupervised Learning** untuk mengelompokkan bayi berdasarkan kemiripan karakteristiknya.

Proyek ini dikembangkan sebagai bagian dari tugas mata kuliah Pembelajaran Mesin, Fakultas Ilmu Komputer, Universitas Sriwijaya, 2026.

## Tujuan

1. Menganalisis karakteristik data neonatal.
2. Menerapkan algoritma Machine Learning untuk prediksi luaran neonatal.
3. Membandingkan performa beberapa algoritma klasifikasi.
4. Melakukan pengelompokan data menggunakan K-Means.
5. Mengembangkan dashboard untuk menampilkan hasil analisis dan prediksi.

## Dataset

Dataset terdiri dari 500 catatan bayi dengan delapan variabel, yaitu:

- Birth_Weight_kg
- Gestational_Age_weeks
- Maternal_Age_years
- Antenatal_Visits
- Delivery_Complications
- Place_of_Delivery
- Breastfeeding_Initiation_hrs
- Neonatal_Outcome

Dataset memiliki dua kelas luaran, yaitu Alive dan Died.

## Metode yang Digunakan

### 1. Preprocessing
- Pemeriksaan data kosong dan duplikasi.
- Stratified train-test split (80:20).
- One-Hot Encoding.
- StandardScaler.
- SMOTE pada data training.

### 2. Supervised Learning
Algoritma yang digunakan:
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Naive Bayes

### 3. Unsupervised Learning
- K-Means Clustering
- Evaluasi menggunakan Silhouette Score dan Davies-Bouldin Index.

### 4. Evaluasi Model
Evaluasi klasifikasi menggunakan:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

## Dashboard

Proyek dilengkapi dashboard berbasis Streamlit dengan empat bagian utama:

1. Summary
2. Tren Risiko
3. Cluster Risk
4. Prediksi dan Rekomendasi

## Teknologi

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- Streamlit

## Struktur Repository

- `dataset/` — Dataset yang digunakan.
- `notebooks/` — Notebook analisis dan perhitungan manual.
- `src/` — Implementasi preprocessing, modeling, clustering, dan evaluasi.
- `dashboard/` — Source code dashboard.
- `screenshots/` — Dokumentasi tampilan dashboard.
- `docs/` — Laporan proyek.

## Cara Menjalankan

1. Clone repository:

   ```bash
   git clone URL_REPOSITORY
   ```

2. Masuk ke folder proyek:

   ```bash
   cd prediksi-risiko-kematian-neonatal
   ```

3. Instal dependensi:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan dashboard:

   ```bash
   streamlit run dashboard/app.py
   ```

## Anggota Kelompok 5

- Agna
- Iqbal
- Fhanus
- Nayla
- Revania
- Zikri

## Disclaimer

Proyek ini merupakan prototipe akademik untuk pembelajaran dan analisis data. Hasil prediksi bukan diagnosis medis dan tidak dimaksudkan sebagai pengganti penilaian tenaga kesehatan. Dataset dan hasil eksperimen memerlukan validasi lebih lanjut menggunakan data klinis nyata sebelum dapat diterapkan dalam konteks pelayanan kesehatan.
