# ❤️ Prediksi Penyakit Jantung — Pipeline CRISP-DM & Zero Data Leakage

Proyek Machine Learning end-to-end berbasis **CRISP-DM** dengan aplikasi **Streamlit** interaktif untuk memprediksi risiko penyakit jantung berdasarkan dataset Kaggle [**Heart Failure Prediction Dataset (fedesoriano)**](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction/data) — dirancang dengan jaminan **Zero Data Leakage** yang terverifikasi secara otomatis.

---

## ✨ Ringkasan Perbaikan Utama

1. **Zero Data Leakage Terverifikasi (7/7 Audit PASS):**
   - **Stratified Train-Test Split 80:20 di paling awal** (`734` Train / `184` Hold-out Test) sebelum menghitung statistik apa pun.
   - Seluruh sanitasi nilai `0 → NaN` (`ClinicalValueSanitizer`), imputasi median/modus, `StandardScaler`, dan `OneHotEncoder` dibungkus dalam satu `sklearn.pipeline.Pipeline` sehingga `fit` hanya terjadi pada fold latih di tiap iterasi 5-Fold Stratified CV.
   - **Seleksi model murni berbasis 5-Fold CV ROC-AUC pada `X_train`** (memperbaiki kebocoran seleksi berbasis `X_test` pada versi sebelumnya).
   - **Kalibrasi threshold skrining klinis** dihitung murni dari prediksi Out-of-Fold (OOF) `X_train`.
2. **Menghilangkan Training-Serving Skew:**
   - Pada versi sebelumnya, konversi `RestingBP = 0` dan `Cholesterol = 0` ke `NaN` dilakukan di luar `Pipeline`, sehingga `app.py` mengirim nilai `0` mentah ke model. Sekarang `ClinicalValueSanitizer` menjadi step pertama di dalam `model.pkl`.
3. **Komparasi 6 Keluarga Algoritma ML & Pengendalian Overfitting:**
   - Membandingkan **Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, SVM (RBF),** dan **K-Nearest Neighbors** (menggantikan versi lama yang hanya membandingkan 3 varian Random Forest dengan overfitting `Training Acc = 1.0000`).
   - Model terpilih via 5-Fold CV: **Gradient Boosting** (`CV ROC-AUC = 0.9315 ± 0.0262`, `Hold-Out Test ROC-AUC = 0.9313`, `Test Accuracy = 89.67%`, `Test F1 = 0.9082`, `Test Recall = 92.16%`, `Overfitting Gap = 0.65%`).
4. **Aplikasi Streamlit CRISP-DM Lengkap (6 Tahap + Ringkasan):**
   - Ringkasan Alur & Perbaikan Proyek
   - 1. Pemahaman Bisnis (*Business Understanding*)
   - 2. Pemahaman Data (*Data Understanding* & EDA Interaktif)
   - 3. Persiapan Data & Audit Anti-Data Leakage (*Data Preparation*)
   - 4. Proses Pemodelan (*Modeling* — 6 Algoritma + Eksperimen Class Imbalance In-Fold)
   - 5. Evaluasi Model (*Evaluation* — Overfitting, Confusion Matrix, ROC/PR/Kalibrasi, Threshold OOF, Permutation Importance, Error Analysis FN/FP)
   - 6. Simulasi Prediksi Pasien (Tunggal & Batch CSV)

---

## 📁 Struktur Proyek

```text
PPJ/
├── app.py                                              # Aplikasi Streamlit CRISP-DM lengkap
├── train.py                                            # Entrypoint pelatihan & audit anti-leakage
├── model.pkl                                           # Pipeline produksi terlatih (Gradient Boosting)
├── requirements.txt                                    # Daftar dependensi Python
├── src/
│   ├── metadata.py                                     # Metadata dataset Kaggle & kamus fitur klinis
│   ├── pipeline_utils.py                               # ClinicalValueSanitizer, preprocessor & verifikasi leakage
│   ├── training.py                                     # 5-Fold CV tuning, OOF threshold, evaluasi & ekspor artefak
│   └── charts.py                                       # Visualisasi interaktif Plotly
├── artifacts/
│   ├── training_report.json                            # Laporan metrik, kurva, & bukti audit anti-leakage
│   ├── model_comparison.csv                            # Tabel ringkas perbandingan 6 algoritma
│   └── test_predictions.csv                            # Prediksi Hold-Out Test Set untuk error analysis
├── tests/
│   └── test_leakage_and_pipeline.py                    # Pengujian otomatis zero data leakage & inference
└── kagglecolab/
    ├── heart.csv                                       # Dataset Heart Failure Prediction (918 baris)
    └── heart-project_prediksi_penyakit_jantung.ipynb   # Notebook Colab/Jupyter bebas data leakage
```

---

## 🚀 Cara Menjalankan

### 1. Instalasi Dependensi
```bash
# Untuk menjalankan aplikasi Streamlit (sama seperti Streamlit Community Cloud)
pip install -r requirements.txt

# (Opsional) Tambahan dependensi untuk menjalankan ulang train.py & notebook lokal
pip install -r requirements-dev.txt
```

### 2. Latih Ulang Model & Verifikasi Anti-Data Leakage (Opsional — `model.pkl` & `artifacts/` sudah tersedia)
```bash
python train.py
```

### 3. Jalankan Pengujian Otomatis Anti-Data Leakage & Kompatibilitas Cloud
```bash
python tests/test_leakage_and_pipeline.py
```

### 4. Jalankan Aplikasi Streamlit Secara Lokal
```bash
streamlit run app.py
```

---

## ☁️ Deploy ke Streamlit Community Cloud

Proyek ini telah dioptimalkan agar berjalan **tanpa error** di Streamlit Community Cloud (Linux / Python 3.11–3.13):

- **`requirements.txt` ramping & bebas konflik:** Hanya memuat 6 paket runtime yang dipakai `app.py` (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `plotly`, `joblib`) tanpa pustaka berat/konflik seperti `imbalanced-learn` atau `matplotlib`.
- **Self-Healing Model Loader:** Jika versi `scikit-learn`/`NumPy`/Python di Streamlit Cloud berbeda dari lokal sehingga `model.pkl` memicu `InconsistentVersionWarning` atau error *unpickling*, `app.py` otomatis membangun ulang *pipeline* `Gradient Boosting` yang identik secara deterministik murni dari `X_train` (734 baris, 0 data leakage) dalam < 0,3 detik.
- **Adaptif Versi Streamlit & Pandas:** Otomatis menyesuaikan parameter `width="stretch"` (Streamlit ≥ 1.50) vs `use_container_width=True` (Streamlit < 1.50), serta aman di Pandas 2.x maupun 3.x.

### Langkah Deploy di `share.streamlit.io`
1. Pastikan seluruh file proyek (`app.py`, `requirements.txt`, `.streamlit/config.toml`, `model.pkl`, `src/`, `artifacts/`, dan `kagglecolab/heart.csv`) sudah di-**commit** dan **push** ke repositori GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io/) → **Create app** → pilih repositori & branch (`main`).
3. Isi **Main file path:** `app.py`.
4. (Opsional) Di **Advanced settings**, pilih **Python 3.11** atau **Python 3.12**, lalu klik **Deploy**.

---

## ⚠️ Disclaimer Medis

Aplikasi dan model ini dikembangkan untuk tujuan pembelajaran, demonstrasi metodologi data science (*CRISP-DM*), dan skrining awal (*decision support*). Hasil prediksi **bukan merupakan diagnosis medis resmi** dan tidak menggantikan evaluasi dokter spesialis jantung.
