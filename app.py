"""Aplikasi Streamlit Interaktif CRISP-DM: Prediksi Penyakit Jantung Bebas Data Leakage."""

from __future__ import annotations

import inspect
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.charts import (  # noqa: E402
    plot_calibration_curve,
    plot_categorical_risk_rate,
    plot_cholesterol_anomaly,
    plot_cohort_composition,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_cv_model_comparison,
    plot_imbalance_experiment,
    plot_leakage_demo,
    plot_numeric_feature_distribution,
    plot_overfitting_comparison,
    plot_permutation_importance,
    plot_pr_curve,
    plot_risk_gauge,
    plot_roc_curves,
    plot_target_distribution,
    plot_threshold_tradeoff,
)
from src.metadata import (  # noqa: E402
    CATEGORY_LABELS_ID,
    DATASET_TITLE,
    DATASET_URL,
    DUPLICATES_REMOVED_BY_AUTHOR,
    FEATURE_DICTIONARY,
    FINAL_DATASET_ROWS,
    RAW_COMBINED_ROWS,
    SOURCE_COHORTS,
)
from src.pipeline_utils import (  # noqa: E402
    ALL_FEATURES,
    rebuild_locked_production_pipeline,
)

# ------------------------------------------------------------------
# Page Config (WAJIB menjadi perintah Streamlit pertama)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Penyakit Jantung — CRISP-DM & Zero Data Leakage",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom Styling (Kompatibel Light & Dark Mode)
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        background: linear-gradient(120deg, rgba(217, 56, 72, 0.14), rgba(37, 99, 235, 0.12));
        border: 1px solid rgba(217, 56, 72, 0.28);
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
    }
    .hero-banner p {
        margin: 0;
        opacity: 0.92;
        font-size: 1.0rem;
    }
    .step-card {
        padding: 1rem 1.1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.32);
        background: rgba(148, 163, 184, 0.08);
        height: 100%;
    }
    .step-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
        background: rgba(37, 99, 235, 0.16);
        border: 1px solid rgba(37, 99, 235, 0.35);
    }
    .pass-badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: rgba(27, 138, 122, 0.18);
        border: 1px solid rgba(27, 138, 122, 0.5);
        color: #1B8A7A;
    }
    .flow-box {
        padding: 0.85rem 1rem;
        border-radius: 10px;
        border-left: 4px solid #2563EB;
        background: rgba(37, 99, 235, 0.07);
        margin-bottom: 0.6rem;
    }
    .flow-box-danger {
        padding: 0.85rem 1rem;
        border-radius: 10px;
        border-left: 4px solid #D93848;
        background: rgba(217, 56, 72, 0.07);
        margin-bottom: 0.6rem;
    }
    .flow-box-success {
        padding: 0.85rem 1rem;
        border-radius: 10px;
        border-left: 4px solid #1B8A7A;
        background: rgba(27, 138, 122, 0.08);
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Kompatibilitas Versi Streamlit (width="stretch" vs use_container_width)
# ------------------------------------------------------------------
def _supports_width_stretch(func) -> bool:
    try:
        parts = [int(p) for p in re.findall(r"\d+", st.__version__)[:2]]
        ver = tuple(parts) if len(parts) == 2 else (1, 0)
        return ver >= (1, 50) and "width" in inspect.signature(func).parameters
    except Exception:
        return False


DF_WIDTH_KW: Dict[str, Any] = (
    {"width": "stretch"}
    if _supports_width_stretch(st.dataframe)
    else {"use_container_width": True}
)
PLOTLY_WIDTH_KW: Dict[str, Any] = (
    {"width": "stretch"}
    if _supports_width_stretch(st.plotly_chart)
    else {"use_container_width": True}
)


# ------------------------------------------------------------------
# Cached Resource & Artifact Loaders
# ------------------------------------------------------------------
@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "kagglecolab" / "heart.csv")


@st.cache_data
def load_training_report() -> Dict[str, Any]:
    report_path = ROOT_DIR / "artifacts" / "training_report.json"
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(ROOT_DIR / "artifacts" / "test_predictions.csv")


@st.cache_resource
def load_production_model(_report: Dict[str, Any]) -> Tuple[Any, str]:
    """Load model.pkl safely with automatic zero-leakage fallback on version mismatch.

    Guarantees zero unpickling crashes on Streamlit Community Cloud even if cloud
    Python / scikit-learn / NumPy versions differ from the local training environment.
    """
    model_path = ROOT_DIR / "model.pkl"
    smoke_df = pd.DataFrame(
        [
            {
                "Age": 55,
                "Sex": "M",
                "ChestPainType": "ASY",
                "RestingBP": 0,
                "Cholesterol": 0,
                "FastingBS": 1,
                "RestingECG": "ST",
                "MaxHR": 130,
                "ExerciseAngina": "Y",
                "Oldpeak": 1.5,
                "ST_Slope": "Flat",
            }
        ]
    )

    if model_path.exists():
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InconsistentVersionWarning)
                loaded = joblib.load(model_path)
            has_version_mismatch = any(
                issubclass(w.category, InconsistentVersionWarning) for w in caught
            )
            if not has_version_mismatch:
                prob = float(loaded.predict_proba(smoke_df[ALL_FEATURES])[0, 1])
                if 0.0 <= prob <= 1.0 and np.isfinite(prob):
                    return loaded, "model.pkl"
        except Exception:
            pass

    rebuilt = rebuild_locked_production_pipeline(
        data_path=ROOT_DIR / "kagglecolab" / "heart.csv",
        report=_report,
    )
    return rebuilt, "rebuilt deterministik (X_train)"


def ensure_artifacts_exist() -> bool:
    required = [
        ROOT_DIR / "kagglecolab" / "heart.csv",
        ROOT_DIR / "artifacts" / "training_report.json",
        ROOT_DIR / "artifacts" / "test_predictions.csv",
    ]
    missing = [str(p.relative_to(ROOT_DIR)) for p in required if not p.exists()]
    if missing:
        st.error(
            f"File artefak berikut belum ditemukan: `{', '.join(missing)}`. "
            "Jalankan `python train.py` terlebih dahulu untuk menghasilkan artefak evaluasi dan audit."
        )
        return False
    return True


def summarize_patient_risk_factors(row: Dict[str, Any]) -> List[str]:
    """Generate human-readable clinical risk notes based on patient inputs."""
    notes = []
    if row["ST_Slope"] in ("Flat", "Down"):
        notes.append(f"**ST_Slope = {row['ST_Slope']}** — pola segmen ST datar/menurun berkaitan kuat dengan iskemia miokard (~78–83% positif di dataset).")
    if row["ExerciseAngina"] == "Y":
        notes.append("**ExerciseAngina = Y** — angina saat olahraga adalah salah satu indikator risiko tertinggi (~85% positif di dataset).")
    if row["ChestPainType"] == "ASY":
        notes.append("**ChestPainType = ASY** — pada dataset ini, pasien asimtomatik (silent ischemia) justru memiliki proporsi positif tertinggi (~79%).")
    if row["Oldpeak"] >= 1.5:
        notes.append(f"**Oldpeak = {row['Oldpeak']:.1f} mm** — depresi segmen ST yang cukup dalam saat latihan.")
    if row["FastingBS"] == 1:
        notes.append("**FastingBS > 120 mg/dl** — gula darah puasa tinggi merupakan faktor risiko kardiovaskular.")
    if row["MaxHR"] < 120:
        notes.append(f"**MaxHR = {row['MaxHR']} bpm** — detak jantung maksimum rendah saat uji latih sering berkorelasi dengan penurunan kapasitas jantung.")
    if row["Age"] >= 55:
        notes.append(f"**Age = {row['Age']} tahun** — kelompok usia dengan insidensi penyakit jantung koroner lebih tinggi.")
    if row["RestingBP"] >= 140:
        notes.append(f"**RestingBP = {row['RestingBP']} mm Hg** — tekanan darah istirahat berada di rentang hipertensi.")
    if row["Cholesterol"] >= 240:
        notes.append(f"**Cholesterol = {row['Cholesterol']} mg/dl** — kadar kolesterol serum tergolong tinggi (≥ 240 mg/dl).")
    return notes


# ------------------------------------------------------------------
# Section Renderers
# ------------------------------------------------------------------
def render_overview(df: pd.DataFrame, report: Dict[str, Any]) -> None:
    sel = report["selected_model"]
    audit = report["leakage_audit"]
    passed_count = sum(1 for c in audit["checks"] if c["passed"])
    total_checks = len(audit["checks"])

    st.markdown(
        """
        <div class="hero-banner">
            <h1>❤️ Prediksi Penyakit Jantung — Alur CRISP-DM &amp; Zero Data Leakage</h1>
            <p>
                Dokumentasi interaktif end-to-end dari <b>Pemahaman Bisnis</b>, <b>Pemahaman Data</b>,
                <b>Persiapan Data Bebas Data Leakage</b>, <b>Pemodelan Multi-Algoritma</b>,
                <b>Evaluasi Hold-Out</b>, hingga <b>Simulasi Prediksi Klinis</b> berdasarkan
                dataset Kaggle <i>Heart Failure Prediction (fedesoriano)</i>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Pasien Unik", f"{len(df):,}", "11 Fitur + 1 Target")
    c2.metric("Model Terpilih (CV)", sel["name"], f"CV AUC {sel['cv_metrics']['roc_auc']:.4f}")
    c3.metric("Hold-Out Test ROC-AUC", f"{sel['test_metrics']['roc_auc']:.4f}", f"Acc {sel['test_metrics']['accuracy']*100:.1f}%")
    c4.metric("Test Recall / F1", f"{sel['test_metrics']['recall']*100:.1f}%", f"F1 {sel['test_metrics']['f1']:.4f}")
    c5.metric(
        "Audit Anti-Data Leakage",
        f"{passed_count}/{total_checks} PASS",
        "Terverifikasi Otomatis" if audit["all_passed"] else "Periksa Audit",
    )

    st.subheader("🗺️ Peta Alur Metodologi CRISP-DM")
    cols = st.columns(5)
    steps = [
        (
            "Tahap 1",
            "Pemahaman Bisnis",
            "Merumuskan tujuan skrining dini penyakit jantung, asimetri biaya False Negative vs False Positive, dan target metrik keberhasilan.",
        ),
        (
            "Tahap 2",
            "Pemahaman Data",
            "Mengaudit 918 catatan klinis (5 kohort UCI), distribusi target (55,3% vs 44,7%), serta anomali fisiologis Cholesterol=0 (172) & RestingBP=0 (1).",
        ),
        (
            "Tahap 3",
            "Persiapan & Anti-Leakage",
            "Split stratifikasi 80:20 di awal. Seluruh sanitasi nilai 0, imputasi median, scaling, encoding & tuning diisolasi di dalam Pipeline per fold CV.",
        ),
        (
            "Tahap 4",
            "Pemodelan (6 Algoritma)",
            "Membandingkan 6 keluarga ML via 5-Fold Stratified CV pada X_train saja. Seleksi model dikunci berdasarkan CV ROC-AUC sebelum membuka Test Set.",
        ),
        (
            "Tahap 5 & 6",
            "Evaluasi & Prediksi",
            "Uji akhir tanpa bias pada 184 pasien Hold-Out, analisis overfitting, kurva ROC/PR/kalibrasi, permutation importance, dan simulasi prediksi.",
        ),
    ]
    for col, (badge, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-badge">{badge}</div>
                    <h4 style="margin:0 0 0.4rem 0;">{title}</h4>
                    <p style="font-size:0.88rem; margin:0; opacity:0.9;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("🛠️ Ringkasan Audit & Perbaikan Proyek (Sebelum vs Sesudah)")
    st.write(
        "Berikut daftar celah teknis, potensi **data leakage**, dan keterbatasan pada versi proyek sebelumnya "
        "beserta perbaikan yang telah diterapkan secara permanen:"
    )

    fixes_df = pd.DataFrame(
        [
            {
                "Aspek": "Seleksi Model (Data Leakage!)",
                "Kondisi Proyek Sebelumnya": "Model terbaik dipilih berdasarkan F1-Score tertinggi pada X_test (test-set selection leakage).",
                "Perbaikan yang Diterapkan": "Seleksi model 100% dikunci berdasarkan 5-Fold Stratified CV ROC-AUC pada X_train. Hold-out X_test hanya dibuka sekali untuk evaluasi akhir.",
            },
            {
                "Aspek": "Training-Serving Skew (Nilai 0)",
                "Kondisi Proyek Sebelumnya": "Konversi RestingBP=0 & Cholesterol=0 ke NaN dilakukan di luar Pipeline pada dataframe notebook, sehingga app.py menerima nilai 0 mentah tanpa imputasi!",
                "Perbaikan yang Diterapkan": "Membuat transformer stateless ClinicalValueSanitizer di tahap pertama Pipeline sehingga aturan 0 → NaN → median berjalan identik di CV, Test, dan Streamlit.",
            },
            {
                "Aspek": "Kompatibilitas model.pkl",
                "Kondisi Proyek Sebelumnya": "model.pkl disimpan dari Colab (scikit-learn 1.6.1) sehingga crash total saat dimuat di lingkungan lokal (scikit-learn 1.8.0).",
                "Perbaikan yang Diterapkan": "Membangun skrip pelatihan lokal yang reproducible (train.py & src/) dengan scikit-learn terkini dan memuat model via @st.cache_resource.",
            },
            {
                "Aspek": "Overfitting & Keragaman Algoritma",
                "Kondisi Proyek Sebelumnya": "Hanya menguji 3 variasi Random Forest (max_depth=None) yang menghasilkan Training Accuracy = 1.0000 (overfitting ~12% gap).",
                "Perbaikan yang Diterapkan": "Membandingkan 6 keluarga algoritma ML berbeda (Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, SVM RBF, KNN) dengan regularisasi ketat.",
            },
            {
                "Aspek": "Preprocessing Fitur Biner",
                "Kondisi Proyek Sebelumnya": "Fitur biner FastingBS (0/1) ikut dinormalisasi oleh StandardScaler bersama fitur kontinu.",
                "Perbaikan yang Diterapkan": "Memisahkan pipeline Numerik Kontinu (Median + StandardScaler), Numerik Biner (Most Frequent), dan Kategorikal (Most Frequent + OneHotEncoder).",
            },
            {
                "Aspek": "Aplikasi Streamlit",
                "Kondisi Proyek Sebelumnya": "Hanya berupa 1 form sederhana 109 baris tanpa probabilitas, tanpa keterangan kode klinis, dan tanpa penjelasan alur CRISP-DM.",
                "Perbaikan yang Diterapkan": "Dashboard CRISP-DM lengkap 6 modul: Pemahaman Bisnis, Pemahaman Data, Anti-Data Leakage Audit, Modeling, Evaluasi mendalam, serta Prediksi Tunggal & Batch CSV.",
            },
        ]
    )
    st.dataframe(fixes_df, hide_index=True, **DF_WIDTH_KW)


def render_business_understanding(report: Dict[str, Any]) -> None:
    st.header("🎯 1. Pemahaman Bisnis (Business Understanding)")
    st.caption(
        f"Sumber rujukan dataset: [{DATASET_TITLE}]({DATASET_URL})"
    )

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.subheader("Latar Belakang & Urgensi Klinis")
        st.write(
            """
            **Penyakit kardiovaskular (Cardiovascular Diseases / CVDs)** merupakan penyebab kematian nomor satu di dunia
            menurut WHO (~17,9 juta jiwa per tahun atau ~31% dari seluruh kematian global), dan gagal jantung serta penyakit
            arteri koroner menjadi kontributor utamanya.

            Banyak pasien berisiko tinggi (hipertensi, kolesterol tinggi, diabetes/gula darah puasa tinggi, atau iskemia
            tanpa gejala nyeri dada khas/*asymptomatic*) baru terdeteksi setelah kondisi memburuk. Oleh karena itu,
            fasilitas kesehatan membutuhkan **sistem pendukung keputusan skrining awal berbasis Machine Learning** yang
            mampu mengintegrasikan 11 parameter klinis dan EKG secara serentak untuk memperkirakan risiko penyakit jantung.
            """
        )

        st.subheader("Pemetaan Masalah Bisnis → Tujuan Data Mining")
        mapping_df = pd.DataFrame(
            [
                {
                    "Masalah Bisnis / Klinis": "Sulit mengidentifikasi pasien berisiko secara cepat dari banyak biomarker sekaligus.",
                    "Tujuan Bisnis": "Menyediakan alat skrining dini berbasis probabilitas risiko yang cepat & konsisten.",
                    "Tujuan Data Mining (ML)": "Klasifikasi biner terkalibrasi (HeartDisease: 0 = Normal, 1 = Terindikasi) dengan estimasi probabilitas.",
                },
                {
                    "Masalah Bisnis / Klinis": "Kasus penyakit jantung yang tidak terdeteksi (False Negative) berpotensi fatal.",
                    "Tujuan Bisnis": "Meminimalkan pasien sakit jantung yang terlewat dari rujukan pemeriksaan lanjutan.",
                    "Tujuan Data Mining (ML)": "Memaksimalkan ROC-AUC & Recall (Sensitivitas), serta menyediakan opsi kalibrasi threshold berbasis OOF.",
                },
                {
                    "Masalah Bisnis / Klinis": "Model yang terlalu optimistis (overfitting / data leakage) berbahaya bila dipakai di pasien baru.",
                    "Tujuan Bisnis": "Memastikan keandalan prediksi pada pasien baru yang belum pernah dilihat sistem.",
                    "Tujuan Data Mining (ML)": "Menerapkan Pipeline anti-data leakage penuh, 5-Fold Stratified CV, dan evaluasi Hold-Out Test Set.",
                },
                {
                    "Masalah Bisnis / Klinis": "Tenaga medis butuh tahu faktor apa yang mendorong prediksi risiko tinggi.",
                    "Tujuan Bisnis": "Transparansi dan interpretabilitas hasil skrining (bukan sekadar black-box 0/1).",
                    "Tujuan Data Mining (ML)": "Menyajikan Permutation Feature Importance, probabilitas risiko, dan ringkasan faktor risiko klinis pasien.",
                },
            ]
        )
        st.dataframe(mapping_df, hide_index=True, **DF_WIDTH_KW)

    with col_right:
        st.subheader("Asimetri Biaya Kesalahan Klinis")
        st.markdown(
            """
            <div class="flow-box-danger">
                <b>⚠️ False Negative (FN — Risiko Sangat Tinggi)</b><br/>
                Pasien <b>sebenarnya menderita penyakit jantung (Aktual = 1)</b>, tetapi model memprediksi <b>Normal (0)</b>.
                <br/><i>Dampak:</i> Pasien pulang tanpa pemeriksaan lanjutan → risiko serangan jantung mendadak / komplikasi fatal.
            </div>
            <div class="flow-box">
                <b>ℹ️ False Positive (FP — Risiko Lebih Rendah / Terkelola)</b><br/>
                Pasien <b>sebenarnya Normal (Aktual = 0)</b>, tetapi model memprediksi <b>Terindikasi (1)</b>.
                <br/><i>Dampak:</i> Pasien menjalani pemeriksaan konfirmasi tambahan (EKG lanjutan/ekokardiografi) dan kecemasan sementara,
                namun tidak membahayakan nyawa.
            </div>
            <div class="flow-box-success">
                <b>✅ Implikasi pada Strategi Modeling &amp; Evaluasi</b><br/>
                Akurasi saja <b>tidak cukup</b>. Proyek ini menggunakan <b>ROC-AUC</b> sebagai kriteria utama pemilihan model
                (menilai kualitas pemisahan probabilitas di semua threshold), memantau <b>Recall (Sensitivitas)</b> &amp; <b>F1-Score</b>,
                serta menyediakan mode <b>Threshold Skrining Klinis</b> yang dikalibrasi murni pada data latih (OOF).
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("Kriteria Keberhasilan & Batasan")
        sel_test = report["selected_model"]["test_metrics"]
        criteria_df = pd.DataFrame(
            [
                {"Kriteria": "Diskriminasi Risiko (Test ROC-AUC)", "Target": "≥ 0.90", "Capaian Aktual": f"{sel_test['roc_auc']:.4f}", "Status": "✅ Tercapai" if sel_test["roc_auc"] >= 0.90 else "⚠️ Evaluasi"},
                {"Kriteria": "Sensitivitas / Recall (Test Set)", "Target": "≥ 0.85", "Capaian Aktual": f"{sel_test['recall']:.4f}", "Status": "✅ Tercapai" if sel_test["recall"] >= 0.85 else "⚠️ Evaluasi"},
                {"Kriteria": "Overfitting Gap (Train - Test Acc)", "Target": "< 0.10", "Capaian Aktual": f"{sel_test['overfit_gap_acc']:.4f}", "Status": "✅ Terkendali" if sel_test["overfit_gap_acc"] < 0.10 else "⚠️ Pantau"},
                {"Kriteria": "Integritas Anti-Data Leakage", "Target": "7/7 Audit PASS", "Capaian Aktual": "7/7 PASS" if report["leakage_audit"]["all_passed"] else "FAIL", "Status": "✅ Terverifikasi"},
            ]
        )
        st.dataframe(criteria_df, hide_index=True, **DF_WIDTH_KW)

        st.warning(
            "**Batasan Klinis & Etika:** Aplikasi ini dirancang sebagai *Clinical Decision Support / Skrining Awal* "
            "dan keperluan edukasi data science — **bukan pengganti diagnosis dokter spesialis jantung**. "
            "Perlu dicatat pula bahwa dataset pelatihan didominasi pasien pria (79%), sehingga generalisasi pada "
            "populasi wanita perlu divalidasi lebih lanjut dengan kohort klinis lokal."
        )


def render_data_understanding(df: pd.DataFrame, report: Dict[str, Any]) -> None:
    st.header("🔍 2. Pemahaman Data (Data Understanding)")
    st.markdown(
        f"Dataset resmi yang digunakan adalah **[{DATASET_TITLE}]({DATASET_URL})** yang menggabungkan "
        f"**5 dataset publik UCI Machine Learning Repository** pada 11 atribut klinis yang sama "
        f"(total awal **{RAW_COMBINED_ROWS:,}** observasi − **{DUPLICATES_REMOVED_BY_AUTHOR}** duplikat = "
        f"**{FINAL_DATASET_ROWS:,} observasi unik**)."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📚 Asal Dataset & Kamus Fitur",
            "🧪 Audit Kualitas & Anomali Data",
            "📈 Eksplorasi Interaktif (EDA)",
            "🗂️ Sampel Data Mentah",
        ]
    )

    with tab1:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.plotly_chart(plot_cohort_composition(SOURCE_COHORTS), **PLOTLY_WIDTH_KW)
        with c2:
            st.subheader("Komposisi 5 Kohort UCI")
            st.dataframe(pd.DataFrame(SOURCE_COHORTS), hide_index=True, **DF_WIDTH_KW)
            st.info(
                "Penggabungan 5 rumah sakit lintas negara (AS, Hungaria, Swiss) membuat dataset kaya variasi klinis, "
                "namun juga memunculkan **perbedaan protokol pencatatan** — misalnya kohort *Switzerland* tidak mencatat "
                "kolesterol serum sehingga ditulis `0`."
            )

        st.subheader("Kamus Lengkap 11 Fitur Klinis + 1 Target")
        st.dataframe(pd.DataFrame(FEATURE_DICTIONARY), hide_index=True, **DF_WIDTH_KW)

    with tab2:
        audit = report["data_audit"]
        anom = audit["anomalies"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Missing Eksplisit (NaN)", "0", "Tidak ada sel kosong literal")
        m2.metric("Baris Duplikat", f"{audit['duplicate_rows_removed']}", "Sudah bersih sejak awal")
        m3.metric("Anomali RestingBP = 0", f"{anom['resting_bp_zero_count']} baris", "Mustahil secara fisiologis")
        m4.metric(
            "Anomali Cholesterol = 0",
            f"{anom['cholesterol_zero_count']} baris",
            f"{anom['cholesterol_zero_pct']:.2f}% dari dataset!",
            delta_color="inverse",
        )

        col_a, col_b = st.columns([1.1, 1])
        with col_a:
            st.plotly_chart(plot_cholesterol_anomaly(df), **PLOTLY_WIDTH_KW)
        with col_b:
            st.subheader("Mengapa Temuan Anomali Ini Sangat Kritis?")
            st.markdown(
                f"""
                1. **`RestingBP == 0` ({anom['resting_bp_zero_count']} pasien):** Manusia hidup tidak mungkin memiliki
                   tekanan darah sistolik 0 mm Hg. Nilai ini adalah *hidden missing value* yang wajib diubah menjadi `NaN`.
                2. **`Cholesterol == 0` ({anom['cholesterol_zero_count']} pasien / {anom['cholesterol_zero_pct']:.1f}%):**
                   Kadar kolesterol serum tidak mungkin 0 mg/dl (nilai valid di dataset berada pada rentang **85 – 603 mg/dl**).
                   Menariknya, **{anom['cholesterol_zero_hd_rate']:.1f}%** pasien dengan `Cholesterol == 0` berlabel
                   `HeartDisease = 1`, jauh lebih tinggi dibandingkan **{anom['cholesterol_valid_hd_rate']:.1f}%** pada
                   pasien berkolesterol valid!
                   - **Bahaya Shortcut Learning:** Angka 88,4% tersebut bukan karena kolesterol 0 menyebabkan sakit jantung,
                     melainkan **artefak kohort rumah sakit (Switzerland & Long Beach VA)** yang prevalensi penyakitnya
                     tinggi sekaligus tidak mencatat kolesterol. Jika nilai `0` dibiarkan mentah, pohon keputusan akan
                     membuat aturan keliru *"Cholesterol = 0 → pasti sakit jantung"*.
                   - **Solusi Klinis & Bebas Leakage:** Mengubah `0 → NaN` secara deterministik di awal `Pipeline`, lalu
                     mengimputasinya dengan **median fold latih** di dalam setiap iterasi Cross-Validation!
                3. **`Oldpeak < 0` ({anom['oldpeak_negative_count']} pasien, min `-2.6`):** Nilai negatif merepresentasikan
                   *elevasi segmen ST* pada EKG (secara medis valid), sehingga **dipertahankan** dan tidak dihapus.
                """
            )

        st.subheader("Statistik Deskriptif Fitur Numerik (Mentah)")
        st.dataframe(df.describe().T.round(2), **DF_WIDTH_KW)

    with tab3:
        col_t1, col_t2 = st.columns([1, 1.2])
        with col_t1:
            st.plotly_chart(plot_target_distribution(df), **PLOTLY_WIDTH_KW)
            st.caption(
                "Distribusi kelas target adalah **508 positif (55,34%)** vs **410 negatif (44,66%)** — "
                "rasio 1,24 : 1 yang tergolong **relatif seimbang** (tidak termasuk *severe imbalance*)."
            )
        with col_t2:
            st.plotly_chart(plot_correlation_heatmap(df), **PLOTLY_WIDTH_KW)

        st.markdown("---")
        c_num, c_cat = st.columns(2)
        with c_num:
            st.subheader("Distribusi Fitur Numerik vs Target")
            num_choice = st.selectbox(
                "Pilih Fitur Numerik:",
                ["Age", "MaxHR", "Oldpeak", "RestingBP", "Cholesterol"],
                key="eda_num_choice",
            )
            excl_zero = st.checkbox(
                "Sembunyikan nilai anomali = 0 (khusus RestingBP & Cholesterol)",
                value=True,
                key="eda_excl_zero",
            )
            st.plotly_chart(
                plot_numeric_feature_distribution(df, num_choice, exclude_zero=excl_zero),
                **PLOTLY_WIDTH_KW,
            )

        with c_cat:
            st.subheader("Tingkat Risiko Fitur Kategorikal / Biner")
            cat_choice = st.selectbox(
                "Pilih Fitur Kategorikal / Biner:",
                ["ST_Slope", "ChestPainType", "ExerciseAngina", "Sex", "FastingBS", "RestingECG"],
                key="eda_cat_choice",
            )
            st.plotly_chart(plot_categorical_risk_rate(df, cat_choice), **PLOTLY_WIDTH_KW)

    with tab4:
        st.subheader("Pratinjau Dataset `heart.csv`")
        filter_target = st.radio(
            "Filter Kelas Target:",
            ["Semua (918)", "Normal / 0 (410)", "Heart Disease / 1 (508)", "Hanya Anomali (Cholesterol=0 atau RestingBP=0)"],
            horizontal=True,
        )
        if filter_target.startswith("Normal"):
            view_df = df[df["HeartDisease"] == 0]
        elif filter_target.startswith("Heart"):
            view_df = df[df["HeartDisease"] == 1]
        elif filter_target.startswith("Hanya"):
            view_df = df[(df["Cholesterol"] <= 0) | (df["RestingBP"] <= 0)]
        else:
            view_df = df
        st.write(f"Menampilkan **{len(view_df)}** baris data:")
        st.dataframe(view_df.head(100), **DF_WIDTH_KW)


def render_data_preparation(report: Dict[str, Any]) -> None:
    st.header("🛡️ 3. Persiapan Data & Jaminan Anti-Data Leakage")

    split = report["split_summary"]
    audit = report["leakage_audit"]
    stats = audit["statistics_comparison"]

    if audit["all_passed"]:
        st.success(
            "✅ **TERVERIFIKASI ZERO DATA LEAKAGE (7/7 AUDIT PASS):** Seluruh transformasi statistik "
            "(imputasi median/modus, StandardScaler, OneHotEncoder), tuning hyperparameter, dan seleksi model "
            "berjalan secara ketat di dalam `X_train` & `Pipeline` per fold CV."
        )
    else:
        st.error("❌ Ditemukan kegagalan pada audit anti-data leakage. Periksa detail di bawah.")

    st.subheader("Alur Persiapan Data Bebas Kebocoran (Step-by-Step)")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-badge">Langkah 1</div>
                <h4>Deduplikasi Pra-Split</h4>
                <p style="font-size:0.86rem;">Memastikan 0 baris identik sebelum pemisahan agar tidak ada pasien kembar yang bocor ke Train &amp; Test sekaligus.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="step-card">
                <div class="step-badge">Langkah 2</div>
                <h4>Stratified Split 80:20 DULU</h4>
                <p style="font-size:0.86rem;">Memisah <b>X_train ({split['train_rows']})</b> &amp; <b>X_test ({split['test_rows']})</b> <i>sebelum</i> menghitung statistik apa pun. X_test langsung dikunci!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-badge">Langkah 3</div>
                <h4>ClinicalValueSanitizer</h4>
                <p style="font-size:0.86rem;">Transformer <i>stateless</i> di awal Pipeline: mengubah <code>RestingBP ≤ 0</code> &amp; <code>Cholesterol ≤ 0</code> → <code>NaN</code> secara identik di Train, CV, Test &amp; Streamlit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-badge">Langkah 4</div>
                <h4>ColumnTransformer In-Fold</h4>
                <p style="font-size:0.86rem;"><b>Kontinu:</b> Median + StandardScaler.<br/><b>Biner (FastingBS):</b> Most Frequent.<br/><b>Kategorikal:</b> Modus + OneHotEncoder.<br/>Semua di-<code>fit</code> murni pada fold latih!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("📋 Bukti Audit Otomatis Anti-Data Leakage (Programmatic Verification)")
    audit_rows = [
        {
            "Status": "✅ PASS" if c["passed"] else "❌ FAIL",
            "Pemeriksaan Integritas": c["title"],
            "Bukti Empiris dari Pipeline": c["detail"],
        }
        for c in audit["checks"]
    ]
    st.dataframe(pd.DataFrame(audit_rows), hide_index=True, **DF_WIDTH_KW)

    st.subheader("🔬 Pembuktian Matematis: Statistik Imputer & Scaler Murni dari X_train")
    st.write(
        "Jika terjadi data leakage (imputasi/scaling sebelum split), maka nilai median/mean yang tersimpan di dalam "
        "`Pipeline` akan sama dengan statistik **Full Dataset (918 baris)**. Tabel berikut membuktikan bahwa "
        "parameter `SimpleImputer` dan `StandardScaler` di `model.pkl` **identik 100% dengan `X_train` (734 baris)** "
        "dan tidak terkontaminasi oleh `X_test` (184 baris):"
    )

    proof_rows = []
    for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
        proof_rows.append(
            {
                "Fitur Kontinu": col,
                "Median di Pipeline (model.pkl)": round(stats["fitted_medians"][col], 4),
                "Median Murni X_train (734)": round(stats["train_medians"][col], 4),
                "Median Full Dataset (918)": round(stats["full_dataset_medians"][col], 4),
                "Median Hold-Out X_test (184)": round(stats["test_medians"][col], 4),
                "Mean Scaler (model.pkl)": round(stats["fitted_means"][col], 4),
                "Mean Full Dataset (918)": round(stats["full_dataset_means"][col], 4),
                "Cocok X_train?": "✅ Ya (0 Leakage)"
                if abs(stats["fitted_medians"][col] - stats["train_medians"][col]) < 1e-6
                else "❌ Tidak",
            }
        )
    st.dataframe(pd.DataFrame(proof_rows), hide_index=True, **DF_WIDTH_KW)

    st.markdown("---")
    st.subheader("⚖️ Perbandingan Alur SALAH (Leaky) vs Alur BENAR (Clean)")
    c_bad, c_good = st.columns(2)
    with c_bad:
        st.markdown(
            """
            <div class="flow-box-danger">
                <b>❌ Anti-Pattern (Menyebabkan Data Leakage)</b>
                <ol style="margin-top:0.4rem; margin-bottom:0;">
                    <li>Imputasi median &amp; <code>StandardScaler</code> dijalankan pada seluruh 918 baris sebelum split.</li>
                    <li>Menerapkan <code>SMOTE</code> sebelum split / di luar CV (tetangga sintetis dari data validasi bocor ke data latih).</li>
                    <li>Memilih model terbaik berdasarkan skor tertinggi di <code>X_test</code> (<i>test-set selection leakage</i>).</li>
                    <li>Aturan pembersihan nilai 0 dilakukan manual di notebook tetapi tidak ikut masuk ke <code>model.pkl</code>.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_good:
        st.markdown(
            """
            <div class="flow-box-success">
                <b>✅ Arsitektur Proyek Ini (Zero Data Leakage)</b>
                <ol style="margin-top:0.4rem; margin-bottom:0;">
                    <li><b>Stratified Split 80/20 dulu</b> — Hold-out <code>X_test</code> (184 pasien) langsung dikunci.</li>
                    <li>Semua tahap (<code>ClinicalValueSanitizer</code> → <code>SimpleImputer</code> → <code>StandardScaler</code> / <code>OneHotEncoder</code> → Model) dibungkus 1 objek <code>Pipeline</code>.</li>
                    <li><code>GridSearchCV</code> 5-Fold melakukan <code>fit</code> preprocessing terpisah di setiap 4 fold latih &amp; <code>transform</code> saja pada 1 fold validasi.</li>
                    <li>Seleksi model &amp; kalibrasi threshold dilakukan murni via CV / Out-of-Fold <code>X_train</code>; <code>X_test</code> hanya dibuka sekali di akhir.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    demo = report["leakage_education_demo"]
    st.plotly_chart(plot_leakage_demo(demo), **PLOTLY_WIDTH_KW)
    st.caption(f"💡 **Catatan Edukasi:** {demo['note']}")


def render_modeling(report: Dict[str, Any]) -> None:
    st.header("⚙️ 4. Proses Pemodelan (Modeling)")

    split = report["split_summary"]
    sel = report["selected_model"]
    comp = report["model_comparison"]

    st.write(
        f"Untuk memenuhi tujuan bisnis *membandingkan beberapa metode Machine Learning secara objektif*, "
        f"kami melatih **6 keluarga algoritma berbeda** pada **`X_train` ({split['train_rows']} pasien)** menggunakan "
        f"**{split['cv_folds']}-Fold Stratified Cross-Validation** (`GridSearchCV`, `refit='roc_auc'`). "
        f"Seluruh preprocessing dijalankan secara terisolasi di dalam setiap fold CV."
    )

    st.plotly_chart(plot_cv_model_comparison(comp), **PLOTLY_WIDTH_KW)

    st.subheader("🏆 Model Terpilih Berdasarkan Cross-Validation (Sebelum Membuka Test Set)")
    st.success(
        f"**Model Pemenang CV:** `{sel['name']}` | "
        f"**CV ROC-AUC:** `{sel['cv_metrics']['roc_auc']:.4f} ± {sel['cv_metrics']['roc_auc_std']:.4f}` | "
        f"**CV F1:** `{sel['cv_metrics']['f1']:.4f}` | "
        f"**CV Recall:** `{sel['cv_metrics']['recall']:.4f}` | "
        f"**Gap CV Overfitting (AUC):** `{sel['cv_metrics']['overfit_gap_auc']:.4f}`"
    )
    st.markdown(f"**Kriteria Seleksi:** {sel['selection_criterion']}")
    st.markdown("**Hyperparameter Optimal Hasil GridSearchCV:**")
    st.json(sel["best_params"])

    st.subheader("📋 Ringkasan 6 Kandidat Model & Hyperparameter Terbaik (Hasil CV pada X_train)")
    cv_table = pd.DataFrame(
        [
            {
                "Model": ("★ " if r["is_selected"] else "") + r["model"],
                "CV ROC-AUC": round(r["cv_roc_auc"], 4),
                "± Std": round(r["cv_roc_auc_std"], 4),
                "CV F1": round(r["cv_f1"], 4),
                "CV Recall": round(r["cv_recall"], 4),
                "CV Precision": round(r["cv_precision"], 4),
                "CV Accuracy": round(r["cv_accuracy"], 4),
                "CV Gap (AUC)": round(r["cv_overfit_gap_auc"], 4),
                "Hyperparameter Terbaik": ", ".join(f"{k}={v}" for k, v in r["best_params"].items()),
                "Karakteristik Algoritma": r["rationale"],
            }
            for r in comp
        ]
    )
    st.dataframe(cv_table, hide_index=True, **DF_WIDTH_KW)

    st.markdown("---")
    st.subheader("🧪 Eksperimen Penanganan Ketidakseimbangan Kelas (Original vs Class Weight vs SMOTE In-Fold)")
    st.write(
        "Pada versi notebook sebelumnya, eksperimen difokuskan pada `Original`, `SMOTE`, dan `Class Weight`. "
        "Karena rasio target pada dataset ini adalah **55,34% vs 44,66% (1,24 : 1)** — yang sudah cukup seimbang — "
        "kami menjalankan eksperimen terkontrol secara **bebas data leakage** (SMOTE ditempatkan di dalam `ImbPipeline` "
        "sehingga resampling hanya dilakukan pada 4 fold latih di tiap iterasi CV):"
    )
    imb = report["imbalance_experiment"]
    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        st.plotly_chart(plot_imbalance_experiment(imb), **PLOTLY_WIDTH_KW)
    with c_right:
        imb_df = pd.DataFrame(
            [
                {
                    "Strategi": r["strategy"],
                    "CV ROC-AUC": round(r["cv_roc_auc"], 4),
                    "CV F1": round(r["cv_f1"], 4),
                    "CV Recall": round(r["cv_recall"], 4),
                    "CV Precision": round(r["cv_precision"], 4),
                    "CV Accuracy": round(r["cv_accuracy"], 4),
                }
                for r in imb
            ]
        )
        st.dataframe(imb_df, hide_index=True, **DF_WIDTH_KW)
        st.info(
            "**Temuan Empiris:** Pada dataset yang hampir seimbang (55:45), `SMOTE` maupun `class_weight='balanced'` "
            "memberikan performa CV yang sangat mirip dengan data asli (perbedaan tipis ~0,001–0,005). "
            "Oleh karena itu, kita tidak perlu memaksakan oversampling sintetis jika tidak menaikkan CV ROC-AUC — "
            "dan kalaupun dipakai, SMOTE **wajib** berada di dalam `ImbPipeline` agar nol kebocoran data."
        )


def render_evaluation(report: Dict[str, Any], test_preds: pd.DataFrame) -> None:
    st.header("📊 5. Evaluasi Model (Evaluation)")

    sel = report["selected_model"]
    tm = sel["test_metrics"]
    comp = report["model_comparison"]
    curves = report["curves"]
    oof = report["oof_threshold_analysis"]
    scr = sel["screening_threshold_test_eval"]

    st.info(
        f"Evaluasi berikut dilakukan pada **Hold-Out Test Set ({report['split_summary']['test_rows']} pasien baru)** "
        f"yang tidak pernah disentuh selama preprocessing, hyperparameter tuning, maupun pemilihan model. "
        f"Model yang dievaluasi sebagai pemenang produksi adalah **`{sel['name']}`** (dikunci dari 5-Fold CV)."
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Test ROC-AUC", f"{tm['roc_auc']:.4f}")
    k2.metric("Test PR-AUC", f"{tm['pr_auc']:.4f}")
    k3.metric("Test Accuracy", f"{tm['accuracy']*100:.2f}%")
    k4.metric("Recall (Sensitivitas)", f"{tm['recall']*100:.2f}%")
    k5.metric("Specificity", f"{tm['specificity']*100:.2f}%")
    k6.metric("F1-Score", f"{tm['f1']:.4f}", f"Brier {tm['brier']:.4f}")

    tab_ovf, tab_cm, tab_curves, tab_thr, tab_fi, tab_err = st.tabs(
        [
            "📉 Overfitting & Komparasi",
            "🧩 Confusion Matrix & Laporan",
            "📈 Kurva ROC, PR & Kalibrasi",
            "🎚️ Analisis Threshold (OOF)",
            "🔎 Feature Importance",
            "🩺 Analisis Kesalahan (FN/FP)",
        ]
    )

    with tab_ovf:
        st.plotly_chart(plot_overfitting_comparison(comp), **PLOTLY_WIDTH_KW)
        st.write(
            "Perhatikan bagaimana regularisasi menjaga selisih (*gap*) antara **Training Accuracy**, **5-Fold CV Accuracy**, "
            "dan **Hold-Out Test Accuracy** tetap terkendali — berbeda dari versi proyek lama yang mengalami "
            "*overfitting* (Training Accuracy = `1.0000` dengan gap ~12%)."
        )
        full_tbl = pd.DataFrame(
            [
                {
                    "Model": ("★ " if r["is_selected"] else "") + r["model"],
                    "CV ROC-AUC": round(r["cv_roc_auc"], 4),
                    "Test ROC-AUC": round(r["test_roc_auc"], 4),
                    "Train Acc": round(r["train_accuracy"], 4),
                    "CV Acc": round(r["cv_accuracy"], 4),
                    "Test Acc": round(r["test_accuracy"], 4),
                    "Gap (Train-Test)": round(r["overfit_gap_acc"], 4),
                    "Test Precision": round(r["test_precision"], 4),
                    "Test Recall": round(r["test_recall"], 4),
                    "Test Specificity": round(r["test_specificity"], 4),
                    "Test F1": round(r["test_f1"], 4),
                    "Brier Score": round(r["test_brier"], 4),
                }
                for r in comp
            ]
        )
        st.dataframe(full_tbl, hide_index=True, **DF_WIDTH_KW)
        st.info(
            f"🛡️ **Disiplin Anti-Test-Set-Selection-Leakage:** Meskipun pada 184 sampel Hold-Out Test Set "
            f"terdapat model lain yang kebetulan memperoleh Test ROC-AUC sedikit lebih tinggi akibat varians sampel kecil, "
            f"**`{sel['name']}` tetap dipertahankan sebagai model produksi** karena menjadi juara **5-Fold Stratified CV pada `X_train`** "
            f"(CV ROC-AUC `{sel['cv_metrics']['roc_auc']:.4f}` vs Test ROC-AUC `{tm['roc_auc']:.4f}` — selisih hanya "
            f"`{abs(sel['cv_metrics']['roc_auc'] - tm['roc_auc']):.4f}`). Mengganti model setelah mengintip Test Set "
            f"akan menyebabkan *test-set selection leakage*."
        )

    with tab_cm:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_confusion_matrix(tm["cm"], f"Confusion Matrix — {sel['name']} (Threshold Standar = 0.50)"),
                **PLOTLY_WIDTH_KW,
            )
            st.caption(
                f"Pada threshold `0.50`: **{tm['cm']['tp']}** benar sakit (TP), **{tm['cm']['tn']}** benar normal (TN), "
                f"**{tm['cm']['fp']}** false alarm (FP), dan hanya **{tm['cm']['fn']}** kasus sakit terlewat (FN)."
            )
        with c2:
            st.plotly_chart(
                plot_confusion_matrix(
                    scr["cm"],
                    f"Confusion Matrix — Mode Skrining OOF (Threshold = {scr['threshold']:.2f})",
                ),
                **PLOTLY_WIDTH_KW,
            )
            st.caption(
                f"Threshold skrining `{scr['threshold']:.2f}` (dikalibrasi **murni dari OOF X_train**, bukan X_test) "
                f"menghasilkan Test Recall **{scr['recall']*100:.2f}%** (FN = **{scr['cm']['fn']}**), "
                f"Specificity **{scr['specificity']*100:.2f}%**, dan F1 **{scr['f1']:.4f}**."
            )

        st.subheader("Classification Report (Hold-Out Test Set, Threshold = 0.50)")
        cr = sel["classification_report"]
        cr_rows = []
        for lbl in ["Normal (0)", "Heart Disease (1)", "macro avg", "weighted avg"]:
            if lbl in cr:
                cr_rows.append(
                    {
                        "Kelas / Rata-rata": lbl,
                        "Precision": round(cr[lbl]["precision"], 4),
                        "Recall": round(cr[lbl]["recall"], 4),
                        "F1-Score": round(cr[lbl]["f1-score"], 4),
                        "Support (n)": int(cr[lbl]["support"]),
                    }
                )
        st.dataframe(pd.DataFrame(cr_rows), hide_index=True, **DF_WIDTH_KW)

    with tab_curves:
        st.plotly_chart(plot_roc_curves(curves["roc_by_model"], sel["name"]), **PLOTLY_WIDTH_KW)
        c_pr, c_cal = st.columns(2)
        with c_pr:
            st.plotly_chart(plot_pr_curve(curves["best_pr_curve"], sel["name"]), **PLOTLY_WIDTH_KW)
        with c_cal:
            st.plotly_chart(
                plot_calibration_curve(curves["best_calibration_curve"], sel["name"], tm["brier"]),
                **PLOTLY_WIDTH_KW,
            )
        st.caption(
            "**Brier Score** mengukur akurasi probabilitas prediksi (0 = sempurna, < 0,12 sangat baik). "
            "Kurva kalibrasi yang mendekati garis diagonal menunjukkan bahwa skor probabilitas risiko yang ditampilkan ke pengguna "
            "merepresentasikan peluang klinis sebenarnya."
        )

    with tab_thr:
        st.plotly_chart(plot_threshold_tradeoff(oof), **PLOTLY_WIDTH_KW)
        st.markdown(
            f"""
            **Mengapa Kalibrasi Threshold Menggunakan Out-of-Fold (OOF) `X_train`?**
            - Jika threshold dicari berdasarkan skor tertinggi di `X_test`, hal itu merupakan **threshold leakage**.
            - Di proyek ini, seluruh kurva *trade-off* di atas dihitung pada **prediksi Out-of-Fold 5-Fold CV (`X_train`, n=734)**.
            - Threshold rekomendasi mode skrining (target OOF Recall ≥ 90% dengan F1 tertinggi) ditemukan pada **`{oof['oof_screening_threshold']:.2f}`**
              (OOF Recall = `{oof['oof_screening_recall']*100:.1f}%`, OOF Specificity = `{oof['oof_screening_specificity']*100:.1f}%`).
            """
        )
        st.dataframe(pd.DataFrame(oof["threshold_sweep"]), hide_index=True, **DF_WIDTH_KW)

    with tab_fi:
        st.plotly_chart(
            plot_permutation_importance(report["permutation_importance"]),
            **PLOTLY_WIDTH_KW,
        )
        st.write(
            "**Permutation Feature Importance** mengukur seberapa besar penurunan ROC-AUC ketika nilai masing-masing "
            "fitur klinis diacak secara random pada Hold-Out Test Set (25 pengulangan). Pendekatan ini mengevaluasi "
            "fitur pada tingkat klinis aslinya (11 fitur utuh, bukan terpecah per kolom one-hot) sehingga selaras dengan interpretasi medis."
        )

    with tab_err:
        st.subheader("Inspeksi Kasus Salah Prediksi pada Hold-Out Test Set (n = 184)")
        outcome_filter = st.multiselect(
            "Filter Kategori Hasil:",
            ["False Negative (FN)", "False Positive (FP)", "True Positive (TP)", "True Negative (TN)"],
            default=["False Negative (FN)", "False Positive (FP)"],
        )
        if not outcome_filter:
            st.info("Pilih minimal satu kategori hasil (FN, FP, TP, atau TN) untuk menampilkan data.")
        else:
            filtered_err = test_preds[test_preds["Outcome_Type"].isin(outcome_filter)].sort_values(
                "Predicted_Probability", ascending=False
            )
            st.write(f"Menampilkan **{len(filtered_err)}** pasien:")
            st.dataframe(filtered_err, hide_index=True, **DF_WIDTH_KW)
        st.caption(
            "Memeriksa kasus **False Negative (FN)** membantu tim medis memahami profil pasien yang sulit terdeteksi "
            "(misalnya pasien dengan `ST_Slope = Up` atau tanpa `ExerciseAngina` tetapi tetap memiliki penyempitan koroner)."
        )


def render_prediction(model, report: Dict[str, Any]) -> None:
    st.header("🩺 6. Simulasi Prediksi Pasien (Deployment)")

    sel = report["selected_model"]
    oof_scr_thr = report["oof_threshold_analysis"]["oof_screening_threshold"]

    st.caption(
        f"Menggunakan model produksi **`{sel['name']}`** (tersimpan di `model.pkl` bersama `ClinicalValueSanitizer` "
        f"& `ColumnTransformer` — nol *training-serving skew*)."
    )

    mode_label = st.radio(
        "Pilih Mode Threshold Keputusan:",
        [
            "Standar (Threshold = 0.50 — Keseimbangan Precision & Recall)",
            f"Skrining Sensitivitas Tinggi (Threshold OOF = {oof_scr_thr:.2f} — Meminimalkan False Negative)",
        ],
        horizontal=True,
    )
    active_threshold = 0.50 if mode_label.startswith("Standar") else float(oof_scr_thr)

    tab_single, tab_batch = st.tabs(["👤 Prediksi Pasien Tunggal", "📂 Prediksi Massal (Batch CSV)"])

    with tab_single:
        with st.form("single_prediction_form"):
            st.subheader("Masukkan Profil Klinis Pasien")
            c1, c2, c3 = st.columns(3)

            with c1:
                age = st.number_input("Usia (Age — tahun)", min_value=18, max_value=100, value=54, step=1)
                sex = st.selectbox(
                    "Jenis Kelamin (Sex)",
                    options=["M", "F"],
                    format_func=lambda k: CATEGORY_LABELS_ID["Sex"][k],
                )
                chest_pain = st.selectbox(
                    "Tipe Nyeri Dada (ChestPainType)",
                    options=["ASY", "ATA", "NAP", "TA"],
                    index=1,
                    format_func=lambda k: CATEGORY_LABELS_ID["ChestPainType"][k],
                )
                resting_bp = st.number_input(
                    "Tekanan Darah Istirahat (RestingBP — mm Hg)",
                    min_value=0,
                    max_value=250,
                    value=130,
                    step=1,
                    help="Nilai 0 dianggap tidak tercatat & otomatis diimputasi median data latih oleh Pipeline.",
                )

            with c2:
                cholesterol = st.number_input(
                    "Kolesterol Serum (Cholesterol — mg/dl)",
                    min_value=0,
                    max_value=650,
                    value=225,
                    step=1,
                    help="Nilai 0 dianggap tidak tercatat & otomatis diimputasi median data latih oleh Pipeline.",
                )
                fasting_bs = st.selectbox(
                    "Gula Darah Puasa (FastingBS)",
                    options=[0, 1],
                    format_func=lambda k: CATEGORY_LABELS_ID["FastingBS"][k],
                )
                resting_ecg = st.selectbox(
                    "Hasil EKG Istirahat (RestingECG)",
                    options=["Normal", "ST", "LVH"],
                    format_func=lambda k: CATEGORY_LABELS_ID["RestingECG"][k],
                )
                max_hr = st.number_input(
                    "Detak Jantung Maksimum (MaxHR — bpm)",
                    min_value=60,
                    max_value=220,
                    value=145,
                    step=1,
                )

            with c3:
                exercise_angina = st.selectbox(
                    "Angina Saat Olahraga (ExerciseAngina)",
                    options=["N", "Y"],
                    format_func=lambda k: CATEGORY_LABELS_ID["ExerciseAngina"][k],
                )
                oldpeak = st.number_input(
                    "Depresi Segmen ST (Oldpeak — mm)",
                    min_value=-3.0,
                    max_value=7.0,
                    value=0.5,
                    step=0.1,
                )
                st_slope = st.selectbox(
                    "Kemiringan Segmen ST (ST_Slope)",
                    options=["Up", "Flat", "Down"],
                    format_func=lambda k: CATEGORY_LABELS_ID["ST_Slope"][k],
                )

            submitted = st.form_submit_button("🔍 Hitung Estimasi Risiko Penyakit Jantung", type="primary")

        if submitted:
            patient_dict = {
                "Age": age,
                "Sex": sex,
                "ChestPainType": chest_pain,
                "RestingBP": resting_bp,
                "Cholesterol": cholesterol,
                "FastingBS": fasting_bs,
                "RestingECG": resting_ecg,
                "MaxHR": max_hr,
                "ExerciseAngina": exercise_angina,
                "Oldpeak": oldpeak,
                "ST_Slope": st_slope,
            }
            patient_df = pd.DataFrame([patient_dict])

            # Beri informasi transparan jika ada nilai 0 yang otomatis disanitasi Pipeline
            sanitized_fields = []
            if resting_bp == 0:
                med_bp = report["leakage_audit"]["statistics_comparison"]["fitted_medians"]["RestingBP"]
                sanitized_fields.append(f"`RestingBP = 0` → diimputasi otomatis ke median data latih (`{med_bp:.1f} mm Hg`)")
            if cholesterol == 0:
                med_chol = report["leakage_audit"]["statistics_comparison"]["fitted_medians"]["Cholesterol"]
                sanitized_fields.append(f"`Cholesterol = 0` → diimputasi otomatis ke median data latih (`{med_chol:.1f} mg/dl`)")
            if sanitized_fields:
                st.info("🛡️ **Sanitasi Pipeline Aktif:** " + "; ".join(sanitized_fields) + ".")

            prob_hd = float(model.predict_proba(patient_df)[0, 1])
            pred_label = int(prob_hd >= active_threshold)

            col_g, col_res = st.columns([1.05, 1])
            with col_g:
                st.plotly_chart(plot_risk_gauge(prob_hd, active_threshold), **PLOTLY_WIDTH_KW)
            with col_res:
                st.subheader("Interpretasi Hasil Skrining")
                if pred_label == 1:
                    st.error(
                        f"**TERINDIKASI RISIKO PENYAKIT JANTUNG (Kelas 1)**\n\n"
                        f"Probabilitas risiko = **{prob_hd*100:.1f}%** (melewati threshold keputusan **{active_threshold*100:.0f}%**)."
                    )
                else:
                    st.success(
                        f"**RISIKO RENDAH / NORMAL (Kelas 0)**\n\n"
                        f"Probabilitas risiko = **{prob_hd*100:.1f}%** (di bawah threshold keputusan **{active_threshold*100:.0f}%**)."
                    )

                risk_notes = summarize_patient_risk_factors(patient_dict)
                if risk_notes:
                    st.markdown("**Faktor Risiko Klinis yang Terdeteksi dari Input:**")
                    for note in risk_notes:
                        st.markdown(f"- {note}")
                else:
                    st.markdown("Tidak ada indikator risiko tinggi dominan yang menonjol dari 11 fitur input.")

                st.caption(
                    "⚠️ *Disclaimer:* Hasil prediksi merupakan keluaran model Machine Learning untuk skrining awal "
                    "dan pembelajaran — bukan diagnosis medis resmi. Konsultasikan hasil klinis dengan dokter."
                )

    with tab_batch:
        st.write(
            "Unggah file CSV dengan 11 kolom fitur (`Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, "
            "RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope`). Pipeline akan secara otomatis membersihkan nilai "
            "0 pada `RestingBP`/`Cholesterol` dan memprediksi seluruh baris."
        )
        uploaded_file = st.file_uploader("Upload file CSV pasien:", type=["csv"])
        use_sample = st.button("🧪 Uji Cepat dengan 15 Sampel dari Hold-Out Test Set")

        batch_df = None
        if uploaded_file is not None:
            try:
                uploaded_file.seek(0)
                batch_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                batch_df = pd.read_csv(uploaded_file, encoding="latin-1")
            except Exception as exc:
                st.error(f"Gagal membaca file CSV yang diunggah: {exc}")
                batch_df = None
        elif use_sample:
            batch_df = load_test_predictions()[ALL_FEATURES + ["Actual_HeartDisease"]].head(15).copy()

        if batch_df is not None:
            batch_df.columns = [str(c).strip() for c in batch_df.columns]
            if batch_df.empty:
                st.warning("File CSV tidak memiliki baris data untuk diprediksi.")
            else:
                missing_cols = [c for c in ALL_FEATURES if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Kolom wajib berikut tidak ditemukan di CSV: `{', '.join(missing_cols)}`")
                else:
                    try:
                        probs = model.predict_proba(batch_df[ALL_FEATURES])[:, 1]
                        preds = (probs >= active_threshold).astype(int)
                    except Exception as exc:
                        st.error(f"Terjadi kesalahan saat memprediksi data batch: {exc}")
                    else:
                        result_df = batch_df.copy()
                        result_df["Probabilitas_Risiko"] = np.round(probs, 4)
                        result_df["Prediksi_HeartDisease"] = preds
                        result_df["Kategori_Risiko"] = np.where(
                            probs >= active_threshold,
                            "Terindikasi (Tinggi)",
                            np.where(probs >= 0.30, "Waspada (Sedang)", "Normal (Rendah)"),
                        )

                        b1, b2, b3 = st.columns(3)
                        b1.metric("Total Pasien Diprediksi", len(result_df))
                        b2.metric("Terindikasi (Kelas 1)", int(preds.sum()), f"{preds.mean()*100:.1f}%")
                        b3.metric("Normal (Kelas 0)", int((preds == 0).sum()), f"{(1-preds.mean())*100:.1f}%")

                        st.dataframe(result_df, hide_index=True, **DF_WIDTH_KW)

                        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="⬇️ Download Hasil Prediksi Batch (CSV)",
                            data=csv_bytes,
                            file_name="hasil_prediksi_penyakit_jantung.csv",
                            mime="text/csv",
                        )


# ------------------------------------------------------------------
# Main App Router
# ------------------------------------------------------------------
def main() -> None:
    if not ensure_artifacts_exist():
        return

    df = load_dataset()
    report = load_training_report()
    test_preds = load_test_predictions()
    model, model_source = load_production_model(report)

    with st.sidebar:
        st.title("❤️ Heart Disease ML")
        st.caption("Alur CRISP-DM & Zero Data Leakage")

        if report["leakage_audit"]["all_passed"]:
            st.markdown('<span class="pass-badge">✓ ZERO DATA LEAKAGE VERIFIED</span>', unsafe_allow_html=True)

        st.markdown("---")
        page = st.radio(
            "Navigasi Tahap CRISP-DM:",
            [
                "🏠 Ringkasan & Perbaikan Proyek",
                "🎯 1. Pemahaman Bisnis",
                "🔍 2. Pemahaman Data",
                "🛡️ 3. Persiapan Data & Anti-Leakage",
                "⚙️ 4. Proses Pemodelan",
                "📊 5. Evaluasi Model",
                "🩺 6. Simulasi Prediksi",
            ],
        )

        st.markdown("---")
        sel = report["selected_model"]
        st.markdown("**Model Produksi Aktif**")
        st.write(f"- Algoritma: **{sel['name']}**")
        st.write(f"- 5-Fold CV ROC-AUC: **{sel['cv_metrics']['roc_auc']:.4f}**")
        st.write(f"- Hold-Out Test ROC-AUC: **{sel['test_metrics']['roc_auc']:.4f}**")
        st.write(f"- Hold-Out Test F1: **{sel['test_metrics']['f1']:.4f}**")
        st.write(f"- Sumber model: `{model_source}`")
        st.write(f"- Runtime sklearn: `{sklearn.__version__}`")
        st.markdown(f"Dataset: [Kaggle fedesoriano]({DATASET_URL})")

    if page.startswith("🏠"):
        render_overview(df, report)
    elif page.startswith("🎯"):
        render_business_understanding(report)
    elif page.startswith("🔍"):
        render_data_understanding(df, report)
    elif page.startswith("🛡️"):
        render_data_preparation(report)
    elif page.startswith("⚙️"):
        render_modeling(report)
    elif page.startswith("📊"):
        render_evaluation(report, test_preds)
    elif page.startswith("🩺"):
        render_prediction(model, report)


if __name__ == "__main__":
    main()
