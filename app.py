
import streamlit as st
import pandas as pd
import joblib

# Memuat model
model = joblib.load("model.pkl")

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Aplikasi Prediksi Penyakit Jantung")
st.write(
    "Masukkan data berikut untuk melakukan prediksi "
    "menggunakan model Machine Learning."
)

with st.form("form_prediksi"):

    age = st.number_input("Usia", 1, 100, 30)

    sex = st.selectbox("Jenis Kelamin", ["M", "F"])

    chest_pain = st.selectbox(
        "Jenis Nyeri Dada",
        ["TA", "ATA", "NAP", "ASY"]
    )

    resting_bp = st.number_input(
        "Tekanan Darah Istirahat",
        0, 250, 120
    )

    cholesterol = st.number_input(
        "Kolesterol",
        0, 600, 200
    )

    fasting_bs = st.selectbox(
        "Gula Darah Puasa",
        [0, 1]
    )

    resting_ecg = st.selectbox(
        "Hasil ECG Istirahat",
        ["Normal", "ST", "LVH"]
    )

    max_hr = st.number_input(
        "Detak Jantung Maksimum",
        0, 250, 150
    )

    exercise_angina = st.selectbox(
        "Angina Saat Olahraga",
        ["N", "Y"]
    )

    oldpeak = st.number_input(
        "Oldpeak",
        min_value=-3.0,
        max_value=10.0,
        value=0.0,
        step=0.1
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )

    tombol = st.form_submit_button("Prediksi")

if tombol:

    data = pd.DataFrame([{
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
        "ST_Slope": st_slope
    }])

    hasil = model.predict(data)[0]

    st.subheader("Hasil Prediksi")

    if hasil == 1:
        st.error(
            "Model memprediksi indikator penyakit jantung: 1"
        )
    else:
        st.success(
            "Model memprediksi indikator penyakit jantung: 0"
        )

    st.caption(
        "Hasil ini merupakan prediksi model untuk keperluan "
        "pembelajaran, bukan diagnosis medis."
    )
