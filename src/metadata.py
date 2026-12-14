"""Dataset metadata, clinical reference definitions, and CRISP-DM documentation."""

DATASET_URL = "https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction/data"
DATASET_TITLE = "Heart Failure Prediction Dataset (fedesoriano / Kaggle)"

SOURCE_COHORTS = [
    {"Sumber Dataset (UCI)": "Cleveland", "Jumlah Observasi Awal": 303, "Keterangan": "Cleveland Clinic Foundation, AS"},
    {"Sumber Dataset (UCI)": "Hungarian", "Jumlah Observasi Awal": 294, "Keterangan": "Hungarian Institute of Cardiology, Budapest"},
    {"Sumber Dataset (UCI)": "Switzerland", "Jumlah Observasi Awal": 123, "Keterangan": "University Hospital, Zurich & Basel (banyak nilai Cholesterol = 0)"},
    {"Sumber Dataset (UCI)": "Long Beach VA", "Jumlah Observasi Awal": 200, "Keterangan": "V.A. Medical Center, Long Beach, California"},
    {"Sumber Dataset (UCI)": "Statlog (Heart)", "Jumlah Observasi Awal": 270, "Keterangan": "Statlog Project Heart Disease Dataset"},
]

RAW_COMBINED_ROWS = 1190
DUPLICATES_REMOVED_BY_AUTHOR = 272
FINAL_DATASET_ROWS = 918

FEATURE_DICTIONARY = [
    {
        "Fitur": "Age",
        "Tipe": "Numerik Kontinu",
        "Satuan / Nilai": "Tahun (28 – 77)",
        "Deskripsi Klinis": "Usia pasien dalam tahun. Risiko penyakit kardiovaskular meningkat seiring bertambahnya usia.",
        "Catatan Kualitas Data": "Lengkap, tidak ada nilai 0 atau missing."
    },
    {
        "Fitur": "Sex",
        "Tipe": "Kategorikal (Biner)",
        "Satuan / Nilai": "M (Pria), F (Wanita)",
        "Deskripsi Klinis": "Jenis kelamin biologis pasien.",
        "Catatan Kualitas Data": "Lengkap. Ketimpangan demografi: 79,0% Pria vs 21,0% Wanita."
    },
    {
        "Fitur": "ChestPainType",
        "Tipe": "Kategorikal (Nominal)",
        "Satuan / Nilai": "TA, ATA, NAP, ASY",
        "Deskripsi Klinis": "Tipe nyeri dada: TA (Typical Angina), ATA (Atypical Angina), NAP (Non-Anginal Pain), ASY (Asymptomatic / tanpa gejala khas).",
        "Catatan Kualitas Data": "Lengkap. Pasien ASY memiliki proporsi HeartDisease tertinggi (~79%)."
    },
    {
        "Fitur": "RestingBP",
        "Tipe": "Numerik Kontinu",
        "Satuan / Nilai": "mm Hg",
        "Deskripsi Klinis": "Tekanan darah sistolik saat istirahat (diukur saat masuk rumah sakit).",
        "Catatan Kualitas Data": "Terdapat 1 nilai anomali = 0 mmHg (tidak mungkin secara fisiologis) → dikonversi ke NaN di dalam Pipeline."
    },
    {
        "Fitur": "Cholesterol",
        "Tipe": "Numerik Kontinu",
        "Satuan / Nilai": "mg/dl",
        "Deskripsi Klinis": "Kadar kolesterol serum darah pasien.",
        "Catatan Kualitas Data": "Terdapat 172 nilai anomali = 0 mg/dl (18,7%, umumnya dari kohort Switzerland & VA) → dikonversi ke NaN & diimputasi median fold latih."
    },
    {
        "Fitur": "FastingBS",
        "Tipe": "Numerik Biner (0/1)",
        "Satuan / Nilai": "1 (> 120 mg/dl), 0 (≤ 120 mg/dl)",
        "Deskripsi Klinis": "Indikator gula darah puasa tinggi (> 120 mg/dl sebagai faktor risiko diabetes/kardiovaskular).",
        "Catatan Kualitas Data": "Lengkap. Diperlakukan sebagai fitur biner (tidak di-StandardScaler agar skala 0/1 tetap terinterpretasi)."
    },
    {
        "Fitur": "RestingECG",
        "Tipe": "Kategorikal (Nominal)",
        "Satuan / Nilai": "Normal, ST, LVH",
        "Deskripsi Klinis": "Hasil elektrokardiogram istirahat: Normal, ST (kelainan gelombang ST-T), LVH (hipertrofi ventrikel kiri kriteria Estes).",
        "Catatan Kualitas Data": "Lengkap, 3 kategori valid."
    },
    {
        "Fitur": "MaxHR",
        "Tipe": "Numerik Kontinu",
        "Satuan / Nilai": "bpm (60 – 202)",
        "Deskripsi Klinis": "Detak jantung maksimum yang dicapai saat uji latih jantung (stress test).",
        "Catatan Kualitas Data": "Lengkap, rentang fisiologis valid (60–202 bpm)."
    },
    {
        "Fitur": "ExerciseAngina",
        "Tipe": "Kategorikal (Biner)",
        "Satuan / Nilai": "Y (Ya), N (Tidak)",
        "Deskripsi Klinis": "Munculnya nyeri dada (angina) yang dipicu oleh aktivitas fisik/olahraga.",
        "Catatan Kualitas Data": "Lengkap. Prediktor sangat kuat (85,2% pasien dengan ExerciseAngina='Y' positif HeartDisease)."
    },
    {
        "Fitur": "Oldpeak",
        "Tipe": "Numerik Kontinu",
        "Satuan / Nilai": "mm (-2.6 – 6.2)",
        "Deskripsi Klinis": "Depresi segmen ST yang diinduksi olahraga relatif terhadap kondisi istirahat.",
        "Catatan Kualitas Data": "Lengkap. 13 nilai negatif merepresentasikan elevasi segmen ST pada EKG (tetap dipertahankan)."
    },
    {
        "Fitur": "ST_Slope",
        "Tipe": "Kategorikal (Ordinal/Nominal)",
        "Satuan / Nilai": "Up, Flat, Down",
        "Deskripsi Klinis": "Kemiringan segmen ST pada puncak latihan: Up (naik/umumnya normal), Flat (datar), Down (menurun).",
        "Catatan Kualitas Data": "Lengkap. Salah satu fitur paling diskriminatif (Flat 82,8% & Down 77,8% positif vs Up 19,7%)."
    },
    {
        "Fitur": "HeartDisease (Target)",
        "Tipe": "Target Biner",
        "Satuan / Nilai": "1 (Penyakit Jantung), 0 (Normal)",
        "Deskripsi Klinis": "Kelas keluaran: 1 = terindikasi penyakit jantung (penyempitan arteri koroner >50%), 0 = normal.",
        "Catatan Kualitas Data": "Distribusi cukup seimbang: 508 positif (55,34%) vs 410 negatif (44,66%)."
    },
]

CATEGORY_LABELS_ID = {
    "Sex": {
        "M": "M — Pria (Male)",
        "F": "F — Wanita (Female)",
    },
    "ChestPainType": {
        "ASY": "ASY — Asymptomatic (Tanpa Gejala Nyeri Dada Khas)",
        "ATA": "ATA — Atypical Angina (Angina Atipikal)",
        "NAP": "NAP — Non-Anginal Pain (Nyeri Non-Angina)",
        "TA": "TA — Typical Angina (Angina Tipikal)",
    },
    "FastingBS": {
        0: "0 — Normal (≤ 120 mg/dl)",
        1: "1 — Tinggi (> 120 mg/dl)",
    },
    "RestingECG": {
        "Normal": "Normal — EKG Istirahat Normal",
        "ST": "ST — Kelainan Gelombang ST-T",
        "LVH": "LVH — Hipertrofi Ventrikel Kiri (Left Ventricular Hypertrophy)",
    },
    "ExerciseAngina": {
        "N": "N — Tidak Ada Angina Saat Olahraga",
        "Y": "Y — Ada Angina Saat Olahraga",
    },
    "ST_Slope": {
        "Up": "Up — Upsloping (Menanjak)",
        "Flat": "Flat — Datar (Indikator Risiko Tinggi)",
        "Down": "Down — Downsloping (Menurun / Risiko Tinggi)",
    },
}
