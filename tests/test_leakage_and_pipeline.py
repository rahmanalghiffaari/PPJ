"""Automated verification suite for zero data leakage, pipeline parity, and Cloud readiness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline_utils import (  # noqa: E402
    ALL_FEATURES,
    ClinicalValueSanitizer,
    rebuild_locked_production_pipeline,
)


def run_all_tests() -> None:
    report_path = ROOT_DIR / "artifacts" / "training_report.json"
    model_path = ROOT_DIR / "model.pkl"
    data_path = ROOT_DIR / "kagglecolab" / "heart.csv"
    req_path = ROOT_DIR / "requirements.txt"

    assert data_path.exists(), "Dataset heart.csv tidak ditemukan."
    assert model_path.exists(), "Model produksi model.pkl tidak ditemukan."
    assert report_path.exists(), "Laporan artifacts/training_report.json tidak ditemukan."
    assert req_path.exists(), "requirements.txt tidak ditemukan."

    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    # 1. All programmatic anti-data-leakage checks must PASS
    audit = report["leakage_audit"]
    assert audit["all_passed"] is True, f"Audit anti-data leakage gagal: {audit['checks']}"
    assert len(audit["checks"]) == 7, "Harus terdapat 7 pemeriksaan anti-data leakage."
    for chk in audit["checks"]:
        assert chk["passed"] is True, f"Check gagal: {chk['check_id']} -> {chk['detail']}"

    # 2. Verify model selection strictly matched top CV ROC-AUC (NO test-set selection leakage)
    comp = report["model_comparison"]
    top_cv = max(comp, key=lambda r: r["cv_roc_auc"])["model"]
    selected = report["selected_model"]["name"]
    assert selected == top_cv, (
        f"Seleksi model tidak cocok dengan juara CV! Selected={selected}, TopCV={top_cv}"
    )

    # 3. Verify ClinicalValueSanitizer handles zeros, messy strings, whitespace, and NaNs cleanly
    sanitizer = ClinicalValueSanitizer()
    df_messy = pd.DataFrame(
        [
            {
                "Age": "55",
                "Sex": " M ",
                "ChestPainType": " ASY ",
                "RestingBP": 0,
                "Cholesterol": "0",
                "FastingBS": "1",
                "RestingECG": " ST ",
                "MaxHR": "120",
                "ExerciseAngina": " Y ",
                "Oldpeak": "1.5",
                "ST_Slope": " Flat ",
            },
            {
                "Age": None,
                "Sex": None,
                "ChestPainType": "UNKNOWN_CAT",
                "RestingBP": "N/A",
                "Cholesterol": None,
                "FastingBS": None,
                "RestingECG": "Normal",
                "MaxHR": 140,
                "ExerciseAngina": "N",
                "Oldpeak": 0.0,
                "ST_Slope": "Up",
            },
        ]
    )
    sanitized = sanitizer.transform(df_messy)
    assert np.isnan(sanitized.loc[0, "RestingBP"]), "RestingBP=0 harus diubah menjadi NaN."
    assert np.isnan(sanitized.loc[0, "Cholesterol"]), "Cholesterol='0' harus diubah menjadi NaN."
    assert sanitized.loc[0, "ChestPainType"] == "ASY", "Whitespace kategorikal harus di-strip."
    assert np.isnan(sanitized.loc[1, "RestingBP"]), "String non-numerik 'N/A' harus diubah ke NaN."

    # 4. Verify saved model.pkl loads cleanly and handles messy inputs without error
    model = joblib.load(model_path)
    probs_messy = model.predict_proba(df_messy[ALL_FEATURES])
    assert probs_messy.shape == (2, 2)
    assert np.all((probs_messy >= 0.0) & (probs_messy <= 1.0))
    assert np.all(np.isfinite(probs_messy))

    # 5. Verify Streamlit Cloud self-healing fallback rebuilds bit-for-bit identical predictions
    df_raw = pd.read_csv(data_path)
    rebuilt_model = rebuild_locked_production_pipeline(data_path=data_path, report=report)
    probs_pkl = model.predict_proba(df_raw[ALL_FEATURES].head(50))[:, 1]
    probs_rebuilt = rebuilt_model.predict_proba(df_raw[ALL_FEATURES].head(50))[:, 1]
    max_diff = float(np.max(np.abs(probs_pkl - probs_rebuilt)))
    assert max_diff < 1e-12, f"Mismatch antara model.pkl dan rebuilt fallback: {max_diff}"

    # 6. Verify requirements.txt is clean for Streamlit Community Cloud
    req_lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    req_pkgs = {line.split(">=")[0].split("==")[0].split("<")[0].strip() for line in req_lines}
    for required_pkg in ("streamlit", "pandas", "numpy", "scikit-learn", "plotly", "joblib"):
        assert required_pkg in req_pkgs, f"Paket wajib hilang di requirements.txt: {required_pkg}"
    for forbidden_pkg in ("pickle", "sklearn", "os", "sys", "imbalanced-learn"):
        assert forbidden_pkg not in req_pkgs, f"Paket bermasalah/tidak perlu di requirements.txt: {forbidden_pkg}"

    # 7. Verify performance sanity & controlled overfitting
    tm = report["selected_model"]["test_metrics"]
    assert tm["roc_auc"] >= 0.85, f"Test ROC-AUC terlalu rendah: {tm['roc_auc']}"
    assert tm["overfit_gap_acc"] < 0.12, f"Overfitting gap terlalu tinggi: {tm['overfit_gap_acc']}"

    print(
        f"ALL VERIFICATION TESTS PASSED (7/7 test groups, 7/7 anti-leakage checks, "
        f"fallback max_diff={max_diff:.2e})."
    )


if __name__ == "__main__":
    run_all_tests()
