"""Automated verification suite for zero data leakage, pipeline parity, and model integrity."""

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

from src.pipeline_utils import ALL_FEATURES, ClinicalValueSanitizer  # noqa: E402


def run_all_tests() -> None:
    report_path = ROOT_DIR / "artifacts" / "training_report.json"
    model_path = ROOT_DIR / "model.pkl"
    data_path = ROOT_DIR / "kagglecolab" / "heart.csv"

    assert data_path.exists(), "Dataset heart.csv tidak ditemukan."
    assert model_path.exists(), "Model produksi model.pkl tidak ditemukan."
    assert report_path.exists(), "Laporan artifacts/training_report.json tidak ditemukan."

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

    # 3. Verify ClinicalValueSanitizer converts invalid 0 values to NaN cleanly
    sanitizer = ClinicalValueSanitizer()
    df_sample = pd.DataFrame(
        [
            {
                "Age": 55,
                "Sex": "M",
                "ChestPainType": "ASY",
                "RestingBP": 0,
                "Cholesterol": 0,
                "FastingBS": 1,
                "RestingECG": "ST",
                "MaxHR": 120,
                "ExerciseAngina": "Y",
                "Oldpeak": 1.5,
                "ST_Slope": "Flat",
            }
        ]
    )
    sanitized = sanitizer.transform(df_sample)
    assert np.isnan(sanitized.loc[0, "RestingBP"]), "RestingBP=0 harus diubah menjadi NaN."
    assert np.isnan(sanitized.loc[0, "Cholesterol"]), "Cholesterol=0 harus diubah menjadi NaN."

    # 4. Verify saved model.pkl loads cleanly and predicts valid probabilities on raw & zero inputs
    model = joblib.load(model_path)
    probs_zero = model.predict_proba(df_sample[ALL_FEATURES])
    assert probs_zero.shape == (1, 2)
    assert 0.0 <= float(probs_zero[0, 1]) <= 1.0
    assert not np.isnan(probs_zero).any()

    # 5. Verify batch inference on dataset sample
    df_raw = pd.read_csv(data_path)
    batch_probs = model.predict_proba(df_raw[ALL_FEATURES].head(25))[:, 1]
    assert len(batch_probs) == 25
    assert np.all((batch_probs >= 0.0) & (batch_probs <= 1.0))

    # 6. Verify performance sanity & controlled overfitting
    tm = report["selected_model"]["test_metrics"]
    assert tm["roc_auc"] >= 0.85, f"Test ROC-AUC terlalu rendah: {tm['roc_auc']}"
    assert tm["overfit_gap_acc"] < 0.12, f"Overfitting gap terlalu tinggi: {tm['overfit_gap_acc']}"

    print("ALL VERIFICATION TESTS PASSED (6/6 test groups, 7/7 anti-leakage checks).")


if __name__ == "__main__":
    run_all_tests()
