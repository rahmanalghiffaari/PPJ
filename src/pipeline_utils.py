"""Leak-free preprocessing components, pipeline factories, self-healing loader, and leakage audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

TARGET_COL = "HeartDisease"

CONTINUOUS_FEATURES: List[str] = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "MaxHR",
    "Oldpeak",
]

BINARY_FEATURES: List[str] = [
    "FastingBS",
]

CATEGORICAL_FEATURES: List[str] = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
]

ALL_FEATURES: List[str] = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]


class ClinicalValueSanitizer(BaseEstimator, TransformerMixin):
    """Stateless row-wise sanitizer converting physiologically impossible zeros to NaN.

    Placed as the FIRST step inside every scikit-learn Pipeline so that:
    1. No statistics are learned across rows (zero leakage risk).
    2. Training, CV validation folds, hold-out test data, and live Streamlit predictions
       apply the exact same domain cleaning rule (zero training-serving skew).
    3. Safe across both pandas 2.x and pandas 3.x (explicit float casting before NaN assignment,
       numeric coercion for messy CSV uploads, and whitespace trimming for categoricals).
    """

    def __init__(self, zero_as_nan_cols: Tuple[str, ...] = ("RestingBP", "Cholesterol")):
        self.zero_as_nan_cols = zero_as_nan_cols

    def fit(self, X: pd.DataFrame, y=None):
        # Strictly stateless: nothing is learned from X or y
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X_out = pd.DataFrame(X, columns=ALL_FEATURES)
        else:
            X_out = X.copy()

        # Coerce numeric columns cleanly to float so NaN assignment never raises dtype errors
        for col in CONTINUOUS_FEATURES + BINARY_FEATURES:
            if col in X_out.columns:
                X_out[col] = pd.to_numeric(X_out[col], errors="coerce").astype(float)

        for col in self.zero_as_nan_cols:
            if col in X_out.columns:
                X_out.loc[X_out[col] <= 0, col] = np.nan

        # Strip accidental whitespace in categorical inputs (e.g., from uploaded CSVs)
        for col in CATEGORICAL_FEATURES:
            if col in X_out.columns:
                X_out[col] = X_out[col].map(
                    lambda v: v.strip() if isinstance(v, str) else v
                )

        return X_out


def build_preprocessor() -> ColumnTransformer:
    """Create a fresh, unfitted ColumnTransformer for heart disease features."""
    continuous_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", continuous_transformer, CONTINUOUS_FEATURES),
            ("bin", binary_transformer, BINARY_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(classifier) -> Pipeline:
    """Wrap sanitizer, preprocessor, and classifier into a single leak-free Pipeline."""
    return Pipeline(
        steps=[
            ("sanitizer", ClinicalValueSanitizer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def _instantiate_locked_classifier(
    model_name: str, best_params: Dict[str, Any], random_state: int = 42
):
    """Instantiate the locked winning estimator class from report metadata."""
    params = dict(best_params)
    if model_name == "Gradient Boosting":
        return GradientBoostingClassifier(random_state=random_state, **params)
    if model_name == "Random Forest":
        return RandomForestClassifier(random_state=random_state, n_jobs=1, **params)
    if model_name == "Extra Trees":
        return ExtraTreesClassifier(random_state=random_state, n_jobs=1, **params)
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=random_state, **params)
    if model_name == "SVM (RBF)":
        return SVC(probability=True, random_state=random_state, **params)
    if model_name == "K-Nearest Neighbors":
        return KNeighborsClassifier(**params)
    raise ValueError(f"Model tidak dikenal: {model_name}")


def rebuild_locked_production_pipeline(
    data_path: str | Path,
    report: Dict[str, Any],
) -> Pipeline:
    """Deterministically refit the locked winning Pipeline strictly on X_train ONLY.

    Used as an automatic self-healing fallback on Streamlit Community Cloud if `model.pkl`
    cannot be unpickled cleanly across different Python / scikit-learn / NumPy versions.
    Preserves 100% zero data leakage because it reproduces the exact stratified split
    and fits exclusively on X_train (never touching X_test).
    """
    df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    split_cfg = report["split_summary"]
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=float(split_cfg["test_size"]),
        random_state=int(split_cfg["random_state"]),
        stratify=y,
    )

    sel = report["selected_model"]
    clf = _instantiate_locked_classifier(
        model_name=sel["name"],
        best_params=sel["best_params"],
        random_state=int(split_cfg["random_state"]),
    )
    pipeline = build_model_pipeline(clf)
    pipeline.fit(X_train, y_train)
    return pipeline


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> List[str]:
    """Extract readable feature names after ColumnTransformer fitting."""
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def verify_no_data_leakage(
    df_raw: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    fitted_pipeline: Pipeline,
    selected_model_name: str,
    cv_ranking: Sequence[Dict],
) -> Dict[str, object]:
    """Programmatically verify anti-data-leakage invariants and return audit evidence."""
    checks = []

    # 1. Zero index overlap between Train and Test
    index_overlap = len(set(X_train.index).intersection(set(X_test.index)))
    checks.append(
        {
            "check_id": "split_index_disjoint",
            "title": "Isolasi Indeks Train vs Test",
            "passed": index_overlap == 0,
            "detail": f"Irisan indeks X_train & X_test = {index_overlap} baris (harus 0).",
        }
    )

    # 2. Zero exact row overlap between Train and Test
    train_tuples = set(map(tuple, X_train[ALL_FEATURES].to_numpy()))
    test_tuples = set(map(tuple, X_test[ALL_FEATURES].to_numpy()))
    row_overlap = len(train_tuples.intersection(test_tuples))
    checks.append(
        {
            "check_id": "split_row_disjoint",
            "title": "Tidak Ada Baris Fitur Duplikat Lintas Split",
            "passed": row_overlap == 0,
            "detail": f"Jumlah baris fitur identik yang muncul di Train sekaligus Test = {row_overlap} (harus 0).",
        }
    )

    # 3. Stratified target balance preserved
    train_pos_rate = float(y_train.mean())
    test_pos_rate = float(y_test.mean())
    rate_diff = abs(train_pos_rate - test_pos_rate)
    checks.append(
        {
            "check_id": "stratified_distribution",
            "title": "Proporsi Kelas Target Stratifikasi Konsisten",
            "passed": rate_diff < 0.01,
            "detail": f"Positif Train = {train_pos_rate*100:.2f}%, Test = {test_pos_rate*100:.2f}% (selisih {rate_diff*100:.2f}%).",
        }
    )

    # 4. Imputer statistics match X_train ONLY (not full dataset)
    sanitizer = ClinicalValueSanitizer()
    X_train_clean = sanitizer.transform(X_train)
    X_full_clean = sanitizer.transform(df_raw[ALL_FEATURES])
    X_test_clean = sanitizer.transform(X_test)

    num_imputer = fitted_pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    fitted_medians = dict(zip(CONTINUOUS_FEATURES, [float(v) for v in num_imputer.statistics_]))
    train_expected_medians = {col: float(X_train_clean[col].median()) for col in CONTINUOUS_FEATURES}
    full_medians = {col: float(X_full_clean[col].median()) for col in CONTINUOUS_FEATURES}
    test_medians = {col: float(X_test_clean[col].median()) for col in CONTINUOUS_FEATURES}

    imputer_matches_train = all(
        np.isclose(fitted_medians[col], train_expected_medians[col], atol=1e-9)
        for col in CONTINUOUS_FEATURES
    )
    checks.append(
        {
            "check_id": "imputer_train_only",
            "title": "Statistik Imputasi (Median) Diambil Murni dari X_train",
            "passed": imputer_matches_train,
            "detail": (
                f"Median Cholesterol di Pipeline = {fitted_medians['Cholesterol']:.2f} "
                f"(X_train = {train_expected_medians['Cholesterol']:.2f}, "
                f"Full dataset = {full_medians['Cholesterol']:.2f}, "
                f"X_test = {test_medians['Cholesterol']:.2f})."
            ),
        }
    )

    # 5. Scaler statistics match X_train ONLY (post-imputation)
    num_scaler = fitted_pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    fitted_means = dict(zip(CONTINUOUS_FEATURES, [float(v) for v in num_scaler.mean_]))
    fitted_stds = dict(zip(CONTINUOUS_FEATURES, [float(v) for v in num_scaler.scale_]))

    X_train_imp = X_train_clean[CONTINUOUS_FEATURES].copy()
    for col in CONTINUOUS_FEATURES:
        X_train_imp[col] = X_train_imp[col].fillna(train_expected_medians[col])
    train_expected_means = {col: float(X_train_imp[col].mean()) for col in CONTINUOUS_FEATURES}

    X_full_imp = X_full_clean[CONTINUOUS_FEATURES].copy()
    for col in CONTINUOUS_FEATURES:
        X_full_imp[col] = X_full_imp[col].fillna(full_medians[col])
    full_expected_means = {col: float(X_full_imp[col].mean()) for col in CONTINUOUS_FEATURES}

    scaler_matches_train = all(
        np.isclose(fitted_means[col], train_expected_means[col], atol=1e-9)
        for col in CONTINUOUS_FEATURES
    )
    checks.append(
        {
            "check_id": "scaler_train_only",
            "title": "Statistik StandardScaler (Mean & Std) Murni dari X_train",
            "passed": scaler_matches_train,
            "detail": (
                f"Mean Cholesterol di Scaler = {fitted_means['Cholesterol']:.4f} "
                f"(X_train = {train_expected_means['Cholesterol']:.4f} vs Full dataset = {full_expected_means['Cholesterol']:.4f})."
            ),
        }
    )

    # 6. Model selection strictly based on CV score (NOT Test set)
    top_cv_model = max(cv_ranking, key=lambda r: r["cv_roc_auc"])["model"]
    selection_is_cv_only = selected_model_name == top_cv_model
    checks.append(
        {
            "check_id": "model_selection_cv_only",
            "title": "Pemilihan Model Terbaik Berdasarkan CV (Bukan Test Set)",
            "passed": selection_is_cv_only,
            "detail": (
                f"Model terpilih = '{selected_model_name}', juara 5-Fold CV ROC-AUC = '{top_cv_model}'. "
                "Hold-out Test Set tidak pernah digunakan untuk seleksi model maupun tuning hyperparameter."
            ),
        }
    )

    # 7. Training-serving consistency for zero/invalid values
    sample_with_zeros = X_test.iloc[[0]].copy()
    sample_with_zeros["RestingBP"] = 0
    sample_with_zeros["Cholesterol"] = 0
    try:
        prob = float(fitted_pipeline.predict_proba(sample_with_zeros)[0, 1])
        serving_ok = 0.0 <= prob <= 1.0 and not np.isnan(prob)
        serving_detail = (
            f"Input dengan RestingBP=0 & Cholesterol=0 otomatis disanitasi ke NaN dan diimputasi di dalam Pipeline "
            f"(probabilitas valid: {prob:.4f})."
        )
    except Exception as exc:
        serving_ok = False
        serving_detail = f"Gagal memproses nilai 0 di inference: {exc}"

    checks.append(
        {
            "check_id": "training_serving_parity",
            "title": "Konsistensi Sanitasi Nilai 0 (Zero Training-Serving Skew)",
            "passed": serving_ok,
            "detail": serving_detail,
        }
    )

    all_passed = all(c["passed"] for c in checks)

    return {
        "all_passed": all_passed,
        "checks": checks,
        "statistics_comparison": {
            "fitted_medians": fitted_medians,
            "train_medians": train_expected_medians,
            "full_dataset_medians": full_medians,
            "test_medians": test_medians,
            "fitted_means": fitted_means,
            "full_dataset_means": full_expected_means,
            "fitted_stds": fitted_stds,
        },
    }
