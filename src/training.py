"""Reproducible, zero-data-leakage training & evaluation pipeline for Heart Disease Prediction."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.pipeline_utils import (
    ALL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    TARGET_COL,
    ClinicalValueSanitizer,
    build_model_pipeline,
    build_preprocessor,
    verify_no_data_leakage,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5


def get_candidate_models() -> Dict[str, Tuple[Any, Dict[str, List[Any]], str]]:
    """Return candidate ML algorithms, hyperparameter grids, and clinical rationale."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
            "Model linear terkalibrasi & mudah diinterpretasikan (baseline klinis).",
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [5, 8, 12],
                "classifier__min_samples_leaf": [2, 4],
                "classifier__class_weight": [None, "balanced"],
            },
            "Ensemble bagging pohon keputusan dengan regularisasi kedalaman untuk menekan overfitting.",
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [6, 10],
                "classifier__min_samples_leaf": [2, 4],
                "classifier__class_weight": [None, "balanced"],
            },
            "Ensemble pohon dengan split acak untuk menurunkan varians pada dataset tabular klinis.",
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {
                "classifier__n_estimators": [60, 120],
                "classifier__learning_rate": [0.03, 0.06, 0.1],
                "classifier__max_depth": [2, 3],
                "classifier__subsample": [0.85, 1.0],
            },
            "Ensemble boosting sekuensial yang kuat menangkap interaksi non-linear antar biomarker.",
        ),
        "SVM (RBF)": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.5, 1.0, 3.0],
                "classifier__gamma": ["scale", 0.05],
                "classifier__class_weight": [None, "balanced"],
            },
            "Classifier berbasis margin maksimum & kernel RBF untuk batas keputusan non-linear.",
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [7, 11, 15, 19, 23],
                "classifier__weights": ["uniform", "distance"],
                "classifier__metric": ["euclidean", "manhattan"],
            },
            "Classifier berbasis jarak fitur setelah standarisasi bebas kebocoran data.",
        ),
    }


def run_imbalance_strategy_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> List[Dict[str, Any]]:
    """Compare Original vs Class Weight vs Leak-Free In-Fold SMOTE on X_train CV only.

    Demonstrates:
    1. Proper placement of SMOTE inside imblearn Pipeline (never before train-test split!).
    2. Empirical effect on a nearly balanced (55.3% vs 44.7%) dataset.
    """
    base_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    experiments = {
        "Original (Tanpa Resampling)": build_model_pipeline(clone(base_rf)),
        "Class Weight (balanced)": build_model_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
        ),
        "SMOTE (Di Dalam CV Pipeline)": ImbPipeline(
            steps=[
                ("sanitizer", ClinicalValueSanitizer()),
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("classifier", clone(base_rf)),
            ]
        ),
    }

    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    rows = []
    for label, pipe in experiments.items():
        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )
        rows.append(
            {
                "strategy": label,
                "cv_train_roc_auc": float(np.mean(cv_res["train_roc_auc"])),
                "cv_roc_auc": float(np.mean(cv_res["test_roc_auc"])),
                "cv_f1": float(np.mean(cv_res["test_f1"])),
                "cv_recall": float(np.mean(cv_res["test_recall"])),
                "cv_precision": float(np.mean(cv_res["test_precision"])),
                "cv_accuracy": float(np.mean(cv_res["test_accuracy"])),
            }
        )
    return rows


def run_leakage_education_demo(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, Any]:
    """Educational-only contrast: pre-split SMOTE/preprocessing leakage vs clean in-fold CV.

    NEVER used to build or select the production model; strictly illustrates why
    applying SMOTE & preprocessing before splitting inflates CV metrics artificially.
    """
    rf_demo = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1
    )

    # Clean in-fold ImbPipeline CV on X_train
    clean_pipe = ImbPipeline(
        steps=[
            ("sanitizer", ClinicalValueSanitizer()),
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", clone(rf_demo)),
        ]
    )
    clean_scores = cross_validate(
        clean_pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "f1", "accuracy"], n_jobs=1
    )

    # Leaky anti-pattern (DO NOT USE IN PRODUCTION): preprocess + SMOTE on ALL data before CV
    X_all = df[ALL_FEATURES].copy()
    y_all = df[TARGET_COL].copy()
    X_all_clean = ClinicalValueSanitizer().transform(X_all)
    prep_leaky = build_preprocessor()
    X_all_prep = prep_leaky.fit_transform(X_all_clean)
    X_smote_leaky, y_smote_leaky = SMOTE(random_state=RANDOM_STATE).fit_resample(X_all_prep, y_all)
    leaky_scores = cross_validate(
        clone(rf_demo),
        X_smote_leaky,
        y_smote_leaky,
        cv=cv,
        scoring=["roc_auc", "f1", "accuracy"],
        n_jobs=1,
    )

    return {
        "clean_cv_roc_auc": float(np.mean(clean_scores["test_roc_auc"])),
        "clean_cv_f1": float(np.mean(clean_scores["test_f1"])),
        "clean_cv_accuracy": float(np.mean(clean_scores["test_accuracy"])),
        "leaky_cv_roc_auc": float(np.mean(leaky_scores["test_roc_auc"])),
        "leaky_cv_f1": float(np.mean(leaky_scores["test_f1"])),
        "leaky_cv_accuracy": float(np.mean(leaky_scores["test_accuracy"])),
        "note": (
            "Simulasi edukasi semata: melakukan preprocessing + SMOTE sebelum pemisahan data "
            "menyebabkan tetangga sintetis muncul di fold latih sekaligus validasi, sehingga "
            "skor CV terlihat lebih tinggi secara semu (optimistic bias)."
        ),
    }


def compute_oof_threshold_analysis(
    best_estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, Any]:
    """Tune decision threshold strictly on Out-of-Fold (OOF) training predictions (zero test leakage)."""
    oof_probs = cross_val_predict(
        clone(best_estimator),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresholds = np.round(np.arange(0.20, 0.81, 0.05), 2)
    sweep = []
    for thr in thresholds:
        preds = (oof_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sweep.append(
            {
                "threshold": float(thr),
                "accuracy": float(accuracy_score(y_train, preds)),
                "precision": float(precision_score(y_train, preds, zero_division=0)),
                "recall": float(recall_score(y_train, preds, zero_division=0)),
                "specificity": float(specificity),
                "f1": float(f1_score(y_train, preds, zero_division=0)),
                "fn": int(fn),
                "fp": int(fp),
            }
        )

    best_f1_row = max(sweep, key=lambda r: r["f1"])
    # High-sensitivity screening threshold: highest F1 among thresholds with OOF recall >= 0.90
    high_recall_candidates = [r for r in sweep if r["recall"] >= 0.90]
    screening_row = (
        max(high_recall_candidates, key=lambda r: r["f1"])
        if high_recall_candidates
        else best_f1_row
    )

    return {
        "oof_roc_auc": float(roc_auc_score(y_train, oof_probs)),
        "oof_f1_at_050": float(f1_score(y_train, (oof_probs >= 0.50).astype(int))),
        "default_threshold": 0.50,
        "oof_best_f1_threshold": float(best_f1_row["threshold"]),
        "oof_screening_threshold": float(screening_row["threshold"]),
        "oof_screening_recall": float(screening_row["recall"]),
        "oof_screening_specificity": float(screening_row["specificity"]),
        "threshold_sweep": sweep,
    }


def train_and_evaluate(
    data_path: str | Path = "kagglecolab/heart.csv",
    model_output_path: str | Path = "model.pkl",
    artifacts_dir: str | Path = "artifacts",
) -> Dict[str, Any]:
    """Execute end-to-end leak-free CRISP-DM pipeline and export model + report artifacts."""
    data_path = Path(data_path)
    model_output_path = Path(model_output_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load & Audit Raw Data
    # ------------------------------------------------------------------
    df_raw = pd.read_csv(data_path)
    n_raw = int(len(df_raw))
    n_duplicates = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)

    try:
        rel_source = data_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        rel_source = data_path.name

    data_audit = {
        "source_file": rel_source,
        "raw_rows": n_raw,
        "duplicate_rows_removed": n_duplicates,
        "clean_rows": int(len(df)),
        "n_features": len(ALL_FEATURES),
        "target_counts": {str(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()},
        "target_positive_rate": float(df[TARGET_COL].mean()),
        "explicit_nulls": {col: int(df[col].isnull().sum()) for col in df.columns},
        "anomalies": {
            "resting_bp_zero_count": int((df["RestingBP"] <= 0).sum()),
            "cholesterol_zero_count": int((df["Cholesterol"] <= 0).sum()),
            "cholesterol_zero_pct": float((df["Cholesterol"] <= 0).mean() * 100.0),
            "cholesterol_zero_hd_rate": float(
                df.loc[df["Cholesterol"] <= 0, TARGET_COL].mean() * 100.0
            ),
            "cholesterol_valid_hd_rate": float(
                df.loc[df["Cholesterol"] > 0, TARGET_COL].mean() * 100.0
            ),
            "oldpeak_negative_count": int((df["Oldpeak"] < 0).sum()),
        },
        "feature_groups": {
            "continuous": CONTINUOUS_FEATURES,
            "binary": BINARY_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
    }

    # ------------------------------------------------------------------
    # 2. Strict Train-Test Split FIRST (Before ANY statistical fitting!)
    # ------------------------------------------------------------------
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    split_summary = {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cv_folds": CV_SPLITS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_positive": int(y_train.sum()),
        "train_negative": int((y_train == 0).sum()),
        "train_positive_rate": float(y_train.mean()),
        "test_positive": int(y_test.sum()),
        "test_negative": int((y_test == 0).sum()),
        "test_positive_rate": float(y_test.mean()),
    }

    # ------------------------------------------------------------------
    # 3. 5-Fold Stratified Cross-Validation Tuning on X_train ONLY
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    candidate_specs = get_candidate_models()
    fitted_models: Dict[str, Any] = {}
    cv_records: List[Dict[str, Any]] = []

    print("=" * 72)
    print("MELATIH & MENGEVALUASI MODEL DENGAN 5-FOLD STRATIFIED CV (X_train ONLY)")
    print("=" * 72)

    for model_name, (estimator, param_grid, rationale) in candidate_specs.items():
        pipe = build_model_pipeline(estimator)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            refit="roc_auc",
            return_train_score=True,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        best_idx = int(grid.best_index_)
        res = grid.cv_results_

        fitted_models[model_name] = grid.best_estimator_

        cv_train_auc = float(res["mean_train_roc_auc"][best_idx])
        cv_val_auc = float(res["mean_test_roc_auc"][best_idx])
        cv_val_auc_std = float(res["std_test_roc_auc"][best_idx])
        cv_train_acc = float(res["mean_train_accuracy"][best_idx])
        cv_val_acc = float(res["mean_test_accuracy"][best_idx])

        record = {
            "model": model_name,
            "rationale": rationale,
            "best_params": {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()},
            "cv_train_roc_auc": cv_train_auc,
            "cv_roc_auc": cv_val_auc,
            "cv_roc_auc_std": cv_val_auc_std,
            "cv_overfit_gap_auc": float(cv_train_auc - cv_val_auc),
            "cv_train_accuracy": cv_train_acc,
            "cv_accuracy": cv_val_acc,
            "cv_precision": float(res["mean_test_precision"][best_idx]),
            "cv_recall": float(res["mean_test_recall"][best_idx]),
            "cv_f1": float(res["mean_test_f1"][best_idx]),
        }
        cv_records.append(record)
        print(
            f"[CV] {model_name:20s} | CV ROC-AUC: {cv_val_auc:.4f} ± {cv_val_auc_std:.4f} "
            f"| CV F1: {record['cv_f1']:.4f} | CV Recall: {record['cv_recall']:.4f} "
            f"| Gap(AUC): {record['cv_overfit_gap_auc']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Lock Best Model STRICTLY from CV (BEFORE touching X_test!)
    # ------------------------------------------------------------------
    cv_records.sort(key=lambda r: r["cv_roc_auc"], reverse=True)
    best_model_name = cv_records[0]["model"]
    best_pipeline = fitted_models[best_model_name]

    print("-" * 72)
    print(f"MODEL TERPILIH (BERDASARKAN CV ROC-AUC TERBAIK): {best_model_name}")
    print(f"CV ROC-AUC = {cv_records[0]['cv_roc_auc']:.4f} ± {cv_records[0]['cv_roc_auc_std']:.4f}")
    print("-" * 72)

    # OOF threshold calibration strictly on X_train
    oof_threshold_info = compute_oof_threshold_analysis(best_pipeline, X_train, y_train, cv)

    # Imbalance handling comparison strictly on X_train CV
    imbalance_comparison = run_imbalance_strategy_experiment(X_train, y_train, cv)

    # Educational contrast demo (not used for production)
    leakage_edu_demo = run_leakage_education_demo(df, X_train, y_train, cv)

    # ------------------------------------------------------------------
    # 5. Final Unbiased Evaluation on Untouched Hold-Out X_test
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("EVALUASI AKHIR PADA HOLD-OUT TEST SET (184 PASIEN TAK PERNAH DILIHAT)")
    print("=" * 72)

    full_comparison: List[Dict[str, Any]] = []
    test_roc_curves: Dict[str, Dict[str, List[float]]] = {}

    for rec in cv_records:
        name = rec["model"]
        model = fitted_models[name]

        y_train_pred = model.predict(X_train)
        y_train_prob = model.predict_proba(X_train)[:, 1]
        y_test_pred = model.predict(X_test)
        y_test_prob = model.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        test_roc_curves[name] = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "auc": float(roc_auc_score(y_test, y_test_prob)),
        }

        row = {
            **rec,
            "is_selected": name == best_model_name,
            "train_accuracy": float(accuracy_score(y_train, y_train_pred)),
            "train_roc_auc": float(roc_auc_score(y_train, y_train_prob)),
            "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
            "test_precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
            "test_specificity": float(specificity),
            "test_f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_test_prob)),
            "test_pr_auc": float(average_precision_score(y_test, y_test_prob)),
            "test_brier": float(brier_score_loss(y_test, y_test_prob)),
            "overfit_gap_acc": float(
                accuracy_score(y_train, y_train_pred) - accuracy_score(y_test, y_test_pred)
            ),
            "test_cm": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }
        full_comparison.append(row)
        marker = " <-- TERPILIH (CV)" if name == best_model_name else ""
        print(
            f"[TEST] {name:20s} | Test ROC-AUC: {row['test_roc_auc']:.4f} "
            f"| Acc: {row['test_accuracy']:.4f} | F1: {row['test_f1']:.4f} "
            f"| Recall: {row['test_recall']:.4f} | Prec: {row['test_precision']:.4f}{marker}"
        )

    # Detailed evaluation artifacts for the selected best model
    y_test_prob_best = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred_default = (y_test_prob_best >= 0.50).astype(int)
    screening_thr = oof_threshold_info["oof_screening_threshold"]
    y_test_pred_screening = (y_test_prob_best >= screening_thr).astype(int)

    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_test_prob_best)
    cal_true, cal_pred = calibration_curve(y_test, y_test_prob_best, n_bins=8, strategy="quantile")

    cls_report_dict = classification_report(
        y_test,
        y_test_pred_default,
        target_names=["Normal (0)", "Heart Disease (1)"],
        output_dict=True,
        zero_division=0,
    )

    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_test, y_test_pred_screening).ravel()
    screening_test_eval = {
        "threshold": float(screening_thr),
        "accuracy": float(accuracy_score(y_test, y_test_pred_screening)),
        "precision": float(precision_score(y_test, y_test_pred_screening, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred_screening, zero_division=0)),
        "specificity": float(tn_s / (tn_s + fp_s)) if (tn_s + fp_s) > 0 else 0.0,
        "f1": float(f1_score(y_test, y_test_pred_screening, zero_division=0)),
        "cm": {"tn": int(tn_s), "fp": int(fp_s), "fn": int(fn_s), "tp": int(tp_s)},
    }

    # Permutation feature importance on raw 11 features (evaluated on X_test)
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=25,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    feature_importance_rows = [
        {
            "feature": col,
            "importance_mean": float(mean_val),
            "importance_std": float(std_val),
        }
        for col, mean_val, std_val in zip(
            ALL_FEATURES, perm.importances_mean, perm.importances_std
        )
    ]
    feature_importance_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    # ------------------------------------------------------------------
    # 6. Automated Anti-Data Leakage Audit
    # ------------------------------------------------------------------
    leakage_audit = verify_no_data_leakage(
        df_raw=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        fitted_pipeline=best_pipeline,
        selected_model_name=best_model_name,
        cv_ranking=cv_records,
    )

    print("\n" + "=" * 72)
    print("AUDIT ANTI-DATA LEAKAGE")
    print("=" * 72)
    for chk in leakage_audit["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['title']}: {chk['detail']}")

    if not leakage_audit["all_passed"]:
        raise RuntimeError("Audit anti-data leakage GAGAL! Periksa pipeline sebelum deployment.")

    # ------------------------------------------------------------------
    # 7. Save Production Model & Evaluation Artifacts
    # ------------------------------------------------------------------
    joblib.dump(best_pipeline, model_output_path)

    # Save tabular comparison CSV
    comp_df = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Terpilih_CV": r["is_selected"],
                "CV_ROC_AUC": round(r["cv_roc_auc"], 4),
                "CV_ROC_AUC_Std": round(r["cv_roc_auc_std"], 4),
                "CV_F1": round(r["cv_f1"], 4),
                "CV_Recall": round(r["cv_recall"], 4),
                "CV_Accuracy": round(r["cv_accuracy"], 4),
                "Train_Accuracy": round(r["train_accuracy"], 4),
                "Test_ROC_AUC": round(r["test_roc_auc"], 4),
                "Test_Accuracy": round(r["test_accuracy"], 4),
                "Test_Precision": round(r["test_precision"], 4),
                "Test_Recall": round(r["test_recall"], 4),
                "Test_Specificity": round(r["test_specificity"], 4),
                "Test_F1": round(r["test_f1"], 4),
                "Gap_Train_Test_Acc": round(r["overfit_gap_acc"], 4),
            }
            for r in full_comparison
        ]
    )
    comp_df.to_csv(artifacts_dir / "model_comparison.csv", index=False)

    # Save per-patient hold-out predictions for transparent error analysis
    test_pred_df = X_test.copy()
    test_pred_df["Actual_HeartDisease"] = y_test.values
    test_pred_df["Predicted_HeartDisease"] = y_test_pred_default
    test_pred_df["Predicted_Probability"] = np.round(y_test_prob_best, 4)
    test_pred_df["Outcome_Type"] = np.where(
        (test_pred_df["Actual_HeartDisease"] == 1) & (test_pred_df["Predicted_HeartDisease"] == 1),
        "True Positive (TP)",
        np.where(
            (test_pred_df["Actual_HeartDisease"] == 0) & (test_pred_df["Predicted_HeartDisease"] == 0),
            "True Negative (TN)",
            np.where(
                (test_pred_df["Actual_HeartDisease"] == 0) & (test_pred_df["Predicted_HeartDisease"] == 1),
                "False Positive (FP)",
                "False Negative (FN)",
            ),
        ),
    )
    test_pred_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)

    # Save complete JSON report
    best_row = next(r for r in full_comparison if r["model"] == best_model_name)
    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": __import__("sklearn").__version__,
        "data_audit": data_audit,
        "split_summary": split_summary,
        "selected_model": {
            "name": best_model_name,
            "selection_criterion": "5-Fold Stratified CV ROC-AUC tertinggi pada X_train (Test Set tidak disentuh saat seleksi)",
            "best_params": best_row["best_params"],
            "cv_metrics": {
                "roc_auc": best_row["cv_roc_auc"],
                "roc_auc_std": best_row["cv_roc_auc_std"],
                "f1": best_row["cv_f1"],
                "recall": best_row["cv_recall"],
                "precision": best_row["cv_precision"],
                "accuracy": best_row["cv_accuracy"],
                "train_roc_auc": best_row["cv_train_roc_auc"],
                "overfit_gap_auc": best_row["cv_overfit_gap_auc"],
            },
            "test_metrics": {
                "roc_auc": best_row["test_roc_auc"],
                "pr_auc": best_row["test_pr_auc"],
                "brier": best_row["test_brier"],
                "accuracy": best_row["test_accuracy"],
                "precision": best_row["test_precision"],
                "recall": best_row["test_recall"],
                "specificity": best_row["test_specificity"],
                "f1": best_row["test_f1"],
                "train_accuracy": best_row["train_accuracy"],
                "overfit_gap_acc": best_row["overfit_gap_acc"],
                "cm": best_row["test_cm"],
            },
            "classification_report": cls_report_dict,
            "screening_threshold_test_eval": screening_test_eval,
        },
        "model_comparison": full_comparison,
        "imbalance_experiment": imbalance_comparison,
        "oof_threshold_analysis": oof_threshold_info,
        "leakage_education_demo": leakage_edu_demo,
        "curves": {
            "roc_by_model": test_roc_curves,
            "best_pr_curve": {
                "precision": [float(x) for x in pr_prec],
                "recall": [float(x) for x in pr_rec],
                "ap": float(best_row["test_pr_auc"]),
            },
            "best_calibration_curve": {
                "prob_true": [float(x) for x in cal_true],
                "prob_pred": [float(x) for x in cal_pred],
            },
        },
        "permutation_importance": feature_importance_rows,
        "leakage_audit": leakage_audit,
    }

    with open(artifacts_dir / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nModel produksi tersimpan di: {model_output_path.resolve()}")
    print(f"Laporan evaluasi & audit tersimpan di: {(artifacts_dir / 'training_report.json').resolve()}")
    return report
