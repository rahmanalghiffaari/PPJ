"""Reusable interactive Plotly visualization builders for the CRISP-DM Heart Disease app."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PRIMARY_RED = "#D93848"
PRIMARY_TEAL = "#1B8A7A"
PRIMARY_BLUE = "#2563EB"
PRIMARY_AMBER = "#D97706"
MUTED_SLATE = "#64748B"

TARGET_COLORS = {"Normal (0)": PRIMARY_TEAL, "Heart Disease (1)": PRIMARY_RED}


def plot_target_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df["HeartDisease"].value_counts().sort_index()
    labels = ["Normal (0)", "Heart Disease (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    pcts = [v / sum(values) * 100 for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                text=[f"{v} pasien ({p:.1f}%)" for v, p in zip(values, pcts)],
                textposition="outside",
                marker_color=[PRIMARY_TEAL, PRIMARY_RED],
                width=0.52,
            )
        ]
    )
    fig.update_layout(
        title="Distribusi Variabel Target (HeartDisease)",
        yaxis_title="Jumlah Pasien",
        xaxis_title="Kelas Target",
        yaxis=dict(range=[0, max(values) * 1.18]),
        height=370,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_cohort_composition(cohorts: List[Dict[str, Any]]) -> go.Figure:
    cdf = pd.DataFrame(cohorts)
    fig = px.bar(
        cdf,
        x="Sumber Dataset (UCI)",
        y="Jumlah Observasi Awal",
        text="Jumlah Observasi Awal",
        color="Sumber Dataset (UCI)",
        color_discrete_sequence=["#2563EB", "#0EA5E9", "#D93848", "#F59E0B", "#10B981"],
        title="Komposisi 5 Kohort UCI Penyusun Dataset (Total Awal 1.190 → 918 Setelah Deduplikasi)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        showlegend=False,
        yaxis=dict(range=[0, 360]),
        height=360,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_cholesterol_anomaly(df: pd.DataFrame) -> go.Figure:
    tmp = df.copy()
    tmp["Status Kolesterol"] = np.where(
        tmp["Cholesterol"] == 0,
        "Cholesterol = 0 (Anomali / Tidak Tercatat)",
        "Cholesterol > 0 (Valid secara Klinis)",
    )
    grouped = (
        tmp.groupby("Status Kolesterol")["HeartDisease"]
        .agg(["count", "mean"])
        .reset_index()
    )
    grouped["Persen_HD"] = grouped["mean"] * 100

    fig = go.Figure(
        data=[
            go.Bar(
                x=grouped["Status Kolesterol"],
                y=grouped["Persen_HD"],
                text=[
                    f"{p:.1f}% positif<br>(n={c})"
                    for p, c in zip(grouped["Persen_HD"], grouped["count"])
                ],
                textposition="outside",
                marker_color=[PRIMARY_RED, PRIMARY_BLUE],
                width=0.48,
            )
        ]
    )
    fig.update_layout(
        title="Dampak Artefak Kohort: Proporsi HeartDisease pada Cholesterol = 0 vs Valid",
        yaxis_title="Persentase HeartDisease = 1 (%)",
        yaxis=dict(range=[0, 108]),
        height=370,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_numeric_feature_distribution(
    df: pd.DataFrame, feature: str, exclude_zero: bool = True
) -> go.Figure:
    plot_df = df[[feature, "HeartDisease"]].copy()
    subtitle = ""
    if exclude_zero and feature in ("RestingBP", "Cholesterol"):
        n_zero = int((plot_df[feature] <= 0).sum())
        plot_df = plot_df[plot_df[feature] > 0]
        subtitle = f" (menyingkirkan {n_zero} nilai anomali = 0)"

    plot_df["Status"] = plot_df["HeartDisease"].map(
        {0: "Normal (0)", 1: "Heart Disease (1)"}
    )
    fig = px.histogram(
        plot_df,
        x=feature,
        color="Status",
        barmode="overlay",
        marginal="box",
        opacity=0.65,
        nbins=28,
        color_discrete_map=TARGET_COLORS,
        title=f"Distribusi {feature} Berdasarkan Status Penyakit Jantung{subtitle}",
    )
    fig.update_layout(height=420, margin=dict(t=55, b=40, l=45, r=20))
    return fig


def plot_categorical_risk_rate(df: pd.DataFrame, feature: str) -> go.Figure:
    plot_df = df[[feature, "HeartDisease"]].copy()
    plot_df[feature] = plot_df[feature].astype(str)
    summary = (
        plot_df.groupby(feature)["HeartDisease"]
        .agg(total="count", positive="sum", rate="mean")
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    summary["negative"] = summary["total"] - summary["positive"]
    summary["rate_pct"] = summary["rate"] * 100

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Normal (0)",
            x=summary[feature],
            y=summary["negative"],
            marker_color=PRIMARY_TEAL,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Heart Disease (1)",
            x=summary[feature],
            y=summary["positive"],
            marker_color=PRIMARY_RED,
            text=[f"{r:.1f}% HD" for r in summary["rate_pct"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="stack",
        title=f"Distribusi & Persentase Risiko Penyakit Jantung Menurut {feature}",
        xaxis_title=feature,
        yaxis_title="Jumlah Pasien",
        height=400,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    clean = df.copy()
    clean["RestingBP"] = pd.to_numeric(clean["RestingBP"], errors="coerce").astype(float)
    clean["Cholesterol"] = pd.to_numeric(clean["Cholesterol"], errors="coerce").astype(float)
    clean.loc[clean["RestingBP"] <= 0, "RestingBP"] = np.nan
    clean.loc[clean["Cholesterol"] <= 0, "Cholesterol"] = np.nan
    num_cols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak", "HeartDisease"]
    corr = clean[num_cols].corr().round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Matriks Korelasi Fitur Numerik (Setelah Nilai Anomali 0 Dikonversi ke NaN)",
    )
    fig.update_layout(height=440, margin=dict(t=55, b=40, l=45, r=20))
    return fig


def plot_cv_model_comparison(comparison: List[Dict[str, Any]]) -> go.Figure:
    cdf = pd.DataFrame(comparison).sort_values("cv_roc_auc", ascending=True)
    colors = [PRIMARY_RED if sel else PRIMARY_BLUE for sel in cdf["is_selected"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=cdf["model"],
            x=cdf["cv_roc_auc"],
            orientation="h",
            error_x=dict(type="data", array=cdf["cv_roc_auc_std"], visible=True),
            marker_color=colors,
            text=[
                f"{val:.4f} ± {std:.4f}" + (" ★ TERPILIH" if sel else "")
                for val, std, sel in zip(
                    cdf["cv_roc_auc"], cdf["cv_roc_auc_std"], cdf["is_selected"]
                )
            ],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Perbandingan 5-Fold Stratified CV ROC-AUC pada X_train (Kriteria Seleksi Model)",
        xaxis_title="CV ROC-AUC (Mean ± Std)",
        xaxis=dict(range=[0.78, 1.01]),
        height=390,
        margin=dict(t=55, b=40, l=150, r=90),
    )
    return fig


def plot_overfitting_comparison(comparison: List[Dict[str, Any]]) -> go.Figure:
    cdf = pd.DataFrame(comparison)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Training Accuracy",
            x=cdf["model"],
            y=cdf["train_accuracy"],
            marker_color="#94A3B8",
            text=[f"{v:.3f}" for v in cdf["train_accuracy"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="5-Fold CV Accuracy (X_train)",
            x=cdf["model"],
            y=cdf["cv_accuracy"],
            marker_color=PRIMARY_BLUE,
            text=[f"{v:.3f}" for v in cdf["cv_accuracy"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Hold-Out Test Accuracy",
            x=cdf["model"],
            y=cdf["test_accuracy"],
            marker_color=PRIMARY_TEAL,
            text=[f"{v:.3f}" for v in cdf["test_accuracy"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Analisis Overfitting: Training vs 5-Fold CV vs Hold-Out Test Accuracy",
        yaxis_title="Accuracy",
        yaxis=dict(range=[0.70, 1.06]),
        height=420,
        margin=dict(t=55, b=50, l=45, r=20),
    )
    return fig


def plot_imbalance_experiment(imbalance_rows: List[Dict[str, Any]]) -> go.Figure:
    idf = pd.DataFrame(imbalance_rows)
    fig = go.Figure()
    for metric, label, color in [
        ("cv_roc_auc", "CV ROC-AUC", PRIMARY_BLUE),
        ("cv_f1", "CV F1-Score", PRIMARY_TEAL),
        ("cv_recall", "CV Recall", PRIMARY_RED),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                x=idf["strategy"],
                y=idf[metric],
                marker_color=color,
                text=[f"{v:.4f}" for v in idf[metric]],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Eksperimen Penanganan Kelas pada X_train CV (Original vs Class Weight vs SMOTE In-Fold)",
        yaxis_title="Skor 5-Fold CV",
        yaxis=dict(range=[0.75, 1.02]),
        height=390,
        margin=dict(t=55, b=45, l=45, r=20),
    )
    return fig


def plot_leakage_demo(demo: Dict[str, Any]) -> go.Figure:
    metrics = ["ROC-AUC", "F1-Score", "Accuracy"]
    clean_vals = [demo["clean_cv_roc_auc"], demo["clean_cv_f1"], demo["clean_cv_accuracy"]]
    leaky_vals = [demo["leaky_cv_roc_auc"], demo["leaky_cv_f1"], demo["leaky_cv_accuracy"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Alur BENAR (Pipeline & SMOTE di Dalam Fold CV)",
            x=metrics,
            y=clean_vals,
            marker_color=PRIMARY_TEAL,
            text=[f"{v:.4f}" for v in clean_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Alur SALAH (Preprocess & SMOTE Sebelum Split — Leakage)",
            x=metrics,
            y=leaky_vals,
            marker_color=PRIMARY_RED,
            text=[f"{v:.4f}" for v in leaky_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Simulasi Edukasi: Inflasi Skor Semu Akibat Data Leakage Sebelum Split",
        yaxis_title="Skor 5-Fold CV",
        yaxis=dict(range=[0.75, 1.04]),
        height=370,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_confusion_matrix(cm: Dict[str, int], title: str) -> go.Figure:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    labels = [
        [f"TN = {cm['tn']}<br>(Benar Normal)", f"FP = {cm['fp']}<br>(False Alarm)"],
        [f"FN = {cm['fn']}<br>(Terlewat!)", f"TP = {cm['tp']}<br>(Benar Sakit)"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Prediksi: Normal (0)", "Prediksi: Heart Disease (1)"],
            y=["Aktual: Normal (0)", "Aktual: Heart Disease (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        title=title,
        height=370,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_roc_curves(roc_by_model: Dict[str, Dict[str, Any]], selected_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.50)",
            line=dict(dash="dash", color=MUTED_SLATE),
        )
    )
    palette = ["#D93848", "#2563EB", "#1B8A7A", "#D97706", "#7C3AED", "#0891B2"]
    for idx, (name, curve) in enumerate(roc_by_model.items()):
        is_sel = name == selected_name
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=f"{name} (AUC = {curve['auc']:.4f})" + (" ★" if is_sel else ""),
                line=dict(
                    width=3.5 if is_sel else 1.8,
                    color=PRIMARY_RED if is_sel else palette[(idx + 1) % len(palette)],
                ),
            )
        )
    fig.update_layout(
        title="Kurva ROC Multi-Model pada Hold-Out Test Set (n = 184)",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall / Sensitivity)",
        height=430,
        margin=dict(t=55, b=40, l=45, r=20),
        legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
    )
    return fig


def plot_pr_curve(pr_curve: Dict[str, Any], selected_name: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pr_curve["recall"],
            y=pr_curve["precision"],
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(27, 138, 122, 0.14)",
            line=dict(color=PRIMARY_TEAL, width=3),
            name=f"{selected_name} (PR-AUC = {pr_curve['ap']:.4f})",
        )
    )
    fig.update_layout(
        title=f"Kurva Precision-Recall — {selected_name} (PR-AUC = {pr_curve['ap']:.4f})",
        xaxis_title="Recall (Sensitivity)",
        yaxis_title="Precision",
        yaxis=dict(range=[0.4, 1.03]),
        height=390,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_calibration_curve(cal_curve: Dict[str, Any], selected_name: str, brier: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Kalibrasi Sempurna",
            line=dict(dash="dash", color=MUTED_SLATE),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cal_curve["prob_pred"],
            y=cal_curve["prob_true"],
            mode="lines+markers",
            name=f"{selected_name} (Brier = {brier:.4f})",
            line=dict(color=PRIMARY_BLUE, width=3),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title=f"Kurva Kalibrasi Probabilitas Risiko (Brier Score = {brier:.4f})",
        xaxis_title="Rata-rata Probabilitas Prediksi",
        yaxis_title="Proporsi Kasus Positif Aktual",
        height=390,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_threshold_tradeoff(oof_analysis: Dict[str, Any]) -> go.Figure:
    tdf = pd.DataFrame(oof_analysis["threshold_sweep"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=tdf["threshold"], y=tdf["recall"], mode="lines+markers",
            name="Recall / Sensitivity", line=dict(color=PRIMARY_RED, width=3)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tdf["threshold"], y=tdf["specificity"], mode="lines+markers",
            name="Specificity", line=dict(color=PRIMARY_TEAL, width=3)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tdf["threshold"], y=tdf["f1"], mode="lines+markers",
            name="F1-Score", line=dict(color=PRIMARY_BLUE, width=2.5, dash="dot")
        )
    )
    fig.add_vline(
        x=0.50, line_dash="dash", line_color=MUTED_SLATE,
        annotation_text="Default (0.50)", annotation_position="top right"
    )
    scr_thr = oof_analysis["oof_screening_threshold"]
    if abs(scr_thr - 0.50) > 1e-6:
        fig.add_vline(
            x=scr_thr, line_dash="dash", line_color=PRIMARY_AMBER,
            annotation_text=f"Skrining OOF ({scr_thr:.2f})", annotation_position="bottom left"
        )
    fig.update_layout(
        title="Trade-off Threshold Keputusan (Dikalibrasi Murni dari Out-of-Fold X_train)",
        xaxis_title="Threshold Probabilitas",
        yaxis_title="Nilai Metrik",
        yaxis=dict(range=[0.45, 1.03]),
        height=400,
        margin=dict(t=55, b=40, l=45, r=20),
    )
    return fig


def plot_permutation_importance(perm_rows: List[Dict[str, Any]]) -> go.Figure:
    pdf = pd.DataFrame(perm_rows).sort_values("importance_mean", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                y=pdf["feature"],
                x=pdf["importance_mean"],
                orientation="h",
                error_x=dict(type="data", array=pdf["importance_std"], visible=True),
                marker_color=[
                    PRIMARY_RED if v >= 0.02 else PRIMARY_BLUE if v > 0 else MUTED_SLATE
                    for v in pdf["importance_mean"]
                ],
                text=[f"{v:+.4f}" for v in pdf["importance_mean"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Permutation Feature Importance (Penurunan ROC-AUC pada Hold-Out Test Set)",
        xaxis_title="Rata-rata Penurunan ROC-AUC (25 Permutasi)",
        height=430,
        margin=dict(t=55, b=40, l=135, r=70),
    )
    return fig


def plot_risk_gauge(probability: float, threshold: float) -> go.Figure:
    pct = probability * 100
    bar_color = PRIMARY_RED if probability >= threshold else (PRIMARY_AMBER if probability >= 0.30 else PRIMARY_TEAL)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Estimasi Probabilitas Risiko Penyakit Jantung"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 30], "color": "rgba(27, 138, 122, 0.20)"},
                    {"range": [30, threshold * 100], "color": "rgba(217, 119, 6, 0.20)"},
                    {"range": [threshold * 100, 100], "color": "rgba(217, 56, 72, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(t=55, b=15, l=25, r=25))
    return fig
