"""
Credit Card Fraud Detection - Training & Evaluation Pipeline
-------------------------------------------------------------
Stack: Python, Scikit-Learn (Isolation Forest, Random Forest, Logistic Regression),
       Imbalanced-learn (SMOTE).

Key Best Practices Enforced:
1. Train/Test stratified split BEFORE any scaling or resampling (zero data leakage).
2. RobustScaler fit ONLY on training Amount (and Time if present).
3. SMOTE applied ONLY on training data; test set remains 100% untouched & imbalanced.
4. Evaluated with imbalanced-data metrics: Precision, Recall, F1, ROC-AUC, PR-AUC.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.datasets import fetch_openml
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
SAMPLE_PATH = BASE_DIR / "data" / "sample_transactions.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load creditcard.csv from disk, or download it from OpenML (id=1597) if missing."""
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if data_path.exists():
        print(f"[INFO] Loading dataset from {data_path} ...")
        df = pd.read_csv(data_path)
    else:
        print("[INFO] Local dataset not found. Downloading ULB Credit Card Fraud dataset from OpenML (id=1597)...")
        dataset = fetch_openml(data_id=1597, as_frame=True, parser="auto")
        df = dataset.frame
        df["Class"] = df["Class"].astype(int)
        df.to_csv(data_path, index=False)
        print(f"[INFO] Dataset saved to {data_path}")

    df["Class"] = df["Class"].astype(int)
    print(f"[INFO] Shape: {df.shape} | Missing values: {int(df.isna().sum().sum())}")
    counts = df["Class"].value_counts().to_dict()
    fraud_pct = (counts.get(1, 0) / len(df)) * 100
    print(f"[INFO] Class distribution: Normal={counts.get(0, 0)}, Fraud={counts.get(1, 0)} ({fraud_pct:.4f}%)")
    return df


def save_sample_dataset(df: pd.DataFrame, sample_path: Path = SAMPLE_PATH, n_normal: int = 150, n_fraud: int = 50) -> None:
    """Save a small sample CSV for quick Streamlit demoing without committing the full 142 MB dataset."""
    normal_sample = df[df["Class"] == 0].sample(n=min(n_normal, (df["Class"] == 0).sum()), random_state=42)
    fraud_sample = df[df["Class"] == 1].sample(n=min(n_fraud, (df["Class"] == 1).sum()), random_state=42)
    sample_df = pd.concat([normal_sample, fraud_sample], axis=0).sample(frac=1.0, random_state=42)
    sample_df.to_csv(sample_path, index=False)
    print(f"[INFO] Saved demo sample ({len(sample_df)} rows) to {sample_path}")


def prepare_data(df: pd.DataFrame) -> dict[str, Any]:
    """Split data first (preventing leakage), scale Amount/Time on train only, and apply SMOTE on train only."""
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].astype(int).copy()
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cols_to_scale = [col for col in ["Time", "Amount"] if col in X_train.columns]
    scaler = RobustScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    if cols_to_scale:
        X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
        X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    print("[INFO] Applying SMOTE to training set only (test set remains untouched)...")
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    print(f"[INFO] Train before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"[INFO] Train after  SMOTE: {pd.Series(y_train_smote).value_counts().to_dict()}")
    print(f"[INFO] Test  (untouched):  {y_test.value_counts().to_dict()}")

    return {
        "X_train_scaled": X_train_scaled,
        "y_train": y_train,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "scaler": scaler,
        "cols_to_scale": cols_to_scale,
        "feature_columns": feature_columns,
    }


def evaluate_predictions(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> dict[str, Any]:
    """Compute imbalanced-data evaluation metrics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "model": name,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_scores)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_class_distribution(y_train: pd.Series, y_train_smote: pd.Series, output_path: Path) -> None:
    """Plot training class distribution before and after SMOTE."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    before_counts = y_train.value_counts().sort_index()
    after_counts = pd.Series(y_train_smote).value_counts().sort_index()

    sns.barplot(x=["Normal (0)", "Fraud (1)"], y=before_counts.values, ax=axes[0], hue=["Normal (0)", "Fraud (1)"], palette=["#2b6cb0", "#e53e3e"], legend=False)
    axes[0].set_title("Training Set Before SMOTE")
    axes[0].set_ylabel("Transaction Count")
    for idx, val in enumerate(before_counts.values):
        axes[0].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    sns.barplot(x=["Normal (0)", "Fraud (1)"], y=after_counts.values, ax=axes[1], hue=["Normal (0)", "Fraud (1)"], palette=["#2b6cb0", "#e53e3e"], legend=False)
    axes[1].set_title("Training Set After SMOTE")
    axes[1].set_ylabel("Transaction Count")
    for idx, val in enumerate(after_counts.values):
        axes[1].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Class Imbalance Handling with SMOTE (Training Set Only)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results: list[dict[str, Any]], output_path: Path) -> None:
    """Plot confusion matrices side by side for all evaluated models."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        cm = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Normal", "Pred Fraud"],
            yticklabels=["Actual Normal", "Actual Fraud"],
            ax=ax,
        )
        ax.set_title(f"{res['model']}\nF1={res['f1_score']:.3f} | Recall={res['recall']:.3f}")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(y_true: np.ndarray, score_map: dict[str, np.ndarray], output_path: Path) -> None:
    """Plot ROC and Precision-Recall curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, scores in score_map.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = roc_auc_score(y_true, scores)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.4f})")

        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
        axes[1].plot(recall, precision, linewidth=2, label=f"{name} (AP = {pr_auc:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    axes[0].set_title("ROC Curve (Untouched Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    baseline_pr = float(np.mean(y_true))
    axes[1].axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_pr:.4f})")
    axes[1].set_title("Precision-Recall Curve (Untouched Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_isolation_scores(y_true: np.ndarray, iso_scores: np.ndarray, output_path: Path) -> None:
    """Plot Isolation Forest anomaly score distribution for Normal vs Fraud transactions."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.kdeplot(iso_scores[y_true == 0], label="Normal (0)", fill=True, alpha=0.4, color="#2b6cb0", ax=ax)
    sns.kdeplot(iso_scores[y_true == 1], label="Fraud (1)", fill=True, alpha=0.4, color="#e53e3e", ax=ax)
    ax.set_title("Isolation Forest Anomaly Score Distribution (Higher = More Anomalous)")
    ax.set_xlabel("Anomaly Score (-decision_function)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> None:
    """Run end-to-end training, evaluation, plotting, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    save_sample_dataset(df)
    data = prepare_data(df)

    X_train_scaled = data["X_train_scaled"]
    y_train = data["y_train"]
    X_train_smote = data["X_train_smote"]
    y_train_smote = data["y_train_smote"]
    X_test_scaled = data["X_test_scaled"]
    y_test = data["y_test"].to_numpy()

    contamination_rate = float(y_train.mean())
    print(f"[INFO] Training Isolation Forest (contamination={contamination_rate:.6f})...")
    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=contamination_rate,
        random_state=42,
        n_jobs=-1,
    )
    iso_forest.fit(X_train_scaled)
    iso_raw_pred = iso_forest.predict(X_test_scaled)
    iso_pred = np.where(iso_raw_pred == -1, 1, 0)
    iso_scores = -iso_forest.decision_function(X_test_scaled)

    print("[INFO] Training SMOTE + Logistic Regression...")
    smote_lr = LogisticRegression(max_iter=1000, random_state=42)
    smote_lr.fit(X_train_smote, y_train_smote)
    lr_pred = smote_lr.predict(X_test_scaled)
    lr_scores = smote_lr.predict_proba(X_test_scaled)[:, 1]

    print("[INFO] Training SMOTE + Random Forest...")
    smote_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    smote_rf.fit(X_train_smote, y_train_smote)
    rf_pred = smote_rf.predict(X_test_scaled)
    rf_scores = smote_rf.predict_proba(X_test_scaled)[:, 1]

    results = [
        evaluate_predictions("Isolation Forest", y_test, iso_pred, iso_scores),
        evaluate_predictions("SMOTE + Logistic Regression", y_test, lr_pred, lr_scores),
        evaluate_predictions("SMOTE + Random Forest", y_test, rf_pred, rf_scores),
    ]

    results_df = pd.DataFrame(results)
    print("\n=== Test Set Evaluation (Untouched Imbalanced Test Set) ===")
    print(results_df.to_string(index=False))

    results_df.to_csv(OUTPUTS_DIR / "metrics_summary.csv", index=False)
    summary_payload = {
        "dataset_rows": int(len(df)),
        "dataset_frauds": int((df["Class"] == 1).sum()),
        "train_rows_before_smote": int(len(y_train)),
        "train_rows_after_smote": int(len(y_train_smote)),
        "test_rows": int(len(y_test)),
        "test_frauds": int((y_test == 1).sum()),
        "cols_scaled": data["cols_to_scale"],
        "models": results,
    }
    (OUTPUTS_DIR / "metrics_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Save plots
    plot_class_distribution(y_train, y_train_smote, OUTPUTS_DIR / "class_distribution.png")
    plot_confusion_matrices(results, OUTPUTS_DIR / "confusion_matrices.png")
    plot_roc_pr_curves(
        y_test,
        {
            "Isolation Forest": iso_scores,
            "SMOTE + Logistic Regression": lr_scores,
            "SMOTE + Random Forest": rf_scores,
        },
        OUTPUTS_DIR / "roc_pr_curves.png",
    )
    plot_isolation_scores(y_test, iso_scores, OUTPUTS_DIR / "isolation_forest_scores.png")

    # Save trained models and scaler
    joblib.dump(iso_forest, MODELS_DIR / "isolation_forest.joblib")
    joblib.dump(smote_lr, MODELS_DIR / "smote_logistic_regression.joblib")
    joblib.dump(smote_rf, MODELS_DIR / "smote_random_forest.joblib")
    joblib.dump(data["scaler"], MODELS_DIR / "amount_scaler.joblib")
    (MODELS_DIR / "feature_columns.json").write_text(
        json.dumps({"feature_columns": data["feature_columns"], "cols_to_scale": data["cols_to_scale"]}, indent=2),
        encoding="utf-8",
    )

    print(f"\n[DONE] Models saved to {MODELS_DIR}")
    print(f"[DONE] Metrics & charts saved to {OUTPUTS_DIR}")


if __name__ == "__main__":
    train_and_evaluate()
