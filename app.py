"""
Credit Card Fraud Detection - Streamlit Web Application
-------------------------------------------------------
Interactive dashboard for inspecting model evaluation on imbalanced data,
testing single transactions, and running batch CSV fraud detection.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_DIR = BASE_DIR / "data"

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Load trained models, scaler, feature metadata, and evaluation summary."""
    required_files = [
        MODELS_DIR / "isolation_forest.joblib",
        MODELS_DIR / "smote_random_forest.joblib",
        MODELS_DIR / "smote_logistic_regression.joblib",
        MODELS_DIR / "amount_scaler.joblib",
        MODELS_DIR / "feature_columns.json",
    ]
    missing = [str(p.name) for p in required_files if not p.exists()]
    if missing:
        return None, missing

    meta = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    artifacts = {
        "iso_forest": joblib.load(MODELS_DIR / "isolation_forest.joblib"),
        "smote_rf": joblib.load(MODELS_DIR / "smote_random_forest.joblib"),
        "smote_lr": joblib.load(MODELS_DIR / "smote_logistic_regression.joblib"),
        "scaler": joblib.load(MODELS_DIR / "amount_scaler.joblib"),
        "feature_columns": meta["feature_columns"],
        "cols_to_scale": meta["cols_to_scale"],
    }
    return artifacts, []


def scale_features(df_features: pd.DataFrame, scaler, cols_to_scale: list[str]) -> pd.DataFrame:
    """Scale Amount (and Time if present) using the training-fitted RobustScaler."""
    scaled = df_features.copy()
    present_cols = [c for c in cols_to_scale if c in scaled.columns]
    if present_cols:
        scaled[present_cols] = scaler.transform(scaled[present_cols])
    return scaled


def predict_with_model(
    X_scaled: pd.DataFrame,
    artifacts: dict,
    model_name: str,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return binary predictions (0=Normal, 1=Fraud) and continuous risk scores."""
    if model_name == "Isolation Forest":
        raw_pred = artifacts["iso_forest"].predict(X_scaled)
        preds = np.where(raw_pred == -1, 1, 0)
        scores = -artifacts["iso_forest"].decision_function(X_scaled)
        return preds, scores

    model = artifacts["smote_rf"] if model_name == "SMOTE + Random Forest" else artifacts["smote_lr"]
    probs = model.predict_proba(X_scaled)[:, 1]
    preds = (probs >= threshold).astype(int)
    return preds, probs


def main() -> None:
    st.title("💳 Credit Card Fraud Detection (Imbalanced Data)")
    st.caption("Built with Python, Scikit-Learn (Isolation Forest, Random Forest, Logistic Regression) & Imbalanced-learn (SMOTE)")

    artifacts, missing = load_artifacts()
    if missing:
        st.error(
            f"Model artifacts are missing: {', '.join(missing)}. "
            "Please run `python train.py` first to train the models and generate outputs."
        )
        st.stop()

    with st.sidebar:
        st.header("⚙️ Model Controls")
        model_choice = st.selectbox(
            "Active Detection Model",
            ["SMOTE + Random Forest", "Isolation Forest", "SMOTE + Logistic Regression"],
        )
        threshold = st.slider(
            "Fraud Probability Threshold (Supervised Models)",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Lower threshold catches more fraud (higher recall) with more false positives.",
        )
        st.divider()
        st.markdown(
            "**Leakage-Free Pipeline:**\n"
            "- Stratified 80/20 split *first*\n"
            "- `RobustScaler` fit on train only\n"
            "- `SMOTE` applied to train only\n"
            "- Test set kept 100% imbalanced"
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Overview & Metrics", "🔍 Single Transaction Check", "📁 Batch CSV Prediction", "🧠 How It Works"]
    )

    with tab1:
        summary_path = OUTPUTS_DIR / "metrics_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Transactions", f"{summary['dataset_rows']:,}")
            c2.metric("Fraud Cases", f"{summary['dataset_frauds']:,}", f"{summary['dataset_frauds'] / summary['dataset_rows'] * 100:.3f}%")
            c3.metric("Train After SMOTE", f"{summary['train_rows_after_smote']:,}")
            c4.metric("Untouched Test Set", f"{summary['test_rows']:,}", f"{summary['test_frauds']} frauds")

            st.subheader("Test Set Evaluation (Untouched Imbalanced Data)")
            metrics_df = pd.DataFrame(summary["models"])
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `python train.py` to generate evaluation metrics.")

        st.subheader("Evaluation Visualizations")
        col_a, col_b = st.columns(2)
        if (OUTPUTS_DIR / "class_distribution.png").exists():
            col_a.image(str(OUTPUTS_DIR / "class_distribution.png"), caption="Training Set Before vs After SMOTE", use_container_width=True)
        if (OUTPUTS_DIR / "isolation_forest_scores.png").exists():
            col_b.image(str(OUTPUTS_DIR / "isolation_forest_scores.png"), caption="Isolation Forest Anomaly Score Distribution", use_container_width=True)

        if (OUTPUTS_DIR / "roc_pr_curves.png").exists():
            st.image(str(OUTPUTS_DIR / "roc_pr_curves.png"), caption="ROC & Precision-Recall Curves", use_container_width=True)
        if (OUTPUTS_DIR / "confusion_matrices.png").exists():
            st.image(str(OUTPUTS_DIR / "confusion_matrices.png"), caption="Confusion Matrices on Untouched Test Set", use_container_width=True)

    with tab2:
        st.subheader("Test a Single Transaction")
        sample_path = DATA_DIR / "sample_transactions.csv"
        if not sample_path.exists():
            st.warning("Demo sample file `data/sample_transactions.csv` not found. Run `python train.py` first.")
        else:
            sample_df = pd.read_csv(sample_path)
            preset_type = st.radio("Choose a sample preset:", ["Known Fraud Sample", "Known Normal Sample"], horizontal=True)
            subset = sample_df[sample_df["Class"] == (1 if preset_type == "Known Fraud Sample" else 0)].reset_index(drop=True)
            row_idx = st.number_input("Sample Row Index", min_value=0, max_value=len(subset) - 1, value=0, step=1)
            selected_row = subset.iloc[int(row_idx)].copy()

            st.write("**Adjust Key Features Before Predicting:**")
            col1, col2, col3 = st.columns(3)
            amount_val = col1.number_input("Amount ($)", min_value=0.0, value=float(selected_row["Amount"]), step=5.0)
            v14_val = col2.number_input("V14 (PCA Feature)", value=float(selected_row["V14"]), step=0.5, format="%.4f")
            v17_val = col3.number_input("V17 (PCA Feature)", value=float(selected_row["V17"]), step=0.5, format="%.4f")

            col4, col5, col6 = st.columns(3)
            v12_val = col4.number_input("V12 (PCA Feature)", value=float(selected_row["V12"]), step=0.5, format="%.4f")
            v10_val = col5.number_input("V10 (PCA Feature)", value=float(selected_row["V10"]), step=0.5, format="%.4f")
            v4_val = col6.number_input("V4 (PCA Feature)", value=float(selected_row["V4"]), step=0.5, format="%.4f")

            tx = selected_row[artifacts["feature_columns"]].copy()
            tx["Amount"] = amount_val
            tx["V14"] = v14_val
            tx["V17"] = v17_val
            tx["V12"] = v12_val
            tx["V10"] = v10_val
            tx["V4"] = v4_val

            if st.button("🔎 Analyze Transaction", type="primary"):
                tx_df = pd.DataFrame([tx])
                tx_scaled = scale_features(tx_df, artifacts["scaler"], artifacts["cols_to_scale"])
                pred, score = predict_with_model(tx_scaled, artifacts, model_choice, threshold)

                if pred[0] == 1:
                    st.error(f"🚨 **FRAUD DETECTED** by `{model_choice}` (Score: `{score[0]:.4f}`)")
                else:
                    st.success(f"✅ **NORMAL TRANSACTION** according to `{model_choice}` (Score: `{score[0]:.4f}`)")

                st.caption(f"Original sample ground-truth label: {'Fraud (1)' if int(selected_row['Class']) == 1 else 'Normal (0)'}")

                comparison = []
                for m_name in ["Isolation Forest", "SMOTE + Logistic Regression", "SMOTE + Random Forest"]:
                    p, s = predict_with_model(tx_scaled, artifacts, m_name, threshold)
                    comparison.append({"Model": m_name, "Prediction": "Fraud (1)" if p[0] == 1 else "Normal (0)", "Risk Score": round(float(s[0]), 4)})
                st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Batch CSV Fraud Detection")
        uploaded = st.file_uploader("Upload a CSV with transaction features (V1..V28, Amount)", type=["csv"])
        use_demo = st.checkbox("Use built-in demo sample (`data/sample_transactions.csv`)", value=uploaded is None)

        batch_df = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_demo and (DATA_DIR / "sample_transactions.csv").exists():
            batch_df = pd.read_csv(DATA_DIR / "sample_transactions.csv")

        if batch_df is not None:
            missing_cols = [c for c in artifacts["feature_columns"] if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
            else:
                X_batch = batch_df[artifacts["feature_columns"]].copy()
                X_batch_scaled = scale_features(X_batch, artifacts["scaler"], artifacts["cols_to_scale"])
                preds, scores = predict_with_model(X_batch_scaled, artifacts, model_choice, threshold)

                out_df = batch_df.copy()
                out_df["Predicted_Class"] = preds
                out_df["Risk_Score"] = np.round(scores, 4)

                m1, m2, m3 = st.columns(3)
                m1.metric("Rows Analyzed", f"{len(out_df):,}")
                m2.metric("Flagged as Fraud", f"{int((preds == 1).sum()):,}")
                m3.metric("Fraud Rate", f"{(preds == 1).mean() * 100:.2f}%")

                if "Class" in batch_df.columns:
                    y_true_batch = batch_df["Class"].astype(int).to_numpy()
                    p_score = precision_score(y_true_batch, preds, zero_division=0)
                    r_score = recall_score(y_true_batch, preds, zero_division=0)
                    f_score = f1_score(y_true_batch, preds, zero_division=0)
                    cm = confusion_matrix(y_true_batch, preds)
                    st.info(
                        f"**Batch Evaluation vs Ground Truth (`Class`):** "
                        f"Precision = `{p_score:.4f}` | Recall = `{r_score:.4f}` | F1 = `{f_score:.4f}` | "
                        f"Confusion Matrix = `{cm.tolist()}`"
                    )

                st.dataframe(out_df.sort_values("Risk_Score", ascending=False).head(50), use_container_width=True)
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_predictions.csv",
                    mime="text/csv",
                )

    with tab4:
        st.subheader("Why Imbalanced Fraud Detection Needs Special Care")
        st.markdown(
            """
1. **Why Accuracy Lies:** Only ~0.17% of transactions are fraudulent. A dummy model predicting *"Normal"* for every transaction gets **99.83% accuracy** while catching **0 frauds**. Instead, we track **Precision, Recall, F1-Score, ROC-AUC, and PR-AUC**.
2. **Zero Data Leakage:** We split the data into Train (80%) and Test (20%) **before** scaling `Amount` or applying `SMOTE`. The test set stays 100% real and imbalanced.
3. **Isolation Forest (Unsupervised Anomaly Detection):** Builds random trees to isolate points. Frauds are rare and different, so they require fewer splits (shorter path length) and get higher anomaly scores.
4. **SMOTE + Supervised Classifiers:** SMOTE (*Synthetic Minority Over-sampling Technique*) generates synthetic fraud examples in the training set so classifiers like Random Forest and Logistic Regression learn fraud patterns without ignoring the minority class.
            """
        )


if __name__ == "__main__":
    main()
