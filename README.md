# 💳 Credit Card Fraud Detection (Imbalanced Data)

An end-to-end Machine Learning project for detecting fraudulent credit card transactions on highly imbalanced data (**0.1727% fraud rate**), combining **Isolation Forest** (unsupervised anomaly detection) and **SMOTE** (*Synthetic Minority Over-sampling Technique*) with supervised classifiers, served via an interactive **Streamlit** web application.

---

## 🎯 Why This Project Matters (Beginner-Friendly Overview)
In real-world banking, over **99.8%** of transactions are legitimate. A naive model that predicts *"Normal"* for every transaction achieves **99.83% accuracy** while catching **zero frauds**.

To solve this properly, this project enforces **zero data leakage** and evaluates models using imbalanced-data metrics:
1. **Stratified Train/Test Split First (80/20):** Split before any scaling or resampling so the test set remains 100% realistic and untouched.
2. **Leakage-Free Scaling:** `RobustScaler` is fit **only** on the training `Amount` column, then applied to test data.
3. **SMOTE on Training Set Only:** Synthetic fraud samples are generated only in the training set (`227,451` normal / `227,451` fraud).
4. **Right Metrics:** Evaluated on **Precision, Recall, F1-Score, ROC-AUC, and PR-AUC (Average Precision)** instead of misleading accuracy.

---

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **ML & Imbalanced Learning:** `scikit-learn==1.6.1` (`IsolationForest`, `RandomForestClassifier`, `LogisticRegression`, `RobustScaler`), `imbalanced-learn==0.13.0` (`SMOTE`)
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `joblib`
- **Web App:** `streamlit`

---

## 📊 Dataset Information
- **Source:** ULB Credit Card Fraud Detection Dataset via OpenML (`data_id=1597`)
- **Total Transactions:** `284,807`
- **Normal (`Class = 0`):** `284,315` (`99.8273%`)
- **Fraud (`Class = 1`):** `492` (`0.1727%`)
- **Features:** `V1`–`V28` (PCA-transformed anonymized features), `Amount`, `Class`
- **Note on Git:** `data/creditcard.csv` (142 MB) is excluded via `.gitignore`. Running `python train.py` automatically downloads it from OpenML if missing. A 200-row `data/sample_transactions.csv` is included for instant app demos.

---

## 🚀 Installation & Run Commands (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd "Growfinix-Internship-Tasks\Task-2-Credit-Card-Fraud-Detection"

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train models and generate evaluation outputs
python train.py

# 5. Launch the Streamlit web app
python -m streamlit run app.py
```

> **Tip (Windows 11 Smart App Control):** Running `python -m streamlit run app.py` is recommended over `streamlit.exe` to avoid Windows Application Control blocks.

---

## 📈 Real Evaluation Results (Untouched Test Set: 56,962 rows, 98 frauds)

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest** (Unsupervised) | 0.2963 | 0.3265 | 0.3107 | 0.9535 | 0.1743 | 56,788 | 76 | 66 | 32 |
| **SMOTE + Logistic Regression** | 0.0566 | 0.9184 | 0.1066 | 0.9708 | 0.7249 | 55,363 | 1,501 | 8 | 90 |
| **SMOTE + Random Forest** | **0.5092** | **0.8469** | **0.6360** | **0.9803** | **0.8282** | 56,784 | 80 | 15 | 83 |

### Key Takeaways
- **SMOTE + Random Forest** delivers the best overall balance (`F1 = 0.6360`, `PR-AUC = 0.8282`, `ROC-AUC = 0.9803`), catching **83 out of 98** frauds with only 80 false alarms out of 56,864 normal transactions.
- **SMOTE + Logistic Regression** achieves the highest recall (`91.84%`, catching **90 out of 98** frauds) at the cost of more false positives (`1,501`).
- **Isolation Forest** works **without any fraud labels** during training, achieving `0.9535` ROC-AUC purely through anomaly isolation.

---

## 📸 Visual Outputs & Screenshots

### 1. Class Distribution Before vs After SMOTE
![Class Distribution](outputs/class_distribution.png)

### 2. ROC & Precision-Recall Curves
![ROC and PR Curves](outputs/roc_pr_curves.png)

### 3. Confusion Matrices (Untouched Test Set)
![Confusion Matrices](outputs/confusion_matrices.png)

### 4. Isolation Forest Anomaly Score Distribution
![Isolation Forest Scores](outputs/isolation_forest_scores.png)

---

## 📁 Project Structure
```text
Task-2-Credit-Card-Fraud-Detection/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── README.md
│   └── sample_transactions.csv       # 200-row demo sample (creditcard.csv is gitignored)
├── models/
│   ├── isolation_forest.joblib
│   ├── smote_logistic_regression.joblib
│   ├── smote_random_forest.joblib
│   ├── amount_scaler.joblib
│   └── feature_columns.json
├── outputs/
│   ├── class_distribution.png
│   ├── confusion_matrices.png
│   ├── isolation_forest_scores.png
│   ├── roc_pr_curves.png
│   ├── metrics_summary.csv
│   └── metrics_summary.json
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
└── train.py
```
