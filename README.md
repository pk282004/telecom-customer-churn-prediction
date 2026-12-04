# telecom-customer-churn-prediction
End-to-end machine learning pipeline predicting telecom customer churn on imbalanced data (85:15) using Scikit-Learn Pipelines, 5-Fold Cross-Validation, and LightGBM (0.93 CV ROC-AUC, 0.82 Test F1-Score).
# 📊 Telecom Customer Churn Prediction

An end-to-end, leak-free machine learning pipeline built to predict customer churn in the telecom industry. Designed specifically to handle **severe class imbalance (85% Retained vs. 15% Churned)**, compare multiple gradient-boosted and linear classifiers via stratified cross-validation, and maximize business retention value.

---

## 🎯 Business Problem & Motivation
Acquiring a new telecom customer costs significantly more than retaining an existing one. However, in a dataset where **85% of customers stay** and only **15% churn**, a naive model that predicts "No Churn" for everyone achieves **85% accuracy** while catching **0% of at-risk customers**.

**Objective:** Build a reliable classification pipeline that maximizes **Recall** (catching actual churners before they leave) and **Precision** (avoiding wasted retention discounts on loyal customers), evaluated primarily using **ROC-AUC** and **F1-Score**.

---

## 🛠️ Methodology & Architecture (Zero Data Leakage)

1. **Stratified Holdout Split (`80/20`):** Locked away 20% of the dataset (`stratify=y`) prior to any preprocessing or model selection to serve as an unbiased final test set.
2. **Leak-Free Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - **Numerical Features:** Imputed missing values with `median` (robust to outliers) and standardized scales via `StandardScaler`.
   - **Categorical Features:** Handled missing values with a constant `"Missing"` category and applied `OneHotEncoder(handle_unknown="ignore")`.
3. **Imbalance Handling:** Applied `class_weight="balanced"` (and `scale_pos_weight` for XGBoost) so models penalize missed churners ~5.8x more heavily than false alarms.
4. **5-Fold Stratified Cross-Validation Bake-Off:** Benchmarked 5 distinct model families strictly on the 80% training split before touching the holdout test set.

---

## 📈 Model Comparison (5-Fold Cross-Validation on 80% Train)

| Model | 5-Fold CV ROC-AUC | 5-Fold CV F1-Score (Churn) | Notes |
| :--- | :---: | :---: | :--- |
| Logistic Regression (Baseline) | 0.8095 | 0.4800 | High recall (72%), but low precision (36%) due to linear boundaries |
| Random Forest | 0.9205 | 0.7262 | Strong ranking ability, conservative minority class predictions |
| XGBoost | 0.9225 | 0.8215 | Major jump in F1 via `scale_pos_weight` |
| CatBoost | 0.9281 | 0.8230 | High stability across folds with balanced class weights |
| **LightGBM (Selected Winner)** | **0.9294** | **0.8256** | **Best overall ROC-AUC and F1-Score; fast inference** |

---

## 🏆 Final Holdout Test Results (Untouched 20% Data — 534 Customers)

Evaluated once on the locked test set (`456` Retained, `78` Churned):

- **Test ROC-AUC:** `0.8682`
- **Churn Precision:** `0.93` *(93% of customers flagged as high-risk actually churned)*
- **Churn Recall:** `0.73` *(Successfully identified 73% of all churners prior to departure)*
- **Churn F1-Score:** `0.82`
- **Overall Accuracy:** `95%`

---

## 📂 Repository Structure

```text
telecom-customer-churn-prediction/
├── README.md                        # Project overview, methodology, and benchmark results
├── telecom_churn_prediction.ipynb   # Complete Jupyter Notebook with EDA, CV bake-off, and evaluation
├── lgbm_churn_pipeline.joblib       # Serialized production-ready LightGBM preprocessing + model pipeline
├── requirements.txt                 # Python dependencies
└── LICENSE                          # MIT License
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/telecom-customer-churn-prediction.git
   cd telecom-customer-churn-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook or load the pre-trained model for inference:**
   ```python
   import joblib
   import pandas as pd

   # Load the saved end-to-end pipeline
   model = joblib.load("lgbm_churn_pipeline.joblib")

   # Predict churn probability on new customer records
   # probs = model.predict_proba(new_customers_df)[:, 1]
   ```

---

## 💡 Key Takeaways
- **Metric Selection Matters:** Switching from Accuracy to **ROC-AUC** and **F1-Score** prevented a false sense of performance on an 85:15 imbalanced target.
- **Tree Ensembles Capture Non-Linear Churn Triggers:** Gradient-boosted trees (`LightGBM`) nearly doubled the Churn F1-Score (`0.48` → `0.83`) compared to linear `LogisticRegression` by capturing complex interactions (such as customer service call frequency combined with usage charges).
- **Production-Ready Packaging:** Wrapping imputation, scaling, encoding, and classification into a single Scikit-Learn `Pipeline` eliminates training-serving skew.
