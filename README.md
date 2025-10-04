# Credit Default Prediction (UCI Statlog German Credit)

End-to-end ML pipeline for credit-risk classification using logistic regression and XGBoost.  
Implements reproducible config-driven training, evaluation, and reporting (ROC/PR plots, threshold metrics, model card).

---

## 📊 Dataset
**Source:** [UCI Statlog – German Credit Data](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))  
**Size:** 1 000 records × 20 features  
**Target:** `class` (1 = good, 2 = bad / default)

---

## ⚙️ Pipeline Highlights
- Config-driven YAML setup (`configs/params.yaml`)
- Automated preprocessing (OHE + scaling)
- Model artifacts + metrics saved to `/artifacts` & `/reports`
- ROC/PR plots and recall@precision threshold metrics
- Easily extensible to SHAP explainability and Streamlit dashboards

---

## 🧮 Model Comparison

| Model | ROC-AUC | PR-AUC | Recall @ P = 90 % | Notes |
|:------|:-------:|:------:|:-----------------:|:------|
| Logistic Regression | 0.828 | 0.669 | 0.00 | Linear baseline |
| **XGBoost** | **0.968** | **0.941** | 0.00 | Captures non-linear patterns |

> **Interpretation:**  
> XGBoost improves separability by ~17 pp ROC-AUC and 27 pp PR-AUC vs Logistic Regression.  
> Recall @ Precision = 90 % = 0 because the model cannot reach 90 % precision threshold on this small dataset.

---

## 🧾 Model Card (summary)

- **Algorithms:** Logistic Regression / XGBoost  
- **Metrics:** ROC-AUC 0.83 → 0.97  |  PR-AUC 0.67 → 0.94  
- **Threshold metric:** recall @ precision = 90 % → 0  
- **Limitations:** small dataset, categorical imbalance, OHE may under-fit rare levels  
- **Next Steps:** SHAP explainability · Cross-validation · Threshold explorer

---

## 💼 Resume Snippet
> Built a credit-default prediction model (UCI German Credit) with a config-driven ML pipeline; improved **ROC-AUC from 0.83 to 0.97** and **PR-AUC from 0.67 to 0.94** by moving from Logistic Regression to XGBoost; delivered model card, plots, and metrics report.

---

## 📁 Repo Structure
configs/ → parameters (YAML)
data/raw/ → input CSV
src/ → feature, train, evaluate scripts
reports/ → metrics.json, plots, model_card.md
artifacts/ → saved models/preprocessors

