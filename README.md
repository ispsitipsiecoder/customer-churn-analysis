# 📉 Customer Churn Analysis & Prediction

> Identify at-risk customers before they leave — using EDA, feature engineering, and machine learning.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0+-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7+-11557c?style=flat)
![License](https://img.shields.io/badge/license-MIT-green?style=flat)

---

## 📌 Project Overview

Customer churn — when a customer stops using a service — is one of the most costly problems for subscription-based businesses. This project builds an end-to-end pipeline to:

- **Explore** customer data to uncover churn patterns
- **Engineer features** that capture behavioral and demographic signals
- **Train and compare** classification models (Logistic Regression, Random Forest, Gradient Boosting)
- **Evaluate** model performance with AUC-ROC, precision/recall, and confusion matrices
- **Predict** churn probability for new customers via an inference script

---

## 🗂 Project Structure

```
customer-churn-analysis/
│
├── data/
│   └── customers.csv          # Generated synthetic dataset (2,000 customers)
│
├── notebooks/
│   └── churn_analysis.ipynb   # Full walkthrough notebook
│
├── src/
│   ├── generate_data.py       # Synthetic dataset generator
│   ├── eda.py                 # Exploratory data analysis + visualizations
│   ├── model.py               # Model training, CV, evaluation
│   └── predict.py             # Inference on new customer records
│
├── visuals/                   # All saved charts (auto-generated)
├── models/                    # Saved model artifact (churn_model.pkl)
├── requirements.txt
└── README.md
```

---

## 📊 Key Findings

| Insight | Detail |
|---|---|
| **Contract type** is the strongest churn driver | Month-to-month customers churn at ~3× the rate of two-year customers |
| **Support call volume** is a leading indicator | Customers with 5+ support calls show a sharp increase in churn probability |
| **Fiber optic users** churn more | Likely driven by higher price sensitivity and competition |
| **Tenure** is protective | Every additional month reduces churn probability by ~0.4% |
| **Electronic check** payment correlates with churn | Suggests lower commitment / easier cancellation behaviour |

---

## 🤖 Model Performance

| Model | CV AUC (5-fold) |
|---|---|
| Logistic Regression | ~0.81 |
| Random Forest | ~0.87 |
| **Gradient Boosting** ✅ | **~0.90** |

Best model: **Gradient Boosting** — selected for deployment based on highest AUC and stable cross-validation scores.

---

## ⚡ Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-analysis.git
cd customer-churn-analysis
pip install -r requirements.txt
```

### 2. Generate Data

```bash
python src/generate_data.py
```

### 3. Run EDA

```bash
python src/eda.py
# Saves 4 charts to visuals/
```

### 4. Train the Model

```bash
python src/model.py
# Prints CV results + test metrics, saves model + charts
```

### 5. Predict on New Customers

```bash
# Demo mode (runs 3 example predictions)
python src/predict.py

# Interactive mode (enter your own values)
python src/predict.py --interactive
```

### 6. Explore the Notebook

```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

---

## 📸 Visualizations

| EDA | Model Results |
|---|---|
| Churn Overview | ROC Curve |
| Feature Distributions | Confusion Matrix |
| Segment Analysis | Feature Importances |
| Correlation Heatmap | Score Distribution |

> All charts are auto-generated and saved to `visuals/` when you run `eda.py` and `model.py`.

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Pandas** — data manipulation & aggregation
- **Matplotlib** — custom data visualizations
- **scikit-learn** — model training, cross-validation, metrics
- **Jupyter Notebook** — interactive analysis walkthrough

---

## 🚀 Potential Extensions

- [ ] Add SHAP values for per-customer explainability
- [ ] Build a Streamlit dashboard for real-time predictions
- [ ] Integrate with a real telecom dataset (e.g., IBM Telco)
- [ ] Add hyperparameter tuning with Optuna or GridSearchCV
- [ ] Deploy model as a REST API with FastAPI

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built to demonstrate end-to-end ML on a real-world business problem.*
