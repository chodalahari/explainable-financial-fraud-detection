# Explainable Financial Fraud Detection Using Machine Learning

**AegisWall – Risk Operations**

An explainable machine learning-based financial fraud detection system that identifies potentially fraudulent transactions using classification models and provides interpretable predictions through SHAP (SHapley Additive exPlanations).

## Project Overview

Financial fraud detection is a challenging problem because fraudulent transactions represent only a small proportion of total transactions. This project uses machine learning techniques to identify suspicious transactions while addressing class imbalance and improving model interpretability.

The project combines machine learning, explainable AI and an interactive Streamlit dashboard to support transparent fraud analysis.

## Objectives

- Detect potentially fraudulent financial transactions using machine learning.
- Handle imbalanced transaction data.
- Train and compare classification models.
- Use XGBoost for fraud prediction where supported by experimental results.
- Apply SHAP to explain individual predictions and feature importance.
- Develop an interactive dashboard for transaction monitoring and model insights.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Data | Imbalanced-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |

## System Workflow

1. Dataset loading and exploration.
2. Data preprocessing and feature preparation.
3. Class imbalance handling.
4. Model training and comparison.
5. Fraud prediction using the selected model.
6. Model evaluation using classification metrics.
7. SHAP-based prediction explanations.
8. Interactive dashboard visualization.

## Dashboard – AegisWall

The Streamlit dashboard provides an interactive interface for exploring the fraud detection pipeline.

Key features include:

- Transaction monitoring.
- Fraud prediction insights.
- Model performance visualization.
- Model comparison.
- Reports and analytical summaries.
- SHAP-based explainability.

## Explainable AI with SHAP

SHAP helps explain how individual input features contribute to a model prediction.

It provides:
- Global feature importance.
- Local explanations for individual transactions.
- Insights into features influencing fraud predictions.

## Project Structure

```text
explainable-financial-fraud-detection/
│
├── dashboard/
│   └── app.py
│
├── notebooks/
│   └── Automated_Financial_Fraud.ipynb
│
├── data/
│   └── README.md
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/chodalahari/explainable-financial-fraud-detection.git
cd explainable-financial-fraud-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the dataset

Place the required dataset in the `data/` directory, following the file path expected by the notebook and dashboard.

### 6. Run the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL displayed in the terminal to access AegisWall.

## Results and Evaluation

The project evaluates machine learning models using appropriate classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Refer to the Jupyter notebook for the actual experimental results and model comparisons.

## Future Enhancements

- Integration with real-time transaction data sources.
- Improved fraud detection using advanced ensemble models.
- Enhanced dashboard reporting.
- Deployment as a cloud-based fraud monitoring application.
- Continuous model monitoring and retraining.

## Disclaimer

This project is developed for academic and educational purposes. Dashboard simulations and predictions are not connected to real banking transactions and should not be considered a production fraud detection service.

## Author

**Choda Lahari**

GitHub: [@chodalahari](https://github.com/chodalahari)

---

*Explainable Financial Fraud Detection Using Machine Learning – AegisWall Risk Operations.*