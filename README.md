# E-Commerce Customer Segmentation & Churn Prediction Pipeline

[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ecommerce-churn-radar.streamlit.app/)

An end-to-end machine learning project that segments UK e-commerce customers using **RFM clustering** and predicts **90-day customer churn** via a strictly leak-free time-window split, **Tuned XGBoost**, **SHAP explainability**, and an interactive **Streamlit dashboard**.

## Key Business Impact
* **£5.36M** total observation-window revenue analyzed across **3,368 active customers** (391,283 cleaned transactions, Dec 2010 – Dec 2011).
* **£1.18M (22.0%)** identified as weighted expected revenue at risk over the next 90 days.
* **Pareto Concentration:** **449 Champions (13.3% of base)** drive **£3.13M (58.4% of revenue)** at an average predicted churn probability of just **8.3%**.
* **High-ROI Surgical Rescue:** Flagged **30 high-value at-risk accounts** (29 High-Risk Loyal Regulars + 1 Medium-Risk Champion) averaging **£4,228 spend/customer**—**15.8×** higher revenue per outreach than Hibernating buyers.

## Methodology & Results

### 1. Data Engineering & Leak-Free Labeling (`01_EDA_and_Cleaning.ipynb`)
* Cleaned raw retail transactions into **391,283 valid purchase rows** and isolated **8,872 cancellation records** (`InvoiceNo` starting with `C`) as a behavioral feature (`CancelCount`).
* Applied a strict temporal cutoff (**2011-09-10**): all features are engineered strictly prior to the cutoff; binary churn (`43.02%`) is defined as zero purchases during the subsequent 90-day prediction window.

### 2. Customer Segmentation (`02_RFM_and_Clustering.ipynb`)
Benchmarked three clustering algorithms on log-transformed, standardized RFM features (2D PCA captures **93.2%** variance):

| Algorithm | Silhouette Score (↑) | Notes |
| :--- | :---: | :--- |
| **K-Means (K=4)** *(Selected)* | **0.3774** | Crisp, actionable segment boundaries |
| DBSCAN (`eps=0.5, min=10`) | 0.3293 | Collapses core buyers; flags 4.3% VIPs as noise |
| Hierarchical / Ward (K=4) | 0.2944 | Overlapping mid-tier clusters |

**Customer Personas (Exact Customer-Level Risk):**

| Persona | Customers | Avg Recency | Avg Freq | Avg Spend | Total Revenue | Avg Churn Prob | Expected Rev at Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Champions** | 449 | 14.6 d | 12.39 | £6,970.35 | £3,129,685.29 | 8.3% | £197,431.41 |
| **Loyal Regulars** | 1,041 | 76.4 d | 3.45 | £1,508.37 | £1,570,212.86 | 37.9% | £598,650.30 |
| **Hibernating / At-Risk** | 1,476 | 153.5 d | 1.21 | £291.15 | £429,743.58 | 67.8% | £285,698.38 |
| **Recent / Promising** | 402 | 11.9 d | 2.20 | £581.91 | £233,928.88 | 47.7% | £100,564.80 |

### 3. Supervised Churn Prediction & SHAP (`03_Churn_Prediction_and_SHAP.ipynb`)
* Built a leak-free `ColumnTransformer` + `Pipeline` comparing **Logistic Regression**, **Random Forest**, and **XGBoost** via 5-Fold Stratified CV and `GridSearchCV`.
* **Tuned XGBoost Holdout Performance:** **0.7223 ROC-AUC**, **74.5% Recall** (216/290 churners caught), **58.2% Precision**, **66.0% Accuracy**, **0.654 F1-Score**.
* Integrated **SHAP Beeswarm & Waterfall** plots for global and single-customer explainability, plus False Negative error analysis and wholesale outlier inspection (e.g., single-order bulk buyer `CustomerID 12346`).

## Project Structure
```text
ecommerce_capstone/
├── app.py                              # Interactive 3-tab Streamlit dashboard
├── requirements.txt                    # Reproducible Python dependencies
├── README.md                           # Project documentation
├── notebooks/
│   ├── 01_EDA_and_Cleaning.ipynb
│   ├── 02_RFM_and_Clustering.ipynb
│   └── 03_Churn_Prediction_and_SHAP.ipynb
├── data/processed/
│   ├── clean_transactions.csv
│   ├── cancellations.csv
│   ├── customer_rfm_clustered.csv
│   └── customer_predictions.csv
├── models/
│   ├── kmeans_pipeline.joblib
│   └── churn_model.joblib
└── reports/
    ├── Executive_Report_and_Slides.md
    └── figures/
        ├── model_evaluation.png
        ├── shap_beeswarm.png
        └── shap_waterfall_high_risk.png
```

## Running the Interactive Dashboard Locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
