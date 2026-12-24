# Executive Report & Presentation Blueprint
**Project:** E-Commerce Customer Segmentation & 90-Day Churn Prediction

---

## Executive Summary
Using 391,283 cleaned UK e-commerce transactions (Dec 2010 – Dec 2011), we built a leak-free RFM segmentation and churn prediction pipeline across **3,368 customers** representing **£5.36M** in observation-window revenue. **K-Means (K=4)** outperformed Hierarchical and DBSCAN clustering (Silhouette: **0.3774**), isolating four distinct customer personas. Our tuned **XGBoost** classifier predicts 90-day churn with **0.7223 ROC-AUC** and **74.5% Recall**, quantifying **£1.18M (22.0%)** in weighted expected revenue at risk.

---

## Prioritized Retention Playbook

| Priority | Segment (`Persona × Risk`) | Customers | Avg Spend / Cust | Recommended Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **1. VIP Rescue** | Champions (Med) + Loyal Regulars (High) | 30 | £4,228 | Direct account outreach + concierge retention offer (audit bulk anomalies like ID `12346`) |
| **2. Core Defense** | Loyal Regulars (Medium Risk) | 455 | £1,150 | Personalized SKU bundles, tiered loyalty points & free shipping threshold |
| **3. Convert Early** | Recent / Promising (Med + High) | 320 | £470 | Automated 30-day post-purchase cross-sell sequence & 2nd-order incentive |
| **4. Scale Win-Back** | Hibernating / At-Risk (High + Med) | 1,476 | £291 | Low-cost automated 15% win-back voucher with minimum basket size |
| **5. Protect & Upsell** | Champions + Loyal Regulars (Low Risk) | 1,005 | £4,030 | Zero discounting—early access to seasonal/Q4 drops & VIP perks |

---

## Key Analytical Caveat (Data Quality & B2B Outliers)
Reviewing the top-ranked CRM accounts surfaced wholesale one-off anomalies such as **CustomerID `12346`** (£77,183.60 spend, 1 order, 1 cancellation, 85.3% churn probability). Separating B2B wholesale accounts from B2C retail buyers before outreach ensures retention budgets target true repeat-purchase risk rather than cancelled bulk orders.

---

## 8-Slide Presentation Outline
1. **Title & Business Problem:** 43.02% unseen 90-day churn threatening £5.36M in revenue; moving from blanket discounting to risk-weighted retention.
2. **Leak-Free Data Pipeline:** 391,283 cleaned rows, 8,872 cancellations preserved as `CancelCount`, strict 2011-09-10 temporal cutoff eliminating target leakage.
3. **Segmentation Benchmark:** 3-panel PCA comparison showing K-Means (0.3774) beating DBSCAN (0.3293) and Ward Hierarchical (0.2944).
4. **Personas & Pareto Concentration:** 449 Champions (13.3%) generate £3.13M (58.4%) of total revenue; Loyal Regulars hold the highest total revenue at risk (£598.7K).
5. **Churn Model Performance:** `model_evaluation.png` — Tuned XGBoost achieves 0.7223 ROC-AUC and 74.5% recall (216/290 churners caught); asymmetric cost of retention emails justifies prioritizing recall over precision.
6. **SHAP Explainability & Error Analysis:** `shap_beeswarm.png` & `shap_waterfall_high_risk.png` plus investigation of the 74 False Negatives and wholesale outlier `12346`.
7. **ROI-Ranked Retention Playbook:** The 30 VIP Rescue accounts (£4,228/cust — 15.8× Hibernating value) and 455 Medium-Risk Loyal Regulars.
8. **Live Streamlit Dashboard & Next Steps:** Screenshots of all 3 tabs (Executive Overview, CRM Export, Live Predictor); roadmap for weekly retraining and survival modeling.
