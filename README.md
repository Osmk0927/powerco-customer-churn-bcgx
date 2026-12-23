# PowerCo SME Customer Churn Analysis & Prediction (BCG X Job Simulation)

End-to-end exploratory data analysis, feature engineering, and Random Forest churn modeling for **PowerCo**, a major gas and electricity utility serving SME (small and medium-sized enterprise) clients.

Completed as part of the **BCG X Data Science Job Simulation** (August 2026), following BCG X's 5-step data science framework:
1. Business understanding & problem framing
2. Exploratory data analysis (EDA) & data cleaning
3. Feature engineering
4. Modeling & evaluation
5. Insights & retention recommendations

---

## Business Problem & Hypothesis

Increased competition, flexible tariffs, and the shift toward renewable energy have driven higher-than-average SME churn for PowerCo. The primary hypothesis tested in this analysis is **price sensitivity** — whether variable or fixed price changes across off-peak, peak, and mid-peak periods materially drive customers to leave (`|E| > 1`).

---

## Dataset & Feature Engineering Pipeline

All intermediate datasets contain **14,606 SME client records** with **0 missing values** and a class split of **13,187 retained (90.28%)** vs. **1,419 churned (9.72%)**.

| Stage | File | Shape (Rows × Cols) | Key Additions |
| :--- | :--- | :---: | :--- |
| **1. Raw Client Data** | `client_data.csv` | `14,606 × 26` | Baseline client, consumption, contract, and churn records (hashed IDs preserving commercial meaning) |
| **2. Post-EDA Clean Data** | `clean_data_after_eda.csv` | `14,606 × 44` | +18 price-variation features (`var_year_price_*`, `var_6m_price_*`) |
| **3. Modeling-Ready Data** | `data_for_predictions.csv` | `14,606 × 63` | Tenure/contract features (`months_activ`, `months_to_end`, `months_modif_prod`, `months_renewal`) and one-hot encodings for `channel_sales_*` and `origin_up_*` |
| **4. Extended Feature Set** | `final_feature_engineered_data_corrected.csv` | `14,606 × 68` | Aggregated `price_*_mean` and `price_*_std` features across off-peak, peak, and mid-peak variable and fixed prices |

---

## Modeling Approach & Results

- **Model:** Random Forest Classifier (`class_weight='balanced'`) tuned via `GridSearchCV` (24 hyperparameter combinations × 3-fold cross-validation).
- **Best Parameters:** `n_estimators=100`, `max_depth=20`, `min_samples_leaf=2`.
- **Cross-Validation ROC-AUC:** `0.656`

### Holdout Evaluation (Stratified 30% Test Split)

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **ROC-AUC** | `0.69` | Solid ranking signal on an imbalanced dataset |
| **Accuracy** | `90.8%` | Influenced by the 90.28% majority class |
| **Churn Precision** | `0.69` | High confidence when the model flags a churner |
| **Churn Recall** | `0.10` | Conservative at the default `0.50` probability threshold |

---

## Key Takeaways & Recommended Next Steps

- **Imbalance & threshold trade-off:** At the default `0.50` threshold, precision is strong (`0.69`) but recall is low (`0.10`), meaning most at-risk SMEs go unflagged. Lowering the decision threshold or applying **SMOTE / class resampling** would capture substantially more churners for proactive outreach.
- **Targeted retention:** Pair high-confidence churn probabilities with contract-renewal timing (`months_to_end`, `months_renewal`) and historical price variation signals to prioritize retention offers rather than blanket discounts.

---

## Repository Structure

```text
powerco-customer-churn-bcgx/
├── README.md
├── notebooks/        # EDA, feature engineering & modeling notebooks
├── data/             # Processed CSV snapshots (optional)
└── reports/          # Charts & executive summary slides
```

---

## Tools & Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-Learn` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`

---

## Author

**Omkar Mangesh Kharat**  
Data Analyst & Aspiring Data Scientist  
[GitHub](https://github.com/Osmk0927) · [kharatomkarkumar27@gmail.com](mailto:kharatomkarkumar27@gmail.com)
