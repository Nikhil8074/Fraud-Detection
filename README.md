# Credit Card Fraud Detection with Cost-Sensitive Decision Threshold Optimization

An applied end-to-end machine learning system designed to detect fraudulent credit card transactions under extreme class imbalance (258:1 ratio; 0.386% fraud) and optimize operational classification thresholds against asymmetric financial loss matrices.

---

## Technical Highlights & Results

- **Leakage-Free Temporal Architecture:** Enforced strict chronological splitting (70% Train / 15% Validation / 15% Test) across 555,719 transactions, eliminating future-to-past data leakage.
- **Behavioral Feature Engineering:** Formulated Haversine geospatial proximity, cyclical time transforms ($\sin/\cos$), nighttime surge indicators, customer spending baseline deviations, and $O(\log N)$ past-only rolling burst transaction velocities (1h, 24h, 7d).
- **The ROC-AUC Fallacy:** Addressed the metric trap in extreme imbalance where unweighted ROC-AUC masks thousands of false alarms; optimized model families strictly on **Precision-Recall AUC (PR-AUC)**.
- **Gradient Boosting Supremacy:** Tuned LightGBM achieving **0.8731 PR-AUC** on validation and **0.8359 PR-AUC (0.9879 ROC-AUC)** on held-out test data, significantly outperforming Random Forest and Logistic Regression.
- **Cost-Sensitive Decision Policy:** Calibrated classification thresholds against empirical financial loss equations (\$200 FN chargeback vs \$5 FP review). Slashing the operational threshold to $\tau^* = 0.018$ increased test fraud recall to **91.86%** and reduced net financial loss by **79.1%** compared to the default 0.50 threshold policy (**94.9% savings** vs an unmitigated baseline).

---

## Held-Out Test Evaluation Benchmark

Evaluated on the final untouched test partition (83,359 transactions, 86 frauds):

| Operational Policy | Threshold ($\tau$) | Recall (%) | Precision (%) | F1-Score | Frauds Caught | False Alarms (FP) | Fixed Loss (\$) | Amount Loss (\$) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| **Naive Baseline (No Alerts)** | 1.000 | 0.00% | 0.00% | 0.000 | 0 / 86 | 0 | \$17,200.00 | \$51,427.18 |
| **Default Model Policy** | 0.500 | 70.93% | 88.41% | 0.787 | 61 / 86 | 8 | \$5,040.00 | \$12,499.98 |
| **Cost-Optimized Policy ($\tau^*$)** | **0.018** | **91.86%** | **20.84%** | **0.340** | **79 / 86** | **300** | **\$2,900.00** | **\$2,618.47** |

---

## Pipeline Workflow

```
[01_data_understanding_and_eda.ipynb]
  * 555,719 rows | 258:1 Class Imbalance (0.386% Fraud)
  * Leakage Audit: 'fraud_' merchant prefix verified as synthetic artifact
  * Discovery: Haversine distance identical across classes (~76 km)
  * Discovery: 15x nighttime fraud concentration (22:00 to 03:00)
             |
             v
[02_preprocessing_and_feature_engineering.ipynb]
  * Features: Haversine distance, cyclical time, is_night, spending deviations
  * Vectorized O(log N) rolling transaction counts (1h, 24h, 7d)
  * Chronological Partitioning: 70% Train, 15% Validation, 15% Test
             |
             v
[03_model_training_and_evaluation.ipynb]
  * Dummy Prior Baseline (0.0034 PR-AUC)
  * Tuned Logistic Regression (0.3577 PR-AUC)
  * Tuned Random Forest (0.6616 PR-AUC)
  * Tuned LightGBM (0.8731 PR-AUC)
             |
             v
[04_cost_optimization_and_test_evaluation.ipynb]
  * Validation Cost Optimization: Sweep tau in [0.005, 0.99] -> Optimal tau* = 0.018
  * Frozen Evaluation on Held-Out Test Set (0.8359 PR-AUC, 0.9879 ROC-AUC)
  * Quantified Business Savings: 79.1% loss reduction ($2,618 vs $12,500)
```

---

## Repository Structure

```
.
├── notebooks/
│   ├── 01_data_understanding_and_eda.ipynb           # Exploratory data analysis & integrity audits
│   ├── 02_preprocessing_and_feature_engineering.ipynb # Feature creation & chronological partitioning
│   ├── 03_model_training_and_evaluation.ipynb        # Hyperparameter tuning & PR-AUC benchmarking
│   └── 04_cost_optimization_and_test_evaluation.ipynb # Threshold calibration & final test benchmark
├── figures/                                           # 18 high-resolution analytical visualizations
├── data/
│   ├── train_features.parquet                         # Chronological training features (70%)
│   ├── val_features.parquet                           # Chronological validation features (15%)
│   ├── test_features.parquet                          # Held-out test features (15%)
│   ├── val_predictions.parquet                        # Multi-model validation probability outputs
│   └── lgb_tuned_model.txt                            # Serialized LightGBM booster
├── report.pdf                                         # Formal 16-page LaTeX-typeset investigation report
├── report.md                                          # Comprehensive markdown report
├── report.tex                                         # Complete LaTeX source
├── plan.md                                            # Pipeline execution plan
└── project_proposal.md                                # Methodological blueprint
```

---

## Getting Started

### Prerequisites

```bash
pip install numpy pandas scikit-learn lightgbm matplotlib seaborn pyarrow
```

### Raw Dataset

The dataset used is the simulated credit card transaction dataset (`fraudTest.csv` containing 555,719 rows). Download it from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and place `fraudTest.csv` into the `data/` directory.

### Running the Notebooks

Execute the notebooks sequentially inside `notebooks/`:
1. `01_data_understanding_and_eda.ipynb`
2. `02_preprocessing_and_feature_engineering.ipynb`
3. `03_model_training_and_evaluation.ipynb`
4. `04_cost_optimization_and_test_evaluation.ipynb`

Precomputed feature parquets and the trained LightGBM booster are included in `data/` for immediate execution and evaluation.

---

## Author

**Nikhil**
