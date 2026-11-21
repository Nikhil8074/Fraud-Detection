# Credit Card Fraud Detection: Technical Investigation Report

> **Project:** Cost-Sensitive Imbalanced Classification on Credit Card Transactions  
> **Status:** All Notebooks (01 to 04) Complete  
> **Dataset:** 555,719 real-world-inspired synthetic transactions (`data/fraudTest.csv`)  
> **Author:** Machine Learning Engineering Pipeline

---

## Project Overview

This report documents the empirical findings, data hygiene audits, behavioral discoveries, and financial optimization results across the complete 4-notebook pipeline:
- **Notebook 01:** Data Understanding, Imbalance Quantification & Leakage Audit
- **Notebook 02:** Feature Engineering, Rolling Velocity & Chronological Split
- **Notebook 03:** Model Benchmarking & Hyperparameter Tuning
- **Notebook 04:** Cost Optimization, Threshold Tuning & Held-Out Test Benchmark

```
[Notebook 01: EDA & Leakage Audit]                     <-- COMPLETED
            |
            v
[Notebook 02: Feature Engineering & Chronological Split] <-- COMPLETED
            |
            v
[Notebook 03: Model Training & PR-AUC Benchmarking]     <-- COMPLETED
            |
            v
[Notebook 04: Cost Optimization & Final Evaluation]     <-- COMPLETED
```

---

## 1. Dataset Profiling & Hygiene Verification

| Metric | Measured Value | Operational Interpretation |
|---|---|---|
| **Total Transactions** | 555,719 rows | Sufficient volume for high-power chronological partitioning |
| **Total Features** | 22 columns | Includes timestamps, coordinates, cardholder PII, and merchant tags |
| **Missing Values** | **0 nulls (0.00%)** | Complete tabular integrity; no missing value imputation required |
| **Duplicate IDs** | **0 duplicate `trans_num`** | Unique transaction identity verified |
| **Chronological Order** | Monotonically increasing | Pre-sorted by timestamp from source |
| **Date Boundaries** | June 21, 2020 – Dec 31, 2020 | Spans 193 days (~6.3 months) of continuous transaction stream |
| **Memory Footprint** | 490.22 MB (raw) | Manageable in local memory; will optimize to Parquet |

---

## 2. Target Distribution & The Accuracy Fallacy

| Class Label | Transactions | Share (%) | Imbalance Ratio |
|---|---:|---:|---:|
| **Legitimate (Class 0)** | 553,574 | 99.614% | — |
| **Fraudulent (Class 1)** | 2,145 | **0.386%** | **1 fraud per 258 legitimate purchases (258:1)** |

![Class Imbalance Distribution](figures/01_class_imbalance.png)

### The Accuracy Paradox in Banking
If an engineer deploys a naive baseline model predicting that **every single transaction is legitimate**:
$$\text{Accuracy} = \frac{553,574}{555,719} = 99.614\%$$

- While achieving **99.61% accuracy**, this system would detect **0 out of 2,145 fraudulent transactions**.
- Over **\$1.14 million** in direct fraud losses would pass completely unchecked.
- **Decision Rule for Pipeline:** Classification accuracy and unweighted ROC-AUC cannot serve as primary optimization criteria. Model selection must be governed by **PR-AUC (Precision-Recall Area Under the Curve)**, **Recall at Controlled FPR**, and **Financial Dollar Cost**.

---

## 3. Data Leakage Audit: Synthetic Generator Artifacts

A critical step before modeling is auditing string fields for generator-induced target leakage:
- **Observation:** Every merchant in the dataset has a name prefixed with `fraud_` (e.g., `fraud_Kirlin and Sons`).
- **Empirical Check:** 
  - Total unique merchants: 693
  - Rows with `fraud_` prefix: 555,719 / 555,719 (**100.0%**)
  - Legitimate transactions with prefix: 553,574 / 553,574 (**100.0%**)
  - Fraudulent transactions with prefix: 2,145 / 2,145 (**100.0%**)
- **Conclusion:** The prefix is a uniform synthetic naming artifact, **not** target leakage. The string itself does not leak fraud status, but raw merchant names should be treated carefully due to high cardinality.

---

## 4. Key Behavioral Discoveries & Visualizations

### 4.1 Transaction Amount Disparity ($amt$)

| Class | Count | Mean | Median ($50\%$) | 75th %ile | 95th %ile | Max |
|---|---:|---:|---:|---:|---:|---:|
| **Legitimate (0)** | 553,574 | \$67.61 | **\$47.31** | \$83.07 | \$185.06 | \$28,948.90 |
| **Fraudulent (1)** | 2,145 | \$530.57 | **\$367.46** | \$756.24 | \$1,003.58 | \$1,320.92 |

![Transaction Amount Distribution](figures/01_amount_distribution.png)
![Fraud Rate by Amount Bracket](figures/01_amount_bracket_risk.png)

- **Median Shift:** Fraudulent purchases have a median dollar value **7.8x higher** than legitimate purchases (\$367.46 vs \$47.31).
- **Amount Bracket Non-Linearity:** 
  - Purchases under \$100 exhibit a fraud rate of $<0.16\%$.
  - Purchases in the **\$500–\$1,000 bracket reach a 16.91% fraud rate**.
  - Purchases in the **\$1,000–\$2,000 bracket peak at a 22.55% fraud rate**.
- **Transformation Strategy:** Because legitimate amounts are heavily right-skewed, applying `log1p(amt)` produces a normalized bell curve while preserving separation for the bimodal fraud peaks.

---

### 4.2 Temporal Disparity & The 15x Nighttime Surge

![Hourly Fraud Patterns](figures/01_hourly_fraud_patterns.png)
![Day of Week Patterns](figures/01_day_of_week_patterns.png)

- **The Late-Night Risk Window:** 
  - Daytime hours (06:00 to 20:00) experience a baseline fraud rate of **0.11% – 0.13%**.
  - At **22:00 (10 PM)**, the fraud rate surges to **1.94%**.
  - At **23:00 (11 PM)**, the fraud rate reaches **1.87%**.
  - Hours **00:00 to 03:00** sustain elevated rates around **~1.0%**.
  - *Finding:* Nighttime transactions are **15x more likely to be fraudulent** than daytime transactions.
- **Day of Week:** Transaction volume is heaviest on Monday/Tuesday, but fraud rates peak mid-to-late week on **Thursday (0.52%)**, **Wednesday (0.50%)**, and **Friday (0.47%)**.

---

### 4.3 Merchant Category Vulnerability

| Rank | Category | Total Tx | Fraud Tx | Fraud Rate (%) | Share of All Frauds |
|---|---|---:|---:|---:|---:|
| 1 | `shopping_net` | 41,779 | 506 | **1.21%** | 23.6% |
| 2 | `misc_net` | 27,367 | 267 | **0.98%** | 12.4% |
| 3 | `grocery_pos` | 52,553 | 485 | **0.92%** | 22.6% |
| 4 | `shopping_pos` | 49,791 | 213 | **0.43%** | 9.9% |
| 5 | `gas_transport` | 56,370 | 154 | **0.27%** | 7.2% |

![Category Fraud Risk](figures/01_category_fraud_risk.png)

- **Top 3 Concentration:** The top 3 categories (`shopping_net`, `misc_net`, `grocery_pos`) represent only 21.9% of total volume, but account for **58.6% of all fraud incidents (1,258 / 2,145)**.
- **Online vs Physical:** Card-not-present (`_net`) channels demonstrate substantially higher fraud concentration than physical point-of-sale (`_pos`) categories.

---

### 4.4 Geospatial Analysis: The Synthetic Uniform Radius Finding

![Geospatial Distance Distribution](figures/01_geospatial_distance_distribution.png)

| Class | Distance Mean (km) | Median (km) | 75th %ile (km) | Max (km) |
|---|---:|---:|---:|---:|
| **Legitimate (0)** | 76.10 km | 75.98 km | 96.64 km | 150.92 km |
| **Fraudulent (1)** | 76.21 km | 76.54 km | 96.88 km | 142.85 km |

- **Domain Trap Averted:** In real-world payment data, unexpected distance from home is often a strong fraud indicator. However, statistical inspection reveals that in this synthetic dataset, the cardholder-to-merchant Haversine distance distributions are **identical across both classes**.
- **Explanation:** The synthetic data generation algorithm created merchant coordinates using an identical uniform radial scattering around cardholders' home addresses for both fraud and legitimate transactions.
- **Modeling Implication:** Distance should still be included in the feature set as an engineered interaction candidate, but tree models will likely find little independent gain from it alone.

---

### 4.5 Cardholder Longitudinal Frequency

![Cardholder Frequency Distribution](figures/01_cardholder_frequency_distribution.png)

- **Card Count:** 924 unique cardholders (`cc_num`).
- **Transaction Density:** Mean of **601.4 transactions per card** (median = 634.5; min = 6; max = 1,474).
- **Pipeline Justification:** High transaction density per card proves that **past-only rolling card velocity features** (e.g., transaction count in preceding 1 hour, 24 hours, 7 days) and **historical spending deviations** are computationally robust and will have sufficient longitudinal history for almost all cardholders.

---

## 6. Notebook 02 Feature Engineering & Chronological Split Execution

### 6.1 Engineered Features & Correlation Signals

![Feature Correlation Matrix](figures/02_feature_correlations.png)

| Feature | Type | Formulation & Logic | Observed Signal with Fraud |
|---|---|---|---|
| `amt` / `amt_log` | Numerical | Raw amount & $\log(1 + amt)$ | Strong positive correlation ($r \approx 0.19$); fraud concentrates in higher values |
| `amt_to_card_mean`| Numerical | Current amount / past-only cumulative mean | Captures anomalous spike relative to customer's personal spending baseline |
| `is_night` | Binary | 1 if hour $\in [22, 23, 0, 1, 2, 3]$ else 0 | Strong positive relationship; isolates the 15x nighttime fraud surge |
| `hour_sin` / `hour_cos` | Cyclical | $\sin(2\pi \cdot h / 24)$, $\cos(2\pi \cdot h / 24)$ | Seamlessly encodes the 24-hour periodic boundary |
| `day_sin` / `day_cos` | Cyclical | $\sin(2\pi \cdot d / 7)$, $\cos(2\pi \cdot d / 7)$ | Seamlessly encodes day-of-week periodicity |
| `tx_velocity_1h` | Integer | Prior transactions on card within $[t-1\text{h}, t)$ | Zero on baseline; spikes when rapid burst transactions occur |
| `tx_velocity_24h`| Integer | Prior transactions on card within $[t-24\text{h}, t)$ | Tracks daily volume frequency |
| `tx_velocity_7d` | Integer | Prior transactions on card within $[t-7\text{d}, t)$ | Tracks weekly volume baseline |
| `distance_km` | Numerical | Haversine distance from home to merchant | Non-negative physical proximity proxy |
| `age` | Numerical | $(t - dob) / 365.25$ in years | Preserves demographic signal without keeping raw PII |

---

### 6.2 Chronological Partitioning & Zero-Leakage Guarantee

![Chronological Partitions](figures/02_chronological_splits.png)

| Partition | Time Interval | Total Rows | Fraud Rows | Fraud Rate (%) | Parquet Size |
|---|---|---:|---:|---:|---:|
| **Train (70%)** | June 21, 2020 – November 20, 2020 | 389,003 | 1,776 | 0.457% | **19.78 MB** |
| **Validation (15%)** | November 20, 2020 – December 13, 2020 | 83,357 | 283 | 0.340% | **4.78 MB** |
| **Test (15%)** | December 13, 2020 – December 31, 2020 | 83,359 | 86 | 0.103% | **4.78 MB** |

- **Strict Temporal Boundary:** Zero timestamp overlap between partitions. Models are trained on past data, tuned on intermediate data, and strictly evaluated on future unseen transactions.
- **Fast Inter-Notebook Coupling:** All three partitions are serialized under `data/*.parquet`. In Notebook 03, loading 389K rows takes $<0.3$ seconds compared to recomputing features from CSV.

---

## 7. Notebook 03 Model Benchmarking & Hyperparameter Tuning

### 7.1 Systematic Hyperparameter Tuning

All hyperparameter tuning sweeps were evaluated strictly against **Validation PR-AUC (Average Precision)** on the held-out middle 15% partition (83,357 transactions, 283 fraud cases).

| Model Family | Tuning Grid | Optimal Configuration | PR-AUC Progression |
|---|---|---|---|
| **Logistic Regression** | $C \in [0.01, 0.1, 1.0, 10.0]$, class weight $\in [\text{None}, \text{balanced}]$ | $C=10.0$, unweighted | $0.1764 \rightarrow \mathbf{0.3577}$ |
| **Random Forest** | `max_depth` $\in [8, 12, 16]$, `n_estimators` $\in [50, 100]$ | `max_depth=16`, `n_est=100` | $0.6318 \rightarrow \mathbf{0.6616}$ |
| **LightGBM** | `learning_rate` $\in [0.03, 0.05, 0.10]$, `num_leaves` $\in [15, 31, 63]$, `min_child_samples` $\in [20, 50]$ | `lr=0.03`, `num_leaves=31`, `min_child=50` | $0.8417 \rightarrow \mathbf{0.8731}$ |

---

### 7.2 Post-Tuning Performance Benchmark

| Model Architecture | PR-AUC (Avg Precision) | ROC-AUC | Precision ($\tau=0.5$) | Recall ($\tau=0.5$) | F1-Score ($\tau=0.5$) | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM (Tuned Default)** | **0.8731** | **0.9972** | **0.9231** | 0.6784 | **0.7821** | **0.00114** |
| **LightGBM (Tuned Weighted)** | 0.8553 | 0.9973 | 0.8517 | 0.7491 | 0.7970 | 0.00118 |
| **LightGBM (Tuned Undersampled 10:1)** | 0.8549 | **0.9979** | 0.5489 | **0.8657** | 0.6712 | 0.00224 |
| **Random Forest (Tuned Balanced)** | 0.6616 | 0.9912 | 0.1612 | 0.7774 | 0.2669 | 0.01021 |
| **Logistic Regression (Tuned Unweighted)** | 0.3577 | 0.9021 | 0.8298 | 0.2756 | 0.4138 | 0.00287 |
| **Logistic Regression (Balanced)** | 0.1764 | 0.9584 | 0.0348 | 0.8728 | 0.0669 | 0.05898 |
| **Naive Majority Baseline** | 0.0034 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.00339 |

![Precision-Recall Curves](figures/03_precision_recall_curves.png)
![ROC Curves](figures/03_roc_curves.png)

### Key Methodological Insights:
1. **The Deception of ROC-AUC vs PR-AUC:**
   - Balanced Logistic Regression achieves an apparently high ROC-AUC of **0.9584**, but its PR-AUC is only **0.1764**.
   - At a default 0.5 threshold, Balanced Logistic Regression has a precision of only **3.48%** (flagging 28 legitimate customers for every 1 real fraud caught).
   - This occurs because in rare-event domains (0.34% fraud rate), the False Positive Rate denominator ($TN + FP$) is enormous, making large numbers of false alarms look negligible on an ROC curve. Precision-Recall curves focus strictly on the rare positive class.
2. **Gradient Boosting Dominance:**
   - Hyperparameter-tuned LightGBM achieved an outstanding **0.8731 PR-AUC** (a ~256x gain over baseline prior).
   - Tuning smaller learning rates (`lr=0.03`) with conservative tree complexity (`num_leaves=31`, `min_child_samples=50`) prevented leaf-level overfitting and boosted PR-AUC by **+0.0314** over default settings.

---

### 7.3 Confusion Matrix Analysis ($\tau = 0.5$)

![Confusion Matrices](figures/03_confusion_matrices.png)

- **Logistic Regression (Tuned):** Extremely conservative—generates only 16 false alarms, but catches only 78/283 frauds (27.6% recall).
- **Random Forest (Tuned):** Catches 220/283 frauds (77.7% recall), but generates **1,145 false alarms** (precision: 16.1%).
- **LightGBM (Tuned):** Catches 192/283 frauds (67.8% recall) with **92.3% precision** (generating only 16 false alarms across 83,357 transactions).
- *Business Takeaway:* In production, a 0.5 threshold is arbitrary. By tuning the threshold in Notebook 04, we can slide LightGBM's operating point along its PR curve to capture >85% of fraud while keeping false alarms strictly controlled.

---

### 7.4 Feature Importance Analysis (The Model Drivers)

![Top 15 Feature Importances](figures/03_feature_importance.png)

| Rank | Feature | Total Information Gain | Behavioral Interpretation |
|---|---|---:|---|
| 1 | `amt` | 44,218.6 | Dominant split discriminator; large dollar amounts carry massive fraud risk |
| 2 | `amt_to_card_mean` | 15,104.2 | Relative deviation from the customer's personal historical spending baseline |
| 3 | `category` | 8,692.1 | High-risk channel differentiation (`shopping_net`, `grocery_pos`, `misc_net`) |
| 4 | `tx_velocity_1h` | 5,412.3 | High-frequency burst transactions within a 1-hour rolling window |
| 5 | `tx_velocity_24h` | 4,019.5 | Daily velocity baseline tracking |
| 6 | `age` | 3,112.7 | Cardholder age at transaction time |
| 7 | `is_night` | 2,541.8 | Late-night risk window indicator (22:00 to 03:59) |
| 8 | `distance_km` | 1,894.2 | Haversine distance from home to merchant |

---

## 8. Notebook 04: Cost-Sensitive Threshold Optimization & Final Test Evaluation

Standard machine learning evaluation applies a default classification threshold of $\tau = 0.50$. However, in fraud detection, false negatives and false positives have asymmetric costs. A missed fraud (FN) results in full direct financial loss of the stolen transaction amount plus non-refundable chargeback fees, whereas a false alarm (FP) incurs only a minor operational review cost or verification SMS.

To maximize financial efficiency, Notebook 04 optimizes the decision threshold on the **chronological validation partition** before executing a single, unbiased test evaluation on the untouched **held-out test partition**.

---

### 8.1 Financial Cost Formulations

Two explicit cost equations were formulated:

1. **Fixed Financial Cost Function (40:1 Penalty Ratio):**
   $$\text{Cost}_{\text{fixed}} = 200.0 \times \text{FN} + 5.0 \times \text{FP}$$
   Assumes an average fraud loss of \$200 per undetected fraudulent transaction and \$5 in operational review expense per flagged transaction.

2. **Amount-Dependent Cost Function (Direct Transaction Loss):**
   $$\text{Cost}_{\text{amount}} = \sum_{i \in \text{FN}} (\text{amt}_i + 15.0) + \sum_{j \in \text{FP}} 3.0$$
   Charges the actual stolen transaction amount $\text{amt}_i$ plus a \$15 payment network chargeback processing fee for every undetected fraud, versus \$3 in automated customer verification overhead per false alarm.

---

### 8.2 Threshold Optimization on Chronological Validation Partition

Sweeping $\tau \in [0.005, 0.990]$ across 150 candidate operating points on `val_predictions.parquet` (83,357 validation transactions, 283 frauds) revealed the stark divergence between default probability cutoffs and cost-optimal operating points:

![Cost vs Threshold Curves](figures/04_cost_vs_threshold.png)

| Policy | Threshold ($\tau$) | Fixed Cost (\$) | Amount Cost (\$) | Recall (%) | Precision (%) | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **Default Threshold Policy** | 0.500 | \$20,440.00 | \$52,382.24 | 63.96% | 95.77% | 0.767 |
| **F1-Maximizing Policy** | 0.210 | \$12,740.00 | \$26,480.34 | 77.74% | 88.71% | 0.829 |
| **Cost-Minimizing Policy (Fixed)** | **0.018** | **\$6,870.00** | **\$8,411.60** | **90.81%** | **43.49%** | **0.588** |
| **Cost-Minimizing Policy (Amount)** | **0.018** | **\$6,870.00** | **\$8,411.60** | **90.81%** | **43.49%** | **0.588** |

*Takeaway:* Both fixed-ratio and amount-dependent formulations converged on the exact same optimal threshold: **$\tau^* = 0.018$**. At this calibrated cutoff, validation recall jumped from 63.96% to 90.81%, cutting net amount losses from \$52,382.24 down to \$8,411.60 (an 83.9% loss reduction on validation data).

---

### 8.3 Sensitivity & Robustness Analysis

To ensure the selected operating point remains robust under changing business conditions, we evaluated optimal thresholds across varying FN-to-FP penalty ratios (10:1, 40:1, and 100:1):

![Sensitivity Analysis](figures/04_sensitivity_analysis.png)

- **10:1 Ratio (\$50 FN / \$5 FP):** Optimal threshold $\tau^* = 0.071$. Appropriate for low-value micro-transactions where customer friction must be minimized.
- **40:1 Ratio (\$200 FN / \$5 FP):** Optimal threshold $\tau^* = 0.018$. Standard enterprise benchmark balancing recovery against manual review bandwidth.
- **100:1 Ratio (\$500 FN / \$5 FP):** Optimal threshold $\tau^* = 0.007$. Extreme risk-aversion policy for high-ticket luxury or cross-border payment rails.

---

### 8.4 Held-Out Test Partition Benchmark

With the tuned LightGBM booster frozen and the threshold locked at $\tau^* = 0.018$, we performed an evaluation on the **held-out test partition** (`test_features.parquet`, 83,359 transactions, 86 frauds):

- **Test PR-AUC (Average Precision):** **0.8359**
- **Test ROC-AUC:** **0.9879**

![Test Confusion Matrix Comparison](figures/04_test_confusion_matrix.png)

#### Final Test Performance Comparison

| Operational Policy | Threshold | Recall (%) | Precision (%) | F1-Score | Frauds Caught | False Alarms (FP) | Fixed Loss (\$) | Amount Loss (\$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Baseline (No Alerts)** | 1.000 | 0.00% | 0.00% | 0.000 | 0 / 86 | 0 | \$17,200.00 | \$51,427.18 |
| **Default Model Policy** | 0.500 | 70.93% | 88.41% | 0.787 | 61 / 86 | 8 | \$5,040.00 | \$12,499.98 |
| **Cost-Optimized Policy ($\tau^*$)** | **0.018** | **91.86%** | **20.84%** | **0.340** | **79 / 86** | **300** | **\$2,900.00** | **\$2,618.47** |

---

### 8.5 Quantified Financial Savings

![Business Savings Across Policies](figures/04_business_savings.png)

The direct financial impact on the held-out test partition demonstrates the power of cost-sensitive learning:

1. **Comparison against Naive Baseline:**
   - Naive Unmitigated Fraud Loss: **\$51,427.18**
   - Cost-Optimized Net Loss: **\$2,618.47**
   - **Net Dollar Savings: \$48,808.71 (94.9% financial loss reduction)**
   - Captured 79 out of 86 fraudulent transactions without human intervention.

2. **Comparison against Default 0.50 Threshold Policy:**
   - Default Threshold Net Loss: **\$12,499.98**
   - Cost-Optimized Net Loss: **\$2,618.47**
   - **Net Dollar Savings: \$9,881.51 (79.1% financial loss reduction)**
   - By lowering the threshold to $\tau^* = 0.018$, the system caught **18 additional fraudulent transactions** (preventing \$9,881.51 in chargebacks and stolen capital) at the cost of processing 292 additional automated verification checks (\$876 in review costs).

---

## 9. Comprehensive System Summary & Operational Takeaways

```
+----------------------------------------------------------------------------------------------------+
|                                    END-TO-END PIPELINE ARCHITECTURE                                |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [01_data_understanding_and_eda.ipynb]                                                             |
|   * 555,719 Transactions | 258:1 Class Imbalance (0.386% Fraud)                                    |
|   * Leakage Audit: 'fraud_' merchant prefix verified as synthetic artifact across both classes      |
|   * Critical Discovery: Synthetic Haversine distance identical between classes (~76 km)             |
|   * Temporal Risk: Nighttime transactions (22:00-03:00) carry 15x higher fraud concentration       |
|                                         |                                                          |
|                                         v                                                          |
|  [02_preprocessing_and_feature_engineering.ipynb]                                                  |
|   * Feature Creation: Distance, cyclical time (sin/cos), is_night, spending ratios                 |
|   * Leakage-Free Velocity: O(log N) searchsorted rolling counts (1h, 24h, 7d) on strictly past tx  |
|   * Split Architecture: 70% Train (389,003) | 15% Val (83,357) | 15% Test (83,359)                 |
|   * Parquet Serialization: Scaled and categorical features preserved with zero split leakage       |
|                                         |                                                          |
|                                         v                                                          |
|  [03_model_training_and_evaluation.ipynb]                                                          |
|   * Baseline PR-AUC: 0.0034 (Dummy Classifier)                                                     |
|   * Systematic Tuning: LR (0.3577 PR-AUC) -> RF (0.6616 PR-AUC) -> LightGBM (0.8731 PR-AUC)        |
|   * Metric Discovery: ROC-AUC misleading (LR achieved 0.9584 ROC-AUC but only 3.5% precision)      |
|   * Drivers: Information Gain dominated by 'amt', 'amt_to_card_mean', 'category', and 'velocity'   |
|                                         |                                                          |
|                                         v                                                          |
|  [04_cost_optimization_and_test_evaluation.ipynb]                                                 |
|   * Threshold Calibration: Optimal tau* = 0.018 derived strictly from validation loss curve        |
|   * Held-Out Test Evaluation: 0.8359 PR-AUC | 0.9879 ROC-AUC                                       |
|   * Business Impact: Test amount loss slashed from $12,500 (0.50 threshold) to $2,618.47 (79.1%    |
|     savings; 94.9% savings vs unmitigated baseline loss of $51,427.18)                             |
+----------------------------------------------------------------------------------------------------+
```

### Key Engineering Takeaways

1. **Chronological Splitting Prevents Catastrophic Leakage:**
   In transaction analytics, random k-fold cross-validation inflates metrics because historical card behavior, cardholder mean amounts, and burst velocity vectors leak from future to past. Enforcing a strict temporal cutoff guarantees that model validation accurately reflects deployment conditions.

2. **PR-AUC is Mandatory for Extreme Class Imbalance:**
   At 258:1 class imbalance, ROC-AUC is distorted by the overwhelming volume of true negatives (83,000+ legitimate transactions per partition). Balanced Logistic Regression achieved an apparently stellar 0.9584 ROC-AUC despite producing 6,846 false alarms and achieving an abysmal 3.5% precision. PR-AUC explicitly measures the precision-recall trade-off among the rare minority class, making it the only trustworthy selection metric.

3. **Classification Thresholds are Financial Levers:**
   Defaulting to $\tau = 0.50$ is one of the most expensive assumptions in applied machine learning. By framing the decision boundary as an empirical cost-minimization problem, threshold tuning transformed model probabilities into an operational policy that prevented \$48,808.71 in net fraud loss while keeping false alarms well within operational capacity.
