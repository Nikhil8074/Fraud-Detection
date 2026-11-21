# End-to-End Implementation Plan: Credit Card Fraud Detection

> **Project Architecture:** 4 Notebook-Only Workflow  
> **Primary Goal:** End-to-end fraud detection system with cost-sensitive decision optimization.  
> **Key Distinctions:** Strict leakage prevention, chronological splitting, rare-class metric evaluation, and business dollar impact.

---

## High-Level Execution Roadmap

| Step | Notebook Name | Focus Area | Key Output / Milestone |
|---|---|---|---|
| **Book 01** | `01_data_understanding_and_eda.ipynb` | Data profiling, class imbalance, and leakage audit | Clean data understanding, verified fraud rate, leakage risk report |
| **Book 02** | `02_preprocessing_and_feature_engineering.ipynb` | Chronological split, Haversine geo distance, past-only rolling velocity | Leakage-free feature matrix, chronological train/val/test splits saved to Parquet |
| **Book 03** | `03_model_training_and_evaluation.ipynb` | Multi-model benchmarking & systematic hyperparameter tuning on validation PR-AUC | Pre/post-tuning PR-AUC benchmarks, PR/ROC curves, tuned LightGBM model artifact |
| **Book 04** | `04_cost_optimization_and_test_evaluation.ipynb` | Threshold optimization, asymmetric cost functions, held-out test evaluation | Optimal decision threshold, cost savings vs default threshold, project conclusions |

---

## Notebook 01: Data Understanding, Profiling & Exploratory Data Analysis

### 1. Objective & Scope
Establish deep familiarity with the 555K+ transaction dataset (`fraudTest.csv`). Prove analytical maturity by auditing for target leakage in identifiers and merchant names, quantifying the extreme class imbalance, and identifying behavioral patterns across amounts, time, categories, and locations.

### 2. Inputs & Prerequisites
- Raw dataset file: `data/fraudTest.csv`
- Python environment: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`

### 3. Step-by-Step Task Breakdown

#### Step 1.1: Environment Setup & Data Ingestion
- Set fixed random seeds (`random_state=42`) across the notebook.
- Load `data/fraudTest.csv` and inspect memory usage, initial column types, and dimensions.
- Optimize memory usage early by casting suitable numeric and categorical columns.

#### Step 1.2: Structural Integrity & Identity Verification
- Verify that every transaction has a unique identifier (`trans_num`).
- Parse `trans_date_trans_time` into standard UTC/local datetime objects.
- Check date ranges: determine earliest and latest timestamps in the dataset.
- Confirm whether the dataset is pre-sorted chronologically or requires sorting.
- Profile missing values and verify target column values strictly equal 0 or 1.

#### Step 1.3: Class Imbalance Analysis (The Rare-Event Problem)
- Compute exact counts and percentage share of legitimate (0) vs fraudulent (1) transactions.
- Compute the imbalance ratio (e.g., 1 fraud transaction per $N$ legitimate transactions).
- Document in Markdown why standard classification accuracy (e.g., 99.8%) is a completely misleading metric in fraud detection.

#### Step 1.4: Transaction Amount Behavioral Analysis
- Compare amount distributions between fraud and legitimate transactions using descriptive statistics (mean, median, IQR, 95th/99th percentiles).
- Evaluate raw amount vs log-transformed amount distributions (`log1p`).
- Discretize amounts into representative tiers/bins and compute the observed fraud rate per tier to test the hypothesis that fraud concentrates in specific amount ranges.

#### Step 1.5: Temporal Pattern Discovery
- Extract transaction hour, day of the week, and month.
- Analyze transaction volume vs fraud volume across hours of the day (identifying high-risk night/early-morning windows).
- Analyze transaction volume vs fraud rate across days of the week.
- Evaluate whether fraud incidents cluster in short chronological bursts.

#### Step 1.6: Merchant & Category Risk Profiling
- Group transactions by merchant category: evaluate transaction count, fraud count, and fraud rate per category (e.g., grocery vs online shopping vs travel).
- Analyze merchant cardinality (number of unique merchants).
- **Target Leakage Audit:** Rigorously inspect merchant string names for generator-specific artifacts or prefixes that might directly leak fraud status. Document the findings explicitly.

#### Step 1.7: Geospatial Inspection
- Inspect the relationship between cardholder home coordinates (`lat`, `long`) and merchant coordinates (`merch_lat`, `merch_long`).
- Compute rough distance proxies to visually assess whether fraudulent transactions occur farther away from cardholder home addresses.

#### Step 1.8: Cardholder Activity & Frequency Profiling
- Compute transactions per unique credit card (`cc_num`).
- Inspect activity frequencies to confirm whether card velocity (burst transactions) will be a viable predictive feature.

### 4. Notebook Deliverables & Acceptance Criteria
- [ ] Complete dataset profile table (rows, columns, dtypes, memory, null counts).
- [ ] Imbalance summary stating exact legitimate vs fraud counts and percentage.
- [ ] Clean, publication-quality EDA plots (amount distributions, hourly fraud rates, category risk bars).
- [ ] Explicit Markdown decision list: columns to retain, columns to drop (e.g., `first`, `last`, `street`), and feature engineering hypotheses for Notebook 02.

### 5. Technical Insights & Discussion
- *"Why can't we use accuracy as our primary metric?"* (A dummy model predicting all transactions as legitimate achieves ~99.8% accuracy while missing 100% of fraud).
- *"What did your initial leakage audit look for?"* (Inspected merchant identifiers and strings to ensure the synthetic generator did not embed labels into the name).

---

## Notebook 02: Preprocessing, Feature Engineering & Chronological Split

### 1. Objective & Scope
Design domain-specific, leakage-free features that simulate a real payment processing pipeline. Implement time-aware rolling card velocity, Haversine geospatial distances, and cyclical temporal features. Partition the data chronologically so future information never bleeds into past training records.

### 2. Inputs & Outputs
- **Input:** Raw dataset (`data/fraudTest.csv`)
- **Output:** Cleaned, feature-engineered dataset partitions saved as Parquet:
  - `data/train_features.parquet`
  - `data/val_features.parquet`
  - `data/test_features.parquet`

### 3. Step-by-Step Task Breakdown

#### Step 2.1: Data Cleaning & Identifier Sanitization
- Sort the entire dataset chronologically by transaction datetime.
- Remove high-cardinality/pii identifiers that encourage memorization without generalization: `trans_num`, `first`, `last`, `street`.
- Calculate cardholder `age` at the moment of the transaction using `dob` and `trans_date_trans_time`, then drop raw `dob`.
- Retain `cc_num` strictly for grouping historical behavior (it will be excluded from model training inputs).

#### Step 2.2: Geospatial Feature Engineering (Haversine Distance)
- Formulate the Haversine great-circle distance between cardholder coordinates (`lat`, `long`) and merchant coordinates (`merch_lat`, `merch_long`).
- Convert latitude and longitude to radians and compute distance in kilometers.
- Run sanity checks: verify all computed distances are non-negative, finite, and have no NaN values.

#### Step 2.3: Cyclical Temporal Feature Engineering
- Extract `hour`, `day_of_week`, and `month`.
- Convert `hour` and `day_of_week` into cyclical trigonometric features using sine and cosine transformations (`hour_sin`, `hour_cos`, `day_sin`, `day_cos`).
- Define an indicator for high-risk nighttime transaction windows based on Notebook 01 findings.

#### Step 2.4: Past-Only Card Velocity Features (Strict Leakage Prevention)
- For each cardholder (`cc_num`), compute rolling transaction counts over preceding time windows:
  - Number of previous transactions in the past 1 hour.
  - Number of previous transactions in the past 24 hours.
  - Number of previous transactions in the past 7 days.
- **Strict Leakage Rules:**
  - Calculations must strictly use transactions occurring **prior** to the current transaction timestamp.
  - The current transaction must **never** be included in its own historical count.
  - Future transactions must never be visible.
  - Validate the calculation by printing an isolated multi-transaction card history table and manually verifying the counts.

#### Step 2.5: Historical Spending Deviation Features
- For each cardholder (`cc_num`), compute past-only rolling/expanding spending metrics:
  - Historical mean transaction amount.
  - Ratio of current transaction amount to historical mean amount.
  - Handling cold-start cards (first transaction for a card) using neutral default values (e.g., ratio = 1.0).

#### Step 2.6: Categorical Encoding Strategy
- Identify low-to-medium cardinality categoricals (e.g., `category`, `gender`).
- Ensure encoders (e.g., One-Hot or Target Encoders) are fitted **only** on the training partition and applied to validation and test sets.

#### Step 2.7: Chronological Data Partitioning
- Split the chronologically ordered dataset into three time windows:
  - **Train partition:** Earliest 70% of transactions.
  - **Validation partition:** Middle 15% of transactions (used for model tuning, threshold selection).
  - **Test partition:** Latest 15% of transactions (strictly held out until final evaluation).
- Verify the class balance and fraud counts in each partition to ensure sufficient positive samples exist.
- Save the processed partitions to Parquet files under `data/` for rapid loading in subsequent notebooks.

### 4. Notebook Deliverables & Acceptance Criteria
- [ ] Verified non-negative Haversine distance column.
- [ ] Cyclical time features bounded cleanly in $[-1, 1]$.
- [ ] Leakage-tested past-only card velocity features verified on a sample card.
- [ ] Chronologically split datasets saved with matching column schemas.

### 5. Technical Insights & Discussion
- *"Why did you use a chronological split instead of K-Fold Cross Validation?"* (Standard K-Fold randomly mixes past and future transactions, causing severe look-ahead leakage. Chronological splits reflect real-world deployment where models predict future transactions).
- *"How did you prevent leakage in velocity features?"* (Used time-based rolling windows shifted by one row, ensuring the current transaction's amount and timestamp are excluded from its own historical baseline).

---

## Notebook 03: Model Training, Hyperparameter Tuning & Rare-Class Evaluation

### 1. Objective & Scope
Train and compare multiple classification paradigms on imbalanced data. Perform systematic hyperparameter tuning for Logistic Regression, Random Forest, and LightGBM using strictly out-of-time Validation PR-AUC (Average Precision). Benchmark models using ranking metrics suited for extreme class skew (PR-AUC and ROC-AUC), extract tree information gain feature importances, and serialize validation predictions for financial cost optimization.

### 2. Inputs & Outputs
- **Inputs:** `data/train_features.parquet`, `data/val_features.parquet`
- **Output:** Tuned candidate models, validation prediction probabilities (`data/val_predictions.parquet`), tuned LightGBM model artifact (`data/lgb_tuned_model.txt`), diagnostic curves, and comprehensive pre/post-tuning comparison tables.

### 3. Step-by-Step Task Breakdown

#### Step 3.1: Data Loading & Preprocessing Pipeline
- Load `train_features.parquet` and `val_features.parquet`.
- Separate feature matrix ($X$) from target vector ($y$).
- Drop non-predictive timestamps (`trans_date_trans_time`) and identifiers.
- Build Scikit-Learn pipelines: standard scaling for linear models, categorical encoding for tree models.

#### Step 3.2: Majority Class Baseline Model
- Create a naive baseline predicting class 0 for all transactions.
- Calculate and record its accuracy, PR-AUC, precision, recall, and F1-score to set the benchmark floor.

#### Step 3.3: Linear Challenger — Logistic Regression & Regularization Tuning
- Evaluate L2 regularized Logistic Regression.
- Perform a grid sweep across inverse regularization strength $C \in [0.01, 0.1, 1.0, 10.0]$ and class weighting ($\text{None}$ vs `balanced`).
- Select the best configuration optimizing Validation PR-AUC.

#### Step 3.4: Ensemble Challenger — Random Forest & Depth Tuning
- Evaluate Random Forest Classifier with balanced class weights.
- Perform a grid sweep across tree depth (`max_depth` $\in [8, 12, 16]$) and estimator count (`n_estimators` $\in [50, 100]$) to maximize PR-AUC while preventing overfitting.
- Record validation predictions, metrics, and training duration.

#### Step 3.5: Primary Advanced Model — LightGBM & Hyperparameter Grid Search
- Utilize native categorical handling with binary logloss objective.
- Perform a systematic grid search across:
  - `learning_rate` $\in [0.03, 0.05, 0.10]$
  - `num_leaves` $\in [15, 31, 63]$
  - `min_child_samples` $\in [20, 50]$
- Optimize parameters strictly against Validation PR-AUC.

#### Step 3.6: Class Imbalance & Sampling Experiments
- Evaluate the tuned LightGBM model across three data/weight regimes:
  1. Default natural distribution.
  2. Positive class weighting (`scale_pos_weight = 10`).
  3. Random majority undersampling (10:1 ratio on training partition only).
- Compare ranking metrics, calibration (Brier score), and training efficiency.

#### Step 3.7: Comprehensive Model Comparison Suite
- Construct a master scorecard tracking all models before and after tuning.
- Plot overlaid Precision-Recall (PR) curves for all tuned models.
- Plot overlaid ROC curves for all tuned models.
- Plot confusion matrices at the default 0.5 threshold to illustrate false positive vs false negative counts across architectures.

#### Step 3.8: Feature Importance Analysis (Model Drivers)
- Extract built-in split count and total information gain importances from the winning tuned LightGBM booster.
- Plot the Top 15 most important features and interpret key behavioral drivers (`amt`, `amt_to_card_mean`, `category`, `tx_velocity_1h`, `is_night`).

#### Step 3.9: Artifact Serialization for Notebook 04
- Serialize validation predictions (`val_predictions.parquet`) containing predicted probabilities from all tuned models.
- Save the winning tuned LightGBM model booster (`lgb_tuned_model.txt`).

### 4. Notebook Deliverables & Acceptance Criteria
- [ ] Systematic hyperparameter tuning grid search results recorded for LR, RF, and LightGBM.
- [ ] Master benchmark table demonstrating PR-AUC progression across all tuned configurations.
- [ ] Overlaid PR curves and ROC curves saved to `figures/`.
- [ ] Top 15 feature importance plot with analytical commentary.
- [ ] Validation prediction probabilities and tuned model booster saved under `data/`.

### 5. Technical Insights & Discussion
- *"Why is PR-AUC better than ROC-AUC when fraud is 0.2% of the data?"* (ROC-AUC incorporates True Negative Rate. In massive legitimate populations, huge numbers of False Positives can occur while barely nudging the False Positive Rate, making ROC-AUC look deceptively high (~0.98). PR-AUC focuses strictly on the minority class).
- *"What were your most predictive features?"* (Discuss Haversine distance, recent transaction velocity bursts, and transaction amount relative to historical average).

---

## Notebook 04: Cost-Sensitive Optimization, Held-Out Test Evaluation & Conclusions

### 1. Objective & Scope
Translate raw machine learning probabilities into real-world business value. Build an asymmetric financial cost model balancing missed fraud losses against false-alarm customer friction. Optimize the decision threshold on validation data, evaluate the finalized system on the untouched test partition, and quantify financial dollar savings.

### 2. Inputs & Outputs
- **Inputs:** Trained winning model from Notebook 03, `val_features.parquet`, and held-out `test_features.parquet`.
- **Output:** Financial cost curves, optimal decision threshold, unbiased final test scorecard, business impact report, and project conclusions.

### 3. Step-by-Step Task Breakdown

#### Step 4.1: Financial Cost Modeling Framework
- Formulate the business trade-off between the two types of classification errors:
  - **False Negative (FN):** Model allows a fraudulent transaction to pass undetected. Direct financial loss.
  - **False Positive (FP):** Model falsely flags a legitimate customer transaction. Investigation cost, SMS/call fees, and customer friction/churn risk.
- Define two explicit illustrative cost scenarios:
  - **Fixed-Cost Scenario:** Cost $= (C_{\text{FN}} \times FN) + (C_{\text{FP}} \times FP)$ with $C_{\text{FN}} = \$200$ and $C_{\text{FP}} = \$5$.
  - **Amount-Dependent Scenario:** Cost $= \sum_{i \in FN} (amt_i + \$15 \text{ chargeback fee}) + \sum_{j \in FP} \$3.00 \text{ friction fee}$.

#### Step 4.2: Systematic Validation Threshold Sweep
- Extract predicted probabilities on the validation dataset.
- Sweep classification thresholds $\tau$ across the entire range from $0.01$ to $0.99$ (e.g., in increments of $0.01$).
- At each threshold $\tau$, compute:
  - Confusion matrix counts ($TP$, $FP$, $TN$, $FN$).
  - Precision, Recall, and F1-score.
  - Total financial cost under both fixed and amount-dependent cost models.

#### Step 4.3: Optimal Threshold Selection & Visualization
- Plot Total Financial Cost vs Decision Threshold curve.
- Identify the cost-minimizing threshold ($\tau^*$).
- Contrast the optimal threshold against:
  - Default threshold ($\tau = 0.5$).
  - F1-maximizing threshold.
- Freeze the selected optimal threshold $\tau^*$ for final evaluation.

#### Step 4.4: Sensitivity Analysis
- Vary the ratio of $C_{\text{FN}} / C_{\text{FP}}$ (e.g., $10:1$, $40:1$, $100:1$).
- Demonstrate how the optimal threshold shifts lower as missed fraud penalties increase.

#### Step 4.5: Unbiased Final Test Set Evaluation
- Load the untouched chronological test set (`test_features.parquet`).
- Generate test predictions using the frozen model.
- Apply the frozen optimal threshold $\tau^*$ chosen from the validation phase (no test-set tuning).
- Compute final test metrics: PR-AUC, ROC-AUC, Precision, Recall, F1-score, and confusion matrix.
- Calculate total test financial loss using:
  1. Naive policy (flag nothing).
  2. Default threshold policy ($\tau = 0.5$).
  3. Cost-optimized threshold policy ($\tau = \tau^*$).
- Quantify exact percentage and dollar savings achieved by the cost-optimized system.

#### Step 4.6: Final Conclusions, Business Recommendations & Limitations
- Write a project summary Markdown cell summarizing the project results.
- Outline key takeaways:
  - Effectiveness of leakage-free velocity and geospatial features.
  - Superiority of gradient boosted trees over linear baselines.
  - Critical role of threshold tuning in business metric optimization.
- Document realistic industry limitations:
  - Synthetic nature of dataset generator.
  - Assumption-driven financial penalties vs bank balance sheet data.
  - Need for periodic retraining in production systems.

### 4. Notebook Deliverables & Acceptance Criteria
- [ ] Financial cost function implementation for fixed and variable amount scenarios.
- [ ] Cost vs threshold curve clearly showing the minimum cost dip.
- [ ] Final evaluation table on the untouched test partition.
- [ ] Quantified business savings statement: *"Threshold optimization reduced estimated fraud-related financial loss by X% compared to default 0.5 threshold."*

### 5. Technical Insights & Discussion
- *"Why did you tune the threshold instead of using 0.5?"* (Default 0.5 assumes equal penalty for False Positives and False Negatives. In fraud, missing a \$500 fraud costs 100x more than sending a verification SMS to a legitimate cardholder. Lowering the threshold catches far more fraud and minimizes net dollar loss).
- *"How did you prevent test set contamination during threshold selection?"* (The threshold was optimized strictly on the validation set, frozen, and then evaluated once on the chronological test set).

---

## Project Dependency & File Map

```text
fraud-detection/
├── plan.md                                        # This implementation blueprint
├── project_proposal.md                            # Comprehensive technical proposal
├── data/
│   ├── fraudTest.csv                              # Raw Kaggle dataset (555K rows)
│   ├── train_features.parquet                     # Output of Notebook 02 (70% earliest)
│   ├── val_features.parquet                       # Output of Notebook 02 (15% middle)
│   └── test_features.parquet                      # Output of Notebook 02 (15% latest)
└── notebooks/
    ├── 01_data_understanding_and_eda.ipynb        # Ingestion, profiling, EDA, leakage audit
    ├── 02_preprocessing_and_feature_engineering.ipynb # Geo/velocity features, chronological split
    ├── 03_model_training_and_evaluation.ipynb     # Benchmarking, PR-AUC, feature importance
    └── 04_cost_optimization_and_test_evaluation.ipynb # Cost curves, threshold tuning, test scorecard
```

---

## Step-by-Step Execution Protocol

When executing this project book by book:
1. **Never skip verification:** Complete all acceptance criteria for a notebook before moving to the next.
2. **Keep code inside notebooks:** No external scripts or `.py` files. All logic, outputs, plots, and tables must be self-contained in notebook cells.
3. **Save intermediate data:** Saving train/val/test Parquet files in Notebook 02 ensures Notebooks 03 and 04 load instantly without recomputing expensive rolling features.
4. **Review technical takeaways:** Review the core takeaways at the end of each notebook to ensure complete conceptual clarity.
