# Cost-Sensitive Credit Card Fraud Detection

## Notebook-Only Project Plan

## 1. Project Overview

### Objective

Build an end-to-end machine learning system that identifies potentially fraudulent credit card transactions and evaluates decisions using their estimated financial consequences.

The project focuses on two types of classification errors:

- **False Negatives (FN):** Fraudulent transactions that the model misses.
- **False Positives (FP):** Legitimate transactions that the model incorrectly flags.

Rather than optimizing only for accuracy, the project will compare models using fraud-sensitive metrics and select a decision threshold using an explicit, illustrative cost model.

### Main goals

1. Understand and analyze a real-world-inspired, synthetic credit card transaction dataset.
2. Perform data cleaning and feature engineering using only notebook cells.
3. Build leakage-aware customer-history, temporal and geospatial features.
4. Compare Logistic Regression, Random Forest and LightGBM.
5. Perform systematic hyperparameter tuning for each model family using Validation PR-AUC.
6. Evaluate models using PR-AUC, ROC-AUC, precision, recall and other suitable metrics.
7. Investigate class weighting and random undersampling.
8. Optimize the classification threshold using fixed and transaction-amount-dependent costs.
9. Evaluate final performance and financial cost savings on an untouched chronological test set.
10. Publish the project as a focused collection of 4 self-contained, well-documented Jupyter notebooks.

The project will be implemented entirely in notebooks. No standalone `.py` modules, scripts, package source folders, `requirements.txt`, serialized model files, or generated report files are required. All code, helper functions, explanations, tables and plots will live inside notebook cells.

---

## 2. Dataset Selection

### Selected dataset: Credit Card Transactions Fraud Detection

- **Source:** Kaggle — `kartik2112/fraud-detection`
- **URL:** https://www.kaggle.com/datasets/kartik2112/fraud-detection
- **Alternative mirror:** https://www.kaggle.com/datasets/priyamchoksi/credit-card-transactions-dataset

This is a synthetic credit card transaction dataset with interpretable transaction, cardholder, merchant and location fields. It is not a dump of real bank transactions. This distinction must be stated in the final project documentation.

### Dataset files

| File | Approximate rows | Purpose |
|---|---:|---|
| `fraudTest.csv` | 555,719 | Main project dataset |
| `fraudTrain.csv` | 1,296,675 | Optional additional historical training data |

**Primary scope:** Use `fraudTest.csv` as the complete dataset for the main project. Sort it by transaction timestamp and create chronological train, validation and test partitions within this file.

**Optional extension:** If local memory and runtime permit, use `fraudTrain.csv` as an earlier training period and `fraudTest.csv` as a later holdout period. This is a separate extension and should not be mixed into the primary experiment results.

The exact row counts, fraud rate, file sizes, date ranges and schema must be calculated from the downloaded files in Notebook 01 rather than treated as guaranteed constants.

### Dataset schema

| Column | Description | Planned treatment |
|---|---|---|
| `trans_date_trans_time` | Transaction timestamp | Parse as datetime; derive temporal features |
| `cc_num` | Card/account identifier | Use for historical grouping; do not feed raw identifier to models |
| `merchant` | Merchant name | Inspect cardinality and possible target leakage before use |
| `category` | Merchant category | Categorical predictor |
| `amt` | Transaction amount in USD | Numerical predictor; consider `log1p` |
| `first`, `last` | Cardholder name | Drop from predictors |
| `gender` | Cardholder gender | Evaluate whether to retain; discuss fairness/privacy considerations |
| `street`, `city`, `state`, `zip` | Cardholder address | Avoid raw street/name-like identifiers; assess whether selected coarse location fields are useful |
| `lat`, `long` | Cardholder home coordinates | Use to calculate approximate cardholder-to-merchant distance |
| `city_pop` | Cardholder city population | Numerical predictor |
| `job` | Cardholder occupation | Categorical predictor; inspect cardinality |
| `dob` | Cardholder date of birth | Derive age at transaction time, then drop raw date |
| `trans_num` | Transaction reference | Drop; identifier, not a behavioural predictor |
| `unix_time` | Transaction epoch time | Use for ordering and validation; avoid duplicate raw timestamp representation |
| `merch_lat`, `merch_long` | Merchant coordinates | Use for approximate distance feature |
| `is_fraud` | Fraud label (0/1) | Target |

### Dataset limitations to acknowledge

- The data is synthetic, so its patterns may not represent a live payment network.
- The data includes generated cardholder and merchant attributes.
- The dataset's identifiers and merchant labels must be inspected for accidental target leakage.
- The dataset does not provide genuine bank account balances, issuer decisions, chargeback outcomes or verified fraud-loss amounts.
- Financial cost values used in this project are assumptions for scenario analysis, not actual costs supplied by a payment company.

---

## 3. Notebook-Only Repository Structure

Keep the repository deliberately simple:

```text
fraud-detection/
│
├── notebooks/
│   ├── 01_data_understanding_and_eda.ipynb
│   ├── 02_preprocessing_and_feature_engineering.ipynb
│   ├── 03_model_training_and_evaluation.ipynb
│   └── 04_cost_optimization_and_test_evaluation.ipynb
│
└── data/
    ├── fraudTest.csv
    └── fraudTrain.csv                 # Optional extension
```

Only the notebooks and downloaded dataset files are required. If a processed dataset is saved to avoid repeating expensive feature engineering, it may be saved under `data/` as a data artifact (for example, a Parquet file). It is not necessary to save processed data if the notebook can recreate it in reasonable time.

Do not create:

- `src/` or other Python source-code folders.
- Standalone `.py` files.
- `requirements.txt`.
- Model pickle/joblib files.
- Separate report, chart or image files.
- Separate experiment-result CSVs.

Put explanatory project documentation in Markdown cells inside the notebooks. The notebook outputs themselves can contain plots and result tables.

### Notebook execution approach

- Run locally in JupyterLab or VS Code on Pop!_OS.
- Keep the downloaded CSV files in the project's `data/` directory, or update one clearly marked data-path variable in Notebook 01.
- Install missing libraries from a notebook cell using `%pip install ...`.
- Put reusable helper functions in the first relevant notebook cells.
- Each notebook should state which earlier notebook outputs or data artifacts it expects.
- Use fixed random seeds where applicable.
- Restart the kernel and run notebooks from top to bottom before publishing.

---

## 4. Libraries and Environment

Use Python 3.10+ and the following libraries:

| Purpose | Libraries |
|---|---|
| Data manipulation | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Gradient boosting | LightGBM |
| Statistical utilities | SciPy |
| Efficient data storage (optional) | PyArrow |

Install dependencies inside a notebook cell when required:

```python
%pip install pandas numpy matplotlib seaborn scikit-learn lightgbm scipy pyarrow
```

No GPU is required. Use CPU training.

For laptop memory management:

- Inspect memory usage and data types before creating large copies.
- Convert suitable columns to efficient numeric or categorical dtypes.
- Avoid repeatedly merging or copying the full dataset.
- Start with a sample for plotting and exploratory experiments.
- Train the final selected models on the full primary dataset if memory permits.
- Do not silently report sample-based metrics as full-dataset results.

---

## 5. End-to-End Workflow

```text
Notebook 01: Data Understanding and EDA
                 |
                 v
Notebook 02: Preprocessing and Feature Engineering
                 |
                 v
       Chronological Data Split
                 |
                 v
Notebook 03: Model Training and Evaluation
                 |
                 v
Notebook 04: Cost Optimization and Final Evaluation
```

---

# Notebook 01 — Data Understanding and EDA

## 6. Data Loading and Initial Inspection

### Tasks

1. Import libraries.
2. Set a fixed random seed.
3. Define the data directory in a notebook variable.
4. Load `fraudTest.csv`.
5. Inspect shape, columns, data types and memory usage.
6. Check duplicate rows and duplicate `trans_num` values.
7. Parse `trans_date_trans_time` and inspect `unix_time`.
8. Check whether the file is already chronologically ordered.
9. Calculate the earliest and latest transaction timestamps.
10. Confirm the target column and its values.

### Initial checks

- Row and column count.
- Target values and class counts.
- Missing-value counts and percentages.
- Duplicate transaction references.
- Unique-card, merchant and category counts.
- Numerical summary statistics.
- Categorical cardinalities.

Do not assume the schema or fraud rate from an online description. Verify them from the actual downloaded file.

## 7. Exploratory Data Analysis

### 7.1 Target distribution and class imbalance

- Count legitimate and fraudulent transactions.
- Calculate the fraud percentage and imbalance ratio.
- Visualize class counts.
- Explain why accuracy alone is unsuitable.

### 7.2 Transaction amount

- Compare amount distributions by fraud label.
- Plot the raw and `log1p`-transformed amount.
- Compare medians, quantiles and extreme values.
- Investigate whether fraud rates differ across amount bands.

### 7.3 Temporal patterns

- Transactions by hour.
- Fraud rate by hour.
- Transactions by day of week.
- Fraud rate by day of week.
- Fraud rate over chronological intervals.

Do not assume that fraud must peak at night or on weekends. Treat these as hypotheses to test.

### 7.4 Category and merchant analysis

- Transaction count by category.
- Fraud count and fraud rate by category.
- Merchant frequency.
- Merchant-level fraud rate, used for EDA only unless transformed into a leakage-safe historical feature.

**Important leakage audit:** Inspect whether merchant names contain a pattern or prefix that reveals `is_fraud`. Test the relationship between merchant string patterns and the target. If a field or pattern effectively encodes the label, exclude it from predictors and document the finding.

### 7.5 Geospatial analysis

- Plot cardholder and merchant coordinates using suitable samples.
- Compare cardholder-to-merchant distances for fraud and legitimate transactions.
- Examine distance distributions by transaction category.

Coordinates are synthetic dataset attributes. Distance is a proxy feature, not proof of the cardholder's actual location at transaction time.

### 7.6 Cardholder and transaction behaviour

- Transactions per card.
- Transaction amount distributions by card.
- Number of distinct merchants/categories per card.
- Card-level transaction activity over time.

Use descriptive analysis to identify possible behavioural signals. Do not use full-dataset target aggregates as model features.

### 7.7 Missing values and data quality

- Missingness by column.
- Missingness by target class.
- Invalid coordinates and impossible values.
- Duplicate or inconsistent identifiers.
- Unusual timestamp values.

### Notebook 01 deliverables

- Verified dataset profile.
- EDA plots and tables.
- Fraud-rate and imbalance analysis.
- Data-quality observations.
- A documented list of columns to drop, retain or transform.
- A leakage-risk list for further checks.

---

# Notebook 02 — Preprocessing and Feature Engineering

## 8. Data Cleaning

### 8.1 Target and identifiers

- Set `is_fraud` as the target.
- Retain `cc_num` only for constructing card-history features.
- Drop `trans_num` from predictors.
- Do not use raw card number as a model feature.
- Use timestamps for sorting and feature creation, then decide which derived time features to retain.
- Drop `first`, `last` and `street`.
- Drop raw `dob` after deriving age.
- Inspect `merchant` carefully before deciding whether to encode it.

### 8.2 Date and time processing

- Parse transaction timestamp.
- Sort by transaction timestamp.
- Derive hour, day of week, month and other justified time features.
- Calculate age at transaction time from `dob`.
- Handle invalid or missing dates explicitly.

### 8.3 Missing values and data types

- Inspect missing values before imputation.
- Add missingness indicators only where useful.
- Impute numerical and categorical values within a pipeline.
- Use training data only to fit imputation and encoding transformations.
- Reduce memory usage through appropriate dtypes.

## 9. Feature Engineering

All historical features must use information available before the transaction being scored. Do not use the current transaction in its own historical baseline, and do not use future transactions.

### 9.1 Geospatial feature: Haversine distance

Calculate approximate great-circle distance between cardholder coordinates (`lat`, `long`) and merchant coordinates (`merch_lat`, `merch_long`).

\[
a = \sin^2\left(\frac{\Delta\phi}{2}\right)
+ \cos(\phi_1)\cos(\phi_2)\sin^2\left(\frac{\Delta\lambda}{2}\right)
\]

\[
d = 2R\arcsin(\sqrt{a})
\]

where:

- Coordinates are converted to radians.
- \(R\) is approximately 6371 km.
- \(d\) is the approximate distance in kilometres.

Validate that distances are finite and non-negative. Treat this as a synthetic location-disparity proxy, not a definitive fraud signal.

### 9.2 Cyclical temporal features

Derive:

- `hour`
- `day_of_week`
- `month`
- `hour_sin`
- `hour_cos`
- `day_sin`
- `day_cos`
- `is_night` (with the chosen hour interval documented)

Cyclical encoding avoids treating hour 23 and hour 0 as far apart.

### 9.3 Card velocity features

Using `cc_num`, derive past-only transaction counts such as:

- Number of previous transactions in the last hour.
- Number of previous transactions in the last 24 hours.
- Number of previous transactions in the last 7 days.

Implementation requirements:

- Sort by timestamp.
- Ensure each transaction only uses earlier transaction records.
- For a time-window count, use a time-based rolling calculation with the current timestamp excluded.
- Treat equal timestamps carefully: transactions at the same timestamp should not automatically be treated as earlier than one another.
- Test the calculation on a small manually inspected card history.

If a robust time-window implementation is too expensive or error-prone, begin with a simpler past-only expanding transaction count and document the limitation. Do not use a full-card count calculated over all dates.

### 9.4 Card spending history

Potential features:

- Previous transaction count.
- Previous mean transaction amount.
- Previous standard deviation of amount.
- Current amount divided by previous mean.
- Current amount's deviation from previous mean.

Use shifted expanding or rolling calculations. Ensure the current transaction is excluded. Handle cards with no prior transactions and zero historical standard deviation safely.

### 9.5 Merchant history

Potential features:

- Past transaction count for a merchant.
- Past average transaction amount for a merchant.

These must be calculated from prior transactions only. Do not use the merchant's overall fraud rate calculated across the complete dataset as a predictor.

### 9.6 Demographic and categorical features

Potential features:

- Cardholder age at transaction time.
- Category.
- Gender, subject to a brief fairness/privacy discussion.
- Job, if cardinality and generalization are reasonable.
- City population.
- Selected coarse location fields, only if justified.

Avoid high-cardinality identifiers that allow memorization without meaningful generalization.

### 9.7 Feature set experiments

Compare:

1. Basic cleaned features.
2. Basic + temporal features.
3. Basic + geospatial features.
4. Basic + past-only card history.
5. Combined feature set.

Keep a clear record of which feature groups are present in each experiment.

## 10. Chronological Train / Validation / Test Split

Sort the primary dataset by transaction timestamp and split chronologically:

| Partition | Approximate proportion | Purpose |
|---|---:|---|
| Train | 70% earliest transactions | Fit preprocessing and models |
| Validation | Next 15% | Compare models, calibrate and tune threshold |
| Test | Latest 15% | Final evaluation only |

Check the fraud count in each partition. If a partition contains too few fraud cases for meaningful evaluation, reconsider the split boundaries while preserving chronological order and document the change.

### Leakage controls

- No random shuffling before the chronological split.
- Fit imputers, encoders and scalers on training data only.
- Do not use validation/test labels to construct historical predictor features.
- Do not tune hyperparameters or thresholds on the test set.
- Ensure feature generation for validation and test uses only information available before each transaction.
- If historical features are built across partition boundaries, earlier transactions from the preceding period may be used as history, but labels from future periods must never be used.

### Notebook 02 deliverables

- Cleaned modelling dataset.
- Leakage-aware engineered features.
- Chronological train/validation/test partitions.
- Feature dictionary and validation checks.
- Optional Parquet data artifact under `data/` if needed to avoid repeating expensive calculations.

---

# Notebook 03 — Model Training, Hyperparameter Tuning and Evaluation

## 11. Baseline and Challenger Models

### 11.1 Majority classifier

Predict every transaction as legitimate.

Purpose:
- Establish a naive baseline.
- Demonstrate why high accuracy can coexist with zero fraud recall.

### 11.2 Logistic Regression & Regularization Tuning

- Use standard scaling on numerical features and one-hot encoding on categorical predictors.
- Conduct a hyperparameter sweep across:
  - Inverse regularization strength: $C \in [0.01, 0.1, 1.0, 10.0]$
  - Class weighting: unweighted vs `class_weight='balanced'`
- Optimize configuration based strictly on Validation PR-AUC.

Purpose: provide an interpretable linear baseline and demonstrate the trade-off between unweighted precision and balanced recall.

### 11.3 Random Forest & Structural Tuning

- Capture non-linear feature interactions and threshold splits.
- Conduct a hyperparameter sweep across:
  - Tree depth: `max_depth` $\in [8, 12, 16]$
  - Tree count: `n_estimators` $\in [50, 100]$
  - Subsample class weighting: `class_weight='balanced'`
- Monitor runtime, memory, and validation PR-AUC.

Purpose: capture non-linear relationships without manual feature cross-products.

### 11.4 LightGBM & Hyperparameter Grid Search

Use LightGBM as the primary advanced model, leveraging native categorical binning and leaf-wise tree growth.

Conduct a systematic grid search across:
- `learning_rate` $\in [0.03, 0.05, 0.10]$
- `num_leaves` $\in [15, 31, 63]$
- `min_child_samples` $\in [20, 50]$
- Compare natural class distribution against positive class weighting (`scale_pos_weight = 10`) and random majority undersampling.
- Evaluate each candidate strictly using out-of-time Validation PR-AUC.

Purpose: achieve optimal rare-class ranking and produce calibrated risk probabilities for threshold tuning.

## 12. Class Imbalance Experiments

Compare:

1. Natural class distribution.
2. Class weighting.
3. Random undersampling of the majority class on the training partition only.

For undersampling:

- Never undersample validation or test.
- Preserve all training fraud cases.
- Record the resulting class ratio.
- Compare model ranking quality and operating-point metrics.

SMOTE is not required. It can be difficult to justify for this mixed categorical/geospatial dataset and is not necessary to complete the project.

## 13. Evaluation Metrics

Use the same validation partition for model comparison.

| Metric | Purpose |
|---|---|
| PR-AUC / Average Precision | Primary ranking metric for the rare fraud class |
| ROC-AUC | Overall ranking discrimination |
| Precision | Fraction of flagged transactions that are fraud |
| Recall | Fraction of fraud cases detected |
| F1-score | Harmonic mean of precision and recall |
| Confusion matrix | Counts of TP, FP, TN and FN |
| Brier score | Probability prediction quality |
| Precision@K | Quality of the highest-risk alerts |
| Recall at a chosen FPR | Fraud detection under a false-positive constraint |

Do not claim that ROC-AUC is inherently invalid. Explain that PR-AUC is often more informative for a rare positive class, while ROC-AUC remains a useful complementary metric.

### Model comparison table

| Model | Feature set | PR-AUC | ROC-AUC | Precision | Recall | F1 | Training time |
|---|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | Basic | | | | | | |
| Logistic Regression | Basic / engineered | | | | | | |
| Random Forest | Basic / engineered | | | | | | |
| LightGBM | Basic / engineered | | | | | | |

Populate with actual results only.

### Visualizations

- Precision-recall curves.
- ROC curves.
- Confusion matrices at a clearly stated threshold.
- Model metric comparison.
- Feature importance for tree-based models.
- Training-time comparison.

### Notebook 03 deliverables

- Systematic hyperparameter tuning records and progression tables for LR, RF, and LightGBM.
- Trained candidate models and serialized winning booster (`lgb_tuned_model.txt`).
- Validation predictions dataset (`val_predictions.parquet`) exported for Notebook 04.
- Pre/post-tuning model comparison tables and diagnostic curves (PR curves, ROC curves, confusion matrices).
- Information gain feature importance chart identifying primary fraud drivers.

---

# Notebook 04 — Cost Optimization and Final Test Evaluation

## 14. Cost-Sensitive Fraud Detection

The project must make its financial assumptions explicit. The dataset does not provide actual bank loss or investigation costs.

### 14.1 Fixed-cost scenario

Use an illustrative scenario:

- False Negative cost: ₹5,000.
- False Positive cost: ₹100.

\[
C_{\text{fixed}}(\tau) =
5000 \times FN(\tau) + 100 \times FP(\tau)
\]

These are assumed scenario values, not actual costs from the dataset or CRED.

### 14.2 Transaction-amount-dependent scenario

A second illustrative scenario can use:

- Missed fraud cost: transaction amount plus an assumed chargeback fee.
- False-positive cost: an assumed review/friction cost.

For example:

\[
C_{\text{FN},i} = amt_i + 15
\]

\[
C_{\text{FP},j} = 2.50
\]

\[
C_{\text{amount}}(\tau) =
\sum_{i \in FN(\tau)}(amt_i+15)
+
\sum_{j \in FP(\tau)}2.50
\]

The dollar-denominated assumptions must be clearly labelled as illustrative. Do not mix USD transaction amounts with INR penalties in one calculation. Either convert all amounts using a clearly stated exchange-rate assumption or conduct the amount-dependent scenario entirely in USD.

### 14.3 Threshold sweep

1. Generate predicted probabilities on validation data.
2. Evaluate a range of thresholds.
3. Calculate TP, FP, TN and FN for each threshold.
4. Calculate fixed and amount-dependent costs.
5. Plot cost against threshold.
6. Select the threshold minimizing the chosen validation cost.
7. Freeze the selected threshold before test evaluation.

Compare:

- Default threshold 0.5.
- F1-maximizing threshold.
- Cost-minimizing threshold.
- A threshold meeting a chosen operational precision or recall constraint.

Do not assume the optimal threshold will fall within a particular range. Report the value found by the experiment.

### 14.4 Business comparison

Compare the selected policy against:

- Flag no transactions.
- Flag all transactions.
- Use the default 0.5 threshold.
- Use the cost-optimized threshold.

Report total cost and cost per transaction, alongside precision and recall.

### 14.5 Sensitivity analysis

Vary false-negative and false-positive cost assumptions. Examine whether the selected threshold and preferred model change.

## 15. Final Model Selection and Held-Out Test Evaluation

Choose the final model based on:

1. Validation PR-AUC.
2. Precision/recall trade-off.
3. Validation financial cost.
4. Training time and memory use.
5. Interpretability (built-in tree feature importance from Notebook 03).

Then:

1. Freeze preprocessing and feature engineering.
2. Freeze model configuration.
3. Freeze decision threshold (determined on validation set).
4. Evaluate **once** on the untouched, held-out chronological test set (latest 15% of transactions).
5. Report PR-AUC, ROC-AUC, precision, recall, F1, confusion matrix, and estimated financial cost.
6. Benchmark the financial savings of the cost-optimized threshold against the default 0.5 threshold and naive baseline.

Do not tune the project using the final test results. The test set serves solely as an unbiased final benchmark.

## 16. Final Conclusions and Limitations

Summarize the project findings in a final Markdown section:

- **Project Summary:** Problem statement, dataset scope, and key results.
- **Methodology Highlights:** Leakage-safe chronological splitting, past-only rolling features, and class imbalance handling.
- **Model Performance:** Comparative evaluation of Logistic Regression, Random Forest, and LightGBM.
- **Business Impact:** Measured cost reduction achieved by optimizing the decision threshold compared to the default 0.5 threshold.
- **Key Feature Drivers:** Insights from tree-based feature importances (e.g., transaction amount, distance, transaction velocity).
- **Limitations:** Synthetic data characteristics, hypothetical financial costs, and differences between offline evaluation and live production fraud systems.

### Notebook 04 deliverables

- Validation threshold sweep and cost-versus-threshold curves.
- Selected optimal threshold minimizing financial cost.
- Unbiased final evaluation on the held-out chronological test set.
- Quantified business impact table (cost savings vs default threshold).
- Final conclusions and project takeaways documented in clean Markdown.

---

## 17. Notebook Testing and Reliability Checks

Include validation cells in the relevant notebooks.

### Data checks

- Expected columns exist.
- Target contains only 0 and 1.
- Transaction identifiers are not duplicated unexpectedly.
- Timestamps parse correctly.
- Data is sorted before temporal feature generation.
- No unintended row multiplication occurs.

### Feature checks

- Haversine distances are finite and non-negative.
- Sine/cosine features lie in [-1, 1].
- Historical features exclude the current transaction and all future transactions.
- Same-timestamp transactions are handled consistently.
- Raw identifiers and direct target proxies are excluded from model inputs.
- Train, validation and test feature columns match.

### Evaluation checks

- No sampling is applied to validation or test data.
- No threshold is selected using test labels.
- Probabilities are finite and lie in [0, 1].
- Every metric is calculated against the correct target labels.
- Random seeds are fixed where applicable.
- All reported metrics identify the dataset partition used.

---

## 18. Final Project Deliverables

The finished repository should contain only the notebooks and dataset files:

1. `01_data_understanding_and_eda.ipynb`
2. `02_preprocessing_and_feature_engineering.ipynb`
3. `03_model_training_and_evaluation.ipynb`
4. `04_cost_optimization_and_test_evaluation.ipynb`
5. `fraudTest.csv`
6. `fraudTrain.csv` only if the optional extension is used.

All code, helper functions, plots, result tables and written explanations must be inside the notebooks. No separate Python modules or generated model/report files are part of the required project.

---

## 19. Project Highlights & Summary

**Cost-Sensitive Credit Card Fraud Detection | Python, Scikit-learn, LightGBM**

- Built an end-to-end fraud detection pipeline on 555K+ transactions, engineering leakage-free temporal, geospatial (Haversine distance), and past-only customer velocity features.
- Benchmarked and tuned Logistic Regression, Random Forest, and LightGBM using strict chronological validation and rare-class metrics (PR-AUC, ROC-AUC, Precision@K).
- Optimized classification decision thresholds using asymmetric financial cost models (balancing Missed Fraud vs. False Positive customer friction), quantifying business savings over default thresholds.

Replace or supplement these statements with actual measured results after completing the experiments. Do not claim a specific PR-AUC, cost reduction, recall or runtime before measuring it.

---

## 20. Technical FAQ & Core Concepts

Be ready to explain:

### Dataset and problem

- Why is fraud detection an imbalanced classification problem?
- Why is accuracy misleading?
- What does the synthetic nature of this dataset imply?
- What information is available in the transaction, cardholder and merchant columns?

### Feature engineering

- How does the Haversine formula work for merchant distance?
- Why use cyclical encoding for hour and day?
- How are past-only card velocity features calculated without data leakage?
- How did you ensure future transactions never leaked into historical features?
- Why should raw card and transaction identifiers not be model inputs?
- How did you investigate possible merchant-name target leakage?

### Models and evaluation

- How does Logistic Regression work?
- How does Random Forest differ from gradient boosting?
- How does LightGBM build trees (leaf-wise vs depth-wise)?
- Why optimize hyperparameters against Validation PR-AUC rather than accuracy or ROC-AUC?
- Why tune hyperparameters on a chronological validation partition rather than standard cross-validation?
- What is class weighting vs random undersampling?
- Why is PR-AUC (Average Precision) more informative than ROC-AUC for severe class imbalance?
- What do precision and recall mean in this business context?
- What do the model's built-in feature importances reveal about fraud predictors?

### Cost optimization & business impact

- Why is a threshold of 0.5 not automatically optimal in fraud detection?
- How did you define the financial cost assumptions (False Negatives vs False Positives)?
- How did you tune the threshold on the validation set and evaluate it on the held-out test set?
- How does the optimal threshold change when missed fraud becomes significantly more expensive?
- What financial cost savings were achieved compared to the naive baseline or default 0.5 threshold?

---

## 21. Rules for the Entire Project

1. Use only Jupyter notebooks for code and documentation.
2. Do not create standalone Python scripts or modules.
3. Do not create a separate requirements file; install dependencies in a notebook cell when needed.
4. Keep downloaded dataset files in `data/`.
5. Do not upload the dataset to GitHub unless its license and distribution terms explicitly permit it.
6. Never fabricate results or claim unmeasured performance.
7. Never use future transactions to construct historical features.
8. Never tune thresholds or hyperparameters on the final test set.
9. Never apply sampling to validation or test data.
10. Explicitly label financial cost values as illustrative assumptions.
11. Clearly disclose that the selected dataset is synthetic.
12. Prefer a smaller number of carefully justified experiments over many unnecessary models.

**Final objective:** Deliver a reproducible, notebook-only fraud detection project that demonstrates strong machine learning methodology, careful leakage prevention, cost-sensitive decision-making and the ability to explain technical results in business terms.
