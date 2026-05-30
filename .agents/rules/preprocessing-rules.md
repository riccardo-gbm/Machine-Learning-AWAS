---
trigger: always_on
---

# ML Data Engineering and Modelling Rules
# Dataset: Melbourne Housing Snapshot (melb_data.csv, 13,580 records)

---

## 1. Style and Structure

- All generated code must strictly follow PEP 8 and be fully documented with docstrings.
- The project must be strictly modular. Duplicating data-cleaning logic across training scripts is forbidden.
- All random operations must use `random_state=42` for reproducibility across every function, split, and model.

---

## 2. The Golden Rule: Split Before You Fit

**Before any imputation, encoding, or scaling**, divide the dataset 80/20 into train and test sets:

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

All fitters (imputers, encoders, scalers) must be `.fit()` on `X_train` only, then `.transform()` applied
to both `X_train` and `X_test`. Fitting on the full dataset before splitting is data leakage and
invalidates all results.

---

## 3. Column Decisions (Justified by EDA)

### Columns to DROP (all functions)
| Column       | Reason |
|--------------|--------|
| `Address`    | 13,378 unique values in 13,580 rows — effectively a row ID, no learnable pattern |
| `Bedroom2`   | Correlation of 0.944 with `Rooms` — near-perfect multicollinearity. Keep `Rooms`, drop `Bedroom2` |
| `Postcode`   | Redundant with `Suburb`, `Lattitude`, `Longtitude`, and `Regionname` — adds noise, not signal |

### Columns to ENGINEER (do not use raw)
| Column     | Action |
|------------|--------|
| `Date`     | Parse into two features: `sale_year` (int) and `sale_month` (int). Drop original `Date` string. Melbourne had a market peak in late 2017 — month and year carry real price signal across 58 unique dates. |
| `SellerG`  | Do NOT drop. 268 unique agencies with strong geographic specialization. Apply **Target Encoding** (same as `Suburb`). Top agency (Nelson) has 1,565 listings — this column has predictive signal. |

### Columns to ONE-HOT ENCODE (low cardinality)
| Column       | Unique values | Notes |
|--------------|---------------|-------|
| `Type`       | 3 (h, u, t)   | House, unit, townhouse — core property type signal |
| `Method`     | 5             | Auction method correlates with seller motivation and price |
| `Regionname` | 8             | Clean geographic grouping, previously omitted from rules — include it |

### Columns to TARGET ENCODE (high cardinality) — supervised paths only
| Column        | Unique values | Notes |
|---------------|---------------|-------|
| `Suburb`      | 314           | Primary location signal |
| `SellerG`     | 268           | Agency geographic specialization |
| `CouncilArea` | 33            | Borderline — use target encoding to be safe |

**Important:** Target Encoding requires `Price` to compute group means. It is therefore only valid in
`get_data_for_linear_models()` and `get_data_for_tree_models()`, where `Price` exists as the target.
It must **never** be used in the unsupervised path — see Section 3 below.

### Columns to FREQUENCY ENCODE (high cardinality) — unsupervised path only
In `get_data_for_unsupervised_clustering()` and `get_data_for_autoencoder()`, `Price` is dropped before
any processing. Target Encoding is mathematically impossible without a target variable. Use
**Frequency Encoding** instead for `Suburb`, `SellerG`, and `CouncilArea`:

```python
# Frequency encoding — fit on train, apply to both sets
for col in ['Suburb', 'SellerG', 'CouncilArea']:
    freq_map = X_train[col].value_counts(normalize=True)  # proportion of each category
    X_train[col] = X_train[col].map(freq_map).fillna(0)
    X_test[col]  = X_test[col].map(freq_map).fillna(0)
```

This replaces each category with its proportion of appearances in the training set (e.g. Reservoir → 0.026).
It preserves meaningful variation — larger, more-represented suburbs get higher values — without requiring
any target variable. Categories unseen in train are mapped to 0.

### Columns with significant missingness — special handling required
| Column        | Missing % | Action |
|---------------|-----------|--------|
| `BuildingArea`| 47.50%    | Impute with KNN (k=5) **AND** create a binary indicator column `BuildingArea_was_null` (1 if originally missing, 0 otherwise). The missingness pattern itself may correlate with property type. |
| `YearBuilt`   | 39.58%    | Same treatment: KNN impute + `YearBuilt_was_null` indicator column. |
| `CouncilArea` | 10.08%    | Impute with mode (fit on train) before encoding. |
| `Car`         | 0.46%     | Simple median imputation — negligible missingness. |

---

## 4. Centralized Data Factory

Create `src/data_preprocessing.py` exposing **four** functions.

### Function 1: `get_data_for_linear_models(binarize=False)`
**For:** Linear Regression, SVR, Logistic Regression, SVM, PCA

**Steps (in this order, all fitters trained on train set only):**
1. Parse `Date` → `sale_year`, `sale_month`. Drop original `Date`.
2. Drop `Address`, `Bedroom2`, `Postcode`.
3. Create missingness indicators: `BuildingArea_was_null`, `YearBuilt_was_null`.
4. Separate target `y` (see Section 5). Separate features `X`.
5. **Perform 80/20 train/test split** (Section 2).
6. Impute `CouncilArea` nulls with mode (fit on train).
7. Impute `Car` nulls with median (fit on train).
8. Apply `KNNImputer(n_neighbors=5)` to all remaining numeric nulls (`BuildingArea`, `YearBuilt`). Fit on train only.
9. Apply `OneHotEncoder(drop='first', sparse_output=False)` to: `Type`, `Method`, `Regionname`.
10. Apply `TargetEncoder` to: `Suburb`, `SellerG`, `CouncilArea`. Fit on `(X_train, y_train)` only.
11. Apply `StandardScaler` to all numeric columns. Fit on train only.
12. Return `X_train, X_test, y_train, y_test`.

---

### Function 2: `get_data_for_tree_models(binarize=False, model_type='xgboost')`
**For:** XGBoost (`model_type='xgboost'`), Random Forest (`model_type='rf'`)

Do **not** apply `StandardScaler` — tree models are scale-invariant.

**Steps (in this order):**
1. Parse `Date` → `sale_year`, `sale_month`. Drop original `Date`.
2. Drop `Address`, `Bedroom2`, `Postcode`.
3. Create missingness indicators: `BuildingArea_was_null`, `YearBuilt_was_null`.
4. Separate target `y` (see Section 5). Separate features `X`.
5. **Perform 80/20 train/test split** (Section 2).
6. Impute `CouncilArea` nulls with mode (fit on train).
7. Apply TargetEncoder to high-cardinality categoricals ('Suburb', 'SellerG', 'CouncilArea') fit on 'X_train' and 'y_train' only. Apply OrdinalEncoder to low-cardinality categoricals ('Type', 'Method', 'Regionname') fit on 'X_train' only..
8. If `model_type='xgboost'`: leave remaining numeric nulls as `NaN` — XGBoost learns from missingness natively during node splits. Do not impute.
9. If `model_type='rf'`: apply `SimpleImputer(strategy='median')` to all remaining numeric nulls. Fit on train only. Random Forest in scikit-learn does not handle native NaN values and will raise an error otherwise.
10. Return `X_train, X_test, y_train, y_test`.

---

### Function 3: `get_data_for_unsupervised_clustering()`
**For:** K-Means, DBSCAN

**Steps (in this order):**
1. Parse `Date` → `sale_year`, `sale_month`. Drop original `Date`.
2. Drop `Address`, `Bedroom2`, `Postcode`.
3. **Drop `Price` entirely** — it is the target variable. Including it causes data leakage and dominates all distance calculations.
4. Create missingness indicators: `BuildingArea_was_null`, `YearBuilt_was_null`.
5. **Perform 80/20 train/test split** (no y — split X only).
6. Impute `CouncilArea` nulls with mode (fit on train).
7. Apply `SimpleImputer(strategy='median')` to all numeric nulls. Fit on train only.
8. Apply **Frequency Encoding** to high-cardinality categoricals: `Suburb`, `SellerG`, `CouncilArea`.
   Target Encoding is forbidden here — `Price` does not exist in this path. Fit frequency maps on
   `X_train` only, then apply to both sets. Map unseen categories to 0.
9. Apply `OneHotEncoder(drop='first', sparse_output=False)` to low-cardinality categoricals:
   `Type`, `Method`, `Regionname`.
10. Apply `StandardScaler` to all numeric columns. Fit on train only.
11. Return `X_train, X_test`.

---

### Function 4: `get_data_for_autoencoder()`
**For:** Autoencoder (unsupervised representation learning)

1. Call `get_data_for_unsupervised_clustering()` internally to reuse the same clean pipeline.
2. Return `X_train, X_test, input_dim` where `input_dim = X_train.shape[1]`.

**Expected architecture** (`src/autoencoder_baseline.py`):
- Encoder: `input_dim → 32 → 8` (bottleneck)
- Decoder: `8 → 32 → input_dim`
- Activation: ReLU on hidden layers, linear on output
- Loss: MSE (reconstruction loss)
- The 8-dimensional bottleneck is the learned representation. Use it for downstream visualization.

---

## 5. Target Variable Rules

| Condition | Transformation |
|-----------|----------------|
| `binarize=False` (default) | `y = np.log(df['Price'])` — log-price for regression models |
| `binarize=True` | `threshold = df['Price'].median()` then `y = (df['Price'] >= threshold).astype(int)` |

Log the median threshold to `artifacts/binarization_threshold.txt` whenever `binarize=True` is used.

---

## 6. Artifacts and Reproducibility

Save all fitted preprocessing objects with `joblib.dump()` to `artifacts/`:

```
artifacts/
  knn_imputer_linear.pkl
  scaler_linear.pkl
  target_encoder_linear.pkl
  ordinal_encoder_trees.pkl
  scaler_unsupervised.pkl
  binarization_threshold.txt
```

---

## 7. Validation Checklist Before Any Model Training

- [ ] Train/test split was performed before any imputer or scaler was fitted
- [ ] No columns from the test set were used to fit any transformer
- [ ] `Price` column is absent from all unsupervised feature matrices
- [ ] `Bedroom2` and `Postcode` are absent from all feature matrices
- [ ] `Date` column has been parsed and dropped — `sale_year` and `sale_month` are present
- [ ] `SellerG` is target-encoded, not dropped
- [ ] `Regionname` is one-hot encoded and present in the feature matrix
- [ ] `BuildingArea_was_null` and `YearBuilt_was_null` indicator columns are present
- [ ] Target Encoding is ONLY used in supervised paths (`get_data_for_linear_models`, `get_data_for_tree_models`) — never in the unsupervised path
- [ ] Frequency Encoding is used for `Suburb`, `SellerG`, `CouncilArea` in the unsupervised path — frequency maps fitted on `X_train` only
- [ ] `random_state=42` is set in every stochastic operation
- [ ] No `NaN` values remain in matrices passed to scikit-learn (XGBoost is the only exception)
- [ ] `StandardScaler` was applied to SVR and SVM inputs

---

## 8. Script Map

| Script | Factory function | Model |
|--------|-----------------|-------|
| `src/reg_linear_baseline.py` | `get_data_for_linear_models()` | Linear Regression, SVR |
| `src/clf_logistic_baseline.py` | `get_data_for_linear_models(binarize=True)` | Logistic Regression, SVM |
| `src/reg_xgboost_baseline.py` | `get_data_for_tree_models(model_type='xgboost')` | XGBoost Regressor |
| `src/clf_rf_baseline.py` | `get_data_for_tree_models(model_type='rf', binarize=True)` | Random Forest Classifier |
| `src/clustering_kmeans_baseline.py` | `get_data_for_unsupervised_clustering()` | K-Means |
| `src/clustering_dbscan_baseline.py` | `get_data_for_unsupervised_clustering()` | DBSCAN |
| `src/pca_baseline.py` | `get_data_for_linear_models()` | PCA |
| `src/autoencoder_baseline.py` | `get_data_for_autoencoder()` | Autoencoder |

---

## 9. Required Dependencies

```
pandas numpy scikit-learn xgboost category_encoders joblib torch
```