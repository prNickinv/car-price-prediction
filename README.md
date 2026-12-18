# Car Selling Price Prediction

by Nikita Artamonov

This is a machine learning project for predicting used car selling prices using classical linear regression models, systematic EDA, feature preprocessing, hyperparameter tuning, business-oriented evaluation, and an interactive **Streamlit** web application.

**Link to Streamlit Interactive App**: [click](https://car-price-prediction-ridge.streamlit.app/)


## Repository Structure

```
├── README.md                   
├── app.py                     
├── requirements.txt
├── .gitignore
├── models/
│   └── car_price_model.pickle 
└── notebooks/
    └── car_price_prediction.ipynb 
```


### What Was Done

1. **Exploratory Data Analysis (EDA) & Data Cleaning**
    * Detected and removed feature-level duplicates in training dataset
    * Extracted numeric values via regex from `mileage`, `engine`, and `max_power` and cast them to `float`; dropped the unstructured `torque` column.
    * Imputed missing values in both `train` and `test` using **medians computed on `train`**, and cast `engine` and `seats` to `int`.
    * Analyzed distributions (`describe`, `pairplot`, Pearson correlation `heatmap`, and additional log-scale categorical `boxplot`s).
    * Identified right-skewness of certain variables such as `selling_price` and `km_driven`.

2. **Baseline Models on Numeric Features Only**
    * Trained `LinearRegression` (raw and `StandardScaler`), `Lasso` (default and 10-fold `GridSearchCV`), and `ElasticNet` (10-fold `GridSearchCV`) on the numeric features.

3. **Adding Categorical Features**
    * Applied `OneHotEncoder` fitted on `train` for the categorical features.
    * Built a `Pipeline` (`ColumnTransformer` with `StandardScaler` on numeric features + `OneHotEncoder` on categorical features + `Ridge`) tuned via 10-fold `GridSearchCV`.

4. **Business Metric Evaluation & Serialization**
   * Implemented `business_metric` measuring the share of predictions within $\pm 10\%$ of the true `selling_price`.
   * Packaged the `Pipeline` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder` + `Ridge`) into `models/car_price_model.pickle`.


### Experimental Results

| Model | Feature Set | $R^2$ (Train) | $R^2$ (Test) | Business Metric (Test, ±10%) |
| :--- | :--- | :---: | :---: | :---: |
| `LinearRegression` | Numeric (raw) | `0.5923` | `0.5941` | `22.70`% |
| `LinearRegression` | Numeric (scaled) | `0.5923` | `0.5941` | `22.70`% |
| `Lasso` (`alpha=1.0`) | Numeric (scaled) | `0.5923` | `0.5941` | `22.70`% |
| `Lasso` (`GridSearchCV`) | Numeric (scaled) | `0.5835` | `0.5671` | `23.50`% |
| `ElasticNet` (`GridSearchCV`) | Numeric (scaled) | `0.5856` | `0.5642` | `24.10`% |
| **`Ridge` (`GridSearchCV`)** | **Numeric + OHE** | **`0.6552`** | **`0.6450`** | **`24.70`%** |


### What Gave the Biggest Quality Improvement?

* **Adding One-Hot encoded categorical features together with L2-regularized `Ridge` regression** yielded the largest jump across all metrics.


### What Did Not Work 

* **Feature Selection via `Lasso`:** with default `alpha=1.0`, `Lasso` failed to zero out any coefficients. Even after tuning `alpha`, sparsity brought minimal gains on the numeric features.


## Streamlit Application Evaluation

### Usability & User Experience

* The app is organized into three clear tabs (**EDA & Visualizations**, **Price Prediction**, and **Model Weights**), making it intuitive for users.
* Supports **two inference workflows**:
  1. Interactive manual input form with dropdown options for categorical features;
  2. **Raw CSV upload** that automatically executes the full preprocessing pipeline (feature deduplication, regex unit extraction, dropping `torque`/`name`, train-median imputation, integer casting, and OHE + scaling), displays evaluation metrics whenever `selling_price` is included, and allows downloading predictions as a CSV.


### What Was Visualized Well vs. Less Successfully
* **Visualized well:**
    * Log-scaled boxplots of categorical features vs. `selling_price`
    * The Pearson correlation heatmap
    * Color-coded horizontal bar chart of `Ridge` coefficients
* **Visualized less successfully:**
    * Unlogged histograms for `km_driven` and `selling_price` are heavily compressed toward the left edge, requiring the user to enable the `log1p` toggle to read the distribution clearly.


### Limitations
* **Missing brand input:** Users cannot select a car brand/model because `name` was dropped during modeling, which limits accuracy on luxury vs. budget segments.

### Planned Improvements
* **Richer Feature Engineering & Non-Linear Models:** Extract `brand` from `name` and torque values from `torque`, add non-linear features, and introduce gradient boosting models.
