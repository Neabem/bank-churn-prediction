# 🏦 Bank Customer Churn Prediction

Classification pipeline that predicts whether an active bank customer will churn.

I pulled transaction aggregates and demographic data directly in SQLite, fit preprocessing strictly on training splits via a `ColumnTransformer`, and trained an `XGBClassifier`.

## 🛠️ Tech Stack
* **Database / SQL:** `SQLite3` (JOINs, Aggregations, Window Functions)
* **Data Manipulation:** `Pandas`, `NumPy`
* **Machine Learning:** `Scikit-Learn` (Pipelines, ColumnTransformers), `XGBoost`

## 📊 Project Architecture

### 1. Data Extraction & SQL Aggregates
I calculated customer aggregates directly in SQLite before loading data into Pandas:
* Rolled up raw transaction rows into account metrics (`transaction_count`, `avg_transaction`).
* Used **SQL Window Functions** (`OVER(PARTITION BY...)`) to compare each customer's credit score against their city mean.

### 2. Preprocessing (`ColumnTransformer`)
A `ColumnTransformer` isolates scaling and encoding to training rows and prevents test-set leakage:
* **Numeric Columns** (`age`, `balance`, `credit_score`, etc.) scale with `StandardScaler`.
* **Categorical Columns** (`education`) encode with `OneHotEncoder(handle_unknown='ignore')`.

### 3. Predictive Modeling (`XGBClassifier`)
* **Target Variable:** Account Status (0 = Retained, 1 = Churned)
* **Performance:** On the held-out test split, `XGBClassifier` reached **~73% Accuracy** from transaction frequency and demographic inputs.

## 🚀 How to Explore
1. Clone this repository.
2. Open `Bank_Churn_Prediction.ipynb` to view the full commented code, the SQL extraction query, and the final model evaluation metrics.
