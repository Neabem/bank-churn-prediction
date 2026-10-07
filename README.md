# 🏦 Bank Customer Churn Prediction

An end-to-end Machine Learning pipeline designed to predict bank account churn (whether an active customer is likely to become inactive). 

This project demonstrates a full Data Science workflow: extracting and engineering features directly from a relational database using advanced SQL, building a robust preprocessing pipeline, and training a Gradient Boosting model.

## 🛠️ Tech Stack
* **Database / SQL:** `SQLite3` (JOINs, Aggregations, Window Functions)
* **Data Manipulation:** `Pandas`, `NumPy`
* **Machine Learning:** `Scikit-Learn` (Pipelines, ColumnTransformers), `XGBoost`

## 📊 Project Architecture

### 1. Data Extraction & Feature Engineering (SQL)
Rather than pulling raw tables into Python, predictive features were engineered directly at the database level using a Master SQL Query.
* Aggregated individual transaction histories into account-level features (`transaction_count`, `avg_transaction`).
* Utilized **SQL Window Functions** (`OVER(PARTITION BY...)`) to calculate advanced comparative metrics, such as a customer's credit score compared to their specific city's average.

### 2. Preprocessing Pipeline (Scikit-Learn)
Built a `ColumnTransformer` to ensure the data is mathematically scaled and machine-readable, preventing data leakage and handling unseen future data gracefully:
* **Numeric Features** (`age`, `balance`, `credit_score`, etc.) were normalized using `StandardScaler`.
* **Categorical Features** (`education`) were transformed using `OneHotEncoder(handle_unknown='ignore')`.

### 3. Predictive Modeling (XGBoost)
The processed data was fed into an `XGBClassifier`. 
* **Target Variable:** Account Status (0 = Retained, 1 = Churned)
* **Performance:** The model successfully identified patterns in transaction frequency and demographic data to predict churn with **~73% Accuracy** on the unseen holdout test set.

## 🚀 How to Explore
1. Clone this repository.
2. Open `Bank_Churn_Prediction.ipynb` to view the full commented code, the SQL extraction query, and the final model evaluation metrics.
