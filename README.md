# SaaS Customer Churn Analysis & Survival Modeling


This project demonstrates **end-to-end churn prediction and survival analysis** for a SaaS company using synthetic data. It covers:

1.  **Data generation** - simulating customer behavior, subscriptions, usage, payments, and support tickets.
2.  **Feature engineering** - computing metrics like usage trends, late payments, and support sentiment.
3.  **Churn prediction** - training a LightGBM model to classify customers as likely to churn.
4.  **Risk segmentation** - categorizing customers into Low/Medium/High churn risk.
5.  **Explainability** - using SHAP to explain individual predictions.
6.  **Survival analysis** - predicting time-to-churn using Cox Proportional Hazards model and visualizing survival curves.


## Concepts Used

### 1. **Synthetic Data Generation**

*   **Faker library** used to generate realistic dates, countries, and customer profiles.
*   **Customer table**: 800 synthetic customers.
*   **Subscriptions table**: Each customer assigned a plan (Basic/Pro/Enterprise), billing cycle, and optional churn date (25% churn probability).
*   **Usage events**: Daily events, with decreasing frequency before churn.
*   **Payments & support tickets**: Randomized status and sentiment.

### 2. **Feature Engineering**

*   **Usage features**:
    *   `events_7d`, `events_30d` - number of events in the last 7 and 30 days.
    *   `usage_trend_30d` - slope of daily events over 30 days (using linear regression to capture engagement trends).
    *   `days_since_last_event` - recency of activity.
*   **Payment features**:
    *   `late_payments_90d`, `failed_payments_90d`.
*   **Support features**:
    *   `tickets_90d` - number of tickets.
    *   `avg_sentiment_90d` - mean sentiment of tickets.
*   **Churn label**:
    *   `churn_30d` = 1 if the customer churns within 30 days after a cutoff date.

### 3. **Churn Prediction (LightGBM)**

*   **Model**: Gradient boosting using `lightgbm.LGBMClassifier`.
*   **Imbalanced data**:
    *   `class_weight="balanced"` handles churn vs non-churn imbalance.
*   **Risk segmentation**:
    *   Churn probability mapped to **Low (<0.4), Medium (0.4–0.7), High (>0.7)**.

### 4. **SHAP Explanations**

*   **SHAP (SHapley Additive exPlanations)**:
    *   Explains each prediction by assigning contributions to features.
    *   Provides **top drivers** for individual customers.

### 5. **Survival Analysis**

*   **Goal**: Predict time until churn instead of binary outcome.
*   **Cox Proportional Hazards model**:
    *   Duration: `tenure_days`.
    *   Event: `churn_30d`.
    *   Encoded categorical variables via one-hot.
*   **Kaplan-Meier curves**:
    *   Visualize probability of retention over time.
    *   Can segment by plan type or risk band.


## Scripts and Notebooks

| Script | Purpose |
| --- | --- |
| scripts/generate_data.py | Generates synthetic customer, subscription, usage, payments, and support data into saas_churn.db. |
| scripts/feature_engineering.py | Functions to compute usage, payment, support, and churn features. |
| scripts/build_dataset.py | Creates churn_features.csv by merging tables and computing features. |
| ml/train.py | Trains LightGBM churn model using features. |
| ml/predict.py | Generates churn probabilities and risk bands for new customers. |
| ml/shap_utils.py | Computes SHAP values for explainability. |
| survival-ml/survival_train.py | Trains Cox survival model for time-to-churn. |
| survival-ml/survival_predict.py | Predicts survival curve for individual customers. |


## How to Run the Pipeline

1.  Clone the repo:
    
``` bash
git clone https://github.com/sharlynmuturi/SaaS-Customer-Churn.git  
cd SaaS-Customer-Churn
```
2.  Create a virtual environment:
    
``` bash
python -m venv venv  
venv\Scripts\activate # Windows
source venv/bin/activate # Linux/Mac  
```
3.  Install dependencies:
    
``` bash
pip install -r requirements.txt
```

4. Generate synthetic data

```bash
python scripts/generate_data.py
```
*   This creates `saas_churn.db` with all tables populated.

5. Build feature dataset

```bash
python scripts/build_dataset.py
```
*   Produces `data/churn_features.csv` ready for modeling.

6. Train churn model

```bash
python ml/train.py
```
*   Saves `ml/model.pkl`.

7. Predict churn probabilities

```bash
python ml/predict.py
```

*   Outputs **churn probabilities** and **risk bands** per customer.

8. Train survival model

```bash
python survival-ml/survival_train.py
```

*   Saves `survival-ml/survival_model.pkl`.

9. Predict survival curves

```bash
python survival-ml/survival_predict.py
```

*   Visualizes **predicted retention probability over time** for any customer.


## Extensions

*   Add **subscription upgrade/downgrade features**.
*   Introduce **time-varying covariates** for survival analysis.
*   Integrate **real customer data** for model validation.