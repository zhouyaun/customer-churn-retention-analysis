# Data Dictionary — IBM Telco Customer Churn

One row = one customer at snapshot time. Raw file not redistributed;
see `data/README.md`.

| Variable | Type | Definition | Used as |
|---|---|---|---|
| `customerID` | id | Customer identifier | **excluded (identifier)** |
| `Churn` | Yes/No | Churned in the last month (26.54% Yes) | outcome |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | cat/0-1 | Demographics | predictors |
| `tenure` | int (months) | Time with the company | predictor |
| `PhoneService`, `MultipleLines` | cat | Phone service | predictors |
| `InternetService` | DSL / Fibre optic / No | Internet type | predictor |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | cat | Add-on services | predictors + `service_count` |
| `Contract` | Month-to-month / One year / Two year | Contract term | predictor |
| `PaperlessBilling`, `PaymentMethod` | cat | Billing | predictors |
| `MonthlyCharges` | float | Monthly charge | predictor |
| `TotalCharges` | float (11 blanks, tenure=0) | Cumulative charges ≈ tenure × monthly | **excluded (collinearity)**; blank flag kept |
| `service_count` | int 0–6 | Engineered: number of add-on services | predictor |
| `is_new_customer` | 0/1 | Engineered: tenure ≤ 6 months | predictor |
| `has_internet` | 0/1 | Engineered: any internet service | predictor |
| `total_charges_was_blank` | 0/1 | Engineered audit flag for the 11 blanks | predictor |
