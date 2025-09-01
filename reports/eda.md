# Telco Churn — EDA (Day-1)

- Rows: **7043**
- Churn rate: **26.54%**

## Missingness (top 10)

|                  |   missing_frac |
|:-----------------|---------------:|
| TotalCharges     |     0.00156183 |
| customerID       |     0          |
| DeviceProtection |     0          |
| MonthlyCharges   |     0          |
| PaymentMethod    |     0          |
| PaperlessBilling |     0          |
| Contract         |     0          |
| StreamingMovies  |     0          |
| StreamingTV      |     0          |
| TechSupport      |     0          |
## Numeric Summary

|                |   count |        mean |         std |   min |    25% |     50% |     75% |     max |
|:---------------|--------:|------------:|------------:|------:|-------:|--------:|--------:|--------:|
| SeniorCitizen  |    7043 |    0.162147 |    0.368612 |  0    |   0    |    0    |    0    |    1    |
| tenure         |    7043 |   32.3711   |   24.5595   |  0    |   9    |   29    |   55    |   72    |
| MonthlyCharges |    7043 |   64.7617   |   30.09     | 18.25 |  35.5  |   70.35 |   89.85 |  118.75 |
| TotalCharges   |    7032 | 2283.3      | 2266.77     | 18.8  | 401.45 | 1397.47 | 3794.74 | 8684.8  |
## Churn by Contract

| Contract       |   churn_rate |
|:---------------|-------------:|
| Month-to-month |    0.427097  |
| One year       |    0.112695  |
| Two year       |    0.0283186 |
## Churn by InternetService

| InternetService   |   churn_rate |
|:------------------|-------------:|
| Fiber optic       |    0.418928  |
| DSL               |    0.189591  |
| No                |    0.0740498 |
## Churn by PaymentMethod

| PaymentMethod             |   churn_rate |
|:--------------------------|-------------:|
| Electronic check          |     0.452854 |
| Mailed check              |     0.191067 |
| Bank transfer (automatic) |     0.167098 |
| Credit card (automatic)   |     0.152431 |
## Churn by TechSupport

| TechSupport         |   churn_rate |
|:--------------------|-------------:|
| No                  |    0.416355  |
| Yes                 |    0.151663  |
| No internet service |    0.0740498 |
## Churn by tenure bucket

| tenure_bin   |   churn_rate |
|:-------------|-------------:|
| [0, 6)       |     0.54267  |
| [6, 12)      |     0.36533  |
| [12, 24)     |     0.295129 |
| [24, 48)     |     0.208744 |
| [48, 120)    |     0.096396 |
