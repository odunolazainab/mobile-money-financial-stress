# Mobile Money Financial Stress Prediction

Predicting which mobile money customers are likely to run short of cash (liquidity stress) in the next 30 days, using six months of transaction history.

## Problem

Customers often show early warning signs in their transaction behaviour before any formal default. The goal is to predict the probability (0 to 1) that each customer will experience liquidity stress in the next 30 days.

The challenge is scored with two metrics: Log Loss (60%) and ROC-AUC (40%).

## Data

- `Train`: 40,000 rows with the target `liquidity_stress_next_30d` (10,000 customers, 4 snapshots each)
- `Test`: 30,000 rows without the target (the same 10,000 customers, 3 snapshots each)
- 183 feature columns: customer profile, a 90-day activity rate, and six months of transactions (paybills, merchant payments, money sent, money received, deposits, withdrawals, bank transfers, average daily balance)
- No missing values. About 15% of rows are stressed.

The data files are not included in this repository because of their size. They were provided as part of the course project.

## Approach

1. Explored the data: missing values, data types, class balance, and how train and test relate
2. Compared the behaviour of stressed and non-stressed customers
3. Split the training data 80/20, keeping the 15% stress rate in both parts
4. Trained a gradient boosting model (`HistGradientBoostingClassifier`)
5. Retrained on all training data and predicted the test set

## Results (validation set)

| Model | Log Loss (lower is better) | ROC-AUC (higher is better) |
|---|---|---|
| Baseline (everyone gets 0.15) | 0.4227 | 0.5 |
| Gradient boosting | 0.2869 | 0.8758 |

## Files

- `mobile_money_financial_stress.ipynb`: the full notebook, with an explanation of every step
- `submission.csv`: predicted stress probability for each test row

## Possible improvements

- Add features such as the balance change from month 6 to month 1 and zero-deposit flags
- Tune the model settings
- Average several models

## Tools

Python, pandas, scikit-learn, Jupyter Notebook
