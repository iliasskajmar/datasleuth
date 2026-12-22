# 🔎 DataSleuth

**Can you trust this data to train a model?** DataSleuth inspects a CSV before you train on it, and shows
what is wrong and why.

## The problem

A bank wants to predict, *before calling*, which clients will say yes to an offer. The data has a
`call_length` column. A model trained on it scores very well, because long calls usually end in a yes.
But nobody knows how long a call will be before making it, so the model is useless in real life.

This is **data leakage**: the model learned from information it will not have when it matters.

## What it finds

On the example data included here (made up for this project):

| Level | Column | Finding |
|---|---|---|
| PROBLEM | `contract_status` | Predicts the target perfectly alone: the answer in disguise |
| CHECK | `call_length` | Predicts the target well alone: is it known before the outcome? |
| WARNING | whole table | 12 rows are exact copies |
| WARNING | `job` | 6.0% of the values are missing |
| WARNING | `client_id` | Every value is different, like an ID |
| WARNING | `country` | Every value is the same |

DataSleuth then trains the same model with and without the problem columns. Once `call_length` is marked as
"only known after", the score (ROC AUC, where 0.50 is a coin flip) drops from **1.00 to 0.64**. The second
number is the honest one.

## Tested on real data

[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-full.csv`, 45,211 clients).
Its authors warn that `duration`, the length of the call, should not be used in a realistic model.

- DataSleuth points at `duration` without being told: alone, it reaches a ROC AUC of 0.80.
- Once `duration` is marked as "only known after", the score drops from **0.92 to 0.77**.
- It also finds missing values written as the word `unknown`, up to 82% of one column (`poutcome`).

The first version missed `duration`: its decision tree memorised noise on large files and measured 0.73.
This test led to the fix.

## Run it

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Run the tests with `.venv/bin/pytest`.

## How it works

- **Leakage:** a small decision tree tries to predict the target from one column at a time, and is scored
  on rows it has not seen. A near-perfect score is a PROBLEM, a strong one is a CHECK.
- **Honest score:** a random forest is scored with 3-fold cross-validation, with and without the problem
  columns. Duplicate rows are removed first.
- **You answer what the data cannot:** no calculation can tell *when* a value becomes known, so
  DataSleuth asks.

| File | Contents |
|---|---|
| `datasleuth.py` | The checks |
| `app.py` | The web page |
| `test_datasleuth.py`, `test_app.py` | Tests that plant a defect and confirm it is found |

## Limits

- A clean report does not prove the data is good. A weak leak can stay below the thresholds, which are
  rules of thumb.
- It does not check outliers, wrong labels, dates, or several rows about the same person.
- Scores use a random sample of 20,000 rows on larger files.
- A number with more than 20 different values is treated as a quantity, otherwise as a category.
