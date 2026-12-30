# Fraud Investigation Agent

**Status: in progress (day 1 of 7).**

The goal: a model flags suspicious payments, then an AI agent investigates each one and writes a short report in which every claim points to evidence.

## Data

[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), file `HI-Small_Trans.csv`. The data is synthetic. It is not included in this repo.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.load ~/fraud-data/HI-Small_Trans.csv
python -m pytest
```

## Design decisions

- **Split by time, not at random.** The model trains on the past and is tested on later payments, as it would be in real use.
- **Accounts are identified by bank and account number together.**

## Findings

_To be written by me after Day 1._
