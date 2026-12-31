# Fraud Investigation Agent

**Status: in progress.**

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

1. **Laundering is very rare.** Only 5,177 of 5,078,345 payments (about 1 in 981). A model that flags nothing would be 99.9% accurate, so I use precision and recall instead.
2. **ACH is the riskiest payment type**, with 0.638% laundering. Flagging every ACH payment would still give very low precision. Wire and Reinvestment show none, which comes from how the synthetic data was made.
3. **The last days are misleading.** After 10 September almost all normal payments stop, so I removed 1,108 payments, 59% of which were laundering. Otherwise a model could cheat using the date.
4. **Paying many accounts is not proof of laundering.** The top sender paid 14,230 accounts, but its laundering rate was only 0.144%.
5. **I split by time**, so the model learns from the past and is tested on the future, as a bank would use it.

I used AI tools for parts of the code and for guidance. I ran the analysis and checked the results myself.
6. **Account history helped the most.** Adding what each account did in the previous two days raised validation PR-AUC from 0.08 to 0.45. In ACH training payments, laundering was about 16 times more common between accounts with no payment in the previous two days.
7. **Round amounts did not help.** Only 627 payments were round and one was laundering, so I removed that feature.
