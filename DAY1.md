# Day 1: get to know the data

Answer these yourself and write the results under "Findings" in the README. Run each query with:

    python -m src.query "SELECT count(*) FROM transactions"

Columns: id, ts, from_bank, from_account, to_bank, to_account, amount_received,
receiving_currency, amount_paid, payment_currency, payment_format, is_laundering, split

1. What percentage of all payments are laundering?
   If a model answered "not laundering" every time, what would its accuracy be?
   Why does that make accuracy a bad measure here?

2. Which payment_format has the highest laundering rate?
   Hint: avg(is_laundering) gives a rate. GROUP BY payment_format.

3. How do the number of payments and the laundering rate change from day to day?
   Hint: GROUP BY ts::DATE. Look closely at the last few days.
   Is anything odd there? Could it make a model look better than it is?

4. Which 10 accounts send money to the most different accounts?
   Hint: count(DISTINCT to_account). How many of their payments are laundering?

5. Explain in your own words, without notes:
   why do we split by time instead of shuffling the rows?

Finished when you have answers to all five and one commit with your findings.
