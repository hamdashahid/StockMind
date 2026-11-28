# Submission notes

## What has been trained?
Four specialist logistic-regression classifiers (fundamental, technical, sentiment and risk) and one standalone baseline logistic-regression classifier are fitted and serialized under `models/`.

## What has been tested?
The held-out final 25% of the date range is evaluated chronologically. Both baseline and multi-agent predictions are compared against the same synthetic outcomes. Per-row decisions and rationales are in `results/test_predictions.csv`.

## What is not claimed?
- No live or historical exchange data is included.
- No real financial LLM is trained or evaluated.
- No live trading or investment advice is provided.
- Synthetic backtest metrics are not evidence of expected market returns.

## Recommended next research step
Before making empirical claims, replace the synthetic file with timestamped historical prices, point-in-time company fundamentals and timestamped financial news sentiment. Use a walk-forward protocol and include transaction costs, slippage and delisted securities where applicable.
