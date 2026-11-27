# StockMind — Evaluation Report

> **Data warning:** All reported results below are measured on a synthetic benchmark generated for this project. They are not live-market results and do not establish real investment performance.

- Training/test split: chronological; test begins 2024-08-05
- Held-out rows: 1125

## Classification results
| Metric | Standalone baseline | StockMind multi-agent |
|---|---:|---:|
| Accuracy | 0.8604 | 0.5058 |
| Precision | 0.9811 | 0.9882 |
| Recall | 0.8546 | 0.4320 |
| F1 | 0.9135 | 0.6011 |
| ROC-AUC | 0.9424 | 0.9322 |

## Simplified investment simulation
| Metric | Standalone baseline | StockMind multi-agent |
|---|---:|---:|
| Cumulative return | 0.3146 | 0.1587 |
| Annualized Sharpe | 43.2048 | 23.0441 |
| Maximum drawdown | 0.0000 | -0.0000 |

## System diagnostics
- Decision consistency under deterministic repeated inference: 100.0%
- Explanation completeness proxy: 100.0%
- Average evidence items per decision: 7.00
- Devil's Advocate challenge rate: 62.3%
- Prior company-memory records retrieved: 3345

## Interpretation and limitations
- The multi-agent system uses trained specialist classifiers plus explicit aggregation and challenge rules.
- The baseline is a trained logistic-regression model using the same input feature families; it is not a standalone financial LLM.
- The sentiment agent operates on a synthetic numeric sentiment score; no news corpus or LLM fine-tuning is included.
- Company memory records prior decisions and outcomes after each decision. It is an auditable history store, not a learned long-term memory model.
- The trading simulation assumes no transaction costs, slippage, taxes or execution delay and uses synthetic forward returns.
- Accuracy and backtest metrics are dataset-specific. A real empirical study requires sourced market/fundamental/news data, point-in-time alignment, transaction costs and robust walk-forward validation.

## Reproduction
Run `python run_all.py` from the project root. See `test_predictions.csv` for per-observation decisions and rationales.