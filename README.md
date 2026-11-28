# StockMind — Training, Testing and Evaluation

**Project:** StockMind: An Autonomous Multi-Agent System for Financial Analysis and Investment Decision Support  
**Course:** Agentic Artificial Intelligence | FAST-NUCES Islamabad

## What is included
- Reproducible synthetic financial dataset (`data/stockmind_synthetic.csv`)
- Feature engineering and chronological train/test split
- Five trained specialist models (fundamental, technical, sentiment, risk and baseline)
- Multi-agent manager, Devil's Advocate evidence checks and per-company memory
- Evaluation metrics, investment simulation and figures
- Saved fitted models in `models/` and machine-readable results in `results/`

## Important data and research limitation
The included dataset is **synthetic and generated for reproducible methodology testing**. It is not downloaded market data and does not establish real-world profitability. The numerical results in `results/` are results on this synthetic benchmark only. For a real-world study, replace the CSV with properly sourced historical OHLCV, fundamental and timestamped news/sentiment data, then rerun the pipeline. Do not describe these synthetic results as live-market performance.

The implementation operationalizes the literature review's proposed architecture. The sentiment specialist uses a numeric sentiment feature; it does not call or fine-tune an LLM. The standalone baseline is a trained logistic-regression financial-feature model, not BloombergGPT or another financial LLM. This is a reproducible ML proxy comparison, not a claim that a true financial LLM was evaluated.

## Requirements
Python 3.10+

```bash
pip install -r requirements.txt
```

## Run
From the project root:

```bash
python src/generate_dataset.py
python src/train.py
python src/evaluate.py
```

Or run all stages:

```bash
python run_all.py
```

The scripts use a fixed random seed. Training is chronological: earlier observations are used for training and the latest observations for testing. The split is performed before model fitting to avoid training on future observations.

## Interactive demo

After generating the models and evaluation artifacts, launch the presentation dashboard:

```bash
streamlit run app.py
```

The dashboard includes a project briefing, an interactive specialist-agent sandbox, a synthetic backtest explorer and an architecture overview. All scenarios and metrics are explicitly labeled synthetic; the sandbox runs the saved project models and does not provide live market analysis or investment advice.

## Dataset schema
- `date`, `company`: observation date and company identifier
- `revenue_growth`, `profit_margin`, `debt_to_equity`: fundamental indicators
- `momentum_20d`, `sma_ratio`, `rsi`: technical indicators
- `sentiment_score`: synthetic financial-news sentiment in [-1, 1]
- `volatility_20d`: risk indicator
- `future_return`: simulated forward return used only as the outcome
- `target_up`: 1 when simulated forward return is positive, otherwise 0

## Methodology
1. Generate a reproducible panel dataset for five illustrative companies.
2. Train specialist classifiers on their relevant feature groups.
3. Train a standalone baseline on all available input features.
4. Obtain each specialist's probability of an upward outcome.
5. The Manager aggregates specialist probabilities.
6. The Devil's Advocate challenges bullish decisions when risk is high or specialist evidence is materially contradictory.
7. Company memory records prior decisions and outcomes in chronological order. A prior record is retrieved for context; future outcomes are never used to make the current prediction.
8. Evaluate baseline and multi-agent predictions on the held-out chronological test set.

## Evaluation
Classification: accuracy, precision, recall, F1 and ROC-AUC.  
Trading simulation: each date allocates equal capital across the five illustrative companies; a company is held when the system predicts UP and otherwise held in cash. Company-level strategy returns are aggregated into one daily portfolio return before compounding. Report cumulative strategy return, annualized Sharpe ratio, and maximum drawdown. These are simplified, frictionless synthetic-backtest metrics and exclude transaction costs, slippage and execution constraints.

Additional diagnostics:
- Decision consistency: repeated identical inference produces identical decisions.
- Explanation completeness: fraction of decisions containing an agent rationale and evidence summary. This is a transparent software diagnostic, not a human-rated explanation-quality study.
- Claim count: number of evidence-linked agent statements per decision.

## Interpretation
Use the generated `results/evaluation_report.md`, CSVs and plots in your submission. Clearly identify the data as synthetic. A strong or weak score on this benchmark is not evidence of investment performance in actual markets.
