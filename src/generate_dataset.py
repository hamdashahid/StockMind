"""Generate deterministic synthetic panel data for StockMind methodology testing."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "stockmind_synthetic.csv"

def generate(n_days=900):
    rng = np.random.default_rng(SEED)
    companies = ["ALPHA", "BETA", "GAMMA", "DELTA", "OMEGA"]
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    rows = []
    company_bias = dict(zip(companies, [-0.05, 0.02, 0.06, -0.01, 0.03]))
    for company in companies:
        latent = rng.normal(0, 0.45, n_days)
        sentiment = np.clip(0.55 * latent + rng.normal(0, 0.55, n_days), -1, 1)
        rev = np.clip(0.04 + 0.035 * latent + rng.normal(0, 0.035, n_days), -0.15, 0.20)
        margin = np.clip(0.12 + 0.05 * latent + rng.normal(0, 0.045, n_days), -0.08, 0.35)
        debt = np.clip(0.9 - 0.18 * latent + rng.normal(0, 0.22, n_days), 0.1, 2.0)
        momentum = 0.012 * latent + rng.normal(0, 0.025, n_days)
        sma_ratio = 1.0 + 0.025 * latent + rng.normal(0, 0.025, n_days)
        rsi = np.clip(50 + 14 * latent + rng.normal(0, 9, n_days), 5, 95)
        vol = np.clip(0.025 + 0.012 * np.abs(latent) + rng.normal(0, 0.009, n_days), 0.005, 0.12)
        # Synthetic forward return: a noisy function of observable feature families.
        signal = (1.25 * rev + 0.65 * margin - 0.018 * debt +
                  2.1 * momentum + 0.018 * (sma_ratio - 1) +
                  0.012 * (rsi - 50) / 50 + 0.022 * sentiment +
                  company_bias[company])
        future_return = 0.01 * (signal + rng.normal(0, 0.035, n_days) - 0.10 * vol)
        for i, date in enumerate(dates):
            rows.append({
                "date": date, "company": company,
                "revenue_growth": rev[i], "profit_margin": margin[i],
                "debt_to_equity": debt[i], "momentum_20d": momentum[i],
                "sma_ratio": sma_ratio[i], "rsi": rsi[i],
                "sentiment_score": sentiment[i], "volatility_20d": vol[i],
                "future_return": future_return[i],
                "target_up": int(future_return[i] > 0)
            })
    df = pd.DataFrame(rows).sort_values(["date", "company"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Generated {len(df)} rows -> {OUT}")
    return df

if __name__ == "__main__":
    generate()
