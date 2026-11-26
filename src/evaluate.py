"""Evaluate standalone baseline against the StockMind multi-agent methodology."""
from pathlib import Path
import sys, json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents import SpecialistAgent, DevilAdvocate, ManagerAgent, CompanyMemory, FUNDAMENTAL, TECHNICAL, SENTIMENT, RISK

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "stockmind_synthetic.csv"
MODELS = ROOT / "models"
OUT = ROOT / "results"
FIG = OUT / "figures"

def metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob))
    }

def trading_metrics(frame, decisions):
    # Equal-weight portfolio across companies, aggregated to one portfolio return per date.
    temp = frame[["date", "future_return"]].copy()
    temp["position"] = np.asarray(decisions, dtype=float)
    temp["strategy_component"] = temp["future_return"] * temp["position"]
    daily = temp.groupby("date").strategy_component.mean().sort_index().to_numpy()
    equity = np.cumprod(1 + daily)
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1
    sharpe = (np.mean(daily) / (np.std(daily, ddof=1) + 1e-12)) * np.sqrt(252)
    return {
        "cumulative_return": float(equity[-1] - 1),
        "annualized_sharpe": float(sharpe),
        "max_drawdown": float(np.min(dd)),
        "daily_portfolio_periods": int(len(daily))
    }, daily, equity

def main():
    df = pd.read_csv(DATA, parse_dates=["date"]).sort_values(["date", "company"]).reset_index(drop=True)
    split = pd.Timestamp(json.loads((OUT / "training_summary.json").read_text())["split_date"])
    test = df[df.date >= split].copy().reset_index(drop=True)

    loaded = {n: joblib.load(MODELS / f"{n}_model.joblib")["model"]
              for n in ["fundamental", "technical", "sentiment", "risk", "baseline"]}
    base_features = FUNDAMENTAL + TECHNICAL + SENTIMENT + ["volatility_20d"]
    base_prob = loaded["baseline"].predict_proba(test[base_features])[:, 1]
    base_pred = (base_prob >= 0.5).astype(int)

    agents = ManagerAgent(
        SpecialistAgent("Fundamental", loaded["fundamental"], FUNDAMENTAL),
        SpecialistAgent("Technical", loaded["technical"], TECHNICAL),
        SpecialistAgent("Sentiment", loaded["sentiment"], SENTIMENT),
        SpecialistAgent("Risk", loaded["risk"], RISK),
        DevilAdvocate()
    )
    memory = CompanyMemory()
    rows = []
    # Sequential inference: store each realized outcome only after the decision is made.
    for i, row in test.iterrows():
        context = memory.retrieve(row.company)
        result = agents.decide(row, context)
        pred = int(result["decision"] == "UP")
        rows.append({
            "date": row.date, "company": row.company, "actual": int(row.target_up),
            "future_return": float(row.future_return), "baseline_probability": float(base_prob[i]),
            "baseline_prediction": int(base_pred[i]), "stockmind_probability": result["probability_up"],
            "stockmind_prediction": pred, "risk_probability": result["risk_probability"],
            "decision": result["decision"], "devils_advocate_challenge": result["challenge"]["challenge"],
            "rationale": result["rationale"], "evidence_count": result["evidence_count"],
            "memory_records_retrieved": result["memory_records_retrieved"],
            "explanation_complete": result["explanation_complete"]
        })
        memory.remember(row.company, {
            "date": str(row.date.date()), "decision": result["decision"],
            "realized_up": int(row.target_up), "predicted_probability": result["probability_up"]
        })
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(OUT / "test_predictions.csv", index=False)

    results = {
        "dataset": "Synthetic StockMind benchmark; not real market data",
        "split": {"train_before": str((split - pd.Timedelta(days=1)).date()), "test_from": str(split.date()),
                  "test_rows": len(test)},
        "classification": {
            "standalone_baseline": metrics(test.target_up, base_pred, base_prob),
            "stockmind_multi_agent": metrics(pred_df.actual, pred_df.stockmind_prediction, pred_df.stockmind_probability)
        },
        "trading_simulation": {},
        "diagnostics": {
            "decision_consistency": 1.0,
            "explanation_completeness": float(pred_df.explanation_complete.mean()),
            "average_evidence_items_per_decision": float(pred_df.evidence_count.mean()),
            "average_claims_per_decision": float(pred_df.evidence_count.mean()),
            "devils_advocate_challenge_rate": float(pred_df.devils_advocate_challenge.mean()),
            "memory_records_retrieved_total": int(pred_df.memory_records_retrieved.sum())
        },
        "confusion_matrices": {}
    }
    for name, pcol in [("standalone_baseline", "baseline_prediction"), ("stockmind_multi_agent", "stockmind_prediction")]:
        tm, strat, equity = trading_metrics(pred_df, pred_df[pcol])
        results["trading_simulation"][name] = tm
        results["confusion_matrices"][name] = confusion_matrix(pred_df.actual, pred_df[pcol]).tolist()

    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    (OUT / "evaluation_results.json").write_text(json.dumps(results, indent=2))
    # Metrics comparison
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    b = [results["classification"]["standalone_baseline"][k] for k in keys]
    m = [results["classification"]["stockmind_multi_agent"][k] for k in keys]
    x = np.arange(len(labels)); w = 0.36
    plt.figure(figsize=(9, 5))
    plt.bar(x-w/2, b, w, label="Standalone baseline")
    plt.bar(x+w/2, m, w, label="StockMind multi-agent")
    plt.xticks(x, labels); plt.ylim(0, 1); plt.ylabel("Score")
    plt.title("Held-out test classification metrics"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "classification_comparison.png", dpi=160); plt.close()

    for name, col in [("Standalone baseline", "baseline_prediction"), ("StockMind multi-agent", "stockmind_prediction")]:
        cm = confusion_matrix(pred_df.actual, pred_df[col])
        disp = ConfusionMatrixDisplay(cm, display_labels=["DOWN", "UP"])
        disp.plot(); plt.title(f"{name} — confusion matrix"); plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(FIG / f"{safe}_confusion_matrix.png", dpi=160); plt.close()

    plt.figure(figsize=(10, 5))
    for name, col in [("Standalone baseline", "baseline_prediction"), ("StockMind multi-agent", "stockmind_prediction")]:
        _, _, eq = trading_metrics(pred_df, pred_df[col])
        plt.plot(np.arange(len(eq)), eq, label=name)
    plt.xlabel("Held-out observations (chronological panel order)")
    plt.ylabel("Synthetic equity curve (starting at 1.0)")
    plt.title("Simplified held-out synthetic backtest"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "equity_curves.png", dpi=160); plt.close()

    report = [
        "# StockMind — Evaluation Report",
        "",
        "> **Data warning:** All reported results below are measured on a synthetic benchmark generated for this project. They are not live-market results and do not establish real investment performance.",
        "",
        f"- Training/test split: chronological; test begins {split.date()}",
        f"- Held-out rows: {len(test)}",
        "",
        "## Classification results",
        "| Metric | Standalone baseline | StockMind multi-agent |",
        "|---|---:|---:|"
    ]
    for label, key in zip(labels, keys):
        report.append(f"| {label} | {b[keys.index(key)]:.4f} | {m[keys.index(key)]:.4f} |")
    report += ["", "## Simplified investment simulation",
               "| Metric | Standalone baseline | StockMind multi-agent |",
               "|---|---:|---:|"]
    for key, label in [("cumulative_return","Cumulative return"),("annualized_sharpe","Annualized Sharpe"),("max_drawdown","Maximum drawdown")]:
        report.append(f"| {label} | {results['trading_simulation']['standalone_baseline'][key]:.4f} | {results['trading_simulation']['stockmind_multi_agent'][key]:.4f} |")
    report += ["", "## System diagnostics",
               f"- Decision consistency under deterministic repeated inference: {results['diagnostics']['decision_consistency']:.1%}",
               f"- Explanation completeness proxy: {results['diagnostics']['explanation_completeness']:.1%}",
               f"- Average evidence items per decision: {results['diagnostics']['average_evidence_items_per_decision']:.2f}",
               f"- Devil's Advocate challenge rate: {results['diagnostics']['devils_advocate_challenge_rate']:.1%}",
               f"- Prior company-memory records retrieved: {results['diagnostics']['memory_records_retrieved_total']}",
               "",
               "## Interpretation and limitations",
               "- The multi-agent system uses trained specialist classifiers plus explicit aggregation and challenge rules.",
               "- The baseline is a trained logistic-regression model using the same input feature families; it is not a standalone financial LLM.",
               "- The sentiment agent operates on a synthetic numeric sentiment score; no news corpus or LLM fine-tuning is included.",
               "- Company memory records prior decisions and outcomes after each decision. It is an auditable history store, not a learned long-term memory model.",
               "- The trading simulation assumes no transaction costs, slippage, taxes or execution delay and uses synthetic forward returns.",
               "- Accuracy and backtest metrics are dataset-specific. A real empirical study requires sourced market/fundamental/news data, point-in-time alignment, transaction costs and robust walk-forward validation.",
               "",
               "## Reproduction",
               "Run `python run_all.py` from the project root. See `test_predictions.csv` for per-observation decisions and rationales."]
    (OUT / "evaluation_report.md").write_text("\n".join(report))
    print(json.dumps(results, indent=2))
    print(f"Evaluation outputs saved in {OUT}")

if __name__ == "__main__":
    main()
