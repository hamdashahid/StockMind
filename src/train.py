"""Train StockMind specialists and a standalone baseline using a chronological split."""
from pathlib import Path
import json, sys
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agents import FUNDAMENTAL, TECHNICAL, SENTIMENT, RISK

DATA = ROOT / "data" / "stockmind_synthetic.csv"
MODEL_DIR = ROOT / "models"
RESULTS = ROOT / "results"

def main():
    if not DATA.exists():
        from generate_dataset import generate
        df = generate()
    else:
        df = pd.read_csv(DATA, parse_dates=["date"])
    df = df.sort_values("date")
    split_date = df["date"].sort_values().unique()[int(df["date"].nunique() * 0.75)]
    train = df[df.date < split_date].copy()
    test = df[df.date >= split_date].copy()
    feature_sets = {
        "fundamental": FUNDAMENTAL,
        "technical": TECHNICAL,
        "sentiment": SENTIMENT,
        "risk": RISK,
        "baseline": FUNDAMENTAL + TECHNICAL + SENTIMENT + ["volatility_20d"]
    }
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    summary = {"split_date": str(pd.Timestamp(split_date).date()),
               "train_rows": len(train), "test_rows": len(test), "models": {}}
    for name, features in feature_sets.items():
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42))
        ])
        model.fit(train[features], train["target_up"])
        joblib.dump({"model": model, "features": features}, MODEL_DIR / f"{name}_model.joblib")
        pred = model.predict(test[features])
        summary["models"][name] = {
            "features": features,
            "train_accuracy": float(accuracy_score(train.target_up, model.predict(train[features]))),
            "test_accuracy_preview": float(accuracy_score(test.target_up, pred))
        }
        print(f"Trained {name}: train={summary['models'][name]['train_accuracy']:.3f}, "
              f"test={summary['models'][name]['test_accuracy_preview']:.3f}")
    summary["training_note"] = "Chronological 75/25 split; test preview is descriptive. Final evaluation is in evaluate.py."
    (RESULTS / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved models to {MODEL_DIR}")

if __name__ == "__main__":
    main()
