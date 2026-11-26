"""Run the complete StockMind synthetic training and evaluation pipeline."""
from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parent
for script in ["src/generate_dataset.py", "src/train.py", "src/evaluate.py"]:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
print("\nStockMind pipeline completed. See results/evaluation_report.md")
