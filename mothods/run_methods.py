"""Run the core project methods from existing processed CSVs."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

for method in ["price_decomposition", "frequent_itemsets", "graph_clustering", "clustering"]:
    print(f"\nRunning {method}", flush=True)
    subprocess.run([sys.executable, str(HERE/method/f"{method}.py")], check=True)
