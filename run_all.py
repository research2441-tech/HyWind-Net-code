"""Reproduce the whole study: python run_all.py"""
import subprocess, sys
import config as C
from models import VARIANTS
def go(*a): subprocess.run([sys.executable, *a], check=True)
(C.OUT_DIR / "pred").mkdir(parents=True, exist_ok=True)
for s in map(str, C.SEEDS):
    for m in VARIANTS: go("train.py", "--model", m, "--seed", s)
    for q in C.STATIONS: go("train.py", "--model", "HyWind-Net", "--seed", s, "--station", q); go("train.py", "--model", "LSTM", "--seed", s, "--station", q)
for f in ("baselines.py", "analysis.py", "benchmark.py", "diagrams.py", "figures.py"): go(f)
