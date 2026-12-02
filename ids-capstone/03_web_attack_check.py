"""
Check how the best model handles the three web-attack classes.

Rebuilds the exact test set used by 02_benchmark.py (same sample, split and seed),
loads results/best_model.joblib, and prints:
  1. a confusion table for the web-attack rows (what each one was predicted as)
  2. "detected as any attack" recall, which is what matters for raising an alert

Run after 02_benchmark.py, with the same --sample value (default 0.2):
    python 03_web_attack_check.py
"""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--sample", type=float, default=0.2)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

df = pd.read_parquet("data/processed/cicids2017_clean.parquet")

# Same stratified sampling as 02_benchmark.py
if args.sample < 1.0:
    parts = []
    for label, group in df.groupby("Label"):
        n = len(group) if len(group) < 1000 else max(1000, int(len(group) * args.sample))
        parts.append(group.sample(n=min(n, len(group)), random_state=args.seed))
    df = pd.concat(parts, ignore_index=True)

saved = joblib.load("results/best_model.joblib")
model, encoder, features = saved["model"], saved["encoder"], saved["features"]

X = df[features].values
y = encoder.transform(df["Label"])
_, X_test, _, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=args.seed)

pred = model.predict(X_test)
true_lbl = encoder.inverse_transform(y_test)
pred_lbl = encoder.inverse_transform(pred)

web = [c for c in encoder.classes_ if c.startswith("Web Attack")]
mask = np.isin(true_lbl, web)
table = pd.crosstab(pd.Series(true_lbl[mask], name="True class"),
                    pd.Series(pred_lbl[mask], name="Predicted as"))
print("\nWhat each web attack was predicted as (test set):\n")
print(table.to_string())

print("\nDetection view (an alert is raised for any attack label):\n")
rows = []
for c in web:
    m = true_lbl == c
    n = int(m.sum())
    exact = int((pred_lbl[m] == c).sum())
    any_web = int(np.isin(pred_lbl[m], web).sum())
    any_attack = int((pred_lbl[m] != "BENIGN").sum())
    rows.append({"class": c, "test flows": n,
                 "exact class": f"{exact / n:.3f}",
                 "any web attack": f"{any_web / n:.3f}",
                 "any attack (alert raised)": f"{any_attack / n:.3f}",
                 "missed (called BENIGN)": int(n - any_attack)})
print(pd.DataFrame(rows).to_string(index=False))
