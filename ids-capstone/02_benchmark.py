"""
Phase 2 - Benchmark ML models on cleaned CICIDS2017, evaluated properly for imbalanced data.

Run after 01_load_and_clean.py:
    python 02_benchmark.py              # uses a 20% stratified sample (laptop friendly)
    python 02_benchmark.py --sample 1.0 # full dataset (needs lots of RAM and time)

Outputs (in results/):
    benchmark_summary.csv       one row per model: macro-F1, weighted-F1, accuracy, times
    per_class_<model>.csv       precision/recall/F1 for every attack class
    best_model.joblib           the model with the highest macro-F1, ready for Phase 5
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception as e:
    HAVE_XGB = False
    print(f'NOTE: XGBoost could not be loaded ({type(e).__name__}); running the other four models.')

parser = argparse.ArgumentParser()
parser.add_argument("--sample", type=float, default=0.2, help="fraction of rows to use (0-1]")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

df = pd.read_parquet("data/processed/cicids2017_clean.parquet")

# Stratified sample, but keep every row of rare classes so they don't vanish.
if args.sample < 1.0:
    parts = []
    for label, group in df.groupby("Label"):
        n = len(group) if len(group) < 1000 else max(1000, int(len(group) * args.sample))
        parts.append(group.sample(n=min(n, len(group)), random_state=args.seed))
    df = pd.concat(parts, ignore_index=True)
print(f"Using {len(df):,} rows, {df['Label'].nunique()} classes")

X = df.drop(columns="Label").values
encoder = LabelEncoder()
y = encoder.fit_transform(df["Label"])
class_names = list(encoder.classes_)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=args.seed
)

# The number the paper should have reported: a model that always says "BENIGN".
benign = encoder.transform(["BENIGN"])[0]
baseline_acc = np.mean(y_test == benign)
print(f"\nAll-BENIGN baseline accuracy: {baseline_acc:.4f}  <- any model must beat this by a lot\n")

models = {
    "NaiveBayes": make_pipeline(StandardScaler(), GaussianNB()),
    "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=args.seed),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=args.seed
    ),
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1, n_jobs=-1)),
}
if HAVE_XGB:
    models['XGBoost'] = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method='hist', n_jobs=-1, random_state=args.seed)

rows = []
best_name, best_score, best_model = None, -1.0, None

for name, model in models.items():
    print(f"Training {name}...")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.predict(X_test)
    test_s = time.perf_counter() - t0

    macro = f1_score(y_test, pred, average="macro", zero_division=0)
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": macro,        # every class counts equally - the honest metric
        "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0),
        "train_s": round(train_s, 2),
        "test_s": round(test_s, 2),
    })

    report = classification_report(
        y_test, pred, labels=range(len(class_names)), target_names=class_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).T.round(4).to_csv(RESULTS / f"per_class_{name}.csv")
    print(f"  macro-F1 {macro:.4f} | train {train_s:.1f}s | test {test_s:.1f}s")

    if macro > best_score:
        best_name, best_score, best_model = name, macro, model

summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
summary.to_csv(RESULTS / "benchmark_summary.csv", index=False)
print("\n" + summary.round(4).to_string(index=False))

feature_names = list(df.drop(columns="Label").columns)
joblib.dump(
    {"model": best_model, "encoder": encoder, "features": feature_names},
    RESULTS / "best_model.joblib",
)
print(f"\nBest model by macro-F1: {best_name} ({best_score:.4f}) -> results/best_model.joblib")
