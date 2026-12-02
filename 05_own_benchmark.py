"""
05_own_benchmark.py - Build and benchmark the self-collected IDS dataset.

Reads the labelled diagnostic CSVs produced by 00_collect.py (one file per
session), merges them into a single labelled dataset, trains several ML models,
and ranks them by macro-F1 (the fair score when classes are imbalanced).

It mirrors 02_benchmark.py (used on CICIDS2017) but uses THIS computer's own
diagnostic columns instead of CICIDS2017 flow features.

Usage:
    python 05_own_benchmark.py                 # reads data/own/diag_*.csv
    python 05_own_benchmark.py path/to/folder  # reads <folder>/diag_*.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Columns that are identifiers or unreliable, not features.
DROP_ALWAYS = ["timestamp", "session", "top_proc_name"]
# These four are raw counter differences that overflow/wrap on macOS
# (values like 17179869180 appear), so they are dropped as noise.
DROP_NOISY = ["net_err_in", "net_err_out", "net_drop_in", "net_drop_out"]


def load_dataset(folder):
    files = sorted(glob.glob(os.path.join(folder, "diag_*.csv")))
    if not files:
        sys.exit(f"No diag_*.csv files found in {folder}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        frames.append(df)
        print(f"  {os.path.basename(f):28s} {len(df):5d} rows  "
              f"labels: {sorted(df['label'].unique())}")
    data = pd.concat(frames, ignore_index=True)
    return data


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/own"
    print(f"Loading self-collected dataset from {folder}/ ...")
    data = load_dataset(folder)

    # Plain NumPy text labels: newer pandas stores text in a format that
    # train_test_split cannot index, so convert explicitly.
    y = pd.Series(data["label"].astype(str).to_numpy(dtype=object))
    drop = [c for c in DROP_ALWAYS + DROP_NOISY + ["label"] if c in data.columns]
    X = data.drop(columns=drop)

    # Coerce everything to numeric; blanks/garbage -> NaN -> 0.
    X = X.apply(pd.to_numeric, errors="coerce")
    # Clip absurd overflow values that may survive in any numeric column.
    X = X.clip(lower=-1e9, upper=1e9).fillna(0.0)
    feature_names = list(X.columns)

    print(f"\nMerged dataset: {len(data)} rows, {len(feature_names)} features, "
          f"{y.nunique()} classes")
    print("\nClass distribution:")
    dist = y.value_counts()
    for label, n in dist.items():
        print(f"  {label:12s} {n:5d}  ({100*n/len(y):5.1f}%)")

    # Stratified 70/30 split so every class appears in both train and test.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.to_numpy(dtype=float), y.to_numpy(), test_size=0.30, random_state=42, stratify=y.to_numpy())

    # Scale for the distance/probability models (NB, kNN). Trees don't need it.
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    models = {
        "NaiveBayes":   (GaussianNB(), True),
        "DecisionTree": (DecisionTreeClassifier(random_state=42), False),
        "RandomForest": (RandomForestClassifier(n_estimators=200, random_state=42,
                                                 n_jobs=-1), False),
        "kNN":          (KNeighborsClassifier(n_neighbors=5), True),
    }

    print("\nTraining models ...")
    results = {}
    preds = {}
    for name, (clf, scaled) in models.items():
        Xtr, Xte = (X_tr_s, X_te_s) if scaled else (X_tr, X_te)
        clf.fit(Xtr, y_tr)
        p = clf.predict(Xte)
        preds[name] = p
        results[name] = {
            "macro_f1": f1_score(y_te, p, average="macro"),
            "accuracy": accuracy_score(y_te, p),
        }

    # All-BENIGN baseline: what you get by predicting the majority class only.
    majority = dist.index[0]
    base_pred = np.array([majority] * len(y_te))
    base = {"macro_f1": f1_score(y_te, base_pred, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_te, base_pred)}

    # Ranking table.
    ranked = sorted(results.items(), key=lambda kv: kv[1]["macro_f1"], reverse=True)
    print("\n" + "=" * 52)
    print(f"{'Model':16s} {'macro-F1':>10s} {'accuracy':>10s}")
    print("-" * 52)
    for name, r in ranked:
        print(f"{name:16s} {r['macro_f1']:>10.3f} {r['accuracy']:>10.3f}")
    print("-" * 52)
    print(f"{'(all-BENIGN)':16s} {base['macro_f1']:>10.3f} {base['accuracy']:>10.3f}")
    print("=" * 52)

    best_name = ranked[0][0]
    best_pred = preds[best_name]
    labels_sorted = sorted(y.unique())

    print(f"\nPer-class results for best model ({best_name}):\n")
    print(classification_report(y_te, best_pred, labels=labels_sorted,
                                zero_division=0))

    print("Confusion matrix (rows = true, cols = predicted):")
    cm = confusion_matrix(y_te, best_pred, labels=labels_sorted)
    hdr = "true\\pred".ljust(12) + "".join(f"{l[:9]:>10s}" for l in labels_sorted)
    print(hdr)
    for i, l in enumerate(labels_sorted):
        print(f"{l:12s}" + "".join(f"{cm[i][j]:>10d}" for j in range(len(labels_sorted))))

    # Binary view: can it tell ATTACK from BENIGN at all? (detection rate)
    y_te_bin = np.where(y_te == "BENIGN", "BENIGN", "ATTACK")
    best_bin = np.where(best_pred == "BENIGN", "BENIGN", "ATTACK")
    print("\nDetection view (any attack vs benign):")
    print(classification_report(y_te_bin, best_bin, zero_division=0))

    # Feature importance from the RandomForest (most interpretable).
    if "RandomForest" in models:
        rf = models["RandomForest"][0]
        imp = sorted(zip(feature_names, rf.feature_importances_),
                     key=lambda kv: kv[1], reverse=True)
        print("Top 12 most useful features (RandomForest):")
        for name, score in imp[:12]:
            print(f"  {name:22s} {score:.3f}")

    # Save the merged labelled dataset for the report / submission.
    out = os.path.join(folder, "own_dataset.csv")
    merged = X.copy()
    merged["label"] = y.to_numpy()
    merged.to_csv(out, index=False)
    print(f"\nSaved merged labelled dataset -> {out}  ({len(merged)} rows)")


if __name__ == "__main__":
    main()
