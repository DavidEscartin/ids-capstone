"""
Phase 1 - Load and clean CICIDS2017 (MachineLearningCSV files).

Put the 8 CSV files in data/raw/ and run:
    python 01_load_and_clean.py

Output: data/processed/cicids2017_clean.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

files = sorted(RAW.glob("*.csv"))
if not files:
    raise SystemExit(f"No CSV files found in {RAW.resolve()} - download the dataset first.")

# 1. Load all days into one table.
#    The raw files contain a non-UTF-8 dash in the web-attack labels, so read as latin-1.
frames = []
for f in files:
    part = pd.read_csv(f, encoding="latin-1", low_memory=False)
    print(f"Loaded {f.name:60s} {len(part):>9,} rows")
    frames.append(part)
df = pd.concat(frames, ignore_index=True)
print(f"\nTotal rows loaded: {len(df):,}")

# 2. Fix column names: the originals have leading spaces (' Label') and one duplicate column.
df.columns = df.columns.str.strip()
df = df.loc[:, ~df.columns.duplicated()]
df = df.drop(columns=[c for c in df.columns if c.endswith(".1")], errors="ignore")

# 3. Clean labels: 'Web Attack \x96 Brute Force' -> 'Web Attack - Brute Force'.
def clean_label(s: str) -> str:
    for bad in ("\u00ef\u00bf\u00bd", "\x96", "\u2013", "\ufffd"):
        s = s.replace(bad, "-")
    return " ".join(s.split())

df["Label"] = df["Label"].astype(str).map(clean_label)

# 4. Make every feature numeric; Infinity and NaN values become missing and are dropped.
features = [c for c in df.columns if c != "Label"]
df[features] = df[features].apply(pd.to_numeric, errors="coerce")
df[features] = df[features].replace([np.inf, -np.inf], np.nan)
before = len(df)
df = df.dropna()
print(f"Dropped {before - len(df):,} rows with NaN/Infinity")

# 5. Remove exact duplicate rows (CICIDS2017 has many).
before = len(df)
df = df.drop_duplicates()
print(f"Dropped {before - len(df):,} duplicate rows")

# 6. Remove columns that never change (they carry no information).
constant = [c for c in features if df[c].nunique() <= 1]
df = df.drop(columns=constant)
print(f"Dropped {len(constant)} constant columns: {constant}")

# 7. Shrink memory: float64 -> float32, int64 -> int32 where safe.
for c in df.columns:
    if df[c].dtype == "float64":
        df[c] = df[c].astype("float32")
    elif df[c].dtype == "int64" and df[c].abs().max() < 2**31:
        df[c] = df[c].astype("int32")

out_file = OUT / "cicids2017_clean.parquet"
df.to_parquet(out_file, index=False)

print(f"\nSaved {len(df):,} rows x {df.shape[1] - 1} features -> {out_file}")
print("\nClass distribution:")
counts = df["Label"].value_counts()
print(pd.DataFrame({"count": counts, "percent": (counts / len(df) * 100).round(3)}).to_string())
