"""
06_live_detect.py - Live intrusion detection on this computer.

Every few seconds it takes the same diagnostic readings as 00_collect.py
(CPU, memory, disk, network counters, connections, processes), passes them to
the trained random forest, and prints the predicted class with its confidence.
The alert is based on the chance of ANY attack (100% minus the BENIGN chance),
because the three web attacks look alike and the model often splits its vote
between them. When the attack chance stays high for several readings in a row,
it prints an ALERT with the most likely attack type and writes it to
results/alerts.csv. The defaults (85% for 3 readings, about 15 seconds) were
chosen from a live test: attacks scored 83-98%, normal use 32-48%, and one
short spike in normal use reached 80%.

The model is trained on our own dataset (data/own/own_dataset.csv, built by
05_own_benchmark.py). The first run trains it and saves results/own_model.joblib;
later runs load the saved model.

Examples
    python 06_live_detect.py                       # run until Ctrl+C
    python 06_live_detect.py --minutes 10          # stop after 10 minutes
    python 06_live_detect.py --threshold 0.9 --confirm 4   # stricter alerts
    python 06_live_detect.py --retrain             # rebuild the model from the dataset

Demo: start this in one Terminal tab, start target_app.py in another, then run
an attack from 04_attack.py in a third. The status changes from BENIGN to the
attack name and an ALERT is raised.
"""
import argparse
import csv
import importlib.util
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
DATASET = HERE / "data" / "own" / "own_dataset.csv"
MODEL = HERE / "results" / "own_model.joblib"
ALERTS = HERE / "results" / "alerts.csv"

# Columns in the dataset that are not model inputs (identifiers, text, or noisy counters).
NOT_FEATURES = {"timestamp", "session", "label", "Label", "top_proc_name",
                "net_err_in", "net_err_out", "net_drop_in", "net_drop_out"}


def load_collector():
    """Import 00_collect.py so detection uses exactly the same feature code as collection."""
    spec = importlib.util.spec_from_file_location("collector", HERE / "00_collect.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- model ----------
def train_model():
    """Train a random forest on our own dataset and save it with its feature list."""
    if not DATASET.exists():
        sys.exit(f"{DATASET} not found. Run 05_own_benchmark.py first to build the dataset.")
    df = pd.read_csv(DATASET)
    label_col = "label" if "label" in df.columns else "Label"
    features = [c for c in df.columns if c not in NOT_FEATURES]
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    y = pd.Series(df[label_col].astype(str).to_numpy(dtype=object))  # plain text labels for newer pandas
    model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   n_jobs=-1, random_state=42)
    model.fit(X, y)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": features}, MODEL)
    counts = y.value_counts().to_dict()
    print(f"Trained random forest on {len(df):,} rows, {len(features)} features, classes {counts}")
    print(f"Saved model -> {MODEL}")
    return model, features


def load_model(retrain=False):
    if MODEL.exists() and not retrain:
        saved = joblib.load(MODEL)
        print(f"Loaded model from {MODEL}")
        return saved["model"], saved["features"]
    return train_model()


# ---------- one reading ----------
def take_reading(collector, prev, interval_s):
    """Build one row of features from the change since the previous reading."""
    prev_net, prev_disk, prev_t = prev
    now = time.time()
    dt = max(now - prev_t, 1e-6)
    net, disk = psutil.net_io_counters(), psutil.disk_io_counters()
    row = {"interval_s": round(dt, 2),
           "cpu_percent": psutil.cpu_percent(None),
           "load_1m": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else 0,
           "mem_percent": psutil.virtual_memory().percent,
           "swap_percent": psutil.swap_memory().percent,
           "net_sent_Bps": (net.bytes_sent - prev_net.bytes_sent) / dt,
           "net_recv_Bps": (net.bytes_recv - prev_net.bytes_recv) / dt,
           "net_pkts_sent_s": (net.packets_sent - prev_net.packets_sent) / dt,
           "net_pkts_recv_s": (net.packets_recv - prev_net.packets_recv) / dt}
    if disk and prev_disk:
        row.update({"disk_read_Bps": (disk.read_bytes - prev_disk.read_bytes) / dt,
                    "disk_write_Bps": (disk.write_bytes - prev_disk.write_bytes) / dt,
                    "disk_read_ops_s": (disk.read_count - prev_disk.read_count) / dt,
                    "disk_write_ops_s": (disk.write_count - prev_disk.write_count) / dt})
    row.update(collector.connection_features(collector.connections()))
    proc = collector.process_features()
    proc.pop("top_proc_name", None)
    row.update(proc)
    return row, (net, disk, now)


# ---------- alerts ----------
def log_alert(label, confidence, row):
    new_file = not ALERTS.exists()
    ALERTS.parent.mkdir(exist_ok=True)
    with open(ALERTS, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["time", "likely_type", "attack_chance", "conn_total", "conn_time_wait", "cpu_percent"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), label, f"{confidence:.2f}",
                    row.get("conn_total"), row.get("conn_time_wait"), row.get("cpu_percent")])


def main():
    ap = argparse.ArgumentParser(description="Live intrusion detection from this computer's diagnostics.")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between readings (default 5)")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = until Ctrl+C)")
    ap.add_argument("--threshold", type=float, default=0.85, help="minimum chance of any attack for an alert")
    ap.add_argument("--confirm", type=int, default=3, help="attack readings in a row before an ALERT")
    ap.add_argument("--retrain", action="store_true", help="retrain the model from the dataset")
    args = ap.parse_args()

    collector = load_collector()
    model, features = load_model(args.retrain)

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))

    # Prime the CPU counters so the first reading is meaningful.
    psutil.cpu_percent(None)
    for p in psutil.process_iter():
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    prev = (psutil.net_io_counters(), psutil.disk_io_counters(), time.time())
    end_t = time.time() + args.minutes * 60 if args.minutes else None

    print(f"\nWatching this computer every {args.interval:g}s "
          f"(alert when attack chance >= {args.threshold:.0%} for {args.confirm} readings in a row). Ctrl+C to stop.\n")
    print(f"{'time':8}  {'most likely':11} {'attack%':>7}  {'conns':>5} {'time_wait':>9} {'cpu%':>5}  status")
    print("-" * 70)

    classes = [str(c) for c in model.classes_]
    benign_i = classes.index("BENIGN")
    streak = 0
    readings, alerts, seen = 0, 0, {}
    while not stop["now"]:
        slept = 0.0
        while slept < args.interval and not stop["now"]:
            time.sleep(0.25)
            slept += 0.25
        if stop["now"]:
            break

        row, prev = take_reading(collector, prev, args.interval)
        X = pd.DataFrame([[row.get(f, 0) for f in features]], columns=features)
        proba = model.predict_proba(X)[0]
        attack_p = 1.0 - float(proba[benign_i])            # chance of any attack
        attack_only = proba.copy(); attack_only[benign_i] = -1
        attack_type = classes[int(attack_only.argmax())]   # most likely attack type
        label = classes[int(proba.argmax())]               # most likely class overall
        readings += 1
        seen[label] = seen.get(label, 0) + 1

        is_attack = attack_p >= args.threshold
        streak = streak + 1 if is_attack else 0

        if is_attack and streak == args.confirm:
            status = f"*** ALERT: attack detected (likely {attack_type}) ***"
            alerts += 1
            log_alert(attack_type, attack_p, row)
        elif is_attack:
            status = "suspicious" if streak < args.confirm else f"ALERT continues (likely {attack_type})"
        else:
            status = "ok"
        print(f"{datetime.now():%H:%M:%S}  {label:11} {attack_p:7.0%}  {row['conn_total']:5d} "
              f"{row['conn_time_wait']:9d} {row['cpu_percent']:5.1f}  {status}", flush=True)

        if end_t and time.time() >= end_t:
            break

    print("\nSummary")
    print(f"  readings: {readings}")
    print(f"  predictions: " + ", ".join(f"{k} {v}" for k, v in sorted(seen.items())))
    print(f"  alerts raised: {alerts}" + (f" (saved to {ALERTS})" if alerts else ""))


if __name__ == "__main__":
    main()
