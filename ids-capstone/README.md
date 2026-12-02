# ML-Based Network Intrusion Detection System (CST 498, Group 3)

Jose Escartin and Joseph Benton, NC A&T State University. GitHub: https://github.com/DavidEscartin/ids-capstone

The project trains machine-learning models to recognize attacks and uses the best one to raise
alerts live. It has two paths:

- **Path A, public dataset:** clean CICIDS2017 and benchmark four models (scripts 01 to 03).
- **Path B, our own dataset:** collect this computer's diagnostics during normal use and during
  safe local attacks, build a labelled dataset, benchmark the models, and detect attacks live
  (scripts 00 and 04 to 06, plus target_app.py).

## Files

| File | What it does |
|---|---|
| `00_collect.py` | Records 29 diagnostic readings (CPU, memory, disk, network, connections, processes) every 5 s into a labelled CSV |
| `01_load_and_clean.py` | Loads the 8 CICIDS2017 CSV files, fixes labels, removes bad, duplicate and constant data |
| `02_benchmark.py` | Trains naive Bayes, decision tree, random forest and k-NN; ranks them by macro-F1; saves the best |
| `03_web_attack_check.py` | Shows how the best model handles the three web-attack classes |
| `target_app.py` | Small deliberately vulnerable practice website, listens only on 127.0.0.1:8080 |
| `04_attack.py` | Port scan, brute force, SQL injection and XSS against the practice website only |
| `05_own_benchmark.py` | Merges the collected CSV files into `own_dataset.csv` and benchmarks the models on it |
| `06_live_detect.py` | Reads the diagnostics live, predicts with the random forest and raises ALERTs |
| `requirements.txt` | Python packages |

## Setup (macOS or Linux, Python 3.10 or newer)

```
cd ~/ids-capstone
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

XGBoost is optional. If it cannot load (for example on an Intel Mac), `02_benchmark.py` skips it.

## Path A: CICIDS2017

1. Put the 8 MachineLearningCSV files in `data/raw/`.
2. `python 01_load_and_clean.py` (writes `data/processed/cicids2017_clean.parquet`)
3. `python 02_benchmark.py` (20% sample; add `--sample 1.0` for the full dataset)
4. `python 03_web_attack_check.py`

## Path B: our own dataset

Use three Terminal tabs, each in the project folder with the venv active.

1. Benign data: `python 00_collect.py --label BENIGN --session normal-use --minutes 10`, then use the computer normally.
2. Tab B: `python target_app.py` (leave it running).
3. For each attack, start the collector in Tab C, then the attack in Tab A:
   - `python 00_collect.py --label PortScan --session portscan-run1 --minutes 7` then `python 04_attack.py portscan --minutes 6`
   - `python 00_collect.py --label BruteForce --session brute-run1 --minutes 7` then `python 04_attack.py bruteforce --minutes 6`
   - `python 00_collect.py --label SQLi --session sqli-run1 --minutes 7` then `python 04_attack.py sqli --minutes 6`
   - `python 00_collect.py --label XSS --session xss-run1 --minutes 7` then `python 04_attack.py xss --minutes 6`
4. `python 05_own_benchmark.py` (writes `data/own/own_dataset.csv` and the results)

## Live detection (demonstration)

1. Tab A: `python 06_live_detect.py` (the first run trains the model and saves `results/own_model.joblib`)
2. Tab B: `python target_app.py`
3. Watch a few BENIGN readings, then in Tab C run an attack, for example `python 04_attack.py bruteforce --minutes 2`
4. Within about 15 seconds Tab A prints `*** ALERT: attack detected (likely <type>) ***`. Alerts are saved to `results/alerts.csv`.
5. Press Ctrl+C for a summary.

Options: `--threshold 0.85` (minimum chance of any attack, default), `--confirm 3` (readings in a row before an alert, default),
`--minutes 10` (stop automatically), `--retrain` (rebuild the model).

## Safety

All attacks run only against the practice website on 127.0.0.1. The target refuses to listen on
the network and the attack script refuses any other address, so nothing leaves the computer.
