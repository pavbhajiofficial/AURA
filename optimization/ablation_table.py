"""
optimization/ablation_table.py

Keeps a running log of every configuration you test.
Ensures rigorous, transparent benchmarking with an explicit dataset provenance column
to strictly prevent conflating scalp EEG proxies (CHB-MIT) with ambulatory wearable BTE (SeizeIT2).
"""

import csv
import os
import json
import time
import numbers


ABLATION_LOG_PATH = "optimization/ablation_results.csv"
ABLATION_MANIFEST_PATH = "optimization/ablation_manifest.json"
COLUMNS = ["dataset", "configuration", "accuracy", "sensitivity", "params", "macs_estimate", "notes"]


def _fmt(x):
    return f"{x:.3f}" if isinstance(x, numbers.Real) else str(x)


def log_result(configuration, accuracy, sensitivity, params, macs_estimate, notes="", dataset="SeizeIT2 Wearable BTE"):
    """
    Logs evaluation result to CSV and updates the structured JSON run manifest.
    Strictly deduplicates entries by (dataset, configuration) to prevent duplicated rows.
    """
    rows = []
    file_exists = os.path.exists(ABLATION_LOG_PATH)
    if file_exists:
        try:
            with open(ABLATION_LOG_PATH, "r", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for r in reader:
                    if len(r) >= 2:
                        # Exclude existing matching entry
                        if r[0] == dataset and r[1] == configuration:
                            continue
                        rows.append(r)
        except Exception:
            rows = []

    # Add the updated row
    rows.append([dataset, configuration, accuracy, sensitivity, params, macs_estimate, notes])

    with open(ABLATION_LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow(r)

    print(f"Logged [{dataset}]: {configuration} -> acc={_fmt(accuracy)}, sens={_fmt(sensitivity)}")

    # Update structured JSON run manifest
    manifest_runs = []
    if os.path.exists(ABLATION_MANIFEST_PATH):
        try:
            with open(ABLATION_MANIFEST_PATH, "r") as mf:
                manifest_runs = json.load(mf)
        except Exception:
            manifest_runs = []

    run_entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": dataset,
        "configuration": configuration,
        "accuracy": accuracy if not isinstance(accuracy, str) else accuracy,
        "sensitivity": sensitivity if not isinstance(sensitivity, str) else sensitivity,
        "params": params,
        "macs_estimate": macs_estimate,
        "notes": notes
    }
    manifest_runs.append(run_entry)
    with open(ABLATION_MANIFEST_PATH, "w") as mf:
        json.dump(manifest_runs, mf, indent=2)


def clean_ablation_log():
    """Removes duplicate rows while preserving column headers and latest run metrics."""
    if not os.path.exists(ABLATION_LOG_PATH):
        return
    rows = []
    seen = set()
    with open(ABLATION_LOG_PATH, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for r in reader:
            if not r:
                continue
            key = tuple(r)
            if key not in seen:
                seen.add(key)
                rows.append(r)
    with open(ABLATION_LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        if header:
            writer.writerow(header)
        for r in rows:
            writer.writerow(r)
    print(f"Cleaned {ABLATION_LOG_PATH}: {len(rows)} unique benchmark rows preserved.")


def print_table():
    if not os.path.exists(ABLATION_LOG_PATH):
        print("No results logged yet.")
        return
    with open(ABLATION_LOG_PATH, "r") as f:
        for line in f:
            print(line.strip())


if __name__ == "__main__":
    print_table()
