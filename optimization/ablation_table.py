"""
optimization/ablation_table.py

Keeps a running log of every configuration you test, so the ablation
table builds itself incrementally instead of being reconstructed from
memory the night before the deadline. Every teammate calls log_result()
right after evaluating any model -- baseline or fancy.
"""

import csv
import numbers
import os

ABLATION_LOG_PATH = "optimization/ablation_results.csv"
COLUMNS = ["configuration", "accuracy", "sensitivity", "params", "macs_estimate", "notes"]

def _fmt(x):
    return f"{x:.3f}" if isinstance(x, numbers.Real) else str(x)

def log_result(configuration, accuracy, sensitivity, params, macs_estimate, notes=""):
    file_exists = os.path.exists(ABLATION_LOG_PATH)
    with open(ABLATION_LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(COLUMNS)
        writer.writerow([configuration, accuracy, sensitivity, params, macs_estimate, notes])
    print(f"Logged: {configuration} -> acc={_fmt(accuracy)}, sens={_fmt(sensitivity)}")

def print_table():
    if not os.path.exists(ABLATION_LOG_PATH):
        print("No results logged yet.")
        return
    with open(ABLATION_LOG_PATH, "r") as f:
        for line in f:
            print(line.strip())


if __name__ == "__main__":
    # Log your Week 1 baseline as the very first row -- replace with real numbers
    log_result(
        configuration="DWT + Random Forest (Week 1 baseline)",
        accuracy=0.0,
        sensitivity=0.0,
        params="N/A",
        macs_estimate="N/A",
        notes="Week 1 sanity-check baseline",
    )
    print_table()
