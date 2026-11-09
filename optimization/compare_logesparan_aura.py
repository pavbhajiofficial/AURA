"""
optimization/compare_logesparan_aura.py

Performs rigorous statistical comparison and paired patient-clustered bootstrap analysis
between AURA E0 CUSUM Accumulator and the Logesparan et al. (IEEE TBME 2012) Prior Art Baseline.
"""

import json
import subprocess
import numpy as np
from scipy.stats import binomtest


def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def run_comparison():
    with open("optimization/logesparan_baseline_results.json") as f:
        log_data = json.load(f)
        log_or = log_data["logesparan_or_voting"]
        log_and = log_data["logesparan_and_voting"]
        log_caught = log_or["caught_map"]

    with open("optimization/e0_e1_benchmark_report.json") as f:
        aura_data = json.load(f)
        details = aura_data["semiology"]["details"]
        aura_cusum = aura_data["e0_cusum"]
        aura_persist = aura_data["e0_persistence"]

    aura_caught = {d["seizure_id"]: d["e0_cusum_caught"] for d in details}

    print("=" * 90)
    print("  HEAD-TO-HEAD CLINICAL SEIZURE DETECTIONS: LOGESPARAN (2012) vs. AURA CUSUM")
    print("=" * 90)
    print(f"{'Seizure ID':<55} | {'Semiology':<15} | {'Logesparan':<10} | {'AURA CUSUM':<10}")
    print("-" * 90)

    for d in sorted(details, key=lambda x: x["seizure_id"]):
        sid = d["seizure_id"]
        semi = d["semiology"]
        l_hit = log_caught.get(sid, False)
        a_hit = d["e0_cusum_caught"]
        l_str = "HIT" if l_hit else "miss"
        a_str = "HIT" if a_hit else "miss"
        print(f"{sid:<55} | {semi:<15} | {l_str:<10} | {a_str:<10}")

    # Patient-clustered paired bootstrap (2,000 resamples)
    rng = np.random.default_rng(42)
    patients = ["sub-001", "sub-002", "sub-004", "sub-011"]

    pat_outcomes_aura = {p: [] for p in patients}
    pat_outcomes_log = {p: [] for p in patients}

    for d in details:
        sid = d["seizure_id"]
        p = d["patient"]
        pat_outcomes_aura[p].append(1 if d["e0_cusum_caught"] else 0)
        pat_outcomes_log[p].append(1 if log_caught.get(sid, False) else 0)

    delta_sens = []
    aura_sens_list = []
    log_sens_list = []

    for _ in range(2000):
        sample_p = rng.choice(patients, size=len(patients), replace=True)
        a_h = sum(sum(pat_outcomes_aura[p]) for p in sample_p)
        l_h = sum(sum(pat_outcomes_log[p]) for p in sample_p)
        tot = sum(len(pat_outcomes_aura[p]) for p in sample_p)
        if tot > 0:
            a_s = (a_h / tot) * 100.0
            l_s = (l_h / tot) * 100.0
            aura_sens_list.append(a_s)
            log_sens_list.append(l_s)
            delta_sens.append(a_s - l_s)

    ci_diff_low = float(np.percentile(delta_sens, 2.5))
    ci_diff_high = float(np.percentile(delta_sens, 97.5))
    p_val_paired = float(np.mean(np.array(delta_sens) <= 0.0))

    # Exact McNemar / binomial Sign test on discordant pairs across all seizures
    b_aura_only = sum(1 for d in details if d["e0_cusum_caught"] and not log_caught.get(d["seizure_id"], False))
    c_log_only = sum(1 for d in details if not d["e0_cusum_caught"] and log_caught.get(d["seizure_id"], False))
    discordant = b_aura_only + c_log_only
    exact_mcnemar_p = float(binomtest(b_aura_only, n=discordant, p=0.5, alternative="two-sided").pvalue) if discordant > 0 else 1.0

    print("\n" + "=" * 90)
    print("  STATISTICAL COMPARISON & PAIRED BOOTSTRAP ANALYSIS")
    print("=" * 90)
    print(f"Logesparan (OR-Voting)  : {log_or['overall_sensitivity']:.1f}% ({log_or['caught_count']}/14) | FAR: {log_or['overall_fa_24h']:.2f}/24h | 95% CI: [{np.percentile(log_sens_list, 2.5):.1f}%, {np.percentile(log_sens_list, 97.5):.1f}%]")
    print(f"Logesparan (AND-Voting) : {log_and['overall_sensitivity']:.1f}% ({log_and['caught_count']}/14) | FAR: {log_and['overall_fa_24h']:.2f}/24h")
    print(f"AURA E0 Persistence     : {aura_persist['sensitivity']:.1f}% ({aura_persist['caught_count']}/14) | FAR: {aura_persist['fa_24h']:.2f}/24h")
    print(f"AURA E0 CUSUM (Proposed): {aura_cusum['sensitivity']:.1f}% ({aura_cusum['caught_count']}/14) | FAR: {aura_cusum['fa_24h']:.2f}/24h | 95% CI: [{np.percentile(aura_sens_list, 2.5):.1f}%, {np.percentile(aura_sens_list, 97.5):.1f}%]")
    print("-" * 90)
    print(f"Paired Sensitivity Gain (AURA CUSUM - Logesparan): {np.mean(delta_sens):+.1f}% (95% Bootstrap CI: [{ci_diff_low:+.1f}%, {ci_diff_high:+.1f}%])")
    print(f"Paired Bootstrap p = {p_val_paired:.4f} | Exact McNemar/Sign p = {exact_mcnemar_p:.4f} (b={b_aura_only}, c={c_log_only})")

    # Semiology breakdown comparison
    print("\n[Semiology Detection Breakdown]:")
    categories = ["Motor", "Non-Motor", "Impaired"]
    for cat in ["motor", "non_motor", "impaired"]:
        cat_seizures = [d for d in details if d["category"] == cat]
        tot = len(cat_seizures)
        l_caught = sum(1 for d in cat_seizures if log_caught.get(d["seizure_id"], False))
        a_caught = sum(1 for d in cat_seizures if d["e0_cusum_caught"])
        print(f"  - {cat.capitalize():<12}: Total={tot} | Logesparan={l_caught}/{tot} ({l_caught/max(1,tot)*100:4.1f}%) | AURA CUSUM={a_caught}/{tot} ({a_caught/max(1,tot)*100:4.1f}%)")

    # Save complete comparison JSON
    comparison_report = {
        "execution_metadata": {
            "harness_git_commit": get_git_commit(),
            "warmup_exclusion_sec": aura_data.get("execution_metadata", {}).get("warmup_exclusion_sec", 60.0),
            "archived_prior_json": "optimization/archive/prior_art_comparison_report_b6283de.json"
        },
        "logesparan_or": log_or,
        "logesparan_and": log_and,
        "aura_cusum": aura_cusum,
        "aura_persistence": aura_persist,
        "paired_analysis": {
            "mean_delta_sensitivity": float(np.mean(delta_sens)),
            "ci_95_delta_sensitivity": [ci_diff_low, ci_diff_high],
            "p_value_paired": p_val_paired,
            "exact_mcnemar_p_value": round(exact_mcnemar_p, 4),
            "exact_sign_test_p_value": round(exact_mcnemar_p, 4),
            "discordant_pairs": {"aura_only_b": b_aura_only, "logesparan_only_c": c_log_only},
            "overlapping_intervals": not (ci_diff_low > 0.0)
        }
    }
    with open("optimization/prior_art_comparison_report.json", "w") as fp:
        json.dump(comparison_report, fp, indent=2)
    print("\nSaved comparison report to optimization/prior_art_comparison_report.json")

if __name__ == "__main__":
    run_comparison()
