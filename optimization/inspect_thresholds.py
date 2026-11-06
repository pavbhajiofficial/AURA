import json
import numpy as np

with open("optimization/patient_calibrated_results.json") as f:
    d = json.load(f)

print("=== Matched FAR Benchmark ===")
froc = d["matched_far_benchmark"]
for m, b_dict in froc.items():
    print(f"\nModel: {m}")
    for b, pt in b_dict.items():
        th = pt.get("threshold", "N/A")
        print(f"  Budget {b}: FAR={pt['achieved_far_24h']:.2f}, Hits={pt['discrete_hits']}/14, Sens={pt['discrete_sensitivity_pct']:.1f}%, Thresh={th}")

print("\n=== Per Patient Disparity ===")
disp = d.get("per_patient_disparity", {})
for p, p_info in disp.items():
    print(f"Patient {p}:")
    for k, v in p_info.items():
        print(f"  {k}: {v}")
