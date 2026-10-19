import sys
import os
sys.path.append("data_pipeline")

import numpy as np
import mne
from windowing import load_edf
from features import dwt_features_sequential, fit_normalizer, apply_normalizer

def generate():
    data, sfreq, picks = load_edf("data/chb01/chb01_03.edf", channel_mode="bte")
    sig = data[0] * 1e6  # Convert to uV

    # Normal windows: around t=100s, 200s, 300s
    w_norm0 = sig[int(100*sfreq):int(104*sfreq)]
    w_norm1 = sig[int(200*sfreq):int(204*sfreq)]
    w_norm2 = sig[int(300*sfreq):int(304*sfreq)]

    # Ictal windows: around t=3000s, 3005s, 3010s (seizure at 2996-3036s)
    w_sz0 = sig[int(3000*sfreq):int(3004*sfreq)]
    w_sz1 = sig[int(3005*sfreq):int(3009*sfreq)]
    w_sz2 = sig[int(3010*sfreq):int(3014*sfreq)]

    samples = [
        ("Normal_EEG_Window_0", 0, float(np.mean(w_norm0**2)), w_norm0),
        ("Normal_EEG_Window_1", 0, float(np.mean(w_norm1**2)), w_norm1),
        ("Normal_EEG_Window_2", 0, float(np.mean(w_norm2**2)), w_norm2),
        ("Ictal_Seizure_Window_3000", 1, float(np.mean(w_sz0**2)), w_sz0),
        ("Ictal_Seizure_Window_3005", 1, float(np.mean(w_sz1**2)), w_sz1),
        ("Ictal_Seizure_Window_3010", 1, float(np.mean(w_sz2**2)), w_sz2),
    ]

    all_feats = [dwt_features_sequential(s[3], finest_first=True) for s in samples]
    m, s_std = fit_normalizer(np.array(all_feats[:3]))
    norm_feats = apply_normalizer(np.array(all_feats), m, s_std)

    out_path = "firmware/aura_edge_inference/benchmark_windows.h"
    with open(out_path, "w") as f:
        f.write("// Clinical EEG benchmark test windows with real raw biopotentials (uV scale)\n")
        f.write("// Recorded from CHB-MIT Pediatric Patient 1 Proximal BTE Scalp Electrode (T7-P7)\n")
        f.write("#pragma once\n\n")
        f.write("struct BenchmarkWindow {\n")
        f.write("  const char* label;\n")
        f.write("  int true_class;\n")
        f.write("  float energy;\n")
        f.write("  float raw_samples[1024];\n")
        f.write("  float raw_features[5][4];\n")
        f.write("  float features[5][4];\n")
        f.write("};\n\n")
        f.write("const BenchmarkWindow BENCHMARK_SAMPLES[6] = {\n")
        for idx, (lbl, tc, en, raw) in enumerate(samples):
            rf = all_feats[idx]
            nf = norm_feats[idx]
            f.write(f'  {{"{lbl}", {tc}, {en:.1f}f,\n   {{\n    ')
            for i, val in enumerate(raw):
                f.write(f"{val:.2f}f" + (", " if i < 1023 else "},\n"))
                if (i + 1) % 12 == 0 and i < 1023:
                    f.write("\n    ")
            f.write("   {\n")
            for t in range(5):
                f.write("    {" + ", ".join(f"{rf[t][k]:.6e}f" for k in range(4)) + "},\n")
            f.write("   },\n   {\n")
            for t in range(5):
                f.write("    {" + ", ".join(f"{nf[t][k]:.6f}f" for k in range(4)) + "},\n")
            f.write("   }\n  },\n")
        f.write("};\n")
    print(f"Successfully generated {out_path} with 6 raw EEG windows (1024 samples each in uV).")

if __name__ == "__main__":
    generate()
