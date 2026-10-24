"""
scripts/generate_data_manifest.py

Generates a verifiable clinical dataset manifest (data_manifest.json)
documenting every recording, patient, session, channel configuration,
duration, annotated seizure count, masked impedance events, and SHA-256 integrity checksum.

Documents both:
  1. Bundled raw EDF files (packaged for < 500 MB evaluation archive limit).
  2. Full precomputed 7-run feature dataset (400,128 windows, 14 clinical seizures, 111.2 hours).
"""

import os
import sys
import glob
import json
import hashlib

sys.path.insert(0, os.path.abspath("data_pipeline"))
from simple_edf import SimpleEDFReader
from seizeit2_loader import parse_bids_events


def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("Generating comprehensive dataset manifest...")
    manifest = {
        "dataset_name": "SeizeIT2 Wearable Behind-the-Ear & CHB-MIT Scalp Proxy",
        "description": "Clinical biopotential recordings used for AURA validation and benchmarking",
        "dataset_summary": {
            "evaluation_package_constraints": "Enforces strict < 500 MB distribution archive limit.",
            "recordings_bundled_on_disk": {
                "eeg_recordings": 4,
                "accelerometry_recordings": 2,
                "total_clinical_seizures_on_disk": 5,
                "total_masked_impd_events_on_disk": 5,
                "notes": (
                    "Bundled raw EDF files cover sub-001 (run-02: 0 seizures), sub-002 (run-01: 2 seizures; run-02: 2 seizures), "
                    "and sub-011 (run-02: 1 seizure). 5 impedance-check events ('impd') in sub-011 are masked non-seizures."
                )
            },
            "precomputed_feature_set": {
                "total_recordings": 7,
                "total_patients": 4,
                "patient_ids": ["sub-001", "sub-002", "sub-004", "sub-011"],
                "total_windows": 400128,
                "total_hours": 111.15,
                "total_unique_clinical_seizures": 14,
                "download_script": "python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002 sub-004 sub-011"
            }
        },
        "recordings": []
    }

    # 1. SeizeIT2 recordings
    edf_files = sorted(glob.glob("data/seizeit2/**/*.edf", recursive=True))
    for edf in edf_files:
        rel_path = os.path.normpath(edf).replace("\\", "/")
        fname = os.path.basename(edf)
        parts = fname.split("_")
        pid = parts[0] if len(parts) > 0 else "unknown"
        ses = parts[1] if len(parts) > 1 else "ses-01"
        modality = "eeg" if "_eeg.edf" in fname else ("mov" if "_mov.edf" in fname else "other")

        tsv_path = edf.replace("_eeg.edf", "_events.tsv").replace("_mov.edf", "_events.tsv")
        intervals = []
        masked_intervals = []
        if os.path.exists(tsv_path):
            intervals, masked_intervals = parse_bids_events(tsv_path, return_masked=True)

        try:
            r = SimpleEDFReader(edf)
            chs = r.ch_names
            fs = float(r.get_sampling_rate())
            dur = float(r.num_records * r.record_duration)
        except Exception as e:
            print(f"Error reading {edf}: {e}")
            chs, fs, dur = [], 0.0, 0.0

        sha256 = compute_sha256(edf)
        manifest["recordings"].append({
            "path": rel_path,
            "filename": fname,
            "patient_id": pid,
            "session_id": ses,
            "modality": modality,
            "channels": chs,
            "sampling_rate_hz": fs,
            "duration_sec": dur,
            "duration_hours": round(dur / 3600.0, 2),
            "file_size_bytes": os.path.getsize(edf),
            "file_size_mb": round(os.path.getsize(edf) / (1024 * 1024.0), 2),
            "sha256": sha256,
            "seizure_intervals": intervals,
            "num_seizures": len(intervals),
            "masked_intervals": masked_intervals,
            "num_masked_events": len(masked_intervals)
        })

    # 2. CHB-MIT fallback recordings
    chb_files = sorted(glob.glob("data/chb01/*.edf"))
    for edf in chb_files:
        rel_path = os.path.normpath(edf).replace("\\", "/")
        fname = os.path.basename(edf)
        try:
            r = SimpleEDFReader(edf)
            chs = r.ch_names
            fs = float(r.get_sampling_rate())
            dur = float(r.num_records * r.record_duration)
        except Exception as e:
            print(f"Error reading {edf}: {e}")
            chs, fs, dur = [], 0.0, 0.0

        sha256 = compute_sha256(edf)
        manifest["recordings"].append({
            "path": rel_path,
            "filename": fname,
            "patient_id": "chb01",
            "session_id": "scalp_proxy",
            "modality": "eeg",
            "channels": chs,
            "sampling_rate_hz": fs,
            "duration_sec": dur,
            "duration_hours": round(dur / 3600.0, 2),
            "file_size_bytes": os.path.getsize(edf),
            "file_size_mb": round(os.path.getsize(edf) / (1024 * 1024.0), 2),
            "sha256": sha256,
            "seizure_intervals": [[2996.0, 3036.0]] if fname == "chb01_03.edf" else ([[1467.0, 1494.0]] if fname == "chb01_04.edf" else ([[1732.0, 1772.0]] if fname == "chb01_15.edf" else [])),
            "num_seizures": 1 if fname in ["chb01_03.edf", "chb01_04.edf", "chb01_15.edf"] else 0,
            "masked_intervals": [],
            "num_masked_events": 0
        })

    out_file = "data_manifest.json"
    with open(out_file, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Data manifest successfully written to '{out_file}'.")


if __name__ == "__main__":
    main()
