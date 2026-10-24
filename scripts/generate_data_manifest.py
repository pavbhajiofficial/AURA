"""
scripts/generate_data_manifest.py

Generates a verifiable clinical dataset manifest (data_manifest.json)
documenting every recording, patient, session, channel configuration,
duration, annotated seizure count, and SHA-256 integrity checksum.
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
        if os.path.exists(tsv_path):
            intervals = parse_bids_events(tsv_path)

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
            "num_seizures": len(intervals)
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
            "num_seizures": 1 if "chb01_04" in fname else 0
        })

    out_path = "data_manifest.json"
    with open(out_path, "w") as fp:
        json.dump(manifest, fp, indent=2)

    total_mb = sum(r["file_size_mb"] for r in manifest["recordings"])
    total_sz = sum(r["num_seizures"] for r in manifest["recordings"])
    print(f"Manifest written to '{out_path}': {len(manifest['recordings'])} recordings ({total_mb:.2f} MB total, {total_sz} seizures annotated).")


if __name__ == "__main__":
    main()
