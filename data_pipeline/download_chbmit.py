"""
data_pipeline/download_chbmit.py

Downloads specific patient records from the PhysioNet CHB-MIT Scalp EEG Database.
Database: https://physionet.org/content/chbmit/1.0.0/
Allows selecting specific patients (e.g. chb01, chb02, chb03) and specific files
to build multi-patient leave-one-patient-out (LOPO) validation datasets.
"""

import os
import re
import urllib.request
import argparse

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"

def get_seizure_files_for_patient(patient_id):
    """Fetches summary text and returns list of EDF filenames that contain seizures."""
    summary_url = f"{BASE_URL}/{patient_id}/{patient_id}-summary.txt"
    try:
        req = urllib.request.urlopen(summary_url, timeout=15)
        text = req.read().decode("utf-8")
    except Exception as e:
        print(f"Error fetching summary for {patient_id}: {e}")
        return [], ""

    seizure_files = []
    blocks = text.split("File Name:")
    for b in blocks[1:]:
        lines = b.strip().split("\n")
        fname = lines[0].strip()
        num_sz = re.search(r"Number of Seizures in File:\s*(\d+)", b)
        if num_sz and int(num_sz.group(1)) > 0:
            seizure_files.append(fname)
    return seizure_files, text


def download_file(url, target_path):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path):
        print(f"  Already exists: {target_path}")
        return True
    print(f"  Downloading: {url} -> {target_path}...")
    try:
        def progress(count, block_size, total_size):
            pct = int(count * block_size * 100 / max(total_size, 1))
            if pct % 20 == 0:
                print(f"    ... {pct}% ({count * block_size // 1024} KB)", end="\r")
        urllib.request.urlretrieve(url, target_path, reporthook=progress)
        print(f"\n  Done: {target_path} ({os.path.getsize(target_path)} bytes)")
        return True
    except Exception as e:
        print(f"\n  Failed downloading {url}: {e}")
        if os.path.exists(target_path):
            os.remove(target_path)
        return False


def download_patient(patient_id, data_dir="data", seizure_only=True, max_files=2):
    """Downloads summary and EDF files for a given patient."""
    pat_dir = os.path.join(data_dir, patient_id)
    os.makedirs(pat_dir, exist_ok=True)
    summary_path = os.path.join(pat_dir, f"{patient_id}-summary.txt")

    seizure_files, summary_text = get_seizure_files_for_patient(patient_id)
    if not summary_text:
        return []

    with open(summary_path, "w") as f:
        f.write(summary_text)
    print(f"Saved summary: {summary_path}")
    print(f"Found {len(seizure_files)} seizure recordings for {patient_id}: {seizure_files}")

    files_to_download = seizure_files[:max_files] if seizure_only else seizure_files
    downloaded = []
    for fname in files_to_download:
        url = f"{BASE_URL}/{patient_id}/{fname}"
        dst = os.path.join(pat_dir, fname)
        if download_file(url, dst):
            downloaded.append(dst)
    return downloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download CHB-MIT files for LOPO validation")
    parser.add_argument("--patients", nargs="+", default=["chb02"], help="Patient IDs to download (e.g. chb02 chb03)")
    parser.add_argument("--data_dir", default="data", help="Target data folder")
    parser.add_argument("--max_files", type=int, default=2, help="Max EDF files per patient")
    args = parser.parse_args()

    for p in args.patients:
        print(f"\n=== Processing Patient {p} ===")
        download_patient(p, data_dir=args.data_dir, max_files=args.max_files)
