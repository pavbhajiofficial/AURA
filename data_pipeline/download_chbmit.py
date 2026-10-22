"""
data_pipeline/download_chbmit.py

Downloads specific patient records from the PhysioNet CHB-MIT Scalp EEG Database.
Database: https://physionet.org/content/chbmit/1.0.0/

Key Improvements:
  1. Downloads BOTH seizure recordings and seizure-free background recordings
     (controlled via --background N, default 3). Background files are essential
     for clinical false-alarm rate (FAR / hr) validation.
  2. Free disk space check before downloading to prevent corrupt/truncated EDF files.
  3. Maps chb21 to chb01: PhysioNet records confirm chb21 is the same subject recorded
     1.5 years later. Grouping chb21 with chb01 prevents cross-patient leakage in LOPO.
"""

import os
import re
import shutil
import urllib.request
import argparse
import numpy as np

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"


def check_disk_space(target_dir, min_free_mb=500):
    """Verifies sufficient free disk space exists before initiating EDF downloads."""
    os.makedirs(target_dir, exist_ok=True)
    total, used, free = shutil.disk_usage(os.path.abspath(target_dir))
    free_mb = free / (1024 * 1024)
    if free_mb < min_free_mb:
        raise OSError(
            f"Insufficient disk space in '{target_dir}': {free_mb:.1f} MB free, "
            f"at least {min_free_mb} MB required for EDF downloads."
        )
    return free_mb


def get_patient_files(patient_id, data_dir="data"):
    """
    Fetches patient summary and parses both seizure files and background files.
    Returns (seizure_files, background_files, summary_text).
    """
    local_summary = os.path.join(data_dir, patient_id, f"{patient_id}-summary.txt")
    if os.path.exists(local_summary):
        with open(local_summary, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        summary_url = f"{BASE_URL}/{patient_id}/{patient_id}-summary.txt"
        try:
            req = urllib.request.Request(summary_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                text = r.read().decode("utf-8")
        except Exception as e:
            print(f"Error fetching summary for {patient_id}: {e}")
            return [], [], ""

    seizure_files = []
    background_files = []
    blocks = text.split("File Name:")
    for b in blocks[1:]:
        lines = b.strip().split("\n")
        fname = lines[0].strip()
        num_sz = re.search(r"Number of Seizures in File:\s*(\d+)", b)
        if num_sz:
            count = int(num_sz.group(1))
            if count > 0:
                seizure_files.append(fname)
            else:
                background_files.append(fname)

    return seizure_files, background_files, text


def download_file(url, target_path):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    if os.path.exists(target_path):
        size_mb = os.path.getsize(target_path) / (1024 * 1024)
        print(f"  Already exists: {target_path} ({size_mb:.1f} MB)")
        return True
    print(f"  Downloading: {url} -> {target_path}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as response, open(target_path, "wb") as out_file:
            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0
            block_size = 65536
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                downloaded += len(buffer)
                out_file.write(buffer)
                if total_size > 0:
                    pct = int(downloaded * 100 / total_size)
                    mb = downloaded / (1024 * 1024)
                    if pct % 20 == 0:
                        print(f"    ... {pct}% ({mb:.1f} MB)", end="\r", flush=True)
        size_mb = os.path.getsize(target_path) / (1024 * 1024)
        print(f"\n  Done: {target_path} ({size_mb:.1f} MB)", flush=True)
        return True
    except Exception as e:
        print(f"\n  Failed downloading {url}: {e}", flush=True)
        if os.path.exists(target_path):
            os.remove(target_path)
        return False


def download_patient(patient_id, data_dir="data", max_seizures=2, n_background=3, merge_chb21=True):
    """
    Downloads summary and EDF files for a given patient.
    If patient_id == 'chb21' and merge_chb21 is True, saves into data/chb01
    because chb21 is the same subject as chb01.
    """
    # CHB-MIT Subject Identity mapping: chb21 was recorded from chb01 subject
    effective_folder = patient_id
    if patient_id == "chb21" and merge_chb21:
        effective_folder = "chb01"
        print("Note: chb21 was recorded from the same subject as chb01 (1.5 years later). Merging into data/chb01/.")

    pat_dir = os.path.join(data_dir, effective_folder)
    os.makedirs(pat_dir, exist_ok=True)
    summary_path = os.path.join(pat_dir, f"{patient_id}-summary.txt")

    seizure_files, background_files, summary_text = get_patient_files(patient_id)
    if not summary_text:
        return []

    # Check free disk space before proceeding
    free_mb = check_disk_space(pat_dir, min_free_mb=300)
    print(f"Disk check OK: {free_mb:.0f} MB available in {pat_dir}")

    with open(summary_path, "w") as f:
        f.write(summary_text)
    print(f"Saved summary: {summary_path}")
    print(f"Found for {patient_id}: {len(seizure_files)} seizure files, {len(background_files)} background files.")

    files_to_download = []
    # Add seizure recordings
    if max_seizures > 0:
        files_to_download.extend(seizure_files[:max_seizures])
    # Add evenly-spaced background recordings for circadian false alarm characterization
    if n_background > 0 and background_files:
        if len(background_files) <= n_background:
            selected_bg = background_files
        else:
            # Evenly space background files across the entire monitoring session (day/night cycles)
            indices = np.linspace(0, len(background_files) - 1, n_background, dtype=int)
            selected_bg = [background_files[i] for i in indices]
        files_to_download.extend(selected_bg)

    print(f"Downloading {len(files_to_download)} files ({min(max_seizures, len(seizure_files))} seizure, {min(n_background, len(background_files))} background)...")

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
    parser.add_argument("--max_files", type=int, default=2, help="Max seizure EDF files per patient")
    parser.add_argument("--background", type=int, default=3, help="Number of seizure-free background EDF files per patient")
    parser.add_argument("--seizure_only", action="store_true", help="Download seizure-only files (0 background)")
    parser.add_argument("--no_merge_chb21", action="store_true", help="Keep chb21 in its own folder instead of chb01")
    args = parser.parse_args()

    bg_count = 0 if args.seizure_only else args.background

    for p in args.patients:
        print(f"\n=== Processing Patient {p} ===")
        download_patient(
            p,
            data_dir=args.data_dir,
            max_seizures=args.max_files,
            n_background=bg_count,
            merge_chb21=not args.no_merge_chb21
        )
