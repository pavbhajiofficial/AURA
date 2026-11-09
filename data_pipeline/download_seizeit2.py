"""
data_pipeline/download_seizeit2.py

Downloader for SeizeIT2 Wearable Behind-The-Ear Epilepsy Dataset (OpenNeuro ds005873).
Fetches recordings and BIDS annotations directly via public S3 HTTPS endpoints without
requiring AWS credentials or the AWS CLI.

Usage:
    python data_pipeline/download_seizeit2.py --subjects sub-001 sub-002 --data_dir data/seizeit2
"""

import os
import sys
import argparse
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET


S3_BASE_URL = "https://s3.amazonaws.com/openneuro.org"
BUCKET_PREFIX = "ds005873"


def list_s3_files(prefix):
    """Lists all file keys in OpenNeuro S3 bucket matching prefix, paginating across IsTruncated/NextMarker."""
    keys = []
    marker = None
    encoded_prefix = urllib.parse.quote(prefix, safe="/")
    try:
        while True:
            url = f"{S3_BASE_URL}/?prefix={encoded_prefix}"
            if marker:
                url += f"&marker={urllib.parse.quote(marker, safe='')}"
            req = urllib.request.Request(url, headers={"User-Agent": "AURA-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_data = resp.read()
                root = ET.fromstring(xml_data)
                ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
                page_last_key = None
                for elem in root.findall(f"{ns}Contents"):
                    key_elem = elem.find(f"{ns}Key")
                    size_elem = elem.find(f"{ns}Size")
                    if key_elem is not None and key_elem.text:
                        size = int(size_elem.text) if (size_elem is not None and size_elem.text) else 0
                        keys.append((key_elem.text, size))
                        page_last_key = key_elem.text

                trunc_elem = root.find(f"{ns}IsTruncated")
                is_truncated = (
                    trunc_elem is not None
                    and (trunc_elem.text or "").strip().lower() == "true"
                )
                if not is_truncated:
                    break

                next_marker_elem = root.find(f"{ns}NextMarker")
                next_marker = (
                    next_marker_elem.text
                    if (next_marker_elem is not None and next_marker_elem.text)
                    else page_last_key
                )
                if not next_marker or next_marker == marker:
                    break
                marker = next_marker
        return keys
    except Exception as e:
        print(f"Error querying OpenNeuro S3: {e}")
        return keys if keys else []


def download_file(s3_key, local_path):
    """Downloads a single file from OpenNeuro S3 with progress display."""
    url = f"{S3_BASE_URL}/{s3_key}"
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        print(f"  Already downloaded: {os.path.basename(local_path)}")
        return True

    print(f"  Downloading: {s3_key} -> {local_path} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AURA-Downloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(local_path, "wb") as f:
            total_size = int(resp.headers.get("content-length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = (downloaded / total_size) * 100
                    mb = downloaded / (1024 * 1024)
                    tot_mb = total_size / (1024 * 1024)
                    sys.stdout.write(f"\r    {mb:.1f}/{tot_mb:.1f} MB ({pct:.1f}%)")
                    sys.stdout.flush()
            sys.stdout.write("\n")
        return True
    except Exception as e:
        print(f"\n  Failed downloading {url}: {e}")
        if os.path.exists(local_path):
            os.remove(local_path)
        return False


def download_subject(sub_id, output_dir, max_runs=2):
    """
    Downloads BTE EEG and event files for a given subject (e.g. sub-001).
    Excludes large peripheral sensor modalities (ECG, EMG, accelerometry) to minimize bandwidth.
    """
    print(f"\nDownloading SeizeIT2 Subject {sub_id} into {output_dir}...")
    prefix = f"{BUCKET_PREFIX}/{sub_id}/"
    files = list_s3_files(prefix)
    if not files:
        print(f"  No files found for {sub_id}. Check subject identifier.")
        return False

    # Filter for EEG files and events
    eeg_and_events = [
        (k, sz) for k, sz in files
        if ("/eeg/" in k or k.endswith("_events.tsv") or k.endswith("_eeg.json") or k.endswith("_eeg.edf"))
        and not ("/ecg/" in k or "/emg/" in k or "/motion/" in k)
    ]

    print(f"  Found {len(eeg_and_events)} EEG and event file(s).")
    downloaded_runs = 0
    for key, size in eeg_and_events:
        rel_path = key[len(BUCKET_PREFIX) + 1:]  # strip ds005873/
        dest_path = os.path.join(output_dir, rel_path)
        if key.endswith(".edf") and downloaded_runs >= max_runs:
            continue
        success = download_file(key, dest_path)
        if success and key.endswith(".edf"):
            downloaded_runs += 1

    return True


def discover_all_subjects():
    """
    Discovers all patient subject folders present in OpenNeuro ds005873 via S3 (paginated).
    Returns sorted list of subject IDs: ['sub-001', 'sub-002', ...].
    """
    print(f"Discovering all clinical subjects in OpenNeuro {BUCKET_PREFIX} (paginated S3 listing)...")
    files = list_s3_files(f"{BUCKET_PREFIX}/")
    subjects = set()
    edf_files = []
    total_bytes = 0
    for k, sz in files:
        total_bytes += sz
        if k.endswith(".edf"):
            edf_files.append((k, sz))
        parts = k.split("/")
        if len(parts) > 1 and parts[1].startswith("sub-"):
            subjects.add(parts[1])
    sorted_subs = sorted(list(subjects))
    edf_bytes = sum(sz for _, sz in edf_files)
    print(
        f"Discovered {len(sorted_subs)} subjects, {len(files):,} objects ({total_bytes / 1e9:.2f} GB), "
        f"{len(edf_files):,} .edf files ({edf_bytes / 1e9:.2f} GB) in {BUCKET_PREFIX}."
    )
    return sorted_subs


def generate_patient_split_manifest(subject_list, train_ratio=0.60, val_ratio=0.20, seed=42):
    """
    Partitions subjects strictly by patient ID into Train, Validation, and Test cohorts.
    Guarantees zero patient leakage.
    """
    rng = np.random.RandomState(seed)
    subs = np.array(sorted(subject_list))
    rng.shuffle(subs)

    n_tot = len(subs)
    n_tr = int(n_tot * train_ratio)
    n_va = int(n_tot * val_ratio)

    tr_subs = sorted(subs[:n_tr].tolist())
    va_subs = sorted(subs[n_tr:n_tr + n_va].tolist())
    te_subs = sorted(subs[n_tr + n_va:].tolist())

    manifest = {
        "dataset": "SeizeIT2 (OpenNeuro ds005873)",
        "split_method": "Patient-Strict Split (Zero Patient Leakage)",
        "train_patients": tr_subs,
        "val_patients": va_subs,
        "test_patients": te_subs,
        "counts": {
            "total": n_tot,
            "train": len(tr_subs),
            "val": len(va_subs),
            "test": len(te_subs)
        }
    }
    return manifest


if __name__ == "__main__":
    import json
    import numpy as np

    parser = argparse.ArgumentParser(description="Download & Partition SeizeIT2 Behind-The-Ear EEG from OpenNeuro ds005873")
    parser.add_argument("--subjects", nargs="+", default=None, help="Subject IDs to download (e.g. sub-001 sub-002)")
    parser.add_argument("--discover", action="store_true", help="Discover all subjects available on OpenNeuro S3")
    parser.add_argument("--download_all", action="store_true", help="Download all discovered subjects")
    parser.add_argument("--split_manifest", type=str, default=None, help="Path to save patient-strict train/val/test split manifest")
    parser.add_argument("--data_dir", type=str, default="data/seizeit2", help="Destination root directory")
    parser.add_argument("--max_runs", type=int, default=2, help="Max EEG runs per subject to download")
    args = parser.parse_args()

    target_subjects = args.subjects

    if args.discover or args.download_all:
        discovered = discover_all_subjects()
        if args.split_manifest:
            manifest = generate_patient_split_manifest(discovered)
            with open(args.split_manifest, "w") as fp:
                json.dump(manifest, fp, indent=2)
            print(f"Patient split manifest saved to: {args.split_manifest}")
            print(f"  Train: {manifest['counts']['train']} patients | Val: {manifest['counts']['val']} patients | Test: {manifest['counts']['test']} patients")

        if args.download_all:
            target_subjects = discovered

    if target_subjects:
        for sub in target_subjects:
            download_subject(sub, args.data_dir, max_runs=args.max_runs)
    elif not args.discover:
        # Default behavior: download sub-001
        download_subject("sub-001", args.data_dir, max_runs=args.max_runs)
