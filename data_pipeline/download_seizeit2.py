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
import xml.etree.ElementTree as ET


S3_BASE_URL = "https://s3.amazonaws.com/openneuro.org"
BUCKET_PREFIX = "ds005873"


def list_s3_files(prefix):
    """Lists file keys in OpenNeuro S3 bucket matching prefix."""
    url = f"{S3_BASE_URL}/?prefix={prefix}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AURA-Downloader/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_data = resp.read()
            root = ET.fromstring(xml_data)
            keys = []
            for elem in root.findall("{http://s3.amazonaws.com/doc/2006-03-01/}Contents"):
                key_elem = elem.find("{http://s3.amazonaws.com/doc/2006-03-01/}Key")
                size_elem = elem.find("{http://s3.amazonaws.com/doc/2006-03-01/}Size")
                if key_elem is not None and key_elem.text:
                    size = int(size_elem.text) if size_elem is not None else 0
                    keys.append((key_elem.text, size))
            return keys
    except Exception as e:
        print(f"Error querying OpenNeuro S3: {e}")
        return []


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SeizeIT2 Behind-The-Ear EEG from OpenNeuro ds005873")
    parser.add_argument("--subjects", nargs="+", default=["sub-001"], help="Subject IDs to download (e.g. sub-001 sub-002)")
    parser.add_argument("--data_dir", type=str, default="data/seizeit2", help="Destination root directory")
    parser.add_argument("--max_runs", type=int, default=2, help="Max EEG runs per subject to download")
    args = parser.parse_args()

    for sub in args.subjects:
        download_subject(sub, args.data_dir, max_runs=args.max_runs)
