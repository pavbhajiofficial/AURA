"""
data_pipeline/scan_s3_seizures.py
Fast concurrent scanner for SeizeIT2 (OpenNeuro ds005873) annotations.
Identifies which subjects and runs have clinical seizure events.
"""
import urllib.request
import csv
import json
import argparse
from io import StringIO
from concurrent.futures import ThreadPoolExecutor
from data_pipeline.download_seizeit2 import list_s3_files


def fetch_dataset_metadata():
    url = "https://s3.amazonaws.com/openneuro.org/ds005873/dataset_description.json"
    req = urllib.request.Request(url, headers={"User-Agent": "AURA-Scanner/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def check_event_file(key):
    url = f"https://s3.amazonaws.com/openneuro.org/{key}"
    seizures = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AURA-Scanner/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            content = r.read().decode("utf-8", errors="ignore")
            reader = csv.DictReader(StringIO(content), delimiter="\t")
            for row in reader:
                evt = row.get("eventType", "")
                if evt and "sz" in evt.lower() and "bckg" not in evt.lower():
                    dur_raw = row.get("duration", "0")
                    try:
                        dur = float(dur_raw)
                    except (ValueError, TypeError):
                        dur = 0.0
                    seizures.append({
                        "key": key,
                        "onset": float(row.get("onset", 0)),
                        "duration": dur,
                        "eventType": evt,
                        "localization": row.get("localization", ""),
                    })
    except Exception:
        pass
    return key, seizures


def main():
    parser = argparse.ArgumentParser(description="Scan OpenNeuro ds005873 (SeizeIT2) seizures and file sizes")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    desc = fetch_dataset_metadata()
    print(f"Dataset: {desc.get('Name')} | DOI: {desc.get('DatasetDOI')} | License: {desc.get('License')}")

    print("Listing all files in OpenNeuro ds005873...")
    all_files = list_s3_files("ds005873/")
    size_map = dict(all_files)
    event_files = [k for k, _ in all_files if k.endswith("_events.tsv")]
    print(f"Found {len(event_files)} event files across dataset. Querying in parallel...")

    results = {}
    with ThreadPoolExecutor(max_workers=25) as executor:
        for key, szs in executor.map(check_event_file, event_files):
            results[key] = szs

    print("\n" + "=" * 80)
    print("  SEIZEIT2 (OpenNeuro ds005873) PER-SUBJECT INVENTORY")
    print("=" * 80)

    subjects = {}
    for key in sorted(results.keys()):
        szs = results[key]
        parts = key.split("/")
        if len(parts) < 2 or not parts[1].startswith("sub-"):
            continue
        sub = parts[1]
        edf_key = key.replace("_events.tsv", "_eeg.edf")
        mov_key = key.replace("_eeg_events.tsv", "_mov.edf").replace("_events.tsv", "_mov.edf").replace("/eeg/", "/mov/")
        edf_bytes = size_map.get(edf_key, 0)
        mov_bytes = size_map.get(mov_key, 0)
        entry = subjects.setdefault(sub, {
            "total_runs": 0,
            "seizure_runs": 0,
            "total_seizures": 0,
            "total_eeg_mb": 0.0,
            "total_mov_mb": 0.0,
            "runs": [],
        })
        entry["total_runs"] += 1
        entry["total_eeg_mb"] = round(entry["total_eeg_mb"] + edf_bytes / 1e6, 2)
        entry["total_mov_mb"] = round(entry["total_mov_mb"] + mov_bytes / 1e6, 2)
        if szs:
            entry["seizure_runs"] += 1
            entry["total_seizures"] += len(szs)
        entry["runs"].append({
            "events_key": key,
            "eeg_key": edf_key,
            "eeg_mb": round(edf_bytes / 1e6, 2),
            "mov_key": mov_key if mov_bytes > 0 else None,
            "mov_mb": round(mov_bytes / 1e6, 2),
            "seizures": szs,
        })

    sz_subs = [s for s, d in sorted(subjects.items()) if d["total_seizures"] > 0]
    total_sz = sum(subjects[s]["total_seizures"] for s in sz_subs)
    for sub in sz_subs[:30]:
        d = subjects[sub]
        print(
            f"  {sub}: runs={d['total_runs']:2d} | sz_runs={d['seizure_runs']:2d} | "
            f"sz={d['total_seizures']:2d} | eeg_mb={d['total_eeg_mb']:6.1f} | mov_mb={d['total_mov_mb']:6.1f}"
        )

    print("\n" + "-" * 80)
    print(f"Summary: {total_sz} seizures across {len(sz_subs)} seizure-bearing subjects (of {len(subjects)} total subjects)")
    print("=" * 80)

    if args.out:
        payload = {
            "dataset_description": desc,
            "total_subjects_discovered": len(subjects),
            "seizure_bearing_subjects": sz_subs,
            "total_seizures": total_sz,
            "subjects": subjects,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved inventory to {args.out}")


if __name__ == "__main__":
    main()

