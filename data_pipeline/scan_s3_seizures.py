"""
data_pipeline/scan_s3_seizures.py
Fast concurrent scanner for SeizeIT2 (OpenNeuro ds005873) annotations.
Identifies which subjects and runs have clinical seizure events.
"""
import urllib.request
import csv
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from data_pipeline.download_seizeit2 import list_s3_files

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
                    seizures.append({
                        "key": key,
                        "onset": float(row.get("onset", 0)),
                        "duration": float(row.get("duration", 0)),
                        "eventType": evt,
                        "localization": row.get("localization", ""),
                    })
    except Exception as e:
        pass
    return key, seizures

def main():
    print("Listing all files in OpenNeuro ds005873...")
    all_files = list_s3_files("ds005873/")
    event_files = [k[0] for k in all_files if k[0].endswith("_events.tsv")]
    print(f"Found {len(event_files)} event files across dataset. Querying in parallel...")

    results = {}
    with ThreadPoolExecutor(max_workers=25) as executor:
        futures = {executor.submit(check_event_file, k): k for k in event_files}
        for future in as_completed(futures):
            key, szs = future.result()
            if szs:
                results[key] = szs

    print("\n" + "=" * 80)
    print("  SEIZEIT2 (OpenNeuro ds005873) CLINICAL SEIZURE INVENTORY")
    print("=" * 80)
    total_seizures = 0
    subjects_with_seizures = set()
    for key in sorted(results.keys()):
        szs = results[key]
        sub = key.split("/")[1]
        subjects_with_seizures.add(sub)
        total_seizures += len(szs)
        print(f"\n{key} ({len(szs)} seizures):")
        for s in szs:
            print(f"  Onset: {s['onset']:8.1f}s | Dur: {s['duration']:6.1f}s | Type: {s['eventType']:<20} | Loc: {s['localization']}")

    print("\n" + "-" * 80)
    print(f"Summary: Found {total_seizures} seizures across {len(subjects_with_seizures)} subjects: {sorted(subjects_with_seizures)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
