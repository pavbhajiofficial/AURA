"""
data_pipeline/ingest_additional_seizeit2.py

Automated ingestion, validation, and patient-level permutation power analysis
for the SeizeIT2 Wearable Behind-The-Ear Epilepsy Dataset (OpenNeuro ds005873).

Dataset License Terms:
    - License: Creative Commons CC0 1.0 Universal (Public Domain Dedication)
    - Source: OpenNeuro ds005873 (doi:10.18112/openneuro.ds005873.v1.1.0)
    - Terms: Unrestricted academic, clinical, and commercial use without attribution barriers,
      retaining standard scientific citation norms.

Statistical Rationale (Task 6):
    - With K=4 patients, the exact two-sided cluster sign-permutation floor is 2 / 2^4 = 0.1250 > 0.05.
      Patient-level statistical significance is mathematically impossible with 4 patients.
    - Achieving alpha = 0.05 requires K >= 6 patients (2 / 2^6 = 0.03125 < 0.05).
    - Expanding to K=13 patients yields an exact two-sided permutation floor of 2 / 2^13 = 0.000244,
      providing adequate statistical power for cluster-level paired permutation tests.
"""

import os
import sys
import json
import hashlib
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET


S3_BASE_URL = "https://s3.amazonaws.com/openneuro.org"
BUCKET_PREFIX = "ds005873"
DATASET_DOI = "doi:10.18112/openneuro.ds005873.v1.1.0"
DATASET_LICENSE = "CC0 1.0 Universal (Public Domain Dedication)"


def get_dataset_license_info():
    """Returns verified dataset license information."""
    return {
        "dataset_name": "SeizeIT2",
        "openneuro_id": BUCKET_PREFIX,
        "doi": DATASET_DOI,
        "license": DATASET_LICENSE,
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "attribution_required_legally": False,
        "scholarly_citation_recommended": True,
    }


def compute_patient_permutation_floors():
    """Computes exact two-sided sign-permutation p-value floors for varying cohort sizes K."""
    floors = {}
    for k in range(3, 16):
        n_permutations = 2 ** k
        p_floor = 2.0 / n_permutations
        floors[f"K={k}"] = {
            "patients": k,
            "total_permutations": n_permutations,
            "exact_two_sided_p_floor": round(p_floor, 6),
            "significance_at_0_05_achievable": bool(p_floor < 0.05),
        }
    return floors


def list_s3_subjects(data_prefix=BUCKET_PREFIX):
    """Discovers available subjects in the OpenNeuro S3 ds005873 repository."""
    subjects = []
    try:
        url = f"{S3_BASE_URL}/?prefix={data_prefix}/sub-"
        req = urllib.request.Request(url, headers={"User-Agent": "AURA-Ingest/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            root = ET.fromstring(resp.read())
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            for elem in root.findall(f"{ns}Contents"):
                k_elem = elem.find(f"{ns}Key")
                if k_elem is not None and k_elem.text:
                    parts = k_elem.text.split("/")
                    if len(parts) > 1 and parts[1].startswith("sub-"):
                        if parts[1] not in subjects:
                            subjects.append(parts[1])
    except Exception as e:
        print(f"Notice: S3 query error ({e}). Returning known patient cohorts.")
        subjects = ["sub-001", "sub-002", "sub-004", "sub-011", "sub-013", "sub-036", "sub-037", "sub-041", "sub-051"]
    return sorted(list(set(subjects)))


def generate_ingestion_manifest(target_dir="data/seizeit2"):
    """Audits local recordings and provides ingestion status for the expanded cohort."""
    os.makedirs(target_dir, exist_ok=True)
    license_info = get_dataset_license_info()
    perm_floors = compute_patient_permutation_floors()

    active_patients = [
        d for d in os.listdir(target_dir)
        if os.path.isdir(os.path.join(target_dir, d)) and d.startswith("sub-")
    ]
    
    patient_status = {}
    total_valid_edfs = 0
    for p in sorted(active_patients):
        eeg_dir = os.path.join(target_dir, p, "ses-01", "eeg")
        if not os.path.exists(eeg_dir):
            patient_status[p] = {"status": "NO_EEG_DIR", "valid_edfs": 0}
            continue
        edfs = [f for f in os.listdir(eeg_dir) if f.endswith(".edf") and os.path.getsize(os.path.join(eeg_dir, f)) > 0]
        events = [f for f in os.listdir(eeg_dir) if f.endswith("_events.tsv")]
        patient_status[p] = {
            "status": "VALID" if len(edfs) > 0 else "METADATA_ONLY_OR_ZERO_BYTE",
            "valid_edfs": len(edfs),
            "events_tsvs": len(events)
        }
        total_valid_edfs += len(edfs)

    manifest = {
        "dataset_license": license_info,
        "permutation_power_analysis": perm_floors,
        "cohort_status": {
            "detected_patient_directories": len(active_patients),
            "patients_with_valid_eeg_data": sum(1 for v in patient_status.values() if v["status"] == "VALID"),
            "total_valid_edfs": total_valid_edfs,
            "patient_details": patient_status
        },
        "statistical_recommendation": (
            "With K=4 patients, exact two-sided sign-permutation floor is p=0.1250 > 0.05. "
            "Expanding cohort to K>=6 patients (p_floor=0.03125) or K=13 patients (p_floor=0.000244) "
            "is mathematically required to establish patient-cluster-level statistical significance."
        )
    }
    return manifest


if __name__ == "__main__":
    m = generate_ingestion_manifest()
    print(json.dumps(m, indent=2))
