"""
scripts/package_evaluation.py

Automated packaging and compression utility for AURA model evaluation:
1. Bundles all source code, models, features, firmware, tests, and clinical data.
2. Filters out git history, python cache artifacts, and temporary logs.
3. Produces a self-contained, reproducible distribution archive:
     dist/AURA_evaluation_package.zip
4. Enforces strict compliance with submission and evaluation upload limits (< 500 MB).
5. Computes SHA256 integrity checksum.
"""

import os
import sys
import zipfile
import hashlib
import tempfile
import subprocess

MAX_ALLOWED_MB = 500.0
OUTPUT_DIR = "dist"
ARCHIVE_NAME = "AURA_evaluation_package.zip"

EXCLUDE_PATTERNS = [
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "dist",
    "*.pyc",
    "*.pyo",
    "*.log",
    ".DS_Store"
]

CRITICAL_FILES = [
    "run_ablation_matrix.py",
    "README.md",
    "classifier/temporal_model.py",
    "classifier/fastgrnn_model.py",
    "classifier/compressed_fastgrnn.py",
    "data_pipeline/seizure_evolution_features.py",
    "data_pipeline/features.py",
    "data_pipeline/features_out/X_seq.npy",
    "data_pipeline/features_out/y.npy",
    "data_pipeline/features_out/groups.npy",
    "data_pipeline/features_out/norm_stats.npz",
    "data_pipeline/features_out/multi_patient_data.npy",
    "firmware/aura_edge_inference/aura_pipeline.h",
    "firmware/aura_edge_inference/fastgrnn_weights.h",
    "optimization/evidence_accumulator.py",
    "optimization/train_temporal_ad8232_model.py",
    "optimization/benchmark_alternatives.py",
    "optimization/benchmark_compressed_model.py",
    "optimization/system_power_model.py",
    "data/seizeit2/sub-002/ses-01/eeg/sub-002_ses-01_task-szMonitoring_run-01_eeg.edf",
    "tests/test_temporal_model_and_evidence.py",
    "tests/test_compressed_fastgrnn.py",
    "data_pipeline/ad8232_emulation.py",
    "firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h",
    "optimization/calibration_comparison.py",
    "optimization/cfar_online_threshold.py",
    "optimization/sweep_ad8232_parameters.py",
    "optimization/diagnose_missed_seizures.py",
    "optimization/test_leaky_bucket_governor.py",
    "optimization/leaky_bucket_governor_results.json",
    "optimization/test_cardiac_analysis_rigorous.py",
    "data_pipeline/ecg_seizure_analysis.py",
    "scripts/audit_reproducibility.py",
    "optimization/reproducibility_audit_report.json",
    "optimization/missed_seizure_diagnosis.json",
    "optimization/ecg_seizure_analysis_results.json",
    "optimization/calibration_comparison_results.json",
    "optimization/ad8232_parameter_sweep_results.json",
    "optimization/cfar_online_threshold_results.json",
    "tests/golden_vectors_ad8232.json",
    "tests/test_c_firmware_harness.c",
    "tests/test_ad8232_firmware_parity.py"
]


def should_exclude(rel_path):
    parts = rel_path.replace("\\", "/").split("/")
    for p in parts:
        if p in [".git", "__pycache__", ".vscode", ".idea", "dist", "scratch"]:
            return True
    for ext in [".pyc", ".pyo", ".log", ".zip"]:
        if rel_path.endswith(ext):
            return True
    return False


def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("\n" + "=" * 80)
    print("  AURA EVALUATION PACKAGE BUILDER & COMPRESSOR (< 500 MB)")
    print("=" * 80)

    # 1. Verify critical evaluation files exist
    print("\n1. Verifying critical evaluation files...")
    for cf in CRITICAL_FILES:
        if not os.path.exists(cf):
            raise FileNotFoundError(f"Missing critical evaluation file: {cf}")
    print(f"   All {len(CRITICAL_FILES)} critical evaluation files verified present.")

    # 2. Prepare destination
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    archive_path = os.path.join(OUTPUT_DIR, ARCHIVE_NAME)
    if os.path.exists(archive_path):
        os.remove(archive_path)

    # 3. Create compressed zip archive
    print(f"\n2. Compressing evaluation package into '{archive_path}'...")
    total_uncompressed_bytes = 0
    file_count = 0

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipf:
        for root, dirs, files in os.walk("."):
            # Skip excluded directories
            rel_root = os.path.relpath(root, ".")
            if should_exclude(rel_root):
                continue

            for f in sorted(files):
                file_rel = os.path.normpath(os.path.join(rel_root, f))
                if should_exclude(file_rel):
                    continue

                full_path = os.path.join(root, f)
                file_size = os.path.getsize(full_path)
                total_uncompressed_bytes += file_size
                file_count += 1

                # Archive with forward slashes for cross-platform portability
                arcname = file_rel.replace("\\", "/")
                zipf.write(full_path, arcname=arcname)

    # 4. Measure sizes
    archive_bytes = os.path.getsize(archive_path)
    uncomp_mb = total_uncompressed_bytes / (1024 * 1024.0)
    comp_mb = archive_bytes / (1024 * 1024.0)
    compression_ratio = (1.0 - archive_bytes / total_uncompressed_bytes) * 100.0 if total_uncompressed_bytes > 0 else 0.0

    print(f"\n3. Packaging Statistics:")
    print(f"   Files Packed        : {file_count:,}")
    print(f"   Uncompressed Footprint: {uncomp_mb:.2f} MB")
    print(f"   Compressed Package   : {comp_mb:.2f} MB")
    print(f"   Compression Ratio    : {compression_ratio:.1f}% space saved")

    # 5. Enforce strict < 500 MB limit
    print(f"\n4. Compliance Verification with 500 MB Limit:")
    print(f"   Target Limit        : {MAX_ALLOWED_MB:.1f} MB")
    print(f"   Actual Package Size : {comp_mb:.2f} MB")
    print(f"   Headroom / Margin   : {MAX_ALLOWED_MB - comp_mb:.2f} MB below limit")

    if comp_mb >= MAX_ALLOWED_MB:
        raise ValueError(f"FAILURE: Package size ({comp_mb:.2f} MB) exceeds maximum allowed {MAX_ALLOWED_MB} MB!")

    print("   [PASSED] Package size is STRICTLY below 500 MB limit.")

    # 6. Checksum
    sha256 = compute_sha256(archive_path)
    print(f"\n5. Package Integrity:")
    checksum_file = archive_path + ".sha256"
    with open(checksum_file, "w") as cf:
        cf.write(f"{sha256}  {ARCHIVE_NAME}\n")
    print(f"   Checksum saved to   : '{checksum_file}'")

    # 7. Mirror to root directory
    import shutil
    root_zip = ARCHIVE_NAME
    root_sha = ARCHIVE_NAME + ".sha256"
    shutil.copy2(archive_path, root_zip)
    shutil.copy2(checksum_file, root_sha)
    print(f"   Mirrored package to root : '{root_zip}'")
    print(f"   Mirrored checksum to root: '{root_sha}'")

    print("\n" + "=" * 80)
    print("  PACKAGE BUILD COMPLETE: Ready for distribution and grading.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
