"""
scripts/package_condensed_evaluation.py

Creates a streamlined, condensed evaluation package:
  AURA_condensed_evaluation.zip (placed directly in root workspace directory)

Key Features:
1. Contains all compressed & full-rank model architectures:
   - classifier/compressed_fastgrnn.py (Low-Rank SVD r=8, INT8 Quantized, Q15 LUT)
   - classifier/fastgrnn_model.py (Full-Rank FP32)
   - classifier/saved_models/ (Model checkpoints, weights, and test slices)
2. Contains all firmware implementations:
   - firmware/aura_ad8232_firmware/ (1024-sample ring buffer, 5-level DWT, P^2 normalizer)
   - firmware/aura_edge_inference/ (Low-power edge inference, BLE transmission)
3. Contains all optimization & evaluation benchmarks:
   - optimization/benchmark_compressed_model.py
   - optimization/patient_calibrated_benchmark.py
   - optimization/calibration_comparison.py
   - optimization/sweep_ad8232_parameters.py
   - optimization/system_power_model.py
   - All evaluation results JSONs
4. Contains all 64 unit tests & golden vectors:
   - tests/test_compressed_fastgrnn.py
   - tests/test_ad8232_firmware_parity.py
   - tests/golden_vectors_ad8232.json
   - tests/test_c_firmware_harness.c
5. Contains all SeizeIT2 clinical wearable data and precomputed feature arrays:
   - data/seizeit2/ (Genuine BTE EEG and 3-axis motion accelerometry)
   - data_pipeline/features_out/ (Canonical X_seq, y, groups, norm_stats, multi_patient_data)
6. Omits legacy proxy scalp recordings (data/chb01/) and redundant array variants (X_flat, X_seq_online, X_seq_raw)
   to produce a condensed package (~270 MB), strictly below 500 MB.
7. Computes SHA-256 integrity checksum.
"""

import os
import sys
import zipfile
import hashlib

TARGET_ZIP = "AURA_condensed_evaluation.zip"
MAX_ALLOWED_MB = 500.0

EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".vscode",
    ".idea",
    "dist",
    "scratch",
    "chb01"  # Omit quarantined scalp proxy
}

EXCLUDE_FILES = {
    "X_flat.npy",
    "X_seq_online.npy",
    "X_seq_raw.npy",
    "multi_patient_features.npy"
}

CRITICAL_VERIFICATION_FILES = [
    "run_ablation_matrix.py",
    "README.md",
    "classifier/temporal_model.py",
    "classifier/compressed_fastgrnn.py",
    "classifier/fastgrnn_model.py",
    "classifier/saved_models/fastgrnn_model.pt",
    "data_pipeline/seizure_evolution_features.py",
    "data_pipeline/ad8232_emulation.py",
    "data_pipeline/features.py",
    "data_pipeline/features_out/X_seq.npy",
    "data_pipeline/features_out/y.npy",
    "data_pipeline/features_out/groups.npy",
    "data_pipeline/features_out/norm_stats.npz",
    "data_pipeline/features_out/multi_patient_data.npy",
    "data_pipeline/features_out/multi_patient_data_ad8232.npy",
    "firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h",
    "firmware/aura_edge_inference/aura_pipeline.h",
    "firmware/aura_edge_inference/fastgrnn_weights.h",
    "optimization/evidence_accumulator.py",
    "optimization/train_temporal_ad8232_model.py",
    "optimization/benchmark_compressed_model.py",
    "optimization/patient_calibrated_benchmark.py",
    "optimization/calibration_comparison.py",
    "optimization/cfar_online_threshold.py",
    "optimization/sweep_ad8232_parameters.py",
    "optimization/system_power_model.py",
    "optimization/diagnose_missed_seizures.py",
    "optimization/test_leaky_bucket_governor.py",
    "optimization/leaky_bucket_governor_results.json",
    "optimization/test_cardiac_analysis_rigorous.py",
    "data_pipeline/ecg_seizure_analysis.py",
    "tests/test_temporal_model_and_evidence.py",
    "scripts/audit_reproducibility.py",
    "optimization/reproducibility_audit_report.json",
    "optimization/missed_seizure_diagnosis.json",
    "optimization/ecg_seizure_analysis_results.json",
    "optimization/calibration_comparison_results.json",
    "optimization/ad8232_parameter_sweep_results.json",
    "optimization/cfar_online_threshold_results.json",
    "tests/golden_vectors_ad8232.json",
    "tests/test_c_firmware_harness.c",
    "tests/test_ad8232_firmware_parity.py",
    "tests/test_compressed_fastgrnn.py",
    "data_pipeline/bilateral_evolution_features.py",
    "optimization/run_e0_e1_benchmark.py",
    "optimization/e0_e1_benchmark_report.json",
    "optimization/test_motion_controls.py",
    "optimization/motion_artifact_control_results.json",
    "tests/test_dilated_model_and_72d_features.py",
    "data_pipeline/features_out/seizeit2_72d_bilateral.npz"
]


def should_exclude(rel_path):
    parts = rel_path.replace("\\", "/").split("/")
    for p in parts:
        if p in EXCLUDE_DIRS:
            return True
    filename = parts[-1]
    if filename in EXCLUDE_FILES:
        return True
    if filename.endswith(".zip") or filename.endswith(".pyc") or filename.endswith(".log"):
        return True
    return False


def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("  AURA CONDENSED MODEL & EVALUATION PACKAGE BUILDER (< 500 MB)")
    print("=" * 80)

    # 1. Verify critical files
    print("\n1. Verifying critical model evaluation files...")
    for cf in CRITICAL_VERIFICATION_FILES:
        if not os.path.exists(cf):
            raise FileNotFoundError(f"Missing critical evaluation file: {cf}")
    print(f"   All {len(CRITICAL_VERIFICATION_FILES)} critical evaluation files verified present.")

    # 2. Prepare destination
    if os.path.exists(TARGET_ZIP):
        os.remove(TARGET_ZIP)

    # 3. Create zip archive
    print(f"\n2. Compressing condensed evaluation package into '{TARGET_ZIP}'...")
    total_uncompressed_bytes = 0
    file_count = 0

    with zipfile.ZipFile(TARGET_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for root, dirs, files in os.walk("."):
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

                arcname = file_rel.replace("\\", "/")
                zipf.write(full_path, arcname=arcname)

    # 4. Compute sizes
    archive_bytes = os.path.getsize(TARGET_ZIP)
    uncomp_mb = total_uncompressed_bytes / (1024 * 1024.0)
    comp_mb = archive_bytes / (1024 * 1024.0)
    ratio = (1.0 - archive_bytes / total_uncompressed_bytes) * 100.0 if total_uncompressed_bytes > 0 else 0.0

    print(f"\n3. Packaging Statistics:")
    print(f"   Files Packed          : {file_count:,}")
    print(f"   Uncompressed Size     : {uncomp_mb:.2f} MB")
    print(f"   Compressed Package    : {comp_mb:.2f} MB")
    print(f"   Compression Ratio     : {ratio:.1f}% space saved")

    # 5. Check compliance
    print(f"\n4. Compliance with < 500 MB Limit:")
    print(f"   Ceiling               : {MAX_ALLOWED_MB:.1f} MB")
    print(f"   Actual Size           : {comp_mb:.2f} MB")
    print(f"   Headroom              : {MAX_ALLOWED_MB - comp_mb:.2f} MB")

    if comp_mb >= MAX_ALLOWED_MB:
        raise ValueError(f"FAILURE: Package size ({comp_mb:.2f} MB) exceeds {MAX_ALLOWED_MB} MB limit!")

    print("   [PASSED] Package size is STRICTLY below 500 MB limit.")

    # 6. Compute Checksum
    sha256 = compute_sha256(TARGET_ZIP)
    print(f"\n5. Package Integrity:")
    print(f"   SHA-256 Checksum      : {sha256}")
    checksum_file = TARGET_ZIP + ".sha256"
    with open(checksum_file, "w") as cf:
        cf.write(f"{sha256}  {TARGET_ZIP}\n")
    print(f"   Checksum saved to     : '{checksum_file}'")

    print("\n" + "=" * 80)
    print("  CONDENSED PACKAGE READY: Directly in project directory for evaluation.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
