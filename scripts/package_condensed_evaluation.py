"""
scripts/package_condensed_evaluation.py

Creates a streamlined, condensed evaluation package:
  AURA_condensed_evaluation.zip (placed directly in root workspace directory)

Key Features:
1. Contains all compressed & full-rank model architectures:
   - classifier/compressed_fastgrnn.py (Low-Rank SVD r=8, INT8 Quantized, Q15 LUT)
   - classifier/fastgrnn_model.py (Full-Rank FP32)
   - classifier/saved_models/ (Model checkpoints, weights, and test slices)
2. Contains all optimization & evaluation benchmarks:
   - optimization/benchmark_compressed_model.py
   - optimization/patient_calibrated_benchmark.py
   - optimization/calibration_comparison.py
   - optimization/sweep_ad8232_parameters.py
   - optimization/system_power_model.py
   - optimization/run_e0_e1_benchmark.py
   - optimization/run_aura2_cascaded_benchmark.py
   - All evaluation results JSONs
3. Contains all unit tests & golden vectors:
   - tests/test_compressed_fastgrnn.py
   - tests/test_ad8232_firmware_parity.py
   - tests/golden_vectors_ad8232.json
   - tests/test_dilated_model_and_72d_features.py
   - tests/test_temporal_model_and_evidence.py
4. Contains all SeizeIT2 clinical wearable data and precomputed feature arrays:
   - data/seizeit2/ (Genuine BTE EEG and 3-axis motion accelerometry)
   - data_pipeline/features_out/ (Canonical X_seq, y, groups, norm_stats, multi_patient_data, 72d bilateral)
5. Omits legacy proxy scalp recordings (data/chb01/) and redundant array variants (X_flat, X_seq_online, X_seq_raw)
   to produce a condensed package (~270 MB), strictly below 500 MB.
6. Rigorously verifies archive integrity via testzip() CRC32 verification.
7. Computes SHA-256 integrity checksum into external .sha256 file.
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
    "firmware/aura_ad8232_firmware/aura_ad8232_firmware.ino",
    "firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h",
    "firmware/aura_ad8232_firmware/aura_ad8232_saadc.h",
    "firmware/aura_edge_inference/aura_ble.h",
    "firmware/aura_edge_inference/aura_edge_inference.ino",
    "firmware/aura_edge_inference/aura_pipeline.h",
    "firmware/aura_edge_inference/benchmark_windows.h",
    "firmware/aura_edge_inference/fastgrnn_weights.h",
    "firmware/BUILD_NOTES.md",
    "aura_edge_inference.uf2",
    "tests/test_c_firmware_harness.c",
    "run_pipeline.py",
    "APPLY.md",
    "aura_dashboard.py",
    "aura_ble_receiver.py",
    "run_ablation_matrix.py",
    "run_advanced_metrics.py",
    "run_baseline_comparison.py",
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
    "tests/test_ad8232_firmware_parity.py",
    "tests/test_compressed_fastgrnn.py",
    "data_pipeline/bilateral_evolution_features.py",
    "optimization/run_e0_e1_benchmark.py",
    "optimization/e0_e1_benchmark_report.json",
    "optimization/test_motion_controls.py",
    "optimization/motion_artifact_control_results.json",
    "optimization/test_logesparan_baseline.py",
    "optimization/logesparan_baseline_results.json",
    "optimization/compare_logesparan_aura.py",
    "optimization/prior_art_comparison_report.json",
    "optimization/ablation_normalizer_tier0.py",
    "optimization/tier0_factorial_ablation_results.json",
    "optimization/archive/tier0_factorial_ablation_results_b350d74.json",
    "optimization/improve_detector_tier1_tier2.py",
    "optimization/task3_detector_improvements.json",
    "optimization/run_aura2_cascaded_benchmark.py",
    "optimization/aura2_cascaded_benchmark_report.json",
    "docs/provisional_patent_draft_outline.md",
    "tests/test_dilated_model_and_72d_features.py",
    "tests/test_c_harness_and_normalizer_parity.py",
    "tests/test_eval_utils.py",
    "tests/test_download_and_ablation.py",
    "configs/pre_registered_factorial_config.json",
    "configs/pre_registered_factorial_config_v2.json",
    "configs/pre_registered_factorial_config_v3.json",
    "data_pipeline/features_out/seizeit2_72d_bilateral.npz",
    "optimization/run_warmup_audit.py",
    "optimization/warmup_exclusion_audit.json",
    "optimization/chance_and_baselines_results.json",
    "docs/verification/arm_toolchain_version.txt",
    "docs/verification/build_command.txt",
    "docs/verification/normalizer_nm_output.txt",
    "docs/verification/normalizer_size_output.txt",
    "docs/verification/normalizer_size_map_excerpt.txt",
    "optimization/archive/tier0_factorial_ablation_results_35a0ffa.json",
    "optimization/archive/task3_detector_improvements_01e546d.json",
    "optimization/archive/e0_e1_benchmark_report_b6283de.json",
    "optimization/archive/logesparan_baseline_results_b6283de.json",
    "optimization/archive/prior_art_comparison_report_b6283de.json",
    "optimization/archive/aura2_cascaded_benchmark_report_b6283de.json",
    "optimization/archive/chance_and_baselines_results_b481dcd.json",
    "optimization/archive/patient_calibrated_results_b481dcd.json"
]


def should_exclude(rel_path):
    parts = rel_path.replace("\\", "/").split("/")
    for p in parts:
        if p in EXCLUDE_DIRS:
            return True
    filename = parts[-1]
    if filename in EXCLUDE_FILES:
        return True
    if filename.endswith(".zip") or filename.endswith(".sha256") or filename.endswith(".pyc") or filename.endswith(".log") or filename.endswith(".tmp"):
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
    temp_target = TARGET_ZIP + ".tmp"
    if os.path.exists(temp_target):
        try:
            os.remove(temp_target)
        except OSError:
            pass

    # 3. Create zip archive
    print(f"\n2. Compressing condensed evaluation package into '{TARGET_ZIP}'...")
    total_uncompressed_bytes = 0
    file_count = 0

    with zipfile.ZipFile(temp_target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for root, dirs, files in os.walk("."):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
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

    # 4. Verify Archive Integrity
    print("\n3. Verifying archive integrity (CRC32 test)...")
    with zipfile.ZipFile(temp_target, "r") as test_zip:
        bad_file = test_zip.testzip()
        if bad_file:
            raise RuntimeError(f"Corrupted archive detected! File '{bad_file}' failed CRC check.")
    print("   [PASSED] 100% archive integrity verified. Zero CRC errors.")

    # 5. Atomically replace target
    if os.path.exists(TARGET_ZIP):
        try:
            os.remove(TARGET_ZIP)
        except OSError:
            pass
    os.replace(temp_target, TARGET_ZIP)

    # 6. Compute sizes
    archive_bytes = os.path.getsize(TARGET_ZIP)
    uncomp_mb = total_uncompressed_bytes / (1024 * 1024.0)
    comp_mb = archive_bytes / (1024 * 1024.0)
    ratio = (1.0 - archive_bytes / total_uncompressed_bytes) * 100.0 if total_uncompressed_bytes > 0 else 0.0

    print(f"\n4. Packaging Statistics:")
    print(f"   Files Packed          : {file_count:,}")
    print(f"   Uncompressed Size     : {uncomp_mb:.2f} MB")
    print(f"   Compressed Package    : {comp_mb:.2f} MB")
    print(f"   Compression Ratio     : {ratio:.1f}% space saved")

    # 7. Check compliance
    print(f"\n5. Compliance with < 500 MB Limit:")
    print(f"   Ceiling               : {MAX_ALLOWED_MB:.1f} MB")
    print(f"   Actual Size           : {comp_mb:.2f} MB")
    print(f"   Headroom              : {MAX_ALLOWED_MB - comp_mb:.2f} MB")

    if comp_mb >= MAX_ALLOWED_MB:
        raise ValueError(f"FAILURE: Package size ({comp_mb:.2f} MB) exceeds {MAX_ALLOWED_MB} MB limit!")

    print("   [PASSED] Package size is STRICTLY below 500 MB limit.")

    # 8. Compute Checksum
    sha256 = compute_sha256(TARGET_ZIP)
    print(f"\n6. Package Integrity:")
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
