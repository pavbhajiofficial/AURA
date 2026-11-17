"""
optimization/provenance.py

Content-addressable SHA-256 provenance tracking and pre-overwrite JSON archiving.
Records deterministic SHA-256 hashes of harness scripts, core modules, datasets,
and pre-registration configs without relying on git state or mutating git history.
"""

import os
import shutil
import hashlib
from datetime import datetime, timezone


def sha256_file(path):
    """Returns full lowercase hex SHA-256 digest of a file, or None if missing."""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    """Returns full lowercase hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def archive_existing_json(json_path, archive_dir="optimization/archive"):
    """
    Copies an existing JSON file into archive_dir/<stem>_<sha256[:8]>.json
    before overwriting. Returns dict with archive metadata or None if file did not exist.
    """
    if not json_path or not os.path.exists(json_path):
        return None
    digest = sha256_file(json_path)
    os.makedirs(archive_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(json_path))[0]
    arch_name = f"{stem}_{digest[:8]}.json"
    arch_path = os.path.join(archive_dir, arch_name).replace("\\", "/")
    if not os.path.exists(arch_path):
        shutil.copy2(json_path, arch_path)
    return {
        "archived_path": arch_path,
        "archived_sha256": digest,
    }


def build_provenance(script_path, config_path=None, extra_files=None):
    """
    Constructs a content-addressed provenance block containing SHA-256 hashes
    of the executing harness script, pre-registration config, and core dependencies.
    """
    norm_script = script_path.replace("\\", "/")
    prov = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "harness_script": norm_script,
        "harness_script_sha256": sha256_file(script_path),
    }
    if config_path:
        norm_cfg = config_path.replace("\\", "/")
        prov["pre_registration_config"] = norm_cfg
        prov["pre_registration_config_sha256"] = sha256_file(config_path)

    default_deps = [
        "optimization/provenance.py",
        "optimization/eval_utils.py",
        "optimization/evidence_accumulator.py",
        "optimization/streaming_calibration.py",
        "firmware/aura_ad8232_firmware/aura_ad8232_pipeline.h",
    ]
    all_deps = list(default_deps)
    if extra_files:
        for p in extra_files:
            if p and p not in all_deps:
                all_deps.append(p)

    dep_hashes = {}
    for p in all_deps:
        digest = sha256_file(p)
        if digest is not None:
            dep_hashes[p.replace("\\", "/")] = digest
    prov["artifact_sha256"] = dep_hashes
    return prov
