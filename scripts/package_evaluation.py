"""
scripts/package_evaluation.py

Generates the distribution evaluation package: dist/AURA_evaluation_package.zip
Enforces the strict < 500 MB distribution archive limit.
Computes and writes the SHA-256 checksum in dist/AURA_evaluation_package.zip.sha256.
"""

import os
import sys
import glob
import zipfile
import hashlib
import time


MAX_ALLOWED_SIZE_BYTES = 500 * 1024 * 1024  # Strict 500 MB ceiling


def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def should_include_file(rel_path):
    # Normalize slashes
    p = rel_path.replace("\\", "/")

    # Exclusions
    if p.startswith(".git/") or "/.git/" in p:
        return False
    if "__pycache__" in p or p.endswith(".pyc"):
        return False
    if p.startswith("dist/") or p.endswith(".zip") or p.endswith(".sha256"):
        return False
    if p.startswith("scratch/") or "/scratch/" in p:
        return False
    if p.endswith(".tmp") or p.endswith(".log"):
        return False

    # Exclude 0-byte placeholder EDFs in empty test directories (sub-013, sub-036, sub-037, sub-041, sub-051)
    for placeholder_sub in ["sub-013", "sub-036", "sub-037", "sub-041", "sub-051"]:
        if f"data/seizeit2/{placeholder_sub}/" in p:
            return False

    return True


def build_evaluation_package():
    os.makedirs("dist", exist_ok=True)
    zip_out = os.path.join("dist", "AURA_evaluation_package.zip")
    sha_out = os.path.join("dist", "AURA_evaluation_package.zip.sha256")

    print("=" * 80)
    print("  BUILDING AURA EVALUATION PACKAGE (< 500 MB CONSTRAINT)")
    print("=" * 80)

    # Collect files
    file_list = []
    for root, _, files in os.walk("."):
        for f in files:
            fp = os.path.join(root, f)
            rel = os.path.relpath(fp, ".")
            if should_include_file(rel):
                file_list.append(rel)

    file_list.sort()
    print(f"Total eligible evaluation files collected: {len(file_list)}")

    # Create zip archive with ZIP_DEFLATED
    t0 = time.time()
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for idx, rel in enumerate(file_list, 1):
            zf.write(rel, rel)
            if idx % 50 == 0 or idx == len(file_list):
                sys.stdout.write(f"\r  Compressing files: {idx}/{len(file_list)} ({idx * 100 // len(file_list)}%)...")
                sys.stdout.flush()

    elapsed = time.time() - t0
    sys.stdout.write("\n")

    size_bytes = os.path.getsize(zip_out)
    size_mb = size_bytes / (1024.0 * 1024.0)
    headroom_mb = (MAX_ALLOWED_SIZE_BYTES - size_bytes) / (1024.0 * 1024.0)

    sha256_hash = compute_sha256(zip_out)
    with open(sha_out, "w", encoding="utf-8") as f:
        f.write(f"{sha256_hash}  {os.path.basename(zip_out)}\n")

    print("\n" + "=" * 80)
    print("  EVALUATION PACKAGE VERIFICATION REPORT")
    print("=" * 80)
    print(f"  Archive Path     : {zip_out}")
    print(f"  Files Packed     : {len(file_list)}")
    print(f"  Archive Size     : {size_bytes:,} bytes ({size_mb:.2f} MB)")
    print(f"  Size Limit       : {MAX_ALLOWED_SIZE_BYTES:,} bytes (500.00 MB)")
    print(f"  Safety Headroom  : {headroom_mb:.2f} MB below ceiling")
    print(f"  SHA-256 Checksum : {sha256_hash}")
    print(f"  Checksum File    : {sha_out}")
    print(f"  Compression Time : {elapsed:.2f} seconds")

    if size_bytes <= MAX_ALLOWED_SIZE_BYTES:
        print("\n  >>> STATUS: PASSED - ARCHIVE IS WITHIN 500 MB LIMIT <<<")
    else:
        print(f"\n  >>> STATUS: FAILED - ARCHIVE EXCEEDS 500 MB BY {abs(headroom_mb):.2f} MB <<<")
        sys.exit(1)

    print("=" * 80)
    return {
        "zip_path": zip_out,
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "headroom_mb": headroom_mb,
        "files_packed": len(file_list),
        "sha256": sha256_hash
    }


if __name__ == "__main__":
    build_evaluation_package()
