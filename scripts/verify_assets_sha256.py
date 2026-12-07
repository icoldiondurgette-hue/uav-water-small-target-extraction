#!/usr/bin/env python3
"""
Generate or verify SHA256 checksums for Google Drive deployment ONNX models & checkpoints
(which are excluded from Git by .gitignore).

Usage on Colab (with Drive mounted) to generate real SHA256 values:
  python3 scripts/verify_assets_sha256.py --generate \
      --deploy_dir /content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/deploy_onnx \
      --weights_dir /content/drive/MyDrive/seg_benchmark/models/04_ours/exp1_closedloop/weights \
      --out_file configs/assets_sha256.json

Usage on Jetson Orin after copying files to verify transfer integrity:
  python3 scripts/verify_assets_sha256.py --verify \
      --deploy_dir ./deploy_onnx \
      --manifest configs/assets_sha256.json
"""
import argparse
import hashlib
import json
import os
import sys

EXPECTED_DEPLOY_FILES = [
    "v0base_full_dense_1024x768.onnx",
    "v0base_s2_1024x768.onnx",
    "v0base_p2_block_dynK_40x40.onnx",
]

EXPECTED_WEIGHT_FILES = [
    "exp1_v0base_seadronessee_fixed.pth",
]


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def cmd_generate(deploy_dir: str, weights_dir: str, out_file: str):
    records = {}
    for fname in EXPECTED_DEPLOY_FILES:
        fpath = os.path.join(deploy_dir, fname)
        if not os.path.isfile(fpath):
            print(f"[WARN] Missing deploy file: {fpath}", file=sys.stderr)
            continue
        digest = sha256_file(fpath)
        size_mb = round(os.path.getsize(fpath) / (1024.0 * 1024.0), 2)
        records[fname] = {"sha256": digest, "size_mb": size_mb, "role": "deploy_onnx"}
        print(f"{digest}  {fname}  ({size_mb:.2f} MB)")

    if weights_dir:
        for fname in EXPECTED_WEIGHT_FILES:
            fpath = os.path.join(weights_dir, fname)
            if not os.path.isfile(fpath):
                print(f"[WARN] Missing weight file: {fpath}", file=sys.stderr)
                continue
            digest = sha256_file(fpath)
            size_mb = round(os.path.getsize(fpath) / (1024.0 * 1024.0), 2)
            records[fname] = {"sha256": digest, "size_mb": size_mb, "role": "checkpoint"}
            print(f"{digest}  {fname}  ({size_mb:.2f} MB)")

    if out_file:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Saved SHA256 manifest -> {out_file}")


def cmd_verify(deploy_dir: str, weights_dir: str, manifest_path: str) -> int:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    failed = 0
    checked = 0
    for fname, info in manifest.items():
        expected = info.get("sha256", "")
        if not expected or expected.startswith("TBD"):
            print(f"[SKIP] {fname}: SHA256 not yet populated in {manifest_path}")
            continue
        base_dir = deploy_dir if info.get("role") == "deploy_onnx" else (weights_dir or deploy_dir)
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            if info.get("role") == "checkpoint" and not weights_dir:
                print(f"[SKIP] {fname}: optional checkpoint not requested")
                continue
            print(f"[FAIL] Missing file: {fpath}")
            failed += 1
            continue
        actual = sha256_file(fpath)
        checked += 1
        if actual.lower() == expected.lower():
            print(f"[PASS] {fname} ({actual[:12]}...)")
        else:
            print(f"[FAIL] {fname}: expected {expected}, got {actual}")
            failed += 1

    print(f"\nSummary: {checked} checked, {failed} failed.")
    return 1 if failed > 0 else 0


def main():
    ap = argparse.ArgumentParser(description="Generate or verify SHA256 checksums for ONNX & checkpoint assets")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate", action="store_true", help="Compute SHA256 hashes from Drive/local files")
    group.add_argument("--verify", action="store_true", help="Verify copied files against SHA256 manifest")
    ap.add_argument("--deploy_dir", required=True, help="Directory containing the 3 single-file deploy ONNX models")
    ap.add_argument("--weights_dir", default="", help="Optional directory containing .pth checkpoints")
    ap.add_argument("--manifest", default="configs/assets_sha256.json", help="Path to SHA256 JSON manifest (for --verify)")
    ap.add_argument("--out_file", default="configs/assets_sha256.json", help="Output JSON path (for --generate)")
    args = ap.parse_args()

    if args.generate:
        cmd_generate(args.deploy_dir, args.weights_dir, args.out_file)
    else:
        sys.exit(cmd_verify(args.deploy_dir, args.weights_dir, args.manifest))


if __name__ == "__main__":
    main()
