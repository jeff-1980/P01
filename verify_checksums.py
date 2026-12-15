#!/usr/bin/env python3
"""Verify SHA-256 checksums of all archived P01 artifacts."""
import hashlib
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parent
manifest = root / "SHA256SUMS.txt"
ok = 0
fail = 0
for line in manifest.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, rel = line.split("  ", 1)
    p = root / rel
    if not p.exists():
        print(f"MISSING: {rel}")
        fail += 1
        continue
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected:
        print(f"MISMATCH: {rel}")
        fail += 1
    else:
        ok += 1
print(f"SHA-256 verification: {ok} OK, {fail} FAILED")
sys.exit(0 if fail == 0 else 1)
