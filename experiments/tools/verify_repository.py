"""Verify the distributed source/evidence snapshot without reading raw data."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parents[1]
count = 0
for line in (root / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    expected, name = line.split('  ', 1)
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise SystemExit(f'Missing or unsafe path: {name}')
    if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Checksum mismatch: {name}')
    count += 1
print(f'PASS: {count} repository files verified.')
