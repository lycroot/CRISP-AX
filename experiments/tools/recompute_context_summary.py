"""Recompute recorded context summaries in a new directory, without training."""
import argparse
import importlib.util
from pathlib import Path
import shutil
import json
import hashlib
import csv
import math

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
out = args.output.resolve()
if out.exists():
    raise SystemExit('Choose a new output directory; existing files are never overwritten.')
source = root / 'revision/outputs/r2-context-20261110'
out.mkdir(parents=True)
for directory in ['plan', 'runs']:
    shutil.copytree(source / directory, out / directory)
# Source-path anonymization turned archived split_file values into provenance
# identifiers. Resolve only within the working copy using the frozen split hash.
protocol_path = out / 'plan/protocol.json'
protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
for run in protocol['runs']:
    if run['split_file'].startswith('historical-source:'):
        candidate = out / 'plan/splits' / (run['run_id'] + '.csv')
        expected = protocol['split_sha256'].get(candidate.name)
        # Distributed CSVs were normalized to UTF-8/LF; the original writer
        # used UTF-8 BOM and CRLF. Validate that exact original representation.
        original_bytes = candidate.read_text(encoding='utf-8-sig').replace('\n', '\r\n').encode('utf-8-sig') if candidate.is_file() else b''
        if not candidate.is_file() or hashlib.sha256(original_bytes).hexdigest() != expected:
            raise SystemExit(f'Cannot verify split file for {run["run_id"]}')
        run['split_file'] = candidate.name
protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
spec = importlib.util.spec_from_file_location('context', root / 'revision/tools/reviewer_audit/run_context_diagnostic.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.summarize(out)
for name in ['paired-results.csv', 'environment-summary.csv']:
    def rows(p):
        with p.open(encoding='utf-8-sig', newline='') as f:
            return list(csv.reader(f))
    actual, expected = rows(out/name), rows(source/name)
    assert len(actual) == len(expected) and actual[0] == expected[0]
    for a, b in zip(actual[1:], expected[1:]):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            if x != y:
                if not math.isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12):
                    raise SystemExit(f'Recomputed {name} differs: {x} versus {y}')
print('PASS: both result tables match the archived results within 1e-12 tolerance.')
