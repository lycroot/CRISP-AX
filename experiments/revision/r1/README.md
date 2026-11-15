# R1 signal extraction

From the repository root, activate `pytorch` and install `requirements.txt`.

```bash
python revision/r1/extract.py --dataset-root /absolute/path/to/CRISP-AX --output /absolute/path/to/new-r1-output --workers 2
```

Use `--limit 2` for a quick check; omit it for all 1,360 records. The output directory must be new. Outputs: `curves.npz`, `sample-checks.json`, `summary.json` and `verification.json`.

The original FeitCSI reader, FTM timing, interpolation/filtering and summary functions are supplied locally. Source hashes are recorded in SOURCE_PROVENANCE.json. DAT paths come from the dataset manifest rather than a former workstation directory. Archived R1 curves provide the reference for checking the extracted RX1/RX2/Joint curves; they are not substituted for extracted values.

Fifteen processed DAT records differ from the original only in packet-header device-address bytes 68-73. Their original/processed hashes and verified unchanged CSI payload/FTM fields are recorded in `processed_header_mapping.json`. Both exact versions are accepted; arbitrary changed files are rejected.

Full verification on 15 November 2026: 1,360/1,360 records; all source hashes accepted; all extracted curves and state-change times checked; maximum curve difference 0.0. The extraction reads data without modifying it.
