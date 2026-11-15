# Input paths

The baseline, warning-sensitivity, R1 and maintained context commands accept an extracted dataset root and a new writable output directory. Saved-feature reproduction needs no raw-data path. These are the normal entry points listed in the READMEs.

## Historical raw-data audit inputs

The additional audit scripts describe the checks run on original acquisition files, caches and checkpoints. Those inputs are external to the repository. Use `--path-map /absolute/path/to/local-inputs.json`, or set `CRISP_PATH_MAP` to that file. Map entries must point to existing files/directories; missing entries produce an explicit error.

| Key | Required input / consumer |
| --- | --- |
| `dataset_root` | Original extracted release for historical kitchen preparation |
| `historical_manifest` | Original reference archive_index.csv for audit_baseline_records.py |
| `historical_upload_audit` | Original upload audit document used as provenance by audit_baseline_records.py |
| `historical_paired_203` | Original 203-record supplemental workspace, including its manifests, for raw re-extraction |
| `context_task_root` | Complete original context run workspace (plan, decoded caches, source and model checkpoints) for runtime/pixel audit scripts |
| `video_source_inventory` | Original video-source interval/hash CSV for verify_context_diagnostic.py |
| a recorded `historical-source:...` identifier | The corresponding original acquisition file, if a raw-data audit reads it |

Paths in the map may be outside the repository. Keep the map local. Use the historical original inputs for historical hash assertions; the selected 177-record supplemental release cannot replace the original 203-record raw cohort. The 203-record numerical comparisons can nevertheless be reproduced with `tools/recompute_saved_analyses.py` using the included features.

Historical source/checksum manifests describe former snapshots, including documents not distributed here. They are provenance, not live links or the current inventory. The root `SHA256SUMS.txt` is the current inventory. `docs/HISTORICAL_DOCUMENT_REFERENCES.json` documents translated historical document references.

The optional Linux AutoDL shell scripts now require explicit paths instead of workstation placeholders. They additionally need Bash, flock, sha256sum and the intended Mamba root. Prefer the cross-platform Python commands unless reproducing that original deployment workflow.
