# Revision experiments

## Warning-exclusion retraining

The previously nested training ZIP is unpacked at [m5/training](m5/training/). It includes frozen split inputs, original configurations/predictions, the exclusion list and backend source. The retained human cohort has 6,943 records after removing 17 flagged human windows.

From the repository root, after installing the baseline dependencies in `pytorch`:

```bash
python revision/m5/training/run_m5.py prepare --dataset-root /absolute/path/to/CRISP-AX --output-root /absolute/path/to/new-m5-output --csi-cache-root /absolute/path/to/csi-cache --video-cache-root /absolute/path/to/video-cache
python revision/m5/training/run_m5.py train --output-root /absolute/path/to/new-m5-output
python revision/m5/training/run_m5.py status --output-root /absolute/path/to/new-m5-output
python revision/m5/training/run_m5.py pack --output-root /absolute/path/to/new-m5-output
```

For an input-only check, append `--metadata-only` to `prepare`; this does not decode media or train. Run normal `prepare` before `train`. The [full guide](m5/training/RUN_GUIDE.en.md) describes settings and resumption. Successful completion requires `summary/status.json` with `complete=true` and `completed=105`.

Recorded results: [verified_aggregate.csv](outputs/r4-m5-retrain-results-20261111/verified_aggregate.csv), [verified_per_run.csv](outputs/r4-m5-retrain-results-20261111/verified_per_run.csv), and the unpacked [complete evidence](outputs/r4-m5-retrain-results-20261111/results_complete_evidence/) containing all per-run evidence. New aggregate results appear in your output directory's `summary/aggregate_comparison.csv`.

## Cross-environment video diagnostic

[outputs/r2-context-20261110](outputs/r2-context-20261110/) contains 30 runs, 15 seen/unseen matched comparisons and 7,276 predictions. Inspect `environment-summary.csv`, `paired-results.csv`, `plan/protocol.json`, `plan/splits/` and `runs/`.

Recompute summaries from the supplied run metrics and verify test membership without training:

```bash
python tools/recompute_context_summary.py --output .work/context-summary
```

The command copies inputs into a new work directory and leaves the archived evidence unchanged. The maintained training entry point now reads an extracted release, without depending on old ZIP names:

```bash
python revision/tools/reviewer_audit/run_context_diagnostic.py prepare --dataset-root /absolute/path/to/CRISP-AX --task-root /absolute/path/to/new-context-run --metadata-only
# Omit --metadata-only to build all 3,638 video caches before training.
python revision/tools/reviewer_audit/run_context_diagnostic.py run --task-root /absolute/path/to/new-context-run
```

The preparation stage verifies the original split hashes before creating a working protocol linked to the current manifest. Full training uses the original hyperparameters and CUDA; no experiment results are overwritten.

## Recompute the remaining numerical analyses

```bash
python revision/outputs/r4-m5-warning-sensitivity-20261111/analyze_warning_sensitivity.py --dataset-root /absolute/path/to/CRISP-AX --output /absolute/path/to/new-warning-results
python tools/recompute_saved_analyses.py --output /absolute/path/to/new-historical-results --plots
```

The first command rescored all 105 original runs and reproduced the archived sensitivity results. The second recomputes the 203-record historical unoccupied and kitchen comparisons from supplied feature arrays and checks seven result files numerically; it does not need excluded raw records. Plot labels use English and Matplotlib's bundled font.

For R1, see [extraction instructions](r1/README.md). Full extraction on all 1,360 released records was verified against archived curves, with zero maximum difference.

## Other analyses and their inputs

| Analysis | Source | Inputs and current availability |
| --- | --- | --- |
| Fixed-prediction warning sensitivity | `outputs/r4-m5-warning-sensitivity-20261111/analyze_warning_sensitivity.py` | Original predictions and warning membership; recorded aggregates/per-run scores supplied. CLI accepts --dataset-root and a new --output directory. |
| Unoccupied cross-date analysis | `tools/reviewer_audit/unoccupied_crossday_features.py`, `unoccupied_crossday_analysis.py` | Historical 203-record metadata/profiles and frozen provenance checks; outputs supplied. Raw re-extraction additionally needs the 26 excluded records. |
| Kitchen retrospective comparison | `tools/reviewer_audit/compare_kitchen_hood_history.py`, `plot_kitchen_amplitudes.py` | Historical acquisition inputs and original directory layout; saved features/results supplied. |
| R1 signal diagnostics | `report-evidence/evidence/outputs/r1-rx-sensitivity-20261106/` | Curves, protocol and checks supplied; the extraction program and numerical dependencies are included under revision/r1/. |
| Split/pixel/runtime audits | `tools/reviewer_audit/audit_r2_*.py` | Original decoded videos/runtime inputs; audit outputs supplied in `outputs/r2-leakage-audit-20261111/`. |

Historical raw-data audits use explicit external input mappings described in [PATHS.md](../docs/PATHS.md); old source identifiers are never silently treated as files. Historical hash assertions remain checks of their original inputs. Current file integrity is checked with the root `tools/verify_repository.py`, which uses the current SHA-256 list. Historical JSON/CSV source identifiers are provenance labels, not filesystem paths.

See [the result index](../docs/RESULTS.md) for all result locations. Historical 203-record analyses include 26 hood-off records later removed from the release; the [membership map](report-evidence/historical-203-current-membership.csv) distinguishes them from the retained 177.
