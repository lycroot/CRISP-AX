# Result index

Paths below are relative to the repository root.

| Experiment | Results / evidence |
| --- | --- |
| Original 105 baselines | `baseline/outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence/`: 14 model/protocol groups, per-run configurations/predictions and summaries |
| Four-activity context diagnostic | `revision/outputs/r2-context-20261110/`: environment-summary.csv, paired-results.csv, runs/, plan/ |
| Warning-exclusion retraining | `revision/outputs/r4-m5-retrain-results-20261111/`: verified_aggregate.csv, verified_per_run.csv, results_complete_evidence/ |
| Fixed-prediction warning exclusion | `revision/outputs/r4-m5-warning-sensitivity-20261111/`: aggregate_metrics.csv, per_run_metrics.csv, flagged_sample_membership.csv |
| Historical unoccupied cross-date | `revision/outputs/r4-unoccupied-crossday-20261110/`: group-summary.csv, contrasts.csv, analysis-summary.json, record-features.csv, profiles.npz |
| Kitchen retrospective | `revision/outputs/kitchen-hood-retrospective-20261110/`: signal-summary.json, signal-june-comparisons.json, june-features.npz, amplitude-plots/ |
| R1 signal curves and checks | `revision/report-evidence/evidence/outputs/r1-rx-sensitivity-20261106/`: curves.npz, protocol.json, sample-checks.json, independent-check.json, verification.json, video-csi-crosscheck.json |
| Baseline run inventory | `revision/report-evidence/evidence/outputs/r4-m7-reproducibility-20261111/run-inventory.csv` |
| Historical/current record membership | `revision/report-evidence/historical-203-current-membership.csv` |
| Leakage/runtime checks | `revision/outputs/r2-leakage-audit-20261111/` |

CSV and JSON files can be inspected without training. Load NPZ arrays with `numpy.load(path, allow_pickle=False)` and inspect `.files` for array names. The repository contains the existing numerical evidence; the English narrative reports H and S are separate submission documents.
