# Original human-activity baselines

Four CSI architectures (`cnn2d`, `resnet18`, `bilstm`, `transformer`) and three video architectures (`r3d_18`, `mc3_18`, `r2plus1d_18`) were evaluated on 6,960 human windows, 14 activities and 10 participants. Each model has five in-domain seeds (2026–2030) and ten LOSO folds: 105 runs in total.

## Run CSI training

From the repository root, activate `pytorch` and install the requirements described in the root README. Replace `/absolute/path/...` with your own paths. Commands below are for Bash; in PowerShell use `$env:DATA_ROOT="..."` and `$env:RUN_ROOT="..."`, then replace `$DATA_ROOT`/`$RUN_ROOT` with `$env:DATA_ROOT`/`$env:RUN_ROOT`.

```bash
export DATA_ROOT=/absolute/path/to/CRISP-AX
export RUN_ROOT=/absolute/path/to/new-experiment-output
cd baseline/baseline-csi-2dcnn
python build_cache.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/csi-cache" --workers 4
python run_in_domain.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/csi-cache" --output-dir "$RUN_ROOT/csi-cnn2d-in-domain" --arch cnn2d --seeds 2026 2027 2028 2029 2030
python run_loso.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/csi-cache" --output-dir "$RUN_ROOT/csi-cnn2d-loso" --arch cnn2d
```

Repeat with each architecture and a distinct output directory. Use `--learning-rate 0.0003 --dropout 0.1` for the recorded Transformer settings; the other CSI models use 0.001 and 0.5. Consult each saved `run_config.json` for all settings. The [CSI guide](baseline-csi-2dcnn/README.md) explains preprocessing.

## Run video training

Starting from the repository root with the same environment variables:

```bash
cd baseline/baseline-video-r3d18
python build_cache.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/video-cache" --workers 4
python run_in_domain.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/video-cache" --output-dir "$RUN_ROOT/video-r3d18-in-domain" --reference-assignment-root "$RUN_ROOT/csi-cnn2d-in-domain" --arch r3d_18 --seeds 2026 2027 2028 2029 2030
python run_loso.py --dataset-root "$DATA_ROOT" --cache-dir "$RUN_ROOT/video-cache" --output-dir "$RUN_ROOT/video-r3d18-loso" --arch r3d_18
```

Run the CSI in-domain command first: the video command verifies its five splits against `$RUN_ROOT/csi-cnn2d-in-domain/seed_*/split_assignments.csv`. Alternatively point `--reference-assignment-root` to the archived `in_domain_cnn2d` result directory using an absolute path.

Repeat for `mc3_18` and `r2plus1d_18`, using distinct output directories. See the [video guide](baseline-video-r3d18/README.md) for input processing and optimizer settings. Each entry point supports `--help`. These commands start new runs; they do not load recorded trained checkpoints.

## Where to find results

All original results are under [outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence](outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence/).

- Model/protocol directories contain `in_domain_summary.json` or `loso_summary.json` and CSV aggregates.
- Individual run directories contain `run_config.json`, `metrics.json`, `predictions.csv`, learning histories and confusion matrices/class reports.
- All 105 configurations and prediction tables are present. Prediction tables contain class labels, not logits/probabilities.
- There are 65 per-sample split-assignment CSVs. The 40 CSI LOSO runs instead provide participant allocations, LOSO fold summaries and test predictions.

New results are written to the `--output-dir` you specify. Historical AutoDL scripts in `scripts/autodl/` retain server paths and first-round safeguards; the explicit commands above avoid those deployment assumptions.
