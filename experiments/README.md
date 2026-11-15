# CRISP-AX experiments

Source code, recorded configurations and numerical results for the human-activity baselines and revision experiments accompanying CRISP-AX.

Local validation and remaining portability items: [repository audit](docs/AUDIT.md).

## Start here

| Task | Instructions | Recorded results |
| --- | --- | --- |
| Original CSI and video baselines | [Baseline guide](baseline/README.md) | [105-run evidence](baseline/outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence/) |
| Warning-exclusion retraining | [Revision guide](revision/README.md#warning-exclusion-retraining) | [Verified aggregates](revision/outputs/r4-m5-retrain-results-20261111/verified_aggregate.csv) |
| Cross-environment video diagnostic | [Revision guide](revision/README.md#cross-environment-video-diagnostic) | [Environment summary](revision/outputs/r2-context-20261110/environment-summary.csv) |
| Unoccupied conditions and R1 signal diagnostics | [Evidence directory](docs/RESULTS.md) | [Revision outputs](revision/outputs/) and [R1 attachments](revision/report-evidence/evidence/outputs/r1-rx-sensitivity-20261106/) |

## Repository layout

```text
baseline/                 Original training code and 105-run evidence
revision/tools/           Historical analysis and audit programs
revision/m5/training/     Unpacked warning-exclusion training bundle
revision/outputs/         Supplementary experimental results
revision/report-evidence/ Additional numerical report attachments
docs/                     Result locations and source provenance
tools/                    Read-only repository verification and safe summary command
```

## Environment and dataset

Use Python 3.10 or later in a PyTorch environment. Activate it before running Python:

```bash
mamba activate pytorch
python -m pip install -r requirements.txt
python tools/verify_repository.py
```

Install a mutually compatible PyTorch/Torchvision build for your hardware. The recorded retraining environment is described in [the training guide](revision/m5/training/RUN_GUIDE.en.md); its server-specific setup script is optional.

Download and extract the 34 CRISP-AX session archives and the support archive separately. `DATA_ROOT` in the commands below means the resulting `CRISP-AX` directory containing `manifests/archive_index.csv`, not a ZIP directory. Keep it outside this repository. The selected release contains 7,201 windows: 6,960 human and 241 unoccupied. Human baseline training uses only the 6,960 human windows; warning-exclusion training uses 6,943.

No raw CSI/video, training caches or model checkpoints are included. Video training obtains the corresponding torchvision Kinetics-400 pretrained weights. Use fresh output/cache directories; keep the recorded results unchanged.

## Running versus reading evidence

The guides provide cache/training commands for the original baselines, prepare/train/pack commands for warning-exclusion retraining, and a command to recompute the cross-environment result summaries. R1 extraction and its numerical dependencies are included in [revision/r1](revision/r1/README.md). Historical unoccupied/kitchen results can be recomputed directly from the supplied features. Raw-data audits take explicit external inputs through the [path configuration](docs/PATHS.md).

Historical unoccupied analyses used 203 supplemental records, including 26 later excluded hood-off records. Those historical results are preserved and are not a recomputation on the current 177 retained supplemental records. See the [membership map](revision/report-evidence/historical-203-current-membership.csv).

## Provenance and licensing

[SOURCE_MAP.csv](docs/SOURCE_MAP.csv) maps each imported file to its source archive and member; [SHA256SUMS.txt](SHA256SUMS.txt) verifies this repository snapshot. Historical manifests retain their original meaning and are not the current repository checksum list. `source-ref/...` and `historical-source:...` values identify provenance rather than downloadable paths; the latter are documented in [the reference registry](HISTORICAL_SOURCE_REFERENCES.md).

The source snapshot and historical training-code commit have not been proven identical. Recorded results are provided in full, but exact historical training reproduction also requires matching inputs and environment.

Code follows the existing CRISP-AX repository [MIT License](LICENSE). Dataset materials retain their CC BY 4.0 notice; third-party software/models retain their own terms.
