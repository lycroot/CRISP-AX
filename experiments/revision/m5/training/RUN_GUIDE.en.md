# Warning-exclusion retraining

This bundle runs 105 experiments: four CSI and three video models, each with five in-domain seeds and ten LOSO folds. Remove 17 flagged human windows from 6,960 to obtain 6,943. The separate unoccupied warning never enters human classification. The bundle includes code, original configurations/predictions, 65 saved split tables, 15 ordered split groups and the exclusion list. Original model checkpoints are not required.

The training bundle is already unpacked in this repository. Extract the dataset separately. DATA_ROOT below is the extracted CRISP-AX directory containing manifests/archive_index.csv, not the ZIP directory. The current release has 7,201 records; only the original human cohort is used. The metadata-only preparation check has passed against the processed release manifest.

Environment: Python 3.12.3, PyTorch 2.8.0+cu128, Torchvision 0.23.0+cu128, NumPy 2.5.0, PyAV 17.1.0, Pillow 11.3.0 and Matplotlib 3.10.5; recorded training used RTX 4090. setup_4090.sh creates/updates the pytorch environment. Review its paths and run it in the intended environment. Inspect launch_4090.sh and set writable cache/result paths; do not point outputs at original evidence.

```bash
cd revision/m5/training
# Optional: inspect setup_4090.sh before using it to configure an environment.
export RESULTS_ROOT=/absolute/path/to/new-m5-output
export CSI_CACHE_ROOT=/absolute/path/to/csi-cache
export VIDEO_CACHE_ROOT=/absolute/path/to/video-cache
bash launch_4090.sh /absolute/path/to/CRISP-AX
source activate_env.sh
python -B run_m5.py status --output-root "$RESULTS_ROOT"
```

The pipeline verifies inputs, obtains the three recorded Kinetics-400 weights, builds CSI/video caches, trains sequentially and packages results. CSI_CACHE_ROOT and VIDEO_CACHE_ROOT can select compatible existing caches. Re-running the launcher skips completed verified runs; incomplete runs restart from the original seed in a new attempt directory, not from an interrupted epoch.

Preserve the frozen ordered splits and all 105 training configurations. CSI batch size is 32; learning rate/dropout are 0.001/0.5 except Transformer 0.0003/0.1. Video batch size is 16, learning rate and weight decay 0.0001, with AMP and pretrained weights. Maximum epochs 50, patience 10, workers 8. Class weights are recomputed from retained training samples only. Compare original and retrained predictions on the identical retained test set; also retain original scores on the original test set. Aggregate equally across five seeds or ten folds, use ddof=0 and calculate percentage-point differences before rounding.

Successful completion requires summary/status.json with complete=true and completed=105. summary/aggregate_comparison.csv holds comparisons. The complete evidence ZIP and its SHA file contain predictions, settings, exclusions, splits, histories, environment, logs and summaries; weights remain in the training output. For diagnosis only, python -B run_m5.py pack --allow-partial creates explicitly partial evidence. This guide does not rerun any experiment.
