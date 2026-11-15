# Video baseline reproduction

These historical experiments use 6,960 human windows and 14 activities; background_idle is excluded. The selected dataset now contains 7,201 records, but the original human baseline cohort is unchanged. Warning-exclusion retraining uses a separate 6,943-record cohort.

Video input: 16 uniformly selected frames, RGB uint8 cache (16,128,171,3), model input (3,16,112,112). Training uses random crops and horizontal flipping with probability 0.5; validation/test use center crops. Models: r3d_18, mc3_18 and r2plus1d_18 with corresponding Kinetics-400 weights. AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, CUDA AMP.

In-domain evaluation uses person-by-action stratification, 65/17.5/17.5 percent splits (4,547/1,192/1,221 records), seeds 2026-2030. Subject-wise LOSO uses ten folds: test P01 through P10, validation the next participant cyclically, and eight training participants. Class weights use training data only. Training runs up to 50 epochs with validation Macro-F1 selection and patience 10. Report Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1 and per-class results. Standard deviations use the population convention.

Install requirements.txt in a compatible PyTorch environment. Run commands from this directory. Set paths to the extracted CRISP-AX dataset and writable cache/output directories; source-ref values in historical records are provenance labels, not usable filesystem paths.

```bash
python -m pip install -r requirements.txt
python build_cache.py --help
python run_in_domain.py --help
python run_loso.py --help
```

Use the archived run configurations and split assignments to reproduce the exact historical settings. Cache preparation is separate from training. Validate manifest paths before running. Training outputs include run_config.json, history.csv, metrics.json, predictions.csv and confusion matrices; checkpoints are generated during training and are not supplied by this archive. Historical numerical evidence and source code remain unchanged. Processed metadata may require the field adaptation described in the dataset FIELD_GUIDE.en.md. This package does not provide a multimodal fusion baseline.
