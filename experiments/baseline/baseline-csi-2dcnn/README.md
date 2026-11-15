# CSI baseline reproduction

These historical experiments use 6,960 human windows and 14 activities; background_idle is excluded. The selected dataset now contains 7,201 records, but the original human baseline cohort is unchanged. Warning-exclusion retraining uses a separate 6,943-record cohort.

CSI input: (2,256,128). Parse the 272-byte FeitCSI header and signed int16 complex samples; use log1p(abs(CSI)), interpolate low-energy carriers on the frequency grid, select 256 packet positions and 128 subcarrier positions, then standardize each RX within the window. Models: CNN2D, ResNet-18, BiLSTM and Transformer. The default CNN has convolution channels 32/64/128 and classifier widths 256/128. Use recorded run_config.json files for architecture-specific optimizer, learning rate and dropout.

In-domain evaluation uses person-by-action stratification, 65/17.5/17.5 percent splits (4,547/1,192/1,221 records), seeds 2026-2030. Subject-wise LOSO uses ten folds: test P01 through P10, validation the next participant cyclically, and eight training participants. Class weights use training data only. Training runs up to 50 epochs with validation Macro-F1 selection and patience 10. Report Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1 and per-class results. Standard deviations use the population convention.

Install requirements.txt in a compatible PyTorch environment. Run commands from this directory. Set paths to the extracted CRISP-AX dataset and writable cache/output directories; source-ref values in historical records are provenance labels, not usable filesystem paths.

```bash
python -m pip install -r requirements.txt
python build_cache.py --help
python run_in_domain.py --help
python run_loso.py --help
```

Use the archived run configurations and split assignments to reproduce the exact historical settings. Cache preparation is separate from training. Validate manifest paths before running. Training outputs include run_config.json, history.csv, metrics.json, predictions.csv and confusion matrices; checkpoints are generated during training and are not supplied by this archive. Historical numerical evidence and source code remain unchanged. Processed metadata may require the field adaptation described in the dataset FIELD_GUIDE.en.md. This package does not provide a multimodal fusion baseline.
