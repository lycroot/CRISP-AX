<p align="center">
  <img src=".github/assets/crisp-ax.svg" width="100%" alt="CRISP-AX · Paired Wi-Fi CSI and RGB video · 7,201 pairs · 4 rooms · 10 participants">
</p>

<p align="center">
  <a href="https://www.nature.com/articles/s41597-026-09169-w"><img src=".github/assets/journal.svg" height="21" alt="Scientific Data 2026"></a>
  <a href="https://doi.org/10.5281/zenodo.24269427"><img src=".github/assets/dataset.svg" height="21" alt="Zenodo v1.0.1"></a>
  <a href="https://creativecommons.org/licenses/by/4.0/"><img src=".github/assets/data-license.svg" height="21" alt="Data CC BY 4.0"></a>
  <a href="LICENSE"><img src=".github/assets/code-license.svg" height="21" alt="Code MIT"></a>
</p>

<h3 align="center"><a href="https://www.nature.com/articles/s41597-026-09169-w">Paired Wi-Fi channel state information and RGB video <br>dataset for household activities and unoccupied states</a></h3>

<p align="center">
  <strong>Pengcheng Gao</strong> &amp; <strong>Yunchuang Liu</strong> &nbsp;·&nbsp; <em>Scientific Data</em> &nbsp;·&nbsp; 23 December 2026
</p>

<p align="center">
  <a href="https://www.nature.com/articles/s41597-026-09169-w"><img src=".github/assets/paper.svg" width="16" height="16" alt=""> <strong>Paper</strong></a> &nbsp;&nbsp;
  <a href="https://doi.org/10.5281/zenodo.24269427"><img src=".github/assets/download.svg" width="16" height="16" alt=""> <strong>Dataset</strong></a> &nbsp;&nbsp;
  <a href="#reproducing-the-experiments"><img src=".github/assets/code.svg" width="16" height="16" alt=""> <strong>Experiments</strong></a> &nbsp;&nbsp;
  <a href="#citation"><img src=".github/assets/quote.svg" width="16" height="16" alt=""> <strong>Citation</strong></a>
</p>

## Dataset overview

**CRISP-AX** pairs Wi-Fi channel state information (CSI) with RGB video of everyday activities, simulated falls and unoccupied rooms. Each pair shares a sample ID that links the CSI recording, video clip and metadata for the same time window.

| Subset | Pairs | Coverage |
| --- | ---: | --- |
| Human activities | 6,960 | 10 participants performing 14 activities across a living room, bedroom and bathroom |
| Unoccupied rooms | 241 | 17 combinations of room and recording condition, including kitchen experiments |
| **Total** | **7,201** | **34 sessions across 4 rooms** |

<details>
<summary>Recording specifications and alignment</summary>

- **Wi-Fi CSI** · Intel AX210, IEEE 802.11ax, 5 GHz, 80 MHz bandwidth, 996 subcarriers per packet and a nominal rate of 100 Hz.
- **RGB video** · 640 × 360 pixels. Faces were blurred in the human activity clips.
- **Timing** · Software pairs each CSI segment and video clip using recorded acquisition times. A shared window does not establish frame-by-frame synchronization.

</details>

## Data availability

Download **CRISP-AX v1.0.1** from [Zenodo](https://doi.org/10.5281/zenodo.24269427) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset DOI is [10.5281/zenodo.24269427](https://doi.org/10.5281/zenodo.24269427).

1. Download the 34 session archives, `CRISP-AX_S01_processed.zip` through `CRISP-AX_S34_processed.zip`, and `CRISP-AX_support_processed.zip`.
2. Verify the archives against `SHA256SUMS.txt` and extract all 35 ZIP files into a common directory outside this repository.
3. Use the extracted `CRISP-AX/` folder as your dataset root. Open `manifests/archive_index.csv` to find the CSI, video and metadata paths for each sample.

## Reproducing the experiments

Start with the [experiment guide](experiments/README.md) to set up the environment and run the analyses. To inspect the archived results without training a model, open the [results index](experiments/docs/RESULTS.md).

| Task | Repository entry point |
| --- | --- |
| Train four CSI and three video models on the human activity subset | [Baseline guide](experiments/baseline/README.md) · 105 original runs |
| Check the effect of quality flags or a change of room | [Additional experiments](experiments/revision/README.md) |
| Inspect validation checks and known limitations | [Validation report](experiments/docs/AUDIT.md) |
| Trace how the original recordings were processed | [Data processing scripts](data_processing) · requires original inputs |

<details>
<summary>Verify a local copy of the experiment files</summary>

From a clone of this repository, activate a PyTorch environment with Python 3.10 or later. The verifier checks the files under `experiments/`.

```bash
mamba activate pytorch
cd experiments
python -m pip install -r requirements.txt
python tools/verify_repository.py
```

</details>

<details>
<summary>Original scripts and historical results</summary>

The original [CSI](baseline-csi-2dcnn) and [video](baseline-video-r3d18) directories retain their early project names. The [original processing steps and baseline commands](https://github.com/lycroot/CRISP-AX/blob/5f5979f75603b7bf3aa36def39148d7f106f6020/README.md#data-processing) remain available. The processing scripts use raw recordings and internal review files that are outside the public download.

Historical analyses of unoccupied rooms used 203 supplemental recordings. The release retained 177 of those recordings. See the [sample membership table](experiments/revision/report-evidence/historical-203-current-membership.csv) for the mapping.

</details>

## Citation

If you use CRISP-AX, please cite the paper and the version of the dataset you used.

### Paper

Gao, P. & Liu, Y. [Paired Wi-Fi channel state information and RGB video dataset for household activities and unoccupied states](https://www.nature.com/articles/s41597-026-09169-w). *Scientific Data* (2026). DOI [10.1038/s41597-026-09169-w](https://www.nature.com/articles/s41597-026-09169-w)

```bibtex
@article{gao2026crispax,
  author  = {Gao, Pengcheng and Liu, Yunchuang},
  title   = {Paired {Wi-Fi} channel state information and {RGB} video
             dataset for household activities and unoccupied states},
  journal = {Scientific Data},
  year    = {2026},
  doi     = {10.1038/s41597-026-09169-w},
  url     = {https://www.nature.com/articles/s41597-026-09169-w}
}
```

### Dataset

Liu, Y. & Gao, P. [CRISP-AX, a window-level paired Wi-Fi CSI and RGB video dataset for household activities and unoccupied states](https://doi.org/10.5281/zenodo.24269427). Version 1.0.1. Zenodo (2026).

```bibtex
@misc{liu2026crispax,
  author    = {Liu, Yunchuang and Gao, Pengcheng},
  title     = {{CRISP-AX}, a window-level paired {Wi-Fi CSI} and {RGB}
               video dataset for household activities and unoccupied states},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.1},
  doi       = {10.5281/zenodo.24269427},
  url       = {https://doi.org/10.5281/zenodo.24269427}
}
```

### Software

The [original software archive](https://doi.org/10.5281/zenodo.22806487) (DOI 10.5281/zenodo.22806487) predates the additional experiments. For those analyses, reference the [experiment files at commit `5f5979f`](https://github.com/lycroot/CRISP-AX/tree/5f5979f75603b7bf3aa36def39148d7f106f6020/experiments).

## License

Code is available under the [MIT License](LICENSE). The dataset is available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
