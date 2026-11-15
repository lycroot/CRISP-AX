# Validation — 15 November 2026

The local repository checks passed. Details are recorded in [VALIDATION.json](VALIDATION.json).

| Check | Result |
| --- | --- |
| Chinese text and filenames | None in the distributed experiment snapshot |
| Markdown targets and imported source inventory | All present |
| CSI tests | 38 passed, none skipped |
| Video tests | 47 passed, none skipped |
| Real CSI/video cache checks | One released sample per modality passed |
| Original/retrained/context prediction metrics | All 240 runs matched; maximum error 2.23e-16 |
| R1 extraction | All 1,360 released records matched archived curves exactly |
| Context preparation | All 3,638 records and frozen split inputs accepted |
| Warning rescoring | All 105 runs reproduced |
| Historical unoccupied/kitchen feature analysis | Seven result files matched within 1e-12 |
| English context/kitchen/unoccupied plotting | Completed using bundled fonts |

The original experimental results were preserved. Full 105/30-run GPU training was not repeated; tests include small synthetic training checks. Historical raw-data audits require their original acquisition inputs/caches/checkpoints through [explicit path configuration](PATHS.md); numerical saved-feature reproduction is self-contained.

The 34 data ZIPs and source upload ZIPs were not modified. Current file checksums are in the root SHA256SUMS.txt; older source manifests remain labelled historical provenance.
