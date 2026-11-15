"""Audit archived baseline membership and rescore after test-only warning exclusion.

Run from the repository root in the pytorch environment. No model is trained or
changed. Inputs are hashed and rechecked before outputs are written.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "baseline/outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence"
RELEASE = None
METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "weighted_f1")
SOURCES: dict[str, str] = {}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path: Path) -> Path:
    SOURCES[str(path.resolve())] = sha(path)
    return path


def rows(path: Path) -> list[dict]:
    with source(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def data(path: Path) -> dict:
    return json.loads(source(path).read_text(encoding="utf-8-sig"))


def evaluate(predictions: list[dict], classes: list[str]) -> dict[str, float]:
    truth = np.asarray([int(row["true_index"]) for row in predictions])
    pred = np.asarray([int(row["pred_index"]) for row in predictions])
    n = len(classes)
    assert truth.size and truth.min() >= 0 and truth.max() < n
    assert pred.min() >= 0 and pred.max() < n
    matrix = np.bincount(truth * n + pred, minlength=n * n).reshape(n, n)
    support = matrix.sum(axis=1)
    assert (support > 0).all(), "Class coverage changed after filtering"
    tp = matrix.diagonal()
    class_f1 = np.divide(2 * tp, support + matrix.sum(axis=0), dtype=float)
    calculated = {
        "accuracy": float(tp.sum() / support.sum()),
        "macro_f1": float(class_f1.mean()),
        "balanced_accuracy": float((tp / support).mean()),
        "weighted_f1": float(np.average(class_f1, weights=support)),
    }
    # Independently count sample-ID sets per class instead of using the matrix.
    truth_ids = [{row["sample_id"] for row in predictions if int(row["true_index"]) == i} for i in range(n)]
    pred_ids = [{row["sample_id"] for row in predictions if int(row["pred_index"]) == i} for i in range(n)]
    direct_f1 = [2 * len(a & b) / (len(a) + len(b)) for a, b in zip(truth_ids, pred_ids)]
    independent = {
        "accuracy": sum(row["true_index"] == row["pred_index"] for row in predictions) / len(predictions),
        "macro_f1": sum(direct_f1) / n,
        "balanced_accuracy": sum(len(a & b) / len(a) for a, b in zip(truth_ids, pred_ids)) / n,
        "weighted_f1": sum(value * len(a) for value, a in zip(direct_f1, truth_ids)) / len(predictions),
    }
    assert max(abs(calculated[k] - independent[k]) for k in METRICS) < 1e-12
    return calculated


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    source(Path(__file__).resolve())
    manifest_rows = rows(RELEASE / "manifests/archive_index.csv")
    manifest = {row["sample_id"]: row for row in manifest_rows}
    assert len(manifest) == len(manifest_rows) == 7201
    humans = {sid: row for sid, row in manifest.items() if row["person_id"] != "NONE"}
    assert len(humans) == 6960
    warnings = rows(RELEASE / "reports/original_7024/full_audit/anomalies.csv")
    warning_ids = {row["sample_id"] for row in warnings}
    assert len(warning_ids) == len(warnings) == 18
    flagged = warning_ids & humans.keys()
    assert len(flagged) == 17
    assert all(manifest[sid]["status"] == manifest[sid]["sync_quality_flags"] == "ok" for sid in warning_ids)

    m4_checks = {}  # Manuscript bookkeeping is outside this numerical calculation.

    result_rows, membership_rows = [], []
    group_predictions = defaultdict(list)
    split_sources = Counter()
    reproduction_max_error = 0.0
    for pred_path in sorted(EVIDENCE.glob("*/*/predictions.csv")):
        run = pred_path.parent
        family, replicate = run.relative_to(EVIDENCE).parts
        protocol = "in_domain" if "in_domain" in family else "loso"
        modality = "video" if family.startswith("video_") else "csi"
        model = family.removeprefix("video_").removeprefix(protocol + "_")
        config, saved = data(run / "run_config.json"), data(run / "metrics.json")
        classes = config["class_names"]
        assert len(classes) == 14
        predictions = rows(pred_path)
        ids = {row["sample_id"] for row in predictions}
        assert len(ids) == len(predictions) and ids <= humans.keys()
        for row in predictions:
            assert row["true_label"] == classes[int(row["true_index"])] == humans[row["sample_id"]]["action_id"]
            assert row["pred_label"] == classes[int(row["pred_index"])]

        split_path = run / "split_assignments.csv"
        if split_path.exists():
            assignment = rows(split_path)
            split_map = {row["sample_id"]: row["split"].replace("validation", "val") for row in assignment}
            assert len(assignment) == len(split_map) == 6960
            assert split_map.keys() == humans.keys()
            membership_source = "saved_split_assignments"
        else:
            assert protocol == "loso" and modality == "csi"
            fold = config["fold"]
            people = set(fold["train_people"]) | {fold["val_person"], fold["test_person"]}
            assert people == {row["person_id"] for row in humans.values()} and len(people) == 10
            split_map = {
                sid: ("test" if row["person_id"] == fold["test_person"] else
                      "val" if row["person_id"] == fold["val_person"] else "train")
                for sid, row in humans.items()
            }
            counts = Counter(split_map.values())
            assert all(counts[part] == fold[part + "_samples"] for part in ("train", "val", "test"))
            membership_source = "reconstructed_from_saved_participant_fold"
        assert set(split_map.values()) == {"train", "val", "test"}
        assert {sid for sid, part in split_map.items() if part == "test"} == ids
        split_sources[membership_source] += 1
        for sid in sorted(flagged):
            membership_rows.append({"family": family, "replicate": replicate, "sample_id": sid,
                                    "split": split_map[sid], "membership_source": membership_source,
                                    "test_prediction_observed": sid in ids})
        before = evaluate(predictions, classes)
        error = max(abs(before[k] - saved[k]) for k in METRICS)
        reproduction_max_error = max(reproduction_max_error, error)
        assert error < 1e-12 and saved["num_samples"] == len(predictions)
        retained = [row for row in predictions if row["sample_id"] not in flagged]
        after = evaluate(retained, classes)
        row = {"protocol": protocol, "modality": modality, "model": model, "family": family,
               "replicate": replicate, "original_test_n": len(predictions), "filtered_test_n": len(retained),
               "removed_test_n": len(predictions) - len(retained),
               "flagged_train_n": sum(split_map[sid] == "train" for sid in flagged),
               "flagged_val_n": sum(split_map[sid] == "val" for sid in flagged),
               "split_evidence": membership_source}
        for key in METRICS:
            row.update({key + "_before": before[key], key + "_after": after[key],
                        key + "_delta_pp": 100 * (after[key] - before[key])})
        result_rows.append(row)
        group_predictions[family].extend(ids)

    assert len(result_rows) == 105 and len(group_predictions) == 14
    groups = defaultdict(list)
    for row in result_rows:
        groups[(row["protocol"], row["modality"], row["model"])].append(row)
    aggregate_rows = []
    for (protocol, modality, model), runs in sorted(groups.items()):
        assert len(runs) == (5 if protocol == "in_domain" else 10)
        if protocol == "loso":
            observed = group_predictions[runs[0]["family"]]
            assert len(observed) == len(set(observed)) == 6960 and set(observed) == humans.keys()
            assert sum(row["removed_test_n"] for row in runs) == 17
        aggregate = {"protocol": protocol, "modality": modality, "model": model, "runs": len(runs),
                     "removed_test_n_sum": sum(row["removed_test_n"] for row in runs)}
        for key in METRICS:
            for variant in ("before", "after"):
                values = [row[key + "_" + variant] for row in runs]
                aggregate[key + "_" + variant + "_mean"] = float(np.mean(values))
                aggregate[key + "_" + variant + "_std_ddof0"] = float(np.std(values, ddof=0))
            aggregate[key + "_mean_delta_pp"] = 100 * (aggregate[key + "_after_mean"] - aggregate[key + "_before_mean"])
        aggregate_rows.append(aggregate)
    ranks = {}
    for protocol in ("in_domain", "loso"):
        subset = [row for row in aggregate_rows if row["protocol"] == protocol]
        ranks[protocol] = {variant: [row["modality"] + "/" + row["model"] for row in
                                   sorted(subset, key=lambda row: row["macro_f1_" + variant + "_mean"], reverse=True)]
                           for variant in ("before", "after")}
        ranks[protocol]["unchanged"] = ranks[protocol]["before"] == ranks[protocol]["after"]

    unchanged = all(sha(ROOT / path) == digest for path, digest in SOURCES.items())
    assert unchanged, "An input changed during the analysis"
    summary = {
        "scope": "R4-m5 fixed-prediction warning sensitivity",
        "warning_n": 18, "human_warning_n": 17, "unoccupied_warning_n": 1,
        "warning_type_counts": dict(Counter(row["quality_flags"] for row in warnings)),
        "warning_manifest_status": "All 18 have status=ok and sync_quality_flags=ok; audit warnings are separate fields.",
        "all_runs_retain_17_flagged_humans_in_eligible_6960": True,
        "runs": 105, "split_evidence_counts": dict(split_sources),
        "metrics_reproduction_max_abs_error": reproduction_max_error,
        "independent_metric_check": "All four confusion-matrix metrics match independent sample-ID set calculations within 1e-12, before and after filtering.",
        "all_14_classes_present_after_filtering": True,
        "aggregation": "Unweighted mean over the original 5 seeds or 10 folds; population SD (ddof=0); deltas from unrounded means.",
        "ranking_macro_f1": ranks,
        "mean_delta_pp_ranges": {key: [min(row[key + "_mean_delta_pp"] for row in aggregate_rows),
                                        max(row[key + "_mean_delta_pp"] for row in aggregate_rows)] for key in METRICS},
        "largest_abs_run_macro_f1_delta": max(result_rows, key=lambda row: abs(row["macro_f1_delta_pp"])),
        "m4_current_hash_matches": m4_checks,
        "source_files_unchanged": unchanged,
        "source_sha256": SOURCES,
        "limitations": "Only flagged test predictions were removed from scoring. Training/validation membership, weights, original predictions and split assignments are unchanged. This does not measure exclusion before training.",
    }
    write_csv(OUT / "per_run_metrics.csv", result_rows)
    write_csv(OUT / "aggregate_metrics.csv", aggregate_rows)
    write_csv(OUT / "flagged_sample_membership.csv", membership_rows)
    (OUT / "verification.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = ["# Fixed-prediction warning sensitivity", "",
              "105 original runs; 17 flagged human records. Predictions and training are unchanged.",
              "See aggregate_metrics.csv, per_run_metrics.csv and verification.json."]
    (OUT / 'README.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps({'runs':105,'max_metric_error':reproduction_max_error,'output':str(OUT)},indent=2))


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    RELEASE=args.dataset_root.resolve();OUT=args.output.resolve()
    if OUT.exists():parser.error('Choose a new output directory')
    OUT.mkdir(parents=True)
    main()
