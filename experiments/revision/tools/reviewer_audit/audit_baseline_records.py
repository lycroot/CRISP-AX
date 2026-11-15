"""Read-only audit of saved baseline records and released human video clips.

This program never imports a model, trains, runs inference, or changes inputs.
Run in the user-requested environment: mamba activate pytorch.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = ("train", "validation", "test")
ACTIONS = ("bed_fall_sim", "bend_pick", "brush_teeth", "fall_like", "get_up",
           "lie_down", "post_fall_wave", "reading", "sit_down", "stand_up",
           "support_wall", "turn_over", "walk", "wash_hands")


def sha(path):
    before = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Input changed while reading: {path}")
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def normalize_source(value):
    # Keep the complete relative path; identical basenames in different sessions
    # are distinct recordings. Do not infer recording identity from basename.
    return str(value).replace("\\", "/").strip().casefold()


def interval_pairs(records):
    """All overlaps in inclusive [start, end] intervals, grouped by source."""
    groups = defaultdict(list)
    for row in records:
        groups[row["source_video"]].append(row)
    pairs = []
    for source, rows in sorted(groups.items()):
        active = []
        for row in sorted(rows, key=lambda r: (r["frame_start"], r["frame_end"], r["sample_id"])):
            active = [other for other in active if other["frame_end"] >= row["frame_start"]]
            for other in active:
                pairs.append({"source_video": source,
                              "sample_id_a": other["sample_id"], "sample_id_b": row["sample_id"],
                              "overlap_frames": min(other["frame_end"], row["frame_end"])
                              - max(other["frame_start"], row["frame_start"]) + 1})
            active.append(row)
    return pairs


def in_domain_assignment(manifest, seed):
    groups = defaultdict(list)
    for sid, row in manifest.items():
        groups[(row["person_id"], row["action_id"])].append(sid)
    rng = random.Random(seed)
    result = {}
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        ntrain = round(len(ids) * .65)
        nval = (len(ids) - ntrain) // 2
        for part, members in zip(PARTS, (ids[:ntrain], ids[ntrain:ntrain+nval], ids[ntrain+nval:])):
            result.update({sid: part for sid in members})
    return result


def prediction_metrics(rows, classes):
    matrix = [[0] * len(classes) for _ in classes]
    for row in rows:
        matrix[int(row["true_index"])][int(row["pred_index"])] += 1
    supports = [sum(r) for r in matrix]
    predicted = [sum(r[j] for r in matrix) for j in range(len(classes))]
    f1s = [2 * matrix[i][i] / (supports[i] + predicted[i])
           if supports[i] + predicted[i] else 0.0 for i in range(len(classes))]
    recalls = [matrix[i][i] / supports[i] if supports[i] else 0.0 for i in range(len(classes))]
    total = len(rows)
    return {"accuracy": sum(matrix[i][i] for i in range(len(classes))) / total,
            "balanced_accuracy": math.fsum(recalls) / len(classes),
            "macro_f1": math.fsum(f1s) / len(classes),
            "weighted_f1": math.fsum(a * b for a, b in zip(f1s, supports)) / total}


def audit(args):
    started = time.time()
    release, evidence, out = args.release.resolve(), args.evidence.resolve(), args.out.resolve()
    for source in (release, evidence):
        if out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError("Audit output must be separate from source directories")
    out.mkdir(parents=True, exist_ok=True)
    issues, inputs = [], []

    def check(condition, category, context, detail):
        if not condition:
            issues.append({"category": category, "context": context, "detail": str(detail)})
        return condition

    def record_input(path):
        info = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        inputs.append(info)
        return info["sha256"]

    manifest_path = release / "manifests/archive_index.csv"
    manifest_sha = record_input(manifest_path)
    all_rows = read_csv(manifest_path)
    human_rows = [r for r in all_rows if r["person_id"] != "NONE" and r["action_id"] in ACTIONS]
    manifest = {r["sample_id"]: r for r in human_rows}
    check(len(manifest) == len(human_rows), "manifest_duplicate_id", "manifest", len(human_rows)-len(manifest))
    check(len(manifest) == 6960, "unexpected_human_count", "manifest", len(manifest))
    check(all(r["status"] == r["sync_quality_flags"] == "ok" for r in human_rows),
          "manifest_filter_difference", "manifest", "Some human rows would be filtered by the baseline loader")
    ids = set(manifest)
    people = sorted({r["person_id"] for r in human_rows})

    # Bind the renamed local release to the historical tracked manifest without
    # restoring or changing the user's removed dataset directory.
    head = "user-supplied historical manifest"
    historical_bytes = external("historical_manifest").read_bytes()
    historical_sha = hashlib.sha256(historical_bytes).hexdigest()
    historical_rows = list(csv.DictReader(io.StringIO(historical_bytes.decode("utf-8-sig"))))
    historical_rows_equal = all_rows == historical_rows
    # Git stores LF while this release CSV uses CRLF. Preserve both hashes and
    # compare parsed records; a line-ending difference is not a data discrepancy.
    line_endings_only = (manifest_path.read_bytes().replace(b"\r\n", b"\n")
                         == historical_bytes.replace(b"\r\n", b"\n"))
    check(historical_rows_equal, "historical_manifest_record_mismatch", "manifest", historical_sha)
    for source in (Path(__file__).resolve(), ROOT.parent / "baseline/baseline-csi-2dcnn/axhome_csi/splits.py",
                   ROOT.parent / "baseline/baseline-csi-2dcnn/axhome_csi/training.py",
                   ROOT.parent / "baseline/baseline-video-r3d18/train_fold.py",
                   ROOT.parent / "baseline/baseline-video-r3d18/axhome_video/splits.py",
                   ROOT.parent / "baseline/baseline-video-r3d18/axhome_video/cache.py",
                   external("historical_upload_audit")):
        record_input(source)
    protected = []
    protected_before = {str(p): sha(p) for p in protected}

    # Metadata intervals refer to inclusive original frame indices, not MP4 PTS.
    videos = []
    for i, (sid, row) in enumerate(sorted(manifest.items()), 1):
        path = release / row["archive_metadata_path"]
        if not check(path.is_file(), "metadata_missing", sid, str(path)):
            continue
        digest = record_input(path)
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        sync, sl = meta["source_sync_row"], meta["slice_result"]
        for part_name, part in (("sync", sync), ("slice", sl)):
            for field in ("sample_id", "person_id", "action_id", "environment_id", "session_id", "trial_id"):
                check(part[field] == row[field], "metadata_identity_mismatch", sid, f"{part_name}.{field}")
        source = normalize_source(sl["video_in_path"])
        check(source == normalize_source(sync["video_path"]), "source_video_mismatch", sid, sync["video_path"])
        a, b = int(sl["frame_start_idx_padded"]), int(sl["frame_end_idx_padded"])
        frame_count = int(row["video_frames_written"])
        check(0 <= a <= b < int(sync["video_frame_count_total"]), "source_frame_bounds", sid, (a, b))
        check(b-a+1 == frame_count == int(sl["video_frames_written"]) == int(sl["video_frames_expected"]),
              "frame_count_mismatch", sid, (a, b, frame_count))
        check(int(sl["frame_start_idx_raw"]) == int(sync["frame_start_idx_raw"])
              and int(sl["frame_end_idx_raw"]) == int(sync["frame_end_idx_raw"]),
              "raw_frame_bounds_mismatch", sid, "sync and slice raw intervals differ")
        vp = release / row["archive_video_path"]
        check(vp.is_file(), "video_missing", sid, str(vp))
        if vp.is_file():
            check(vp.stat().st_size == int(row["video_size_bytes"]), "video_size_mismatch", sid, vp.stat().st_size)
        videos.append({"sample_id": sid, "person_id": row["person_id"], "action_id": row["action_id"],
                       "environment_id": row["environment_id"], "source_video": source,
                       "source_video_recorded": sl["video_in_path"],
                       "frame_start": a, "frame_end": b, "frames": frame_count,
                       "metadata_sha256": digest, "video_path": row["archive_video_path"],
                       "video_bytes": vp.stat().st_size if vp.is_file() else 0, "video_sha256": ""})
        if i % 2000 == 0:
            print(f"metadata {i}/{len(manifest)}", flush=True)

    overlaps = interval_pairs(videos)
    source_groups = defaultdict(list)
    for row in videos:
        source_groups[row["source_video"]].append(row["sample_id"])
    source_persons = {source: sorted({manifest[sid]["person_id"] for sid in members})
                      for source, members in source_groups.items()}

    # Read every complete released human MP4 byte stream; do not use a partial
    # prefix hash or interpret different encodings as visually different clips.
    def video_hash(row):
        path = release / row["video_path"]
        return sha(path) if path.is_file() else ""

    print(f"hashing {len(videos)} videos ({sum(r['video_bytes'] for r in videos)/1024**3:.2f} GiB)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for i, (row, digest) in enumerate(zip(videos, executor.map(video_hash, videos)), 1):
            row["video_sha256"] = digest
            if i % 1000 == 0:
                print(f"video SHA256 {i}/{len(videos)}", flush=True)
    hash_groups = defaultdict(list)
    for row in videos:
        if row["video_sha256"]:
            hash_groups[row["video_sha256"]].append(row["sample_id"])
    duplicate_pairs = [{"sha256": digest, "sample_id_a": a, "sample_id_b": b}
                       for digest, members in sorted(hash_groups.items()) if len(members) > 1
                       for a, b in itertools.combinations(sorted(members), 2)]

    run_rows, assignments, shared_sources, cross_pairs = [], {}, [], []
    predictions_by_group = defaultdict(list)
    configs = sorted(evidence.glob("*/*/run_config.json"))
    check(len(configs) == 105, "unexpected_run_count", "evidence", len(configs))
    expected_groups = {f"{p}_{arch}" for p in ("in_domain", "loso")
                       for arch in ("cnn2d", "resnet18", "bilstm", "transformer")}
    expected_groups |= {f"video_{p}_{arch}" for p in ("in_domain", "loso")
                        for arch in ("r3d_18", "mc3_18", "r2plus1d_18")}
    check({p.parent.parent.name for p in configs} == expected_groups,
          "model_group_coverage", "evidence", sorted(p.parent.parent.name for p in configs))
    for group in expected_groups:
        expected_runs = ({f"test_{p}_val_{people[(i+1) % len(people)]}" for i, p in enumerate(people)}
                         if "loso" in group else {f"seed_{seed}" for seed in range(2026, 2031)})
        actual_runs = {p.parent.name for p in configs if p.parent.parent.name == group}
        check(actual_runs == expected_runs, "group_partition_coverage", group,
              {"missing": sorted(expected_runs-actual_runs), "extra": sorted(actual_runs-expected_runs)})
    expected_indomain = {seed: in_domain_assignment(manifest, seed) for seed in range(2026, 2031)}
    for config_path in configs:
        folder = config_path.parent
        group, run = folder.parent.name, folder.name
        key = f"{group}/{run}"
        count_before = len(issues)
        config = json.loads(config_path.read_text(encoding="utf-8-sig"))
        record_input(config_path)
        classes = config["class_names"]
        check(tuple(classes) == ACTIONS, "class_order_mismatch", key, classes)
        protocol = "loso" if "loso" in group else "in_domain"
        modality = "video" if group.startswith("video_") else "csi"
        seed = int(config["training_config"]["seed"])
        if protocol == "loso":
            fold = config["fold"]
            test_person, val_person = fold["test_person"], fold["val_person"]
            declared_people = fold["train_people"]
            check(test_person in people and val_person in people and test_person != val_person,
                  "invalid_loso_people", key, (test_person, val_person))
            check(set(declared_people) == set(people)-{test_person, val_person}
                  and len(declared_people) == len(set(declared_people)), "invalid_train_people", key, declared_people)
            check(run == f"test_{test_person}_val_{val_person}", "run_name_config_mismatch", key, fold)
            expected = {sid: ("test" if r["person_id"] == test_person else
                             "validation" if r["person_id"] == val_person else "train") for sid, r in manifest.items()}
            expected_counts = fold.get("counts", {"train": fold.get("train_samples"),
                                                  "validation": fold.get("val_samples"), "test": fold.get("test_samples")})
        else:
            test_person, val_person = "", ""
            split_info = config.get("split", config.get("in_domain_split"))
            expected_counts = split_info["counts"]
            check(run == f"seed_{seed}" and seed == int(split_info["seed"]),
                  "run_seed_mismatch", key, seed)
            expected = expected_indomain[seed]

        split_path = folder / "split_assignments.csv"
        duplicate_ids = id_intersections = person_intersections = 0
        if split_path.is_file():
            record_input(split_path)
            rows = read_csv(split_path)
            id_counts = Counter(r["sample_id"] for r in rows)
            duplicate_ids = sum(n-1 for n in id_counts.values() if n > 1)
            check(duplicate_ids == 0, "split_duplicate_id", key, duplicate_ids)
            check(set(id_counts) == ids, "split_universe_mismatch", key,
                  {"missing": sorted(ids-set(id_counts)), "extra": sorted(set(id_counts)-ids)})
            parts = {p: {r["sample_id"] for r in rows if r["split"] == p} for p in PARTS}
            id_intersections = sum(len(parts[a] & parts[b]) for a, b in itertools.combinations(PARTS, 2))
            check(id_intersections == 0, "cross_split_sample_id", key, id_intersections)
            for row in rows:
                sid = row["sample_id"]
                check(row["split"] in PARTS, "unknown_split", key, row)
                if sid not in manifest:
                    continue
                for field, mf in (("person_id", "person_id"), ("action_id", "action_id"), ("archive_session", "archive_session_id")):
                    check(row[field] == manifest[sid][mf], "split_manifest_identity", key, f"{sid}:{field}")
                check(int(row["seed"]) == seed, "split_seed_mismatch", key, sid)
            assigned = {r["sample_id"]: r["split"] for r in rows}
            assignment_evidence = "saved_csv"
            check(assigned == expected, "assignment_rule_mismatch", key,
                  sum(assigned.get(sid) != part for sid, part in expected.items()))
        else:
            check(protocol == "loso" and modality == "csi", "unexpected_missing_split", key, str(split_path))
            assigned = expected.copy()
            assignment_evidence = "config_reconstructed"
            parts = {p: {sid for sid, part in assigned.items() if part == p} for p in PARTS}
        counts = Counter(assigned.values())
        check(dict(counts) == expected_counts, "split_count_config_mismatch", key, (dict(counts), expected_counts))
        part_people = {p: {manifest[sid]["person_id"] for sid in members if sid in manifest} for p, members in parts.items()}
        person_intersections = sum(len(part_people[a] & part_people[b]) for a, b in itertools.combinations(PARTS, 2))
        if protocol == "loso":
            check(person_intersections == 0, "cross_split_loso_person", key, part_people)
        else:
            strata = {(r["person_id"], r["action_id"]) for r in manifest.values()}
            for p, members in parts.items():
                present = {(manifest[sid]["person_id"], manifest[sid]["action_id"]) for sid in members if sid in manifest}
                check(present == strata, "in_domain_missing_stratum", key, p)
        assignments[key] = assigned

        pred_path = folder / "predictions.csv"
        record_input(pred_path)
        preds = read_csv(pred_path)
        pred_ids = [r["sample_id"] for r in preds]
        check(len(pred_ids) == len(set(pred_ids)), "prediction_duplicate_id", key, len(pred_ids)-len(set(pred_ids)))
        check(set(pred_ids) == parts["test"], "prediction_test_coverage", key,
              {"missing": sorted(parts["test"]-set(pred_ids)), "extra": sorted(set(pred_ids)-parts["test"])})
        for row in preds:
            sid = row["sample_id"]
            ti, pi = int(row["true_index"]), int(row["pred_index"])
            check(0 <= ti < len(classes) and 0 <= pi < len(classes), "prediction_index_range", key, sid)
            check(sid in manifest and row["true_label"] == manifest[sid]["action_id"] == classes[ti],
                  "prediction_truth_mismatch", key, sid)
            check(row["pred_label"] == classes[pi], "prediction_label_index_mismatch", key, sid)
        metrics_path = folder / "metrics.json"
        record_input(metrics_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
        recalculated = prediction_metrics(preds, classes)
        check(int(metrics["num_samples"]) == len(preds), "metric_sample_count", key, metrics["num_samples"])
        max_delta = max(abs(float(metrics[k])-value) for k, value in recalculated.items())
        check(max_delta <= 1e-10, "metric_prediction_mismatch", key, max_delta)
        if protocol == "loso":
            predictions_by_group[group].extend(pred_ids)

        n_shared = n_test_shared = 0
        for source, members in sorted(source_groups.items()):
            scounts = Counter(assigned[sid] for sid in members if sid in assigned)
            if len(scounts) > 1:
                n_shared += 1
                if scounts["train"] and scounts["test"]:
                    n_test_shared += scounts["test"]
                shared_sources.append({"run": key, "assignment_evidence": assignment_evidence,
                                       "source_video": source, **{p: scounts[p] for p in PARTS}})
        pair_counts = {}
        for pair_type, pairs in (("frame_overlap", overlaps), ("identical_video_bytes", duplicate_pairs)):
            count = 0
            for pair in pairs:
                a, b = pair["sample_id_a"], pair["sample_id_b"]
                if assigned.get(a) != assigned.get(b):
                    count += 1
                    cross_pairs.append({"run": key, "assignment_evidence": assignment_evidence,
                                        "type": pair_type, "sample_id_a": a, "sample_id_b": b,
                                        "split_a": assigned.get(a, "missing"), "split_b": assigned.get(b, "missing")})
            pair_counts[pair_type] = count
        run_rows.append({"group": group, "run": run, "modality": modality, "protocol": protocol,
                         "assignment_evidence": assignment_evidence, "seed": seed, "test_person": test_person,
                         "val_person": val_person, **{p: counts[p] for p in PARTS},
                         "duplicate_assignment_rows": duplicate_ids, "sample_id_intersections": id_intersections,
                         "person_pairwise_intersections": person_intersections,
                         "prediction_count": len(preds), "metric_max_absolute_difference": max_delta,
                         "cross_split_frame_overlap_pairs": pair_counts["frame_overlap"],
                         "cross_split_identical_video_pairs": pair_counts["identical_video_bytes"],
                         "shared_source_videos_across_splits": n_shared,
                         "test_samples_with_source_in_train": n_test_shared,
                         "record_issue_count": len(issues)-count_before})

    comparisons = []
    # Every architecture must have the same mapping for a given seed/fold. CSI
    # LOSO rows below remain reconstructed evidence, not invented saved records.
    for run in sorted({r["run"] for r in run_rows}):
        keys = sorted(k for k in assignments if k.endswith("/"+run))
        check(len(keys) == 7, "model_coverage_per_partition", run, keys)
        for key in keys[1:]:
            mismatch = sum(assignments[key].get(sid) != assignments[keys[0]].get(sid) for sid in ids)
            comparisons.append({"partition": run, "reference": keys[0], "comparison": key, "different_assignments": mismatch})
            check(mismatch == 0, "cross_model_assignment_mismatch", key, mismatch)
    for group, group_ids in predictions_by_group.items():
        check(set(group_ids) == ids and len(group_ids) == len(ids), "loso_test_universe", group,
              {"unique": len(set(group_ids)), "total": len(group_ids)})

    check(all(sha(p) == protected_before[str(p)] for p in protected), "protected_file_changed", "manuscript/reply", "hash changed")
    # Recheck all lightweight inputs after processing to detect concurrent edits.
    for source in inputs:
        check(sha(Path(source["path"])) == source["sha256"], "input_changed", source["path"], "hash changed")
    summary = {
        "completed_at_local": datetime.now().astimezone().isoformat(), "elapsed_seconds": round(time.time()-started, 3),
        "python_executable": sys.executable, "python_version": sys.version,
        "model_training_or_inference_performed": False, "git_head_before_audit": head,
        "release_root": str(release), "evidence_root": str(evidence),
        "manifest_sha256": manifest_sha, "historical_manifest_sha256": historical_sha,
        "historical_manifest_parsed_rows_identical": historical_rows_equal,
        "historical_manifest_equal_after_line_ending_normalization": line_endings_only,
        "manifest_rows": len(all_rows), "human_samples": len(manifest), "people": people,
        "run_count": len(run_rows), "saved_split_runs": sum(r["assignment_evidence"] == "saved_csv" for r in run_rows),
        "config_reconstructed_runs": sum(r["assignment_evidence"] == "config_reconstructed" for r in run_rows),
        "video_saved_split_runs": sum(r["modality"] == "video" and r["assignment_evidence"] == "saved_csv" for r in run_rows),
        "run_groups": dict(Counter(r["group"] for r in run_rows)),
        "prediction_rows_checked": sum(r["prediction_count"] for r in run_rows),
        "maximum_metric_recalculation_difference": max(r["metric_max_absolute_difference"] for r in run_rows),
        "human_metadata_checked": len(videos), "video_files_hashed": sum(bool(r["video_sha256"]) for r in videos),
        "video_bytes_hashed": sum(r["video_bytes"] for r in videos if r["video_sha256"]),
        "unique_original_video_paths": len(source_groups),
        "original_paths_with_multiple_people": {k: v for k, v in source_persons.items() if len(v) > 1},
        "identical_video_byte_pairs": len(duplicate_pairs), "source_frame_overlap_pairs": len(overlaps),
        "cross_split_pair_occurrences": len(cross_pairs), "cross_model_mapping_comparisons": len(comparisons),
        "record_issue_count": len(issues), "issue_categories": dict(Counter(r["category"] for r in issues)),
        "protected_file_sha256_before_and_after": protected_before,
        "limitations": [
            "40 CSI LOSO runs contain no saved per-sample assignment CSV; training/validation membership is reconstructed from saved participant configuration, not observed at runtime.",
            "Hashes cover current local released MP4 bytes; original GPU training cache and checkpoint contents are not locally audited.",
            "Frame-overlap checks use published metadata source paths and inclusive intervals; they do not re-decode and rematch every original source frame.",
            "Different encodings of visually identical or near-identical scenes are not ruled out by file SHA256.",
            "Shared source recordings without overlapping frame intervals indicate shared context, not by themselves duplicated frames.",
            "This audit does not measure causal dependence on background, room, clothing, pose, or static visual cues."]}
    (out / "audit-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_csv(out / "per-run-audit.csv", run_rows, list(run_rows[0]))
    write_csv(out / "video-source-intervals-and-hashes.csv", videos, list(videos[0]))
    write_csv(out / "record-issues.csv", issues, ["category", "context", "detail"])
    write_csv(out / "source-frame-overlaps.csv", overlaps, ["source_video", "sample_id_a", "sample_id_b", "overlap_frames"])
    write_csv(out / "duplicate-video-pairs.csv", duplicate_pairs, ["sha256", "sample_id_a", "sample_id_b"])
    write_csv(out / "cross-split-overlaps.csv", cross_pairs, ["run", "assignment_evidence", "type", "sample_id_a", "sample_id_b", "split_a", "split_b"])
    write_csv(out / "shared-source-videos.csv", shared_sources, ["run", "assignment_evidence", "source_video", *PARTS])
    write_csv(out / "model-split-comparisons.csv", comparisons, ["partition", "reference", "comparison", "different_assignments"])
    write_csv(out / "input-checksums.csv", inputs, ["path", "bytes", "sha256"])
    print(json.dumps({k: summary[k] for k in ("run_count", "saved_split_runs", "config_reconstructed_runs",
                                            "video_files_hashed", "source_frame_overlap_pairs", "identical_video_byte_pairs",
                                            "cross_split_pair_occurrences", "record_issue_count", "issue_categories", "elapsed_seconds")},
                     ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=ROOT.parent / "baseline/outputs/baseline-multiarc-20260902/axhome_multiarc_v2_json_csv_evidence")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
