#!/usr/bin/env python3
"""Frozen-split R4-m5 exclusion experiment. CLI is shipped with its inputs/code."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")
FIELDS = ("person_id", "action_id", "archive_session_id", "session_id", "environment_id",
          "trial_id", "csi_packets_written", "video_frames_written", "video_fps", "status", "sync_quality_flags")
WEIGHTS = {
    "r3d_18-b3b3357e.pth": "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d",
    "mc3_18-a90a0ba3.pth": "a90a0ba35ca1242d15b77511ff28bfb29cc596988b5ea36081042f8e2f54212b",
    "r2plus1d_18-91a641e6.pth": "91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    require(bool(rows), "Cannot write an empty CSV")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_sources():
    for directory in ("baseline-csi-2dcnn", "baseline-video-r3d18"):
        path = str(BUNDLE / directory)
        if path not in sys.path:
            sys.path.insert(0, path)


def verify_bundle():
    manifest = read_json(BUNDLE / "bundle_manifest.json")
    for name, digest in manifest["sha256"].items():
        require(sha(BUNDLE / name) == digest, f"Bundle changed/corrupted: {name}")
    return sha(BUNDLE / "bundle_manifest.json")


def plan():
    return read_json(BUNDLE / "plan.json")


def partitions(run):
    return read_json(BUNDLE / run["partition_file"])


def scores(predictions, classes):
    add_sources()
    import numpy as np
    from axhome_csi.metrics import classification_metrics
    require(len({row["sample_id"] for row in predictions}) == len(predictions), "Duplicate predictions")
    for row in predictions:
        require(0 <= int(row["true_index"]) < len(classes), "Invalid true index")
        require(0 <= int(row["pred_index"]) < len(classes), "Invalid predicted index")
        require(row["true_label"] == classes[int(row["true_index"])], "True label/index mismatch")
        require(row["pred_label"] == classes[int(row["pred_index"])], "Predicted label/index mismatch")
    metrics = classification_metrics(np.array([int(row["true_index"]) for row in predictions]),
                                     np.array([int(row["pred_index"]) for row in predictions]), class_names=classes)
    return {key: float(metrics[key]) for key in METRICS}


def compare(run, new_predictions):
    original = read_csv(BUNDLE / "reference" / run["id"] / "predictions.csv")
    expected = set(partitions(run)["retained"]["test"])
    old_clean = [row for row in original if row["sample_id"] in expected]
    require({row["sample_id"] for row in new_predictions} == expected, "New test IDs differ from frozen clean test")
    require({row["sample_id"] for row in old_clean} == expected, "Old clean test IDs differ")
    truth = {row["sample_id"]: row["true_label"] for row in old_clean}
    require(all(truth[row["sample_id"]] == row["true_label"] for row in new_predictions), "Test labels changed")
    classes = run["config"]["class_names"]
    old_all, old_filtered, new_filtered = [scores(rows, classes) for rows in (original, old_clean, new_predictions)]
    return {"run_id": run["id"], "protocol": run["protocol"], "modality": run["modality"],
            "model": run["config"]["training_config"]["arch"], "clean_test_n": len(expected),
            "old_all_test": old_all, "old_clean_test": old_filtered, "retrained_clean_test": new_filtered,
            "retraining_delta_pp": {k: 100 * (new_filtered[k] - old_filtered[k]) for k in METRICS},
            "combined_delta_vs_original_pp": {k: 100 * (new_filtered[k] - old_all[k]) for k in METRICS}}


def validate_dataset(root):
    reference = read_csv(BUNDLE / "reference/human_manifest.csv")
    actual_rows = read_csv(Path(root) / "manifests/archive_index.csv")
    actual = {row["sample_id"]: row for row in actual_rows}
    require(len(actual) == len(actual_rows), "Dataset manifest has duplicate sample IDs")
    for row in reference:
        sid = row["sample_id"]
        require(sid in actual, f"Missing historical sample: {sid}")
        for field in FIELDS:
            require(row[field] == actual[sid][field], f"Dataset changed: {sid}/{field}")
    return {"human_samples_verified": len(reference), "manifest_sha256": sha(Path(root) / "manifests/archive_index.csv"),
            "dataset_manifest_rows": len(actual), "new_unoccupied_records_used": 0}


def environment():
    import torch
    import torchvision
    import numpy
    import PIL
    import av
    import matplotlib
    versions = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
                "numpy": numpy.__version__, "pillow": PIL.__version__, "pyav": av.__version__, "matplotlib": matplotlib.__version__}
    expected = {"python": "3.12.3", "torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128", "numpy": "2.5.0",
                "pillow": "11.3.0", "pyav": "17.1.0", "matplotlib": "3.10.5"}
    mismatches = {key: {"expected": value, "actual": versions[key]} for key, value in expected.items() if versions[key] != value}
    require(not mismatches, "Environment differs from original runs: " + json.dumps(mismatches) + "; see setup_4090.sh")
    require(torch.cuda.is_available(), "CUDA unavailable")
    gpu = torch.cuda.get_device_name(0)
    require("4090" in gpu, f"This package targets the original RTX 4090; detected {gpu}")
    return {"versions": versions, "gpu": gpu, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory}


def official_weights():
    import torch
    from axhome_video.model import _torchvision_entry
    for arch in ("r3d_18", "mc3_18", "r2plus1d_18"):
        _, weights = _torchvision_entry(arch)
        filename = weights.url.rsplit("/", 1)[-1]
        require(filename in WEIGHTS, "Unexpected pretrained weights URL")
        path = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not path.exists():
            weights.get_state_dict(progress=True, check_hash=True)
        require(sha(path) == WEIGHTS[filename], f"Pretrained checkpoint corrupted: {path}")
    return WEIGHTS


def records_by_id(root, modality):
    add_sources()
    if modality == "csi":
        from axhome_csi.data import load_manifest
        records = load_manifest(root)
    else:
        from axhome_video.data import load_video_manifest
        records = load_video_manifest(root)
    return {record.sample_id: record for record in records}


def prepare(args):
    identity = verify_bundle()
    dataset = validate_dataset(args.dataset_root)
    if args.metadata_only:
        print(json.dumps({"bundle_verified": True, **dataset, "training_started": False}, indent=2))
        return
    add_sources()
    runtime = environment()
    official_weights()
    output = Path(args.output_root).resolve()
    require(not output.is_relative_to(BUNDLE), "Put result output outside the immutable bundle")
    settings = {"bundle_id": identity, "dataset_root": str(Path(args.dataset_root).resolve()),
                "csi_cache_root": str(Path(args.csi_cache_root).resolve()),
                "video_cache_root": str(Path(args.video_cache_root).resolve())}
    settings_path = output / "experiment.json"
    if settings_path.exists():
        require(read_json(settings_path) == settings, "Existing output belongs to different inputs/paths")
    else:
        require(not output.exists() or not any(output.iterdir()), "Output must be new/empty on first prepare")
        write_json(settings_path, settings)
    import numpy as np
    from axhome_csi.cache import CacheConfig, prepare_sample_cache
    from axhome_video.cache import VideoCacheConfig, ensure_cache_entry, cache_path
    excluded = set(plan()["excluded_human_ids"])
    ids = [row["sample_id"] for row in read_csv(BUNDLE / "reference/human_manifest.csv") if row["sample_id"] not in excluded]
    cache_records = []
    for modality in ("csi", "video"):
        samples = records_by_id(args.dataset_root, modality)
        for i, sid in enumerate(ids, 1):
            sample = samples[sid]
            if modality == "csi":
                path = prepare_sample_cache(sample, args.csi_cache_root, CacheConfig())
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                require(array.shape == (2, 256, 128) and np.isfinite(array).all(), f"Invalid CSI cache: {sid}")
            else:
                ensure_cache_entry(sample, args.video_cache_root, VideoCacheConfig())
                path = cache_path(args.video_cache_root, sample, VideoCacheConfig())
            stat = path.stat()
            cache_records.append({"modality": modality, "sample_id": sid, "path": str(path.resolve()),
                                  "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha(path)})
            if i == 1 or i % 100 == 0 or i == len(ids):
                print(f"cache {modality} {i}/{len(ids)}", flush=True)
    write_json(output / "cache_inventory.json", cache_records)
    write_json(output / "preflight.json", {"bundle_id": identity, "dataset": dataset, "runtime": runtime,
                                          "cache_files": len(cache_records), "complete": True,
                                          "cache_inventory_sha256": sha(output / "cache_inventory.json")})
    print(f"PREPARED: {output}; retained=6943; runs=105", flush=True)


def validate_prepared(output, *, cache_check=False):
    identity = verify_bundle()
    settings = read_json(output / "experiment.json")
    check = read_json(output / "preflight.json")
    require(settings["bundle_id"] == check["bundle_id"] == identity and check["complete"], "Preparation identity mismatch")
    require(sha(output / "cache_inventory.json") == check["cache_inventory_sha256"], "Cache inventory changed")
    dataset = validate_dataset(settings["dataset_root"])
    require(dataset["manifest_sha256"] == check["dataset"]["manifest_sha256"], "Manifest changed after preparation")
    if cache_check:
        for row in read_json(output / "cache_inventory.json"):
            path = Path(row["path"])
            stat = path.stat()
            require(stat.st_size == row["size"] and stat.st_mtime_ns == row["mtime_ns"], f"Cache changed; rerun prepare: {path}")
    return settings


def completed(output, run):
    marker = output / "runs" / run["id"] / "completed.json"
    if not marker.exists():
        return None
    record = read_json(marker)
    require(record["bundle_id"] == sha(BUNDLE / "bundle_manifest.json"), "Completed run uses another bundle")
    attempt = marker.parent / record["attempt"]
    require(attempt.parent == marker.parent and attempt.name.startswith("attempt_"), "Invalid attempt path")
    for name, digest in record["sha256"].items():
        require(sha(attempt / name) == digest, f"Completed run changed: {run['id']}/{name}")
    actual = compare(run, read_csv(attempt / "predictions.csv"))
    require(actual == read_json(attempt / "comparison.json"), "Comparison record no longer matches predictions")
    return actual


@contextmanager
def exclusive_lock(path):
    # Linux/AutoDL releases the lock automatically on process exit, including interruption.
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process owns {path}") from error
        yield


def train_one(args):
    output = Path(args.output_root).resolve()
    settings = validate_prepared(output)
    environment()
    add_sources()
    runs = {run["id"]: run for run in plan()["runs"]}
    require(args.run_id in runs, "Unknown run ID")
    run = runs[args.run_id]
    with exclusive_lock(output / "runs" / run["id"] / ".lock"):
        if completed(output, run):
            print(f"SKIP verified complete: {run['id']}", flush=True)
            return
        run_root = output / "runs" / run["id"]
        attempt_number = 1
        while (run_root / f"attempt_{attempt_number:03d}").exists():
            attempt_number += 1
        attempt = run_root / f"attempt_{attempt_number:03d}"
        attempt.mkdir()
        part = partitions(run)
        samples = records_by_id(settings["dataset_root"], run["modality"])
        selected = {key: [samples[sid] for sid in part["retained"][key]] for key in ("train", "val", "test")}
        assignments = [{"sample_id": sample.sample_id, "person_id": sample.person_id, "action_id": sample.action_id,
                        "split": split, "position": i} for split, values in selected.items() for i, sample in enumerate(values)]
        write_csv(attempt / "split_assignments.csv", assignments)
        config = run["config"]
        module_name = "axhome_csi" if run["modality"] == "csi" else "axhome_video"
        engine = importlib.import_module(module_name + ".training")
        cache_module = importlib.import_module(module_name + ".cache")
        cache_values = {k: v for k, v in config["cache_config"].items() if k != "signature"}
        cache_type = cache_module.CacheConfig if run["modality"] == "csi" else cache_module.VideoCacheConfig
        train_config = engine.TrainingConfig(**config["training_config"])
        cache_config = cache_type(**cache_values)
        write_json(attempt / "exclusion_audit.json", {"original_run": run["id"], "bundle_id": settings["bundle_id"],
                   "counts_original": {k: len(v) for k, v in part["original"].items()},
                   "counts_retained": {k: len(v) for k, v in part["retained"].items()},
                   "removed": part["removed"], "parameters_match_original": True,
                   "class_weight_rule": "unchanged; recomputed from retained training labels only"})
        started = time.time()
        engine.train_sample_split(settings["dataset_root"], train_samples=selected["train"], val_samples=selected["val"],
                                  test_samples=selected["test"], output_dir=attempt,
                                  run_metadata={"exclusion_experiment": {"original_run": run["id"], "protocol": run["protocol"],
                                                "bundle_id": settings["bundle_id"], "removed_total": 17}},
                                  metric_metadata={"protocol": run["protocol"], "seed": train_config.seed},
                                  cache_root=settings[run["modality"] + "_cache_root"], cache_config=cache_config,
                                  training_config=train_config, class_names=config["class_names"])
        observed = read_json(attempt / "run_config.json")
        require(observed["training_config"] == config["training_config"], "Training parameters changed")
        require(observed["cache_config"] == config["cache_config"], "Preprocessing parameters changed")
        comparison = compare(run, read_csv(attempt / "predictions.csv"))
        metrics = read_json(attempt / "metrics.json")
        require(metrics["num_samples"] == len(part["retained"]["test"]), "Test count mismatch")
        require(all(abs(metrics[k] - comparison["retrained_clean_test"][k]) < 1e-12 for k in METRICS), "Metric reproduction failed")
        write_json(attempt / "comparison.json", comparison)
        files = ("predictions.csv", "metrics.json", "run_config.json", "split_assignments.csv", "exclusion_audit.json",
                 "comparison.json", "history.csv", "best_model.pt")
        write_json(run_root / "completed.json", {"attempt": attempt.name, "bundle_id": settings["bundle_id"],
                   "elapsed_seconds": time.time() - started, "sha256": {name: sha(attempt / name) for name in files}})
        print(f"COMPLETE {run['id']}: {comparison['retraining_delta_pp']}", flush=True)


def train_all(args):
    output = Path(args.output_root).resolve()
    validate_prepared(output, cache_check=True)
    environment()
    with exclusive_lock(output.parent / (output.name + ".pipeline.lock")):
        for index, run in enumerate(plan()["runs"], 1):
            if completed(output, run):
                print(f"[{index}/105] SKIP {run['id']}", flush=True)
                continue
            log_dir = output / "logs"
            log_dir.mkdir(exist_ok=True)
            log_path = log_dir / (run["id"].replace("/", "__") + ".log")
            print(f"[{index}/105] TRAIN {run['id']}; log={log_path}", flush=True)
            command = [sys.executable, "-u", "-B", str(BUNDLE / "run_m5.py"), "train-one", "--output-root", str(output), "--run-id", run["id"]]
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"\nSTART {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                handle.flush()
                result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
            require(result.returncode == 0, f"Run failed ({result.returncode}); see {log_path}. Rerun train to restart only incomplete runs.")
            require(completed(output, run) is not None, "Worker returned without a verified completion marker")
        summarize(output, allow_partial=False)


def summarize(output, *, allow_partial):
    verify_bundle()
    require((output / "experiment.json").is_file(), "Experiment is not prepared; run prepare first")
    results, missing = [], []
    for run in plan()["runs"]:
        result = completed(output, run)
        if result is None:
            missing.append(run["id"])
        else:
            results.append(result)
    status = {"complete": not missing, "completed": len(results), "expected": 105, "missing": missing}
    write_json(output / "summary/status.json", status)
    if not allow_partial:
        require(not missing, f"Only {len(results)}/105 runs complete; inspect summary/status.json")
    if not results:
        print(json.dumps(status, indent=2))
        return status
    per_run, aggregates = [], []
    for result in results:
        row = {k: result[k] for k in ("run_id", "protocol", "modality", "model", "clean_test_n")}
        for variant in ("old_all_test", "old_clean_test", "retrained_clean_test", "retraining_delta_pp", "combined_delta_vs_original_pp"):
            row.update({variant + "_" + k: result[variant][k] for k in METRICS})
        per_run.append(row)
    groups = sorted({(r["protocol"], r["modality"], r["model"]) for r in results})
    for protocol, modality, model in groups:
        subset = [r for r in results if (r["protocol"], r["modality"], r["model"]) == (protocol, modality, model)]
        expected = 5 if protocol == "in_domain" else 10
        row = {"protocol": protocol, "modality": modality, "model": model, "runs": len(subset), "expected_runs": expected, "complete": len(subset) == expected}
        for variant in ("old_all_test", "old_clean_test", "retrained_clean_test"):
            for metric in METRICS:
                values = [r[variant][metric] for r in subset]
                row[variant + "_" + metric + "_mean"] = statistics.mean(values)
                row[variant + "_" + metric + "_sd_ddof0"] = statistics.pstdev(values)
        for metric in METRICS:
            row["retraining_delta_pp_" + metric] = 100 * (row["retrained_clean_test_" + metric + "_mean"] - row["old_clean_test_" + metric + "_mean"])
            row["combined_delta_vs_original_pp_" + metric] = 100 * (row["retrained_clean_test_" + metric + "_mean"] - row["old_all_test_" + metric + "_mean"])
        aggregates.append(row)
    write_csv(output / "summary/per_run_comparison.csv", per_run)
    write_csv(output / "summary/aggregate_comparison.csv", aggregates)
    write_json(output / "summary/comparison.json", {"status": status, "runs": results, "aggregates": aggregates,
               "primary_comparison": "retrained versus original model on identical clean test IDs",
               "secondary_comparison": "retrained clean-test metric versus originally reported full-test metric",
               "statistics": "equal-weight seed/fold means; population SD; percentage-point deltas from unrounded means"})
    print(f"SUMMARY completed={len(results)}/105 complete={not missing}", flush=True)
    return status


def pack(args):
    output = Path(args.output_root).resolve()
    status = summarize(output, allow_partial=args.allow_partial)
    destination = output.parent / (output.name + ("_complete" if status["complete"] else "_partial") + "_evidence.zip")
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".csv", ".log", ".txt"}:
                archive.write(path, path.relative_to(output).as_posix())
        archive.write(BUNDLE / "bundle_manifest.json", "source_bundle_manifest.json")
        archive.write(BUNDLE / "plan.json", "source_plan.json")
    destination.with_suffix(destination.suffix + ".sha256").write_text(sha(destination) + "  " + destination.name + "\n", encoding="utf-8")
    print(f"RETURN THIS FILE: {destination}\nModel checkpoints remain on the server.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Verify frozen inputs and prepare/reuse per-sample caches")
    prep.add_argument("--dataset-root", required=True)
    prep.add_argument("--output-root", default="/root/autodl-tmp/runs/crisp-m5-excluded")
    prep.add_argument("--csi-cache-root", default="/root/autodl-tmp/crisp-m5-csi-cache")
    prep.add_argument("--video-cache-root", default="/root/autodl-tmp/crisp-m5-video-cache")
    prep.add_argument("--metadata-only", action="store_true", help="No GPU, decoding, cache writes or training")
    for command in ("train", "train-one", "status", "summarize", "pack"):
        child = sub.add_parser(command)
        child.add_argument("--output-root", default="/root/autodl-tmp/runs/crisp-m5-excluded")
        if command == "train-one":
            child.add_argument("--run-id", required=True)
        if command in ("summarize", "pack"):
            child.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.metadata_only:
            prepare(args)
        else:
            root = Path(args.output_root).resolve()
            with exclusive_lock(root.parent / (root.name + ".pipeline.lock")):
                prepare(args)
    elif args.command == "train":
        train_all(args)
    elif args.command == "train-one":
        train_one(args)
    elif args.command == "pack":
        pack(args)
    else:
        summarize(Path(args.output_root).resolve(), allow_partial=args.command == "status" or args.allow_partial)


if __name__ == "__main__":
    main()
