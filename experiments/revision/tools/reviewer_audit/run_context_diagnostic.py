"""Matched seen/unseen-room R3D-18 diagnostic; no changes to original baselines.

All Python commands must run after `mamba activate pytorch`.
The plan is frozen before training. Training calls the original video backend.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ACTIONS = ("fall_like", "post_fall_wave", "sit_down", "stand_up")
ENVS = ("E1", "E2", "E3")
PEOPLE = tuple(f"P{i:02}" for i in range(1, 11))
SEED = 2026
WEIGHT_SHA = "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def ranked(rows):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}|{r['sample_id']}".encode()).hexdigest())


def make_plan(manifest_path, out):
    rows = [r for r in read_csv(manifest_path) if r["person_id"] in PEOPLE
            and r["environment_id"] in ENVS and r["action_id"] in ACTIONS
            and r["status"] == r["sync_quality_flags"] == "ok"]
    cells = defaultdict(list)
    for row in rows:
        cells[(row["person_id"], row["environment_id"], row["action_id"])].append(row)
    assert len(rows) == 3638 and len({r["sample_id"] for r in rows}) == 3638
    assert len(cells) == 120
    per_cell = (min(len(c) for c in cells.values()) // 2) * 2
    assert per_cell == 28
    pairs = [PEOPLE[i:i+2] for i in range(0, 10, 2)]
    fields = ["sample_id", "person_id", "environment_id", "action_id", "split"]
    runs = []
    split_digest = {}
    all_tests = defaultdict(list)
    for env in ENVS:
        other_envs = [e for e in ENVS if e != env]
        for fold, test_people in enumerate(pairs):
            val_people = pairs[(fold+1) % len(pairs)]
            train_people = tuple(p for p in PEOPLE if p not in test_people+val_people)
            test_rows = sorted((r for r in rows if r["person_id"] in test_people and r["environment_id"] == env),
                               key=lambda r: r["sample_id"])
            test_ids = {r["sample_id"] for r in test_rows}
            for condition in ("seen_env", "unseen_env"):
                run_id = f"{env}_test_{'_'.join(test_people)}_{condition}"
                train_envs = [env] if condition == "seen_env" else other_envs
                n_per_env = per_cell // len(train_envs)
                selected = []
                for part, members in (("train", train_people), ("validation", val_people)):
                    for person in members:
                        for action in ACTIONS:
                            for train_env in train_envs:
                                chosen = ranked(cells[(person, train_env, action)])[:n_per_env]
                                selected.extend({**{k: r[k] for k in fields[:-1]}, "split": part} for r in chosen)
                selected.extend({**{k: r[k] for k in fields[:-1]}, "split": "test"} for r in test_rows)
                selected.sort(key=lambda r: (r["split"], r["sample_id"]))
                parts = {p: [r for r in selected if r["split"] == p] for p in ("train", "validation", "test")}
                assert len(selected) == len({r["sample_id"] for r in selected})
                assert len(parts["train"]) == 672 and len(parts["validation"]) == 224
                assert {r["sample_id"] for r in parts["test"]} == test_ids
                for p, expected_people in (("train", train_people), ("validation", val_people), ("test", test_people)):
                    assert {r["person_id"] for r in parts[p]} == set(expected_people)
                assert {r["environment_id"] for r in parts["train"]+parts["validation"]} == set(train_envs)
                assert set(train_people).isdisjoint(val_people+test_people) and set(val_people).isdisjoint(test_people)
                assert len(set(Counter(r["action_id"] for r in parts["train"]).values())) == 1
                assert len(set(Counter(r["action_id"] for r in parts["validation"]).values())) == 1
                path = out / "splits" / f"{run_id}.csv"
                write_csv(path, selected, fields)
                split_digest[path.name] = sha(path)
                all_tests[condition].extend(r["sample_id"] for r in test_rows)
                runs.append({"run_id": run_id, "target_environment": env, "fold_index": fold,
                             "condition": condition, "train_people": list(train_people),
                             "val_people": list(val_people), "test_people": list(test_people),
                             "train_environments": train_envs, "train_samples": 672,
                             "val_samples": 224, "test_samples": len(test_rows),
                             "split_file": path.name})
    for condition, test_ids in all_tests.items():
        assert len(test_ids) == len(set(test_ids)) == len(rows)
    protocol = {
        "created_at_local": datetime.now().astimezone().isoformat(),
        "purpose": "Matched comparison of seen versus unseen target environments with held-out test participants.",
        "manifest_sha256": sha(manifest_path), "cohort_count": len(rows), "actions": list(ACTIONS),
        "environments": list(ENVS), "participants": list(PEOPLE),
        "selection_rule": "Sort each person/environment/action cell by SHA256('2026|'+sample_id); take a fixed prefix, with no model results used.",
        "selection_seed": SEED, "minimum_cell_count": 29, "selected_train_or_val_windows_per_person_action": per_cell,
        "seen_windows_per_person_action_in_target_room": 28,
        "unseen_windows_per_person_action_in_each_of_two_other_rooms": 14,
        "participant_protocol": "Five fixed two-person test folds; next pair for validation, remaining six people for training. Same people and test samples in both conditions.",
        "run_count": len(runs), "architecture": "r3d_18", "pretrained": "R3D_18_Weights.KINETICS400_V1",
        "pretrained_sha256": WEIGHT_SHA,
        "training": {"epochs": 50, "batch_size": 16, "learning_rate": .0001, "weight_decay": .0001,
                     "patience": 10, "num_workers": 8, "seed": SEED, "device": "cuda", "amp": True,
                     "pretrained": True, "arch": "r3d_18"},
        "cache": {"frames": 16, "height": 128, "width": 171, "color_space": "RGB", "implementation_version": 1},
        "primary_metric": "Macro-F1 per target room/test-person pair; paired seen-minus-unseen difference in percentage points.",
        "aggregation": "Report all 15 matched pairs and per-room mean/population SD across 5 folds. No significance test treating rooms or correlated folds as independent samples.",
        "scope": ["Four common actions only; cannot replace the original 14-class benchmark.",
                  "Environment shift includes background, viewpoint, objects and behavior; this experiment does not isolate background pixels causally.",
                  "One architecture and one fixed model seed; estimates are descriptive for this dataset and these three rooms.",
                  "Keep all test windows; no exclusion based on predictions. Unoccupied supplemental candidates are not used."],
        "split_sha256": split_digest, "runs": runs}
    save(out / "protocol.json", protocol)
    write_csv(out / "cohort.csv", sorted(rows, key=lambda r: r["sample_id"]), list(rows[0]))
    print(json.dumps({"runs": len(runs), "cohort": len(rows), "train": 672, "validation": 224,
                      "test_range": [min(r["test_samples"] for r in runs), max(r["test_samples"] for r in runs)],
                      "protocol_sha256": sha(out / "protocol.json")}, indent=2), flush=True)


def safe_extract(zf, member, destination):
    target = (destination / member).resolve()
    if not target.is_relative_to(destination.resolve()):
        raise ValueError(f"Unsafe ZIP member: {member}")
    zf.extract(member, destination)


def prepare(args):
    if args.dataset_root is None: raise ValueError('prepare requires --dataset-root')
    task=args.task_root.resolve();release=args.dataset_root.resolve()
    archived=Path(__file__).resolve().parents[2]/'outputs/r2-context-20261110'
    if task==archived.resolve():raise ValueError('Use a new task directory, not the archived evidence')
    task.mkdir(parents=True,exist_ok=True)
    if not (task/'plan').exists():shutil.copytree(archived/'plan',task/'plan')
    plan=json.loads((task/'plan/protocol.json').read_text(encoding='utf-8'))
    if not plan.get('portable_release_manifest'):
        for spec in plan['runs']:
            name=spec['run_id']+'.csv';path=task/'plan/splits'/name
            original=path.read_text(encoding='utf-8-sig').replace('\n','\r\n').encode('utf-8-sig')
            assert hashlib.sha256(original).hexdigest()==plan['split_sha256'][name]
            spec['split_file']=name;plan['split_sha256'][name]=sha(path)
        plan['historical_manifest_sha256']=plan['manifest_sha256']
        plan['manifest_sha256']=sha(release/'manifests/archive_index.csv')
        plan['portable_release_manifest']=True
        save(task/'plan/protocol.json',plan)
    assert sha(release/'manifests/archive_index.csv')==plan['manifest_sha256']
    backend=Path(__file__).resolve().parents[3]/'baseline/baseline-video-r3d18'
    sys.path.insert(0,str(backend))
    from axhome_video.data import load_video_manifest
    from axhome_video.cache import VideoCacheConfig,ensure_cache_entry,cache_path
    wanted={r['sample_id'] for r in read_csv(task/'plan/cohort.csv')}
    samples=[s for s in load_video_manifest(release,validate_paths=True) if s.sample_id in wanted]
    assert len(samples)==len(wanted)==3638
    for spec in plan['runs']:
        split=read_csv(task/'plan/splits'/spec['split_file'])
        assert all(row['sample_id'] in wanted for row in split)
    if not args.metadata_only:
        config=VideoCacheConfig()
        def cache_one(sample):
            ensure_cache_entry(sample,task/'video-cache',config)
            return {'sample_id':sample.sample_id,'video_sha256':sha(sample.video_path),
                    'cache_sha256':sha(cache_path(task/'video-cache',sample,config))}
        with ThreadPoolExecutor(max_workers=4) as pool:inventory=list(pool.map(cache_one,samples))
        audit={r['sample_id']:r for r in read_csv(task/'plan/released-video-hashes.csv')}
        assert all(r['video_sha256']==audit[r['sample_id']]['video_sha256'] for r in inventory)
        write_csv(task/'cache-inventory.csv',inventory,['sample_id','video_sha256','cache_sha256'])
    save(task/'prepared.json',{'samples':len(samples),'dataset_root':str(release),
         'manifest_sha256':plan['manifest_sha256'],'metadata_only':args.metadata_only})
    print(f'PREPARED samples={len(samples)} metadata_only={args.metadata_only}',flush=True)


def run(args):
    task = args.task_root
    assert (task / "prepared.json").is_file()
    backend = Path(__file__).resolve().parents[3]/'baseline/baseline-video-r3d18'
    sys.path.insert(0, str(backend))
    import torch
    from axhome_video.data import load_video_manifest
    from axhome_video.cache import VideoCacheConfig
    from axhome_video.training import train_sample_split, TrainingConfig
    from axhome_video.model import _torchvision_entry
    plan_path = task / "plan/protocol.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    protocol_sha = sha(plan_path)
    prepared=json.loads((task/'prepared.json').read_text())
    assert not prepared['metadata_only'], 'Run full prepare before training'
    release = Path(prepared['dataset_root'])
    assert sha(release / "manifests/archive_index.csv") == plan["manifest_sha256"]
    samples = {s.sample_id: s for s in load_video_manifest(release)}
    assert torch.cuda.is_available(), 'CUDA is required by the recorded training configuration'
    _, weight = _torchvision_entry("r3d_18")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(weight.url).name
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weight.url, str(checkpoint), hash_prefix=WEIGHT_SHA, progress=False)
    assert sha(checkpoint) == WEIGHT_SHA
    if args.smoke:
        selected_runs = plan["runs"][:1]
    else:
        selected_runs = plan["runs"]
    status = []
    for spec in selected_runs:
        split_path = task / "plan/splits" / spec["split_file"]
        assert sha(split_path) == plan["split_sha256"][spec["split_file"]]
        rows = read_csv(split_path)
        parts = {p: [samples[r["sample_id"]] for r in rows if r["split"] == p] for p in ("train","validation","test")}
        if args.smoke:
            # One GPU epoch checks the original backend; it is excluded from all
            # formal outputs and never used to select hyperparameters.
            parts = {p: [next(s for s in members if s.action_id == action) for action in ACTIONS]
                     for p, members in parts.items()}
        destination = task / ("smoke" if args.smoke else "runs") / spec["run_id"]
        if (destination / "metrics.json").is_file():
            recorded = json.loads((destination / "run_config.json").read_text())
            assert recorded["context_diagnostic"]["protocol_sha256"] == protocol_sha
            status.append({"run_id": spec["run_id"], "status": "previously_completed"})
            continue
        if destination.exists() and any(destination.iterdir()):
            interrupted = task / "interrupted" / f"{spec['run_id']}_{time.time_ns()}"
            interrupted.parent.mkdir(parents=True, exist_ok=True)
            destination.rename(interrupted)
        destination.mkdir(parents=True, exist_ok=True)
        used_ids = {s.sample_id for members in parts.values() for s in members}
        actual_rows = [r for r in rows if r["sample_id"] in used_ids]
        write_csv(destination / "split_assignments.csv", actual_rows, list(rows[0]))
        config = dict(plan["training"])
        if args.smoke:
            config.update(epochs=1, patience=1, num_workers=0)
        start = time.time()
        print(f"START {spec['run_id']} smoke={args.smoke}", flush=True)
        metrics = train_sample_split(release, train_samples=parts["train"], val_samples=parts["validation"],
            test_samples=parts["test"], output_dir=destination,
            run_metadata={"protocol":"matched_seen_unseen_environment_with_independent_people",
                          "context_diagnostic": {**spec, "protocol_sha256":protocol_sha, "smoke":args.smoke,
                                                 "actual_sample_counts": {p:len(s) for p,s in parts.items()}}},
            metric_metadata={"protocol":"matched_seen_unseen_environment", "condition":spec["condition"],
                             "target_environment":spec["target_environment"], "test_people":spec["test_people"]},
            cache_root=task/"video-cache", cache_config=VideoCacheConfig(),
            training_config=TrainingConfig(**config), class_names=ACTIONS)
        preds = read_csv(destination / "predictions.csv")
        expected_test = {s.sample_id for s in parts["test"]}
        assert len(preds) == len(expected_test) and {r["sample_id"] for r in preds} == expected_test
        assert sha(plan_path) == protocol_sha
        status.append({"run_id":spec["run_id"], "status":"completed", "elapsed_seconds":round(time.time()-start,3),
                       "accuracy":metrics["accuracy"], "macro_f1":metrics["macro_f1"]})
        save(task / ("smoke-status.json" if args.smoke else "run-status.json"), status)
        print(json.dumps(status[-1]), flush=True)
    if not args.smoke:
        summarize(task)


def summarize(task):
    plan = json.loads((task / "plan/protocol.json").read_text(encoding="utf-8"))
    metrics = {}
    for spec in plan["runs"]:
        folder = task / "runs" / spec["run_id"]
        result = json.loads((folder / "metrics.json").read_text())
        preds = read_csv(folder / "predictions.csv")
        assert len(preds) == result["num_samples"] == spec["test_samples"]
        split = read_csv(task / "plan/splits" / spec["split_file"])
        assert {r["sample_id"] for r in preds} == {r["sample_id"] for r in split if r["split"] == "test"}
        metrics[(spec["target_environment"],spec["fold_index"],spec["condition"])] = result
    pairs = []
    for env in ENVS:
        for fold in range(5):
            a,b = (metrics[(env,fold,c)] for c in ("seen_env","unseen_env"))
            pairs.append({"environment":env,"fold_index":fold,"test_samples":a["num_samples"],
                          "seen_accuracy":a["accuracy"],"unseen_accuracy":b["accuracy"],
                          "seen_macro_f1":a["macro_f1"],"unseen_macro_f1":b["macro_f1"],
                          "delta_macro_f1_pp":100*(a["macro_f1"]-b["macro_f1"])})
    write_csv(task / "paired-results.csv", pairs, list(pairs[0]))
    by_env = []
    for env in ENVS:
        subset = [r for r in pairs if r["environment"] == env]
        row = {"environment":env,"folds":5,"test_samples":sum(r["test_samples"] for r in subset)}
        for key in ("seen_accuracy","unseen_accuracy","seen_macro_f1","unseen_macro_f1","delta_macro_f1_pp"):
            values = [r[key] for r in subset]
            row[key+"_mean"] = statistics.mean(values)
            row[key+"_std_population"] = statistics.pstdev(values)
        by_env.append(row)
    write_csv(task / "environment-summary.csv", by_env, list(by_env[0]))
    save(task / "completed.json", {"formal_runs":30,"pairs":15,"test_windows_per_condition":3638,
                                  "protocol_sha256":sha(task/"plan/protocol.json"),"completed_at":datetime.now().astimezone().isoformat(),
                                  "results":by_env})
    print("FORMAL_DIAGNOSTIC_COMPLETE runs=30 pairs=15", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan","prepare","run","summarize"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--plan-out", type=Path)
    parser.add_argument("--task-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "plan":
        if (args.plan_out / "protocol.json").exists():
            raise RuntimeError("Existing plan must not be overwritten after preregistration")
        make_plan(args.manifest, args.plan_out)
    elif args.mode == "prepare": prepare(args)
    elif args.mode == "run": run(args)
    else: summarize(args.task_root)


if __name__ == "__main__":
    main()
