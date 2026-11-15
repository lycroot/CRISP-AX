"""Independent verification of the frozen environment diagnostic and predictions.

Uses standard-library counts rather than the training backend's metric functions.
Run in the pytorch environment. --plan-only is valid before any training finishes.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def scores(preds, classes):
    matrix = [[0 for _ in classes] for _ in classes]
    for row in preds:
        matrix[int(row["true_index"])][int(row["pred_index"])]+=1
    support = [sum(row) for row in matrix]
    predicted = [sum(row[i] for row in matrix) for i in range(len(classes))]
    f1 = [2*matrix[i][i]/(support[i]+predicted[i]) if support[i]+predicted[i] else 0.0
          for i in range(len(classes))]
    total=sum(support)
    return {"accuracy":sum(matrix[i][i] for i in range(len(classes)))/total,
            "balanced_accuracy":statistics.mean(matrix[i][i]/support[i] for i in range(len(classes)) if support[i]),
            "macro_f1":statistics.mean(f1),
            "weighted_f1":sum(f*s for f,s in zip(f1,support))/total,
            "confusion_matrix":matrix,"per_class_f1":f1,"support":support,"num_samples":total}


def verify(root, plan_only, partial=False):
    plan_dir = root/"plan"
    protocol=json.loads((plan_dir/"protocol.json").read_text(encoding="utf-8"))
    protocol_sha=digest(plan_dir/"protocol.json")
    assert protocol_sha == "b3e5c1a63bc91f00c0082337ce8c8db4b42d61a15f6b184d9a867268983c0f85"
    classes=protocol["actions"]
    cohort={r["sample_id"]:r for r in rows(plan_dir/"cohort.csv")}
    assert len(cohort)==3638
    repository=Path(__file__).resolve().parents[2]
    previous=external("video_source_inventory")
    audit={r["sample_id"]:r for r in rows(previous)}
    pairs={}
    coverage=defaultdict(Counter)
    recomputed={}
    pooled=defaultdict(list)
    max_error=0.0
    artifact_hashes={}
    verified_count=0
    for spec in protocol["runs"]:
        run_id=spec["run_id"]
        split_path=plan_dir/"splits"/spec["split_file"]
        assert digest(split_path)==protocol["split_sha256"][spec["split_file"]]
        split=rows(split_path)
        assert len({r["sample_id"] for r in split})==len(split)
        sets={s:[r for r in split if r["split"]==s] for s in ("train","validation","test")}
        assert sum(map(len,sets.values()))==len(split)
        people=[]
        sources=[]
        for part,members in sets.items():
            assert len(members)==spec[{"train":"train_samples","validation":"val_samples","test":"test_samples"}[part]]
            persons={r["person_id"] for r in members}
            assert persons==set(spec[{"train":"train_people","validation":"val_people","test":"test_people"}[part]])
            people.append(persons)
            sources.append({audit[r["sample_id"]]["source_video"] for r in members})
            for r in members:
                assert all(r[k]==cohort[r["sample_id"]][k]==audit[r["sample_id"]][k]
                           for k in ("person_id","environment_id","action_id"))
            envs={r["environment_id"] for r in members}
            assert envs==({spec["target_environment"]} if part=="test" else set(spec["train_environments"]))
            if part!="test":
                assert len(set(Counter(r["action_id"] for r in members).values()))==1
                expected_cell=28 if spec["condition"]=="seen_env" else 14
                assert set(Counter((r["person_id"],r["action_id"],r["environment_id"]) for r in members).values())=={expected_cell}
        for group in (people,sources):
            assert all(group[i].isdisjoint(group[j]) for i in range(3) for j in range(i+1,3))
        test_ids={r["sample_id"] for r in sets["test"]}
        expected={i for i,r in cohort.items() if r["person_id"] in spec["test_people"] and r["environment_id"]==spec["target_environment"]}
        assert test_ids==expected
        pair_key=(spec["target_environment"],spec["fold_index"])
        if pair_key in pairs:
            assert pairs[pair_key]==test_ids
        else:
            pairs[pair_key]=test_ids
        coverage[spec["condition"]].update(test_ids)
        if plan_only:
            continue
        folder=root/"runs"/run_id
        if partial and not (folder/"predictions.csv").is_file():
            continue
        config=json.loads((folder/"run_config.json").read_text())
        metrics=json.loads((folder/"metrics.json").read_text())
        context=config["context_diagnostic"]
        assert context["protocol_sha256"]==protocol_sha and context["smoke"] is False
        assert all(context[k]==v for k,v in spec.items())
        assert config["class_names"]==classes and config["training_config"]==protocol["training"]
        assert config["cache_config"]==protocol["cache"]
        assert config["runtime"]["pretrained_checkpoint"]["sha256"]==protocol["pretrained_sha256"]
        assert '4090' in config["runtime"]["accelerator"]["device_name"]
        assert rows(folder/"split_assignments.csv")==split
        predictions=rows(folder/"predictions.csv")
        assert len(predictions)==len(test_ids) and {r["sample_id"] for r in predictions}==test_ids
        for r in predictions:
            assert r["true_label"]==cohort[r["sample_id"]]["action_id"]==classes[int(r["true_index"])]
            assert r["pred_label"]==classes[int(r["pred_index"])]
        calculated=scores(predictions,classes)
        for key in ("accuracy","balanced_accuracy","macro_f1","weighted_f1"):
            error=abs(calculated[key]-metrics[key]); max_error=max(max_error,error)
            assert error<1e-12,(run_id,key,error)
        assert calculated["confusion_matrix"]==metrics["confusion_matrix"]
        assert metrics["num_samples"]==len(test_ids)
        for i,entry in enumerate(metrics["per_class"]):
            assert entry["class_name"]==classes[i]
            assert entry["support"]==calculated["support"][i]
            assert abs(entry["f1"]-calculated["per_class_f1"][i])<1e-12
        history=rows(folder/"history.csv")
        best=max(float(r["val_macro_f1"]) for r in history)
        best_epoch=next(int(r["epoch"]) for r in history if float(r["val_macro_f1"])==best)
        assert metrics["best_val_macro_f1"]==best and metrics["best_epoch"]==best_epoch
        assert int(history[-1]["epoch"])==len(history)<=protocol["training"]["epochs"]
        if len(history)<protocol["training"]["epochs"]:
            assert len(history)-best_epoch==protocol["training"]["patience"]
        recomputed[(spec["target_environment"],spec["fold_index"],spec["condition"])]=calculated
        verified_count+=1
        pooled[(spec["target_environment"],spec["condition"])].extend(predictions)
        for p in folder.glob("*"):
            if p.is_file() and p.suffix in (".csv",".json"):
                artifact_hashes[str(p.relative_to(root))]=digest(p)
    assert len(pairs)==15
    for counts in coverage.values():
        assert set(counts)==set(cohort) and set(counts.values())=={1}
    report={"protocol_sha256":protocol_sha,"paired_test_sets_identical":15,
            "participant_and_raw_source_disjoint_runs":30,"balanced_train_validation_runs":30,
            "all_test_windows_once_per_condition":3638,"formal_runs_verified":verified_count,
            "verification_complete":verified_count==30}
    if not plan_only and verified_count==30:
        paired=rows(root/"paired-results.csv")
        assert len(paired)==15
        for r in paired:
            env,fold=r["environment"],int(r["fold_index"])
            a,b=(recomputed[(env,fold,c)] for c in ("seen_env","unseen_env"))
            for key in ("accuracy","macro_f1"):
                assert abs(float(r["seen_"+key])-a[key])<1e-12
                assert abs(float(r["unseen_"+key])-b[key])<1e-12
            assert abs(float(r["delta_macro_f1_pp"])-100*(a["macro_f1"]-b["macro_f1"]))<1e-10
        for summary in rows(root/"environment-summary.csv"):
            group=[r for r in paired if r["environment"]==summary["environment"]]
            for key in ("seen_accuracy","unseen_accuracy","seen_macro_f1","unseen_macro_f1","delta_macro_f1_pp"):
                values=[float(r[key]) for r in group]
                assert abs(statistics.mean(values)-float(summary[key+"_mean"]))<1e-12
                assert abs(statistics.pstdev(values)-float(summary[key+"_std_population"]))<1e-12
        prepared=json.loads((root/"prepared.json").read_text())
        assert prepared["protocol_sha256"]==protocol_sha and prepared["samples"]==3638
        cache=rows(root/"cache-inventory.csv")
        assert len(cache)==3638 and {r["sample_id"] for r in cache}==set(cohort)
        assert all(r["video_sha256"]==audit[r["sample_id"]]["video_sha256"] for r in cache)
        report.update(maximum_metric_recalculation_error=max_error,prediction_rows_verified=7276,
                      cached_video_hashes_matched_prior_audit=3638)
        dump(root/"verified-pooled-confusions.json",{f"{env}_{condition}":scores(preds,classes)
             for (env,condition),preds in pooled.items()})
        dump(root/"result-artifact-sha256.json",artifact_hashes)
    if not plan_only and verified_count<30:
        assert partial and verified_count>0
        report["maximum_metric_recalculation_error"]=max_error
    output=("independent-plan-verification.json" if plan_only else
            "independent-result-verification.json" if verified_count==30 else "partial-result-verification.json")
    dump(root/output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("outputs/r2-context-20261110"))
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--partial",action="store_true",help="Verify downloaded completed runs; never mark partial results complete.")
    args=parser.parse_args()
    verify(args.root,args.plan_only,args.partial)
