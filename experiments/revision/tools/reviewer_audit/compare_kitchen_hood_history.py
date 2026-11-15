"""Fixed descriptive kitchen comparison, with unknown June hood status.

Run in the pytorch environment: prepare, then run. Uses only local read-only
data, reuses the verified independent float64 sequential parser, and never
changes the earlier frozen analysis or any acquisition labels.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from verify_unoccupied_crossday import digest, middle, read_json, sequential_read

ROOT = Path(__file__).resolve().parents[2]
RELEASE = external("dataset_root") if __name__ == "__main__" else None
PREVIOUS = ROOT / "outputs/r4-unoccupied-crossday-20261110"
OUT = ROOT / "outputs/kitchen-hood-retrospective-20261110"
DATES = ("2026-11-07", "2026-11-08")
CHANNELS = ("rx1", "rx2", "joint")
TASKS = ("kettle", "dry_pot")
MASK = (32, 100, 166, 234, 274, 342, 408, 476,
        519, 587, 653, 721, 761, 829, 895, 963)
KEEP = [i for i in range(996) if i not in MASK]
METHODS = ("raw_distance_pct", "normalized_distance_pct", "signed_delta_l2", "signed_delta_cosine")
MAC = "00:16:ea:12:34:56"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def june_task(sample_id):
    if "_clean_none_" in sample_id:
        return "background"
    if "_kettle_boiling_sim_" in sample_id:
        return "kettle"
    if "_dry_pot_sim_" in sample_id:
        return "dry_pot"
    raise ValueError("Unrecognized June label: " + sample_id)


def november_task(condition):
    if condition == "E4_background":
        return "background", None
    if condition == "E4_hood":
        return "hood_context", "on"
    for task in TASKS:
        for label in ("off", "on"):
            if condition == f"E4_{task}_hood_{label}":
                return task, label
    raise ValueError("Unrecognized November condition: " + condition)


def prepare():
    assert not (OUT / "signal-freeze.json").exists(), "Already frozen; do not overwrite"
    with (RELEASE / "manifests/archive_index.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = [r for r in csv.DictReader(stream)
                    if r["session_id"] == "S01" and r["environment_id"] == "E4"
                    and r["action_id"] == "background_idle"]
    assert len(selected) == 15
    june = []
    for row in selected:
        dat = RELEASE / row["archive_csi_path"]
        metadata = RELEASE / row["archive_metadata_path"]
        if not dat.is_file() or not metadata.is_file():
            raise FileNotFoundError(f"Local data missing: {dat} / {metadata}")
        meta = read_json(metadata)
        ns = int(meta["source_sync_row"]["action_start_unix_ns"])
        stamp = datetime.fromtimestamp(ns / 1e9, timezone(timedelta(hours=8)))
        assert stamp.strftime("%Y-%m") == "2026-06"
        assert meta["slice_result"]["sample_id"] == row["sample_id"]
        june.append({"sample_id": row["sample_id"], "date": stamp.strftime("%Y-%m-%d"),
                     "start_local": stamp.isoformat(), "start_unix_ns": ns,
                     "date_source": "archive metadata source_sync_row.action_start_unix_ns, UTC+08:00",
                     "task": june_task(row["sample_id"]), "recorded_hood_label": None,
                     "hood_label_note": "June running state unknown; author recollection is not an analysis label.",
                     "dat_path": dat.relative_to(ROOT).as_posix(), "dat_sha256": digest(dat),
                     "metadata_path": metadata.relative_to(ROOT).as_posix(), "metadata_sha256": digest(metadata),
                     "expected_packets": int(row["csi_packets_written"]),
                     "expected_bytes": int(row["csi_size_bytes"]), "archive_index_row": row})
    june.sort(key=lambda r: (r["start_unix_ns"], r["sample_id"]))
    assert len({r["date"] for r in june}) == 1
    assert Counter(r["task"] for r in june) == {"background": 5, "kettle": 5, "dry_pot": 5}
    previous = read_json(PREVIOUS / "records.json")
    nov, excluded = [], []
    for row in previous:
        if row["environment_id"] != "E4":
            continue
        task, label = november_task(row["original_condition"])
        record = dict(row, date=row["capture_date"], task=task, recorded_hood_label=label)
        if row["capture_date"] in DATES:
            nov.append(record)
        else:
            excluded.append(record)
    counts = Counter((r["date"], r["task"], r["recorded_hood_label"]) for r in nov)
    assert len(nov) == 60 and len(counts) == 12 and set(counts.values()) == {5}
    assert len([r for r in nov if r["task"] in TASKS]) == 40
    assert len(excluded) == 6
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Descriptive comparison with recorded November on/off configurations to help investigate unknown June kitchen hood status; no automatic historical relabeling.",
        "semantic_scope": "November on/off labels are taken directly from the acquisition program, as clarified by the author. June hood running state is unknown; a recollection that it probably was off is not a reference label. Recorded labels are not claimed to be independent physical motor measurements.",
        "cohort": "All 15 June S01/E4 background_idle records (5 background, 5 kettle, 5 dry-pot), and all 40 matching November task records on November 7/8, plus their 10 same-day backgrounds and 10 hood-only context records.",
        "excluded": "November 9 off-only records lack same-day background and an on counterpart, so do not enter these comparisons.",
        "raw_features": "Full-record target-MAC packets only; float64 RX magnitude and joint sqrt(RX1 power + RX2 power); fixed 980 carrier median per packet, then L=temporal median and Q=1.4826 temporal MAD. No gain calibration, RX relabeling, interpolation or amplitude rescaling for L/Q.",
        "target_mac": MAC, "excluded_carriers_zero_based": list(MASK),
        "profile": "Temporal median magnitude per carrier separately for RX1/RX2/joint; use the fixed980 carriers. Normalize each record/channel profile by its own carrier median. For each date, subtract that date's background group median normalized profile. A condition template is the componentwise median of its normalized record profiles minus its same-date background template.",
        "fixed_metrics": {
            "raw_distance_pct": "200*norm(raw_a-raw_b)/(norm(raw_a)+norm(raw_b)); lower is closer",
            "normalized_distance_pct": "Same symmetric distance on per-record normalized profiles; lower is closer",
            "signed_delta_l2": "Euclidean distance between signed same-day-background-subtracted normalized profiles; lower is closer",
            "signed_delta_cosine": "Dot product divided by the product of norms of signed background differences; higher is closer; zero norm is undefined",
        },
        "validation_first": "For kettle and dry-pot separately, use November 7 templates on every November 8 record, then reverse dates. Evaluate every whole record against both recorded-label templates in RX1, RX2 and joint separately under all four fixed metrics. No fitted model, tuning, selected metric, optimal threshold or within-record train/test split.",
        "decisions": "Retain both template scores and a signed margin favoring on when positive. Exact ties remain ties; undefined cosine remains undefined. Report agreement counts with recorded labels, each label separately, and Cliff ranking of on-record versus off-record margins; no significance claim or binary stability cutoff.",
        "direction_checks": "Report date-specific on-minus-off L/Q median differences and Cliff deltas, and the cross-date cosine between normalized on-minus-off template differences, separately for each task/channel.",
        "june_comparison": "Compare June kettle only to November kettle on/off and June dry-pot only to November dry-pot on/off. Each November date remains separate. Report June group-template and all five individual-record scores for each channel/metric; no forced historical label and no cross-date pooling.",
        "interpretation": "If November recorded-label distinctions change or collapse across days, June resemblance cannot identify historical running state. Even consistent November distinctions provide configuration-similarity evidence, not proof of June motor operation; date, scene and hardware differences remain possible influences.",
        "independent_unit": "One complete recording. Carriers, packets, dependent pairwise scores and the two dates do not supply additional independent experimental repetitions.",
    }
    write_json(OUT / "signal-protocol.json", protocol)
    write_json(OUT / "signal-membership.json", {"june": june, "november": nov,
                                               "november_excluded_no_same_day_background": excluded})
    inputs = [Path(__file__), Path(__file__).with_name("verify_unoccupied_crossday.py"),
              OUT / "signal-protocol.json", OUT / "signal-membership.json",
              RELEASE / "manifests/archive_index.csv", PREVIOUS / "records.json",
              PREVIOUS / "profiles.npz", PREVIOUS / "protocol.json"]
    inputs += [resolve_input(r[key], ROOT) for r in june for key in ("dat_path", "metadata_path")]
    write_json(OUT / "signal-freeze.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                                           "sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
                                           "python": sys.executable, "numpy": np.__version__})
    print("FROZEN: June 15; November 40 target + 10 background + 10 hood context; 4 metrics, 3 channels", flush=True)


def views(profiles):
    raw = profiles[:, :, KEEP].astype(np.float64)
    scale = middle(raw, axis=2)
    assert np.all(scale > 0)
    return raw, raw / scale[:, :, None]


def indices(rows, date, task, label=None):
    return [i for i, r in enumerate(rows) if r["date"] == date and r["task"] == task
            and (label is None or r["recorded_hood_label"] == label)]


def template(rows, raw, normalized, date, task, label=None):
    group = indices(rows, date, task, label)
    background = indices(rows, date, "background")
    assert len(group) == len(background) == 5
    return {"raw": middle(raw[group], axis=0), "normalized": middle(normalized[group], axis=0),
            "delta": middle(normalized[group], axis=0) - middle(normalized[background], axis=0)}


def record_view(rows, raw, normalized, index):
    bg = indices(rows, rows[index]["date"], "background")
    assert len(bg) == 5
    return {"raw": raw[index], "normalized": normalized[index],
            "delta": normalized[index] - middle(normalized[bg], axis=0)}


def cosine(a, b):
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(np.dot(a, b) / denominator, -1, 1)) if denominator else None


def symmetric_distance(a, b):
    denominator = float(np.linalg.norm(a) + np.linalg.norm(b))
    return float(200 * np.linalg.norm(a - b) / denominator) if denominator else None


def compare(query, candidates, channel, recorded_label=None):
    scores = {}
    for label, value in candidates.items():
        scores[label] = {
            "raw_distance_pct": symmetric_distance(query["raw"][channel], value["raw"][channel]),
            "normalized_distance_pct": symmetric_distance(query["normalized"][channel], value["normalized"][channel]),
            "signed_delta_l2": float(np.linalg.norm(query["delta"][channel] - value["delta"][channel])),
            "signed_delta_cosine": cosine(query["delta"][channel], value["delta"][channel]),
        }
    decisions = {}
    for method in METHODS:
        on, off = scores["on"][method], scores["off"][method]
        margin = None if on is None or off is None else (on - off if method == "signed_delta_cosine" else off - on)
        preferred = "undefined" if margin is None else ("on" if margin > 0 else "off" if margin < 0 else "tie")
        decisions[method] = {"preferred_recorded_label": preferred, "margin_favoring_on": margin,
                             "matches_recorded_label": None if recorded_label is None else preferred == recorded_label}
    return {"scores": scores, "decisions": decisions}


def cliff(a, b):
    return float(sum((x > y) - (x < y) for x in a for y in b) / (len(a) * len(b)))


def validation(rows, raw, normalized):
    blocks = []
    for task in TASKS:
        for reference_date in DATES:
            test_date = next(date for date in DATES if date != reference_date)
            candidates = {label: template(rows, raw, normalized, reference_date, task, label) for label in ("off", "on")}
            test_indices = indices(rows, test_date, task)
            assert len(test_indices) == 10
            for channel_index, channel in enumerate(CHANNELS):
                records = []
                for index in test_indices:
                    row = rows[index]
                    result = compare(record_view(rows, raw, normalized, index), candidates, channel_index, row["recorded_hood_label"])
                    records.append({"sample_id": row["sample_id"], "original_sample_id": row["original_sample_id"],
                                    "recorded_hood_label": row["recorded_hood_label"], **result})
                summaries = {}
                for method in METHODS:
                    decisions = [r["decisions"][method] for r in records]
                    margins = {label: [r["decisions"][method]["margin_favoring_on"] for r in records
                                       if r["recorded_hood_label"] == label] for label in ("off", "on")}
                    finite = all(v is not None for values in margins.values() for v in values)
                    summaries[method] = {
                        "records": 10, "matching_recorded_label": sum(d["matches_recorded_label"] for d in decisions),
                        "preferred_label_counts": dict(Counter(d["preferred_recorded_label"] for d in decisions)),
                        "matching_by_recorded_label": {label: sum(r["decisions"][method]["matches_recorded_label"] for r in records
                                                                   if r["recorded_hood_label"] == label) for label in ("off", "on")},
                        "median_margin_by_recorded_label": {label: float(middle(values)) for label, values in margins.items()} if finite else None,
                        "margin_cliff_delta_on_vs_off": cliff(margins["on"], margins["off"]) if finite else None,
                    }
                blocks.append({"task": task, "reference_date": reference_date, "test_date": test_date,
                               "channel": channel, "summaries": summaries, "records": records})
    return blocks


def direction_checks(rows, raw, normalized):
    output = []
    for task in TASKS:
        for channel_index, channel in enumerate(CHANNELS):
            per_date, vectors = {}, []
            for date in DATES:
                candidates = {label: template(rows, raw, normalized, date, task, label) for label in ("off", "on")}
                vector = candidates["on"]["normalized"][channel_index] - candidates["off"]["normalized"][channel_index]
                vectors.append(vector)
                stats = {}
                for feature in ("L", "Q"):
                    values = {label: [float(rows[i]["features"]["target980"][channel][feature])
                                      for i in indices(rows, date, task, label)] for label in ("off", "on")}
                    off, on = (float(middle(values[label])) for label in ("off", "on"))
                    stats[feature] = {"off_record_values": values["off"], "on_record_values": values["on"],
                                      "off_median": off, "on_median": on, "on_minus_off": on - off,
                                      "on_relative_off_pct": 100 * (on / off - 1) if off else None,
                                      "cliff_delta_on_vs_off": cliff(values["on"], values["off"])}
                per_date[date] = {"scalar_features": stats, "normalized_on_minus_off_l2": float(np.linalg.norm(vector))}
            output.append({"task": task, "channel": channel, "per_date": per_date,
                           "cross_date_normalized_on_minus_off_cosine": cosine(*vectors)})
    return output


def extract_june(rows):
    results, profiles = [], []
    for row in rows:
        path = resolve_input(row["dat_path"], ROOT)
        amplitude, times, target, meta, raw_sha, states = sequential_read(path, MAC)
        assert raw_sha == row["dat_sha256"]
        assert meta["all_packets"] == row["expected_packets"]
        assert path.stat().st_size == row["expected_bytes"]
        features, profile = {}, []
        for i, channel in enumerate(CHANNELS):
            selected = amplitude[target, i]
            envelope = middle(selected[:, KEEP], axis=1)
            level = float(middle(envelope))
            features[channel] = {"L": level, "Q": float(1.4826 * middle(abs(envelope - level)))}
            profile.append(middle(selected, axis=0))
        results.append({**row, **meta, "features": features,
                        "byte41_counts_by_source": {source: dict(counts) for source, counts in states.items()},
                        "full_dat_sha256_verified_against_frozen_bytes": True})
        profiles.append(np.asarray(profile))
        print(f"JUNE {len(results)}/15 {row['sample_id']} target={meta['target_packets']} other={meta['other_source_packets']}", flush=True)
    data = np.asarray(profiles)
    raw, normalized = views(data)
    write_json(OUT / "june-features.json", {"records": results, "definitions": "signal-protocol.json",
                                            "profile_shape": list(data.shape), "dtype": str(data.dtype)})
    np.savez_compressed(OUT / "june-features.npz", sample_ids=np.asarray([r["sample_id"] for r in rows]),
                        target_profiles=data, normalized_profiles980=normalized)
    return results, raw, normalized


def june_comparisons(june, june_raw, june_normalized, nov, nov_raw, nov_normalized):
    output = []
    june_date = june[0]["date"]
    for task in TASKS:
        group_query = template(june, june_raw, june_normalized, june_date, task)
        group_indices = indices(june, june_date, task)
        for reference_date in DATES:
            candidates = {label: template(nov, nov_raw, nov_normalized, reference_date, task, label) for label in ("off", "on")}
            for channel_index, channel in enumerate(CHANNELS):
                records = [{"sample_id": june[i]["sample_id"],
                            **compare(record_view(june, june_raw, june_normalized, i), candidates, channel_index)} for i in group_indices]
                output.append({"task": task, "june_date": june_date, "reference_date": reference_date,
                               "channel": channel, "june_group_records": len(group_indices),
                               "group_comparison": compare(group_query, candidates, channel_index),
                               "individual_records": records,
                               "individual_preferred_label_counts": {method: dict(Counter(r["decisions"][method]["preferred_recorded_label"] for r in records)) for method in METHODS},
                               "historical_hood_label_assigned": None})
    return output


def run():
    start = time.perf_counter()
    freeze = read_json(OUT / "signal-freeze.json")
    for name, expected in freeze["sha256"].items():
        assert digest(resolve_input(name, ROOT)) == expected, "Frozen input changed: " + name
    membership = read_json(OUT / "signal-membership.json")
    nov = membership["november"]
    with np.load(PREVIOUS / "profiles.npz", allow_pickle=False) as data:
        lookup = {sid: i for i, sid in enumerate(data["sample_ids"].tolist())}
        nov_profiles = data["target_profiles"][[lookup[r["sample_id"]] for r in nov]]
    nov_raw, nov_normalized = views(nov_profiles)
    held_out = validation(nov, nov_raw, nov_normalized)
    write_json(OUT / "signal-crossday-validation.json", {
        "scope": "Descriptive nearest-template agreement with recorded program labels, not independently measured motor-state classification.",
        "blocks": held_out})
    directions = direction_checks(nov, nov_raw, nov_normalized)
    write_json(OUT / "signal-direction-ranking.json", {"comparisons": directions})
    print("NOVEMBER cross-date reference validation completed before June similarity comparisons", flush=True)
    june, june_raw, june_normalized = extract_june(membership["june"])
    comparisons = june_comparisons(june, june_raw, june_normalized, nov, nov_raw, nov_normalized)
    write_json(OUT / "signal-june-comparisons.json", {"scope": "Each November date separately; similarity to recorded configurations only; June status remains unknown.",
                                                    "comparisons": comparisons})
    context = []
    for date in DATES:
        for task in ("background", "hood_context"):
            group = indices(nov, date, task)
            context.append({"date": date, "task": task, "sample_ids": [nov[i]["sample_id"] for i in group],
                            "record_count": len(group), "L_Q_by_channel": {
                                channel: {f: [nov[i]["features"]["target980"][channel][f] for i in group] for f in ("L", "Q")} for channel in CHANNELS},
                            "role": "Background supplies the same-date reference; hood-only records document context and are not substituted for task-matched on/off templates."})
    write_json(OUT / "signal-context.json", {"november_background_and_hood_only": context})
    unchanged = {name: digest(resolve_input(name, ROOT)) == expected for name, expected in freeze["sha256"].items()}
    assert all(unchanged.values())
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
               "june_records": len(june), "november_task_records": 40, "november_context_records": 20,
               "june_date": june[0]["date"], "november_reference_dates": list(DATES),
               "november_validation_blocks": len(held_out), "june_comparison_blocks": len(comparisons),
               "june_total_packets": sum(r["all_packets"] for r in june),
               "june_target_packets": sum(r["target_packets"] for r in june),
               "june_other_source_packets": sum(r["other_source_packets"] for r in june),
               "validation_overview": [{k: b[k] for k in ("task", "reference_date", "test_date", "channel", "summaries")} for b in held_out],
               "june_group_overview": [{k: b[k] for k in ("task", "reference_date", "channel", "group_comparison", "individual_preferred_label_counts")} for b in comparisons],
               "all_frozen_input_hashes_unchanged": all(unchanged.values()), "frozen_input_checks": unchanged,
               "historical_running_state_assigned": None, "no_original_data_or_labels_modified": True,
               "elapsed_seconds": time.perf_counter() - start}
    write_json(OUT / "signal-summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("june_records", "november_task_records", "june_date", "june_total_packets", "june_other_source_packets", "all_frozen_input_hashes_unchanged", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        run()
