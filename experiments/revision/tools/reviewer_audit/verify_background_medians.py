"""Recompute every designated-date clean-background amplitude median from DAT.

Run after ``mamba activate pytorch``. Uses the independent sequential float64
parser, not the frozen main extraction implementation. Writes only the new
background audit JSON; never changes raw data or frozen analysis outputs.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

from verify_unoccupied_crossday import digest, middle, read_json, sequential_read


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/r4-unoccupied-crossday-20261110"
DESTINATION = ROOT / "outputs/r4-background-median-audit-20261110/raw-recomputed.json"
CHANNELS = ("rx1", "rx2", "joint")
EXPECTED_EXCLUDED = (32, 100, 166, 234, 274, 342, 408, 476,
                     519, 587, 653, 721, 761, 829, 895, 963)


def recompute(row, target_mac, keep):
    start = time.perf_counter()
    path = resolve_input(row["csi_path"], ROOT)
    stat_before = path.stat()
    amplitude, times, target, metadata, raw_sha, byte41_sources = sequential_read(path, target_mac)
    checks = {
        "paired_dat_full_sha256_matches": raw_sha == row["output_csi_sha256"],
        "expected_packet_count_matches": metadata["all_packets"] == row["expected_packets"],
        "saved_packet_count_matches": metadata["all_packets"] == row["all_packets"],
        "saved_target_count_matches": metadata["target_packets"] == row["target_packets"],
        "saved_other_source_count_matches": metadata["other_source_packets"] == row["other_source_packets"],
        "saved_source_counts_match": metadata["source_counts"] == row["source_counts"],
        "ftm_span_matches_within_2ns": abs(metadata["ftm_span_s"] - row["ftm_span_s"]) <= 2e-9,
        "parsed_float64_shape": amplitude.dtype == np.float64 and amplitude.shape == (metadata["all_packets"], 3, 996),
    }
    values = {"target980_carrier_median_then_time_L": {},
              "target996_carrier_median_then_time_L": {},
              "target980_flattened_time_and_carrier_median": {}}
    comparisons = {"target980": {}, "target996": {}}
    for index, channel in enumerate(CHANNELS):
        all_carriers = amplitude[target, index, :]
        selected_carriers = all_carriers[:, keep]
        level980 = float(middle(middle(selected_carriers, axis=1), axis=0))
        level996 = float(middle(middle(all_carriers, axis=1), axis=0))
        flat = float(middle(selected_carriers.reshape(-1), axis=0))
        values["target980_carrier_median_then_time_L"][channel] = level980
        values["target996_carrier_median_then_time_L"][channel] = level996
        values["target980_flattened_time_and_carrier_median"][channel] = flat
        tolerance = 8 * float(np.finfo(np.float32).eps) * max(1.0, float(all_carriers.max()))
        for variant, value in (("target980", level980), ("target996", level996)):
            saved = row["features"][variant][channel]["L"]
            error = abs(value - saved)
            comparisons[variant][channel] = {
                "recomputed_float64": value, "existing_L": saved,
                "signed_difference": value - saved, "absolute_difference": error,
                "absolute_tolerance": tolerance, "passed": error <= tolerance,
            }
    after = path.stat()
    checks["paired_dat_size_and_mtime_unchanged"] = (
        stat_before.st_size, stat_before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    checks["all_saved_L_values_match_within_float32_rounding_bound"] = all(
        c["passed"] for variant in comparisons.values() for c in variant.values())
    return {
        "environment_id": row["environment_id"], "capture_date": row["capture_date"],
        "original_sample_id": row["original_sample_id"], "sample_id": row["sample_id"],
        "original_pair_id": row["original_pair_id"], "original_condition": row["original_condition"],
        "start_local": row["start_local"], "start_unix_ns": row["start_unix_ns"],
        "paired_dat_path": row["csi_path"], "paired_dat_absolute_path": str(path),
        "source_record_metadata_path": row["source_record_metadata_path"],
        "original_effective_byte_start": row["source_byte_start"],
        "original_effective_byte_end": row["source_byte_end"],
        "paired_dat_bytes": stat_before.st_size, "paired_dat_sha256": raw_sha,
        "expected_paired_dat_sha256": row["output_csi_sha256"],
        "all_packets": metadata["all_packets"], "target_packets": metadata["target_packets"],
        "other_source_packets": metadata["other_source_packets"],
        "source_counts": metadata["source_counts"],
        "target_byte41_counts": metadata["target_byte41_counts"],
        "byte41_counts_by_source": {source: dict(counts) for source, counts in byte41_sources.items()},
        "ftm_span_s": metadata["ftm_span_s"], "max_gap_ms": metadata["max_gap_ms"],
        "target_max_gap_ms": metadata["target_max_gap_ms"],
        "values": values, "comparisons_to_existing_records": comparisons,
        "checks": checks, "passed": all(checks.values()),
        "elapsed_seconds": time.perf_counter() - start,
    }


def main():
    start = time.perf_counter()
    paths = {"records": SOURCE / "records.json", "protocol": SOURCE / "protocol.json",
             "independent_parser": Path(__file__).with_name("verify_unoccupied_crossday.py"),
             "this_verifier": Path(__file__)}
    hashes_before = {key: digest(path) for key, path in paths.items()}
    protocol = read_json(paths["protocol"])
    records = read_json(paths["records"])
    assert tuple(protocol["fixed_excluded_subcarriers_zero_based"]) == EXPECTED_EXCLUDED
    assert protocol["expected_target_mac"] == "00:16:ea:12:34:56"
    keep = [i for i in range(996) if i not in set(EXPECTED_EXCLUDED)]
    assert len(keep) == 980
    selected = sorted((row for row in records
                       if row["original_condition"] == row["environment_id"] + "_background"
                       and row["capture_date"] in protocol["primary_dates"][row["environment_id"]]),
                      key=lambda row: (row["environment_id"], row["capture_date"],
                                       row["start_unix_ns"], row["sample_id"]))
    counts = Counter((r["environment_id"], r["capture_date"]) for r in selected)
    expected_groups = {(room, date) for room, dates in protocol["primary_dates"].items() for date in dates}
    assert len(selected) == 40 and len({r["sample_id"] for r in selected}) == 40
    assert set(counts) == expected_groups and all(n == 5 for n in counts.values())
    results = []
    for row in selected:
        result = recompute(row, protocol["expected_target_mac"], keep)
        results.append(result)
        print(f"BACKGROUND {len(results)}/40 {row['capture_date']} {row['original_sample_id']} "
              f"joint L={result['values']['target980_carrier_median_then_time_L']['joint']:.9f} "
              f"passed={result['passed']}", flush=True)
    hashes_after = {key: digest(path) for key, path in paths.items()}
    comparisons = [entry for row in results for variant in row["comparisons_to_existing_records"].values()
                   for entry in variant.values()]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
        "numpy": np.__version__, "passed": all(r["passed"] for r in results) and hashes_before == hashes_after,
        "selection": "All 40 designated-date *_background paired DAT records; four rooms, two dates per room, five full recordings per room/date; no waveform or feature-based reselection.",
        "group_record_counts": [{"environment_id": room, "capture_date": date, "records": n}
                                for (room, date), n in sorted(counts.items())],
        "definitions": {
            "raw_parse": "Full paired/cropped DAT sequentially read as 272-byte header plus 7968-byte payload; int16 LE IQ reshaped (2 RX, 996 carriers, 2 IQ), float64 power/square-root magnitudes; joint=sqrt(power_RX1+power_RX2).",
            "target_source_mac": protocol["expected_target_mac"],
            "target980_carrier_median_then_time_L": "For each target packet and channel, take median across fixed 980 retained carrier magnitudes, then median of these packet medians over all target packets in the complete recording.",
            "target996_carrier_median_then_time_L": "Same ordered two-stage median, retaining all 996 carriers.",
            "target980_flattened_time_and_carrier_median": "One median over all retained target-packet by 980-carrier magnitude elements for each channel; no prior per-packet median.",
            "median_implementation": "Independent explicit sorted midpoint median in float64; reuses only the previously independent verifier's parser/middle helpers, not the main extractor.",
            "saved_result_tolerance": "8*float32_epsilon*max(1,largest target magnitude in the record/channel); a conservative bound for magnitude and median rounding in the original float32 extraction, fixed before this audit.",
            "scaling": "Raw amplitude units throughout; no rescaling, normalization, detrending, RX relabeling, interpolation, classification, or selective time windows.",
            "paired_hash_scope": "SHA-256 covers every byte of each paired DAT, compared with output_csi_sha256; this does not rehash the original uncropped source DAT.",
        },
        "fixed_excluded_subcarriers_zero_based": list(EXPECTED_EXCLUDED),
        "retained_subcarriers_zero_based": keep,
        "input_sha256_before": hashes_before, "input_sha256_after": hashes_after,
        "frozen_inputs_unchanged": hashes_before == hashes_after,
        "summary": {"independently_read_dat_files": len(results),
                    "total_paired_dat_bytes_read": sum(r["paired_dat_bytes"] for r in results),
                    "total_packets": sum(r["all_packets"] for r in results),
                    "total_target_packets": sum(r["target_packets"] for r in results),
                    "total_other_source_packets": sum(r["other_source_packets"] for r in results),
                    "paired_hashes_passed": sum(r["checks"]["paired_dat_full_sha256_matches"] for r in results),
                    "saved_L_comparisons": len(comparisons),
                    "saved_L_comparisons_passed": sum(c["passed"] for c in comparisons),
                    "max_absolute_difference_to_existing_L": max(c["absolute_difference"] for c in comparisons),
                    "max_error_to_tolerance_ratio": max(c["absolute_difference"] / c["absolute_tolerance"] for c in comparisons)},
        "records": results, "elapsed_seconds": time.perf_counter() - start,
        "no_original_or_frozen_result_file_modified": True,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "summary": report["summary"],
                      "elapsed_seconds": report["elapsed_seconds"], "output": str(DESTINATION)}, ensure_ascii=True), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
