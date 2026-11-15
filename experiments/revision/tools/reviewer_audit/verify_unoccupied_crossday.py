"""Independent sequential float64 verification of five fixed cross-day records.

Run after ``mamba activate pytorch``. Reads paired DAT files and saved outputs;
does not import the extraction script or modify data, protocol, or features.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys
import time as clock

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/r4-unoccupied-crossday-20261110"
CHANNELS = ("rx1", "rx2", "joint")
EXCLUDED = (32, 100, 166, 234, 274, 342, 408, 476,
            519, 587, 653, 721, 761, 829, 895, 963)
MIXED_SAMPLE = "S33_NONE_background_idle_face_rx_E1_heater_on_heater_cloth_front_R005"
EPS32 = float(np.finfo(np.float32).eps)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def middle(values, axis=0):
    """Median using a full sort and explicit even-length midpoint."""
    ordered = np.sort(np.asarray(values, dtype=np.float64), axis=axis)
    length = ordered.shape[axis]
    if not length:
        raise ValueError("Empty median input")
    lower = np.take(ordered, (length - 1) // 2, axis=axis)
    upper = np.take(ordered, length // 2, axis=axis)
    return (lower + upper) / 2.0


def quantile(values, fraction):
    ordered = sorted(float(x) for x in values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def sequential_read(path, target_mac):
    """Read headers/payloads sequentially; calculate magnitudes in float64."""
    before = path.stat()
    source_counts, byte41_by_source = Counter(), {}
    ftm, ticks, sources, states, amplitudes = [], [0], [], [], []
    hash_state = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            header = stream.read(272)
            if not header:
                break
            if len(header) != 272:
                raise ValueError("Truncated packet header")
            payload_size = struct.unpack_from("<I", header, 0)[0]
            if payload_size != 7968:
                raise ValueError(f"Unexpected payload size: {payload_size}")
            payload = stream.read(payload_size)
            if len(payload) != payload_size:
                raise ValueError("Truncated packet payload")
            if (header[46], header[47], struct.unpack_from("<I", header, 52)[0]) != (2, 1, 996):
                raise ValueError("Unexpected RX/TX/carrier dimensions")
            hash_state.update(header)
            hash_state.update(payload)
            current_ftm = struct.unpack_from("<I", header, 8)[0]
            if ftm:
                delta = (current_ftm - ftm[-1]) % (2 ** 32)
                if not 0 < delta < 2 ** 31:
                    raise ValueError("Nonpositive or ambiguous FTM step")
                ticks.append(ticks[-1] + delta)
            ftm.append(current_ftm)
            source = ":".join(f"{b:02x}" for b in header[68:74])
            source_counts[source] += 1
            byte41_by_source.setdefault(source, Counter())[str(header[41])] += 1
            sources.append(source)
            states.append(header[41])
            iq = np.frombuffer(payload, dtype="<i2").reshape(2, 996, 2).astype(np.float64)
            power = iq[:, :, 0] ** 2 + iq[:, :, 1] ** 2
            # Joint is the square root of summed RX powers, not a complex sum.
            amplitudes.append(np.vstack((np.sqrt(power), np.sqrt(power.sum(axis=0)))))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("DAT changed during verification")
    if not ftm or before.st_size != len(ftm) * 8240:
        raise ValueError("Invalid byte/packet count")
    times = np.asarray(ticks, dtype=np.float64) / 320000000.0
    target = np.asarray([source == target_mac for source in sources], dtype=bool)
    if not target.any():
        raise ValueError("No target packets")
    selected_states = np.asarray(states, dtype=int)[target]
    gaps_ms = np.diff(np.asarray(ticks, dtype=np.int64)) / 320000.0
    metadata = {
        "all_packets": len(ftm), "target_packets": int(target.sum()),
        "other_source_packets": int((~target).sum()),
        "other_source_indices_zero_based": [i for i, value in enumerate(target) if not value],
        "source_counts": dict(source_counts),
        "target_byte41_counts": dict(Counter(str(x) for x in selected_states)),
        "target_byte41_transitions": int(sum(a != b for a, b in zip(selected_states, selected_states[1:]))),
        "ftm_span_s": float(times[-1]), "target_first_s": float(times[target][0]),
        "target_last_s": float(times[target][-1]), "max_gap_ms": float(gaps_ms.max()),
        "target_max_gap_ms": float(np.diff(times[target]).max() * 1000),
        "gaps_over_100ms": int(sum(gaps_ms > 100)),
        "gaps_over_200ms": int(sum(gaps_ms > 200)),
    }
    return np.asarray(amplitudes), times, target, metadata, hash_state.hexdigest(), byte41_by_source


def summarize(envelope, times):
    level = middle(envelope, axis=0)
    deviation = middle(abs(envelope - level), axis=0) * 1.4826
    seconds = np.asarray([middle(envelope[(times >= s) & (times < s + 1)], axis=0) for s in range(60)])
    first = middle(envelope[times < 10], axis=0)
    last = middle(envelope[times >= 50], axis=0)
    values = {}
    for i, channel in enumerate(CHANNELS):
        spread = quantile(seconds[:, i], .95) - quantile(seconds[:, i], .05)
        values[channel] = {
            "L": float(level[i]), "Q": float(deviation[i]),
            "relative_Q_pct": float(100 * deviation[i] / level[i]),
            "one_second_range_pct": float(100 * spread / level[i]),
            "first10_L": float(first[i]), "last10_L": float(last[i]),
            "last_minus_first_pct": float(100 * (last[i] / first[i] - 1)),
        }
    return values, seconds


def metric_tolerances(values, envelope_error):
    """Conservative forward rounding bounds, fixed before sample execution.

    Median is 1-Lipschitz in infinity norm. MAD has two median/subtraction
    contributions. Eight float32 eps times the largest amplitude covers
    magnitude and even-median rounding. Ratios propagate numerator and
    denominator errors; 32 eps additionally covers saved scalar arithmetic.
    """
    e = envelope_error
    level, deviation = values["L"], values["Q"]
    q_error = 2 * 1.4826 * e + 8 * EPS32 * max(1.0, deviation)
    def ratio_error(numerator, denominator, numerator_error):
        if denominator <= e:
            raise ValueError("Amplitude too small for finite error bound")
        return 100 * (numerator_error / (denominator - e)
                      + abs(numerator) * e / (denominator * (denominator - e)))
    tolerance = dict(L=e, Q=q_error, first10_L=e, last10_L=e)
    tolerance["relative_Q_pct"] = ratio_error(deviation, level, q_error)
    spread = values["one_second_range_pct"] * level / 100
    tolerance["one_second_range_pct"] = ratio_error(spread, level, 2 * e)
    tolerance["last_minus_first_pct"] = ratio_error(values["last10_L"], values["first10_L"], e)
    for metric in ("relative_Q_pct", "one_second_range_pct", "last_minus_first_pct"):
        tolerance[metric] += 32 * EPS32 * max(1.0, abs(values[metric]))
    return tolerance


def verify_one(row, record, saved_arrays, expected_mac):
    start = clock.perf_counter()
    failures = []
    amplitude, times, target, metadata, paired_hash, byte41_sources = sequential_read(resolve_input(row["csi_path"], ROOT), expected_mac)
    if paired_hash != row["output_csi_sha256"]:
        failures.append("Paired DAT SHA-256 does not match membership")
    if metadata["all_packets"] != row["expected_packets"]:
        failures.append("Packet count does not match membership")
    if metadata["other_source_packets"] != int(row["known_other_source_packets_effective"] or 0):
        failures.append("Other-source count does not match membership")
    metadata_checks = {}
    for name, value in metadata.items():
        if name in ("ftm_span_s", "target_first_s", "target_last_s", "max_gap_ms", "target_max_gap_ms"):
            tolerance = 2e-9 if name.endswith("_s") else 2e-6
            error = abs(value - record[name])
            passed = error <= tolerance
            metadata_checks[name] = dict(independent=value, saved=record[name], absolute_error=error, tolerance=tolerance, passed=passed)
        else:
            passed = value == record[name]
            metadata_checks[name] = dict(passed=passed)
        if not passed:
            failures.append("Metadata mismatch: " + name)
    keep = [i for i in range(996) if i not in EXCLUDED]
    envelope980 = middle(amplitude[:, :, keep], axis=2)
    envelope996 = middle(amplitude, axis=2)
    definitions = {"target980": (envelope980[target], times[target]),
                   "all980": (envelope980, times),
                   "target996": (envelope996[target], times[target])}
    # Per-channel bounds also cover temporal profiles and one-second medians.
    error_bounds = 8 * EPS32 * np.maximum(1.0, np.max(amplitude, axis=(0, 2)))
    comparisons = {}
    independent_seconds = None
    for variant, (envelope, variant_times) in definitions.items():
        values, seconds = summarize(envelope, variant_times)
        if variant == "target980":
            independent_seconds = seconds
        comparisons[variant] = {}
        for channel_index, channel in enumerate(CHANNELS):
            bounds = metric_tolerances(values[channel], float(error_bounds[channel_index]))
            comparisons[variant][channel] = {}
            for name, value in values[channel].items():
                saved = record["features"][variant][channel][name]
                error = abs(saved - value)
                passed = error <= bounds[name]
                comparisons[variant][channel][name] = dict(independent_float64=value, saved_float32=saved,
                    absolute_error=error, tolerance=bounds[name], passed=passed)
                if not passed:
                    failures.append(f"Feature mismatch: {variant}/{channel}/{name}")
    arrays = {"target_profiles": middle(amplitude[target], axis=0),
              "all_profiles": middle(amplitude, axis=0),
              "one_second_medians": independent_seconds}
    array_checks = {}
    for key, independent in arrays.items():
        saved = saved_arrays[key]
        shape_match = independent.shape == saved.shape
        checks = {}
        if shape_match:
            difference = abs(independent - saved)
            for i, channel in enumerate(CHANNELS):
                errors = difference[:, i] if key == "one_second_medians" else difference[i]
                maximum = float(np.max(errors))
                passed = maximum <= error_bounds[i]
                checks[channel] = dict(max_absolute_error=maximum, tolerance=float(error_bounds[i]), passed=bool(passed))
                if not passed:
                    failures.append(f"Array mismatch: {key}/{channel}")
        else:
            failures.append("Array shape mismatch: " + key)
        array_checks[key] = dict(independent_shape=list(independent.shape), saved_shape=list(saved.shape),
                                 shape_match=shape_match, channels=checks)
    return {"sample_id": row["sample_id"], "environment_id": row["environment_id"],
            "original_sample_id": row["original_sample_id"], "capture_date": row["capture_date"],
            "paired_dat_sha256": paired_hash, "metadata": metadata,
            "byte41_counts_by_source": {k: dict(v) for k, v in byte41_sources.items()},
            "metadata_checks": metadata_checks, "feature_comparisons": comparisons,
            "array_checks": array_checks, "elapsed_seconds": clock.perf_counter() - start,
            "passed": not failures, "failures": failures}


def main():
    start = clock.perf_counter()
    if not (OUT / "records.json").is_file() or not (OUT / "profiles.npz").is_file():
        raise FileNotFoundError("Wait for completed records.json and profiles.npz before verification")
    rows = read_json(OUT / "analysis-membership.json")
    records = read_json(OUT / "records.json")
    protocol = read_json(OUT / "protocol.json")
    freeze = read_json(OUT / "freeze.json")
    failures = []
    frozen_checks = {name: digest(resolve_input(name, ROOT)) == expected for name, expected in freeze["sha256"].items()}
    if not all(frozen_checks.values()):
        failures.append("Frozen source hash mismatch")
    if protocol["fixed_excluded_subcarriers_zero_based"] != list(EXCLUDED):
        failures.append("Fixed subcarrier list differs from independent specification")
    target_mac = "00:16:ea:12:34:56"
    if protocol["expected_target_mac"] != target_mac:
        failures.append("Target MAC differs from independent specification")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != 203 or len(set(ids)) != 203 or [r["sample_id"] for r in records] != ids:
        failures.append("Membership/records size, uniqueness, or order mismatch")
    by_id = {r["sample_id"]: r for r in records}
    selected = [min((r for r in rows if r["environment_id"] == room),
                    key=lambda r: (r["start_unix_ns"], r["sample_id"])) for room in ("E1", "E2", "E3", "E4")]
    selected.append(next(r for r in rows if r["sample_id"] == MIXED_SAMPLE))
    results = []
    consistency_checked = 0
    with np.load(OUT / "profiles.npz", allow_pickle=False) as bundle:
        if bundle["sample_ids"].tolist() != ids:
            failures.append("Aggregate NPZ sample order mismatch")
        aggregate = {key: bundle[key] for key in ("target_profiles", "all_profiles", "one_second_medians")}
    for i, row in enumerate(rows):
        sid = row["sample_id"]
        if read_json(OUT / "features" / (sid + ".json")) != by_id[sid]:
            failures.append("Per-record JSON vs aggregate mismatch: " + sid)
        with np.load(OUT / "features" / (sid + ".npz"), allow_pickle=False) as local:
            for key, array in aggregate.items():
                if not np.array_equal(local[key], array[i]):
                    failures.append("Per-record NPZ vs aggregate mismatch: " + sid + "/" + key)
        consistency_checked += 1
    for row in selected:
        sid = row["sample_id"]
        i = ids.index(sid)
        result = verify_one(row, by_id[sid], {key: value[i] for key, value in aggregate.items()}, target_mac)
        results.append(result)
        if not result["passed"]:
            failures.append("Independent raw verification failed: " + sid)
        print(f"VERIFIED {len(results)}/5 {row['original_sample_id']}: {result['passed']}", flush=True)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
        "numpy": np.__version__, "passed": not failures, "failures": failures,
        "selection_rule": "Earliest start_unix_ns (tie by sample_id) in each E1-E4, plus the preidentified 182-other-source-packet record; five raw DAT files total.",
        "method": "Independent sequential header/payload reads, struct header decoding, float64 squared-IQ power and square roots, explicitly sorted medians, integer cumulative FTM ticks; no extractor imports.",
        "scope": "All 203 saved per-record JSON/NPZ outputs compared to aggregate records/NPZ; five paired raw DAT files independently decoded. No claim of independent raw verification for all 203.",
        "tolerance_method": "Float32 forward-rounding bounds fixed in verifier before execution: envelope/profile median bound e=8*eps32*max(1, largest per-channel magnitude); MAD bound=2*1.4826*e+8*eps32*max(1,Q); quotient error propagation plus 32*eps32*max(1,abs(percent metric)). Time: 2e-9 s, gaps: 2e-6 ms.",
        "hash_note": "Raw hashes here and source_sha256_verified in the extractor refer to paired/cropped DAT files, not a fresh hash of the original uncropped DAT files.",
        "frozen_source_hash_checks": frozen_checks,
        "saved_output_consistency_records": consistency_checked,
        "input_sha256": {name: digest(OUT / name) for name in ("protocol.json", "freeze.json", "analysis-membership.json", "records.json", "profiles.npz")},
        "verifier_sha256": digest(Path(__file__)), "independently_decoded_records": len(results),
        "results": results, "elapsed_seconds": clock.perf_counter() - start,
        "no_original_data_modified": True,
    }
    destination = OUT / "independent-feature-verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "records": len(results), "output_consistency_records": consistency_checked,
                      "failures": failures, "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
