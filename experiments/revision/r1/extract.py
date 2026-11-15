"""Read-only RX-state sensitivity analysis for released sit/stand/fall windows.

mamba activate pytorch
python tools/amplitude_qc/rx_sensitivity.py

Outputs retain the original stored RX ordering. Joint amplitude is a diagnostic
invariant to pure RX-row exchange, not a physical antenna correction/calibration.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

import sit_stand_all_repeats as base

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/r1-rx-sensitivity-20261106'
ACTIONS = ('sit_down', 'stand_up', 'fall_like')
CHANNELS = ('RX1', 'RX2', 'Joint')
EARLY, LATE = (0.5, 2.5), (3.25, 4.5)
INTERIOR = (0.5, 4.5)
NEAR_S = 0.30


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def median_or_none(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def ratio(a, b):
    return float(a / b) if a is not None and b is not None and b > 0 else None


def in_window(t, window):
    return (t >= window[0]) & (t < window[1])


def process_channels(amp, times, common):
    """Same operations as base.process; channel output width is generalized."""
    grid = np.arange(int(np.floor(times[-1] * 100)) + 1, dtype=float) / 100
    values = base.resample_with_gaps(times, amp[:, :, common], grid, max_gap_s=.1)
    baseline = np.median(amp[:, :, common], axis=0)
    if np.any(baseline <= 1e-6):
        raise ValueError('Nonpositive full-window carrier baseline')
    relative = values / baseline
    valid = np.isfinite(relative).all(axis=(1, 2))
    edges = np.diff(np.r_[False, valid, False].astype(np.int8))
    curve = np.full((len(grid), amp.shape[1]), np.nan)
    segments = []
    sos = butter(4, 8, fs=100, output='sos')
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        start, stop = int(start), int(stop)
        if stop - start <= 15:
            segments.append({'start': start, 'stop': stop, 'status': 'too_short_to_filter'})
            continue
        filtered = sosfiltfilt(sos, relative[start:stop], axis=0, padlen=15)
        mean = uniform_filter1d(filtered, 51, axis=0, mode='nearest')
        local = np.sqrt(np.maximum(0, uniform_filter1d(filtered ** 2, 51, axis=0,
                                                     mode='nearest') - mean ** 2))
        curve[start:stop] = np.median(local, axis=2)
        segments.append({'start': start, 'stop': stop, 'status': 'ok'})
    return grid, curve, segments


def joint_amplitude(amp):
    return np.sqrt(np.mean(amp * amp, axis=1, keepdims=True))


def verify_math():
    rng = np.random.default_rng(20261106)
    amp = np.exp(rng.normal(size=(510, 2, 24)))
    swapped = amp.copy()
    indexes = rng.random(len(amp)) < .5
    swapped[indexes] = swapped[indexes, ::-1]
    joint = joint_amplitude(amp)
    other = joint_amplitude(swapped)
    assert np.array_equal(joint, other)
    times = np.arange(510) * .01
    common = np.ones(24, dtype=bool)
    grid, curve, segments = process_channels(amp, times, common)
    old_grid, old_curve, old_segments = base.process(amp, times, common)
    assert np.array_equal(grid, old_grid)
    assert np.array_equal(curve, old_curve, equal_nan=True)
    assert segments == old_segments
    _, j1, _ = process_channels(joint, times, common)
    _, j2, _ = process_channels(other, times, common)
    assert j1.shape[1] == 1 and np.array_equal(j1, j2, equal_nan=True)
    return {'seed': 20261106, 'synthetic_packetwise_RX_exchange_joint_exact': True,
            'generalized_dual_RX_matches_original_process_exact': True,
            'processed_joint_RX_exchange_exact': True}


def compute_one(task):
    index, original, old_t, old_y, common = task
    record = dict(original)
    path = Path(record['source_path'])
    assert base.digest(path) == record['source_sha256'], record['sample_id']
    csi, clocks, header = base.read_dat(path)
    times, timing = base.unwrap_ftm(clocks)
    amp = np.abs(csi[:, :, 0, :])
    assert amp.shape[1:] == (2, 996)
    assert len(times) == record['packet_count']
    joint = joint_amplitude(amp)
    # Exact equality also tested on every real file using alternating packet swaps.
    swapped = amp.copy()
    swapped[::2] = swapped[::2, ::-1]
    assert np.array_equal(joint, joint_amplitude(swapped))
    grid, curve, segments = process_channels(np.concatenate((amp, joint), axis=1), times, common)
    assert np.array_equal(grid, old_t), record['sample_id']
    assert np.array_equal(curve[:, :2], old_y, equal_nan=True), record['sample_id']

    raw = path.read_bytes()
    assert len(raw) == 8240 * len(times)
    headers = np.frombuffer(raw, dtype=np.uint8).reshape(len(times), 8240)[:, :272]
    state = headers[:, 41]
    changes = state[1:] != state[:-1]
    change_times = times[1:][changes]
    assert int(changes.sum()) == record['byte41_transitions']
    # Whole-packet common gain normalization, shared across both stored RX rows.
    x = amp[:, :, common]
    scale = np.sqrt(np.mean(x * x, axis=(1, 2)))
    normalized = x / scale[:, None, None]
    direct = np.sqrt(np.mean((normalized[1:] - normalized[:-1]) ** 2, axis=(1, 2)))
    exchanged = np.sqrt(np.mean((normalized[1:, ::-1] - normalized[:-1]) ** 2, axis=(1, 2)))
    candidate = (direct > .1) & (exchanged < .4 * direct)
    eligible = np.diff(times) <= .1
    at_change, at_nochange = changes & eligible, ~changes & eligible
    contingency = {'change_candidate': int(np.sum(at_change & candidate)),
                   'change_not_candidate': int(np.sum(at_change & ~candidate)),
                   'nochange_candidate': int(np.sum(at_nochange & candidate)),
                   'nochange_not_candidate': int(np.sum(at_nochange & ~candidate))}
    switch_stats = {
        'transitions': int(changes.sum()), 'adjacent_pairs': len(changes),
        'eligible_pairs': int(eligible.sum()), 'excluded_gap_pairs': int((~eligible).sum()),
        'candidate_pairs': int(np.sum(candidate & eligible)), 'contingency': contingency,
        'candidate_fraction_at_change': float(candidate[at_change].mean()) if at_change.any() else None,
        'candidate_fraction_at_nochange': float(candidate[at_nochange].mean()) if at_nochange.any() else None,
        'direct_distance_median_at_change': median_or_none(direct[at_change]),
        'exchanged_distance_median_at_change': median_or_none(exchanged[at_change]),
        'direct_distance_median_at_nochange': median_or_none(direct[at_nochange]),
        'exchanged_distance_median_at_nochange': median_or_none(exchanged[at_nochange]),
    }
    interior = in_window(grid, INTERIOR)
    if len(change_times):
        nearest = np.min(np.abs(grid[:, None] - change_times[None, :]), axis=1)
        near = nearest <= NEAR_S
    else:
        near = np.zeros(len(grid), dtype=bool)
    finite = np.isfinite(curve).all(axis=1)
    usable = interior & finite
    near_stats = {'coverage': float(near[usable].mean()) if usable.any() else None,
                  'interior_finite_points': int(usable.sum()),
                  'near_points': int(np.sum(usable & near)),
                  'far_points': int(np.sum(usable & ~near)), 'channels': {}}
    windows = {}
    for ch, name in enumerate(CHANNELS):
        early = median_or_none(curve[in_window(grid, EARLY), ch])
        late = median_or_none(curve[in_window(grid, LATE), ch])
        windows[name] = {'early_median': early, 'late_median': late,
                         'early_over_late': ratio(early, late)}
        near_value = median_or_none(curve[usable & near, ch])
        far_value = median_or_none(curve[usable & ~near, ch])
        ix = np.flatnonzero(usable)
        peak = ix[int(np.argmax(curve[ix, ch]))] if len(ix) else None
        near_stats['channels'][name] = {'near_median': near_value, 'far_median': far_value,
                                      'near_over_far': ratio(near_value, far_value),
                                      'peak_time_s': float(grid[peak]) if peak is not None else None,
                                      'peak_near': bool(near[peak]) if peak is not None else None}
    assert base.digest(path) == record['source_sha256']
    record.update(npz_key_prefix=f'{index:04}', header=header, timing=timing,
                  filter_segments=segments, window_stats=windows, switch_stats=switch_stats,
                  near_state_stats=near_stats, old_RX_exact_match=True,
                  joint_exchange_exact=True, source_hash_verified=True)
    return record, grid, curve, change_times


def distribution(values):
    x = np.array([v for v in values if v is not None], dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n': 0, 'min': None, 'q25': None, 'median': None, 'q75': None, 'max': None}
    return {'n': len(x), 'min': float(x.min()), 'q25': float(np.quantile(x, .25)),
            'median': float(np.median(x)), 'q75': float(np.quantile(x, .75)), 'max': float(x.max())}


def summarize_group(records):
    return {
        'records': len(records),
        'state_change_records': sum(r['byte41_transitions'] > 0 for r in records),
        'mixed_rate_flags_records': sum(len(r['rate_flags']) > 1 for r in records),
        'existing_warning_records': [r['sample_id'] for r in records if r.get('existing_audit_status') != 'ok'],
        'early_over_late': {name: {**distribution([r['window_stats'][name]['early_over_late'] for r in records]),
                                  'count_gt_1': sum(r['window_stats'][name]['early_over_late'] is not None and
                                                    r['window_stats'][name]['early_over_late'] > 1 for r in records)}
                            for name in CHANNELS},
        'candidate_fraction_at_change_per_record': distribution([r['switch_stats']['candidate_fraction_at_change'] for r in records]),
        'candidate_fraction_at_nochange_per_record': distribution([r['switch_stats']['candidate_fraction_at_nochange'] for r in records]),
        'near_coverage_per_record': distribution([r['near_state_stats']['coverage'] for r in records]),
        'near_over_far_per_record': {name: distribution([r['near_state_stats']['channels'][name]['near_over_far'] for r in records])
                                     for name in CHANNELS},
        'peak_near_count': {name: sum(r['near_state_stats']['channels'][name]['peak_near'] is True for r in records)
                            for name in CHANNELS},
    }


def build_summary(records):
    result = {'overall': summarize_group(records), 'by_action': {}, 'by_condition': [],
              'by_condition_person': [], 'by_state_stratum': []}
    for a in ACTIONS:
        result['by_action'][a] = summarize_group([r for r in records if r['action'] == a])
    for fields, key in [(('action', 'environment', 'orientation'), 'by_condition'),
                        (('action', 'environment', 'orientation', 'person'), 'by_condition_person')]:
        groups = defaultdict(list)
        for r in records:
            groups[tuple(r[f] for f in fields)].append(r)
        for values, rows in sorted(groups.items()):
            label = dict(zip(fields, values))
            result[key].append({**label, **summarize_group(rows)})
            if key == 'by_condition_person':
                for changed in (False, True):
                    selected = [r for r in rows if (r['byte41_transitions'] > 0) == changed]
                    result['by_state_stratum'].append({**label, 'has_state_change': changed,
                                                       **summarize_group(selected)})
    return result


def main():
    import csv
    parser=argparse.ArgumentParser(description='Extract and verify the R1 curves from released CSI DAT files.')
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--limit',type=int,default=None,help='Optional smoke subset; omit for all 1360 records')
    args=parser.parse_args()
    if not 1 <= args.workers <= 4: parser.error('workers must be 1 through 4')
    if args.output.exists(): parser.error('Choose a new output directory')
    evidence=ROOT/'revision/report-evidence/evidence/outputs/r1-rx-sensitivity-20261106'
    protocol=read_json(evidence/'protocol.json')
    records=read_json(evidence/'sample-checks.json')
    header_mapping=read_json(Path(__file__).with_name('processed_header_mapping.json'))
    assert len(records)==1360
    with (args.dataset_root/'manifests/archive_index.csv').open(encoding='utf-8-sig',newline='') as f:
        manifest={r['sample_id']:r for r in csv.DictReader(f)}
    selected=records if args.limit is None else records[:args.limit]
    mask=np.ones(996,dtype=bool);mask[protocol['excluded_carrier_indices']]=False
    assert mask.sum()==980
    verification=verify_math()
    tasks=[]
    with np.load(evidence/'curves.npz',allow_pickle=False) as saved:
        for i,r in enumerate(selected):
            r=dict(r);path=(args.dataset_root/manifest[r['sample_id']]['archive_csi_path']).resolve()
            assert path.is_relative_to(args.dataset_root.resolve())
            r['source_path']=str(path)
            if r['sample_id'] in header_mapping:
                h=header_mapping[r['sample_id']]
                actual_hash=base.digest(path)
                assert actual_hash in (h['original_sha256'],h['processed_sha256'])
                r['source_sha256']=actual_hash
            prefix=r['npz_key_prefix']
            tasks.append((i,r,saved[prefix+'_time'].copy(),saved[prefix+'_curve'][:,:2].copy(),mask))
    arrays={};completed=[];max_error=0.0
    with np.load(evidence/'curves.npz',allow_pickle=False) as saved:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for i,(record,t,y,changes) in enumerate(executor.map(compute_one,tasks)):
                old_prefix=selected[i]['npz_key_prefix'];prefix=record['npz_key_prefix']
                expected=saved[old_prefix+'_curve']
                assert np.array_equal(np.isnan(y),np.isnan(expected))
                error=float(np.nanmax(np.abs(y-expected)));max_error=max(max_error,error)
                assert np.allclose(y,expected,rtol=1e-9,atol=1e-10,equal_nan=True)
                assert np.array_equal(changes,saved[old_prefix+'_statechange_times'])
                record['source_path']=manifest[record['sample_id']]['archive_csi_path']
                completed.append(record)
                arrays[prefix+'_time']=t;arrays[prefix+'_curve']=y;arrays[prefix+'_statechange_times']=changes
                if (i+1)%50==0: print(f'Verified {i+1}/{len(tasks)}',flush=True)
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'curves.npz',**arrays)
    base.save_json(args.output/'sample-checks.json',completed)
    base.save_json(args.output/'summary.json',build_summary(completed))
    verification.update(records=len(completed),complete=len(completed)==1360,max_curve_error=max_error,
                        source_hashes_verified=True,archived_curves_verified=True)
    base.save_json(args.output/'verification.json',verification)
    print(json.dumps(verification,indent=2))

if __name__=='__main__': main()
