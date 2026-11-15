from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()
"""Read-only R2 split, metadata, decoded-pixel and source-code audit on server.

Run after mamba activate pytorch. Emits JSON on stdout; progress on stderr.
No original experiment files are changed and no model is trained.
"""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = external("context_task_root")
RELEASE = ROOT / 'inputs/CRISP-AX'
TZ = timezone(timedelta(hours=8))
PARTS = ('train', 'validation', 'test')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def norm(value):
    return str(value).replace('\\', '/').strip().casefold()


def dup_groups(mapping):
    return [sorted(set(ids)) for ids in mapping.values() if len(set(ids)) > 1]


def progress(value):
    print(value, file=sys.stderr, flush=True)


report = {'started_at': datetime.now(TZ).isoformat(), 'task_root': str(ROOT)}
plan = read_json(ROOT / 'plan/protocol.json')
cohort = {row['sample_id']: row for row in rows(ROOT / 'plan/cohort.csv')}
manifest = {row['sample_id']: row for row in rows(RELEASE / 'manifests/archive_index.csv')}
assert len(cohort) == 3638
assert sha(ROOT / 'plan/protocol.json') == 'b3e5c1a63bc91f00c0082337ce8c8db4b42d61a15f6b184d9a867268983c0f85'
assert sha(RELEASE / 'manifests/archive_index.csv') == plan['manifest_sha256']
eligible = {sid: row for sid, row in manifest.items() if row['person_id'] in plan['participants']
            and row['environment_id'] in plan['environments'] and row['action_id'] in plan['actions']
            and row['status'] == row['sync_quality_flags'] == 'ok'}
assert eligible == cohort
backend = ROOT / 'source/reproducibility/baseline-video-r3d18'
backend_manifest = read_json(ROOT / 'backend-source-sha256.json')
for name, digest in backend_manifest.items():
    assert sha(backend / name) == digest, name
report['backend_source_files_verified'] = len(backend_manifest)
report['backend_source_sha256'] = backend_manifest
report['runner_sha256'] = sha(ROOT / 'code/run_context_diagnostic.py')

meta_records = {}
source_groups = defaultdict(list)
metadata_mismatches = []
for sid, row in cohort.items():
    meta = read_json(RELEASE / row['archive_metadata_path'])
    sync, sliced = meta['source_sync_row'], meta['slice_result']
    for part in (sync, sliced):
        for key in ('sample_id', 'person_id', 'environment_id', 'action_id', 'session_id', 'trial_id'):
            if part[key] != row[key]:
                metadata_mismatches.append([sid, key, part[key], row[key]])
    assert norm(sync['video_path']) == norm(sliced['video_in_path'])
    start, end = int(sliced['frame_start_idx_padded']), int(sliced['frame_end_idx_padded'])
    assert 0 <= start <= end < int(sync['video_frame_count_total'])
    assert end - start + 1 == int(row['video_frames_written']) == int(sliced['video_frames_written'])
    source = norm(sliced['video_in_path'])
    meta_records[sid] = {'source': source, 'start': start, 'end': end}
    source_groups[source].append(sid)
assert not metadata_mismatches
overlaps = []
for source, ids in source_groups.items():
    active = []
    for sid in sorted(ids, key=lambda s: meta_records[s]['start']):
        current = meta_records[sid]
        active = [other for other in active if meta_records[other]['end'] >= current['start']]
        for other in active:
            overlaps.append({'source': source, 'a': other, 'b': sid,
                             'overlap_frames': min(meta_records[other]['end'], current['end']) - current['start'] + 1})
        active.append(sid)
report['metadata'] = {'samples_checked': len(cohort), 'identity_mismatches': metadata_mismatches,
    'raw_source_paths': len(source_groups), 'overlapping_frame_intervals': overlaps,
    'sources_with_multiple_person_ids': {s: sorted({cohort[i]['person_id'] for i in ids})
        for s, ids in source_groups.items() if len({cohort[i]['person_id'] for i in ids}) > 1}}
progress('Metadata identities and raw source intervals checked.')

inventory = {row['sample_id']: row for row in rows(ROOT / 'cache-inventory.csv')}
byte_groups, cache_groups, pixel_groups, center_groups, frame_groups = [defaultdict(list) for _ in range(5)]
resolved_video_paths = defaultdict(list)
cache_paths = {p.stem: p for p in (ROOT / 'video-cache').rglob('*.npy')}
features = []
ids = sorted(cohort)
for n, sid in enumerate(ids, 1):
    row = cohort[sid]
    resolved_video_paths[str((RELEASE / row['archive_video_path']).resolve())].append(sid)
    byte_groups[inventory[sid]['video_sha256']].append(sid)
    assert sha(cache_paths[sid]) == inventory[sid]['cache_sha256'], sid
    cache_groups[inventory[sid]['cache_sha256']].append(sid)
    clip = np.load(cache_paths[sid], allow_pickle=False)
    assert clip.shape == (16, 128, 171, 3) and clip.dtype == np.uint8
    pixel_groups[hashlib.sha256(clip.tobytes()).hexdigest()].append(sid)
    center = np.ascontiguousarray(clip[:, 8:120, 29:141, :])
    center_groups[hashlib.sha256(center.tobytes()).hexdigest()].append(sid)
    for frame in center:
        frame_groups[hashlib.sha256(frame.tobytes()).hexdigest()].append(sid)
    # Fixed four equally spaced cached frames, 8x8 block-mean RGB thumbnails.
    thumbnail = center[[0, 5, 10, 15]].reshape(4, 8, 14, 8, 14, 3).mean(axis=(2, 4))
    features.append(thumbnail.astype(np.float32).ravel())
    if n % 1000 == 0:
        progress(f'Full decoded clips and individual input frames checked: {n}/3638')
features = np.stack(features)
id_index = {sid: i for i, sid in enumerate(ids)}
duplicates = {'video_bytes': dup_groups(byte_groups), 'cache_files': dup_groups(cache_groups),
    'decoded_full_clips': dup_groups(pixel_groups), 'model_center_crop_clips': dup_groups(center_groups),
    'individual_center_frames': dup_groups(frame_groups), 'resolved_video_paths': dup_groups(resolved_video_paths)}
report['duplicates'] = {'group_counts': {key: len(value) for key, value in duplicates.items()},
                        'groups': duplicates}

run_results = []
cross_pair_nearest = {}
for spec in plan['runs']:
    split_path = ROOT / 'plan/splits' / spec['split_file']
    assert sha(split_path) == plan['split_sha256'][spec['split_file']]
    actual_split = rows(ROOT / 'runs' / spec['run_id'] / 'split_assignments.csv')
    frozen_split = rows(split_path)
    assert actual_split == frozen_split
    assert len(actual_split) == len({r['sample_id'] for r in actual_split})
    parts = {part: [r['sample_id'] for r in actual_split if r['split'] == part] for part in PARTS}
    assert sum(map(len, parts.values())) == len(actual_split)
    mapping = {sid: part for part, members in parts.items() for sid in members}
    rebuilt = {}
    for part, members in parts.items():
        observed_people = {cohort[sid]['person_id'] for sid in members}
        expected_people = set(spec[{'train': 'train_people', 'validation': 'val_people', 'test': 'test_people'}[part]])
        assert observed_people == expected_people
        expected_env = {spec['target_environment']} if part == 'test' else set(spec['train_environments'])
        assert {cohort[sid]['environment_id'] for sid in members} == expected_env
        if part == 'test':
            expected_ids = {sid for sid, row in cohort.items() if row['person_id'] in expected_people and row['environment_id'] in expected_env}
        else:
            expected_ids = set()
            for person, env, action in itertools.product(expected_people, expected_env, plan['actions']):
                candidates = [sid for sid, row in cohort.items() if (row['person_id'], row['environment_id'], row['action_id']) == (person, env, action)]
                candidates.sort(key=lambda sid: hashlib.sha256(('2026|' + sid).encode()).hexdigest())
                expected_ids.update(candidates[:28 // len(expected_env)])
        assert expected_ids == set(members)
        rebuilt[part] = {'samples': len(members), 'people': sorted(observed_people),
                         'environments': sorted(expected_env),
                         'classes': dict(Counter(cohort[sid]['action_id'] for sid in members))}
    intersections = {}
    for a, b in itertools.combinations(PARTS, 2):
        intersections[a + '__' + b] = {
            'sample_ids': sorted(set(parts[a]) & set(parts[b])),
            'people': sorted({cohort[sid]['person_id'] for sid in parts[a]} & {cohort[sid]['person_id'] for sid in parts[b]}),
            'raw_sources': sorted({meta_records[sid]['source'] for sid in parts[a]} & {meta_records[sid]['source'] for sid in parts[b]})}
    crossing_duplicates = {key: [group for group in groups if len({mapping[s] for s in group if s in mapping}) > 1]
                           for key, groups in duplicates.items()}
    train_idx = np.array([id_index[s] for s in parts['train']])
    train_features = features[train_idx]
    nearest = {}
    for part in ('validation', 'test'):
        query_idx = np.array([id_index[s] for s in parts[part]])
        query = features[query_idx]
        sq = ((query * query).sum(1)[:, None] + (train_features * train_features).sum(1)[None, :] - 2 * query @ train_features.T) / features.shape[1]
        sq = np.maximum(sq, 0)
        closest = sq.argmin(axis=1)
        distance = np.sqrt(sq[np.arange(len(query)), closest])
        rank = np.argsort(distance)
        near_pairs = []
        for j in rank[:3]:
            a, b = parts[part][int(j)], parts['train'][int(closest[j])]
            item = {'query_id': a, 'train_id': b, 'thumbnail_rmse_0_255': float(distance[j]),
                    'query_action': cohort[a]['action_id'], 'train_action': cohort[b]['action_id'],
                    'run_id': spec['run_id'], 'query_split': part}
            near_pairs.append(item)
            key = tuple(sorted((a, b)))
            if key not in cross_pair_nearest or item['thumbnail_rmse_0_255'] < cross_pair_nearest[key]['thumbnail_rmse_0_255']:
                cross_pair_nearest[key] = item
        nearest[part] = {'minimum_rmse': float(distance.min()), 'median_rmse': float(np.median(distance)),
                         'under_1_pixel_unit': int(np.sum(distance < 1.0)), 'closest_three': near_pairs}
    run_results.append({'run_id': spec['run_id'], 'parts': rebuilt, 'intersections': intersections,
                        'cross_partition_duplicate_group_counts': {k: len(v) for k, v in crossing_duplicates.items()},
                        'cross_partition_duplicate_groups': crossing_duplicates, 'nearest_train_thumbnail': nearest})
report['runs'] = run_results
report['nearest_cross_partition_clip_pairs'] = sorted(cross_pair_nearest.values(), key=lambda x: x['thumbnail_rmse_0_255'])[:20]
report['screening_method'] = 'RMSE of 4 temporal RGB thumbnails with 8x8 block means of the 112x112 center crop; a candidate screen, not proof that all near-duplicates are absent.'
report['all_sample_person_source_intersections_empty'] = all(not values for run in run_results for group in run['intersections'].values() for values in group.values())
report['all_exact_cross_partition_duplicates_absent'] = all(not n for run in run_results for n in run['cross_partition_duplicate_group_counts'].values())
report['independently_reconstructed_runs'] = len(run_results)
report['finished_at'] = datetime.now(TZ).isoformat()
print(json.dumps(report, ensure_ascii=False, indent=2))
