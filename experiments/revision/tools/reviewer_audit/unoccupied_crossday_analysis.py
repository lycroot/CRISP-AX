"""Frozen exploratory, whole-record statistics and figures for R4-7.

Run after ``mamba activate pytorch``.  Inputs must have passed extraction
verification.  This script never reads or changes raw CSI, labels or the protocol.
"""
from __future__ import annotations
from paths import resolve_input

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'outputs/r4-unoccupied-crossday-20261110'
FEATURES = ('L', 'Q')
ROOMS = {'E1': 'Living room', 'E2': 'Bedroom', 'E3': 'Bathroom', 'E4': 'Kitchen'}
CHANNELS = ('rx1', 'rx2', 'joint')
VARIANTS = {
    'primary': ('target980', 'joint', None),
    'all_source': ('all980', 'joint', None),
    'all996': ('target996', 'joint', None),
    'no_technical_warning': ('target980', 'joint', 'technical_flag'),
    'no_followup': ('target980', 'joint', 'followup'),
    'rx1': ('target980', 'rx1', None),
    'rx2': ('target980', 'rx2', None),
}
ROBUST_VARIANTS = ('all_source', 'all996', 'no_technical_warning', 'no_followup')
STATUS_ZH = {
    'direction_ranking_consistent': 'Direction/ranking consistent',
    'same_direction_limited': 'Same direction, limited support',
    'direction_inconsistent': 'Opposite directions',
    'not_evaluable': 'Not evaluable',
}
KITCHEN_TARGETED = (
    ('E4_kettle_hood_on', 'E4_hood'),
    ('E4_dry_pot_hood_on', 'E4_hood'),
    ('E4_kettle_hood_on', 'E4_kettle_hood_off'),
    ('E4_dry_pot_hood_on', 'E4_dry_pot_hood_off'),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    assert rows
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if
                             isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def sign(x):
    return int(x > 0) - int(x < 0)


def describe(values):
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {'n_records': 0, 'values': [], 'median': None,
                'q25': None, 'q75': None, 'iqr': None, 'min': None, 'max': None}
    assert np.all(np.isfinite(x))
    q25, median, q75 = np.percentile(x, [25, 50, 75], method='linear')
    return {'n_records': len(x), 'values': x.tolist(), 'median': float(median),
            'q25': float(q25), 'q75': float(q75), 'iqr': float(q75 - q25),
            'min': float(x.min()), 'max': float(x.max())}


def cliff_delta(x, y):
    """Descriptive dominance; the n*m comparisons are not independent units."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not len(x) or not len(y):
        return None
    return float((np.count_nonzero(x[:, None] > y[None, :]) -
                  np.count_nonzero(x[:, None] < y[None, :])) / (len(x)*len(y)))


def per_date_stats(x_rows, y_rows, feature, variant):
    source, channel, exclude_flag = VARIANTS[variant]
    x_rows = [r for r in x_rows if not exclude_flag or not r[exclude_flag]]
    y_rows = [r for r in y_rows if not exclude_flag or not r[exclude_flag]]
    x = np.array([r['features'][source][channel][feature] for r in x_rows], float)
    y = np.array([r['features'][source][channel][feature] for r in y_rows], float)
    sx, sy = describe(x), describe(y)
    result = {'condition': sx, 'reference': sy,
              'condition_sample_ids': [r['sample_id'] for r in x_rows],
              'reference_sample_ids': [r['sample_id'] for r in y_rows],
              'median_difference': None, 'relative_reference_pct': None,
              'cliff_delta': None, 'difference_sign': None,
              'loo_evaluable': False, 'loo_all_same_nonzero_sign': False,
              'loo_min_absolute_difference': None, 'loo': []}
    if not len(x) or not len(y):
        return result
    difference = sx['median'] - sy['median']
    result.update(median_difference=difference,
                  relative_reference_pct=100*difference/sy['median'] if sy['median'] > 0 else None,
                  cliff_delta=cliff_delta(x, y), difference_sign=sign(difference))
    # Protocol: every deletion must leave at least three in each group.
    all_eligible = min(len(x), len(y)) >= 4
    loo = []
    for group, rows, vals, other in [('condition', x_rows, x, y), ('reference', y_rows, y, x)]:
        for idx, row in enumerate(rows):
            remaining = np.delete(vals, idx)
            eligible = len(remaining) >= 3 and len(other) >= 3
            delta = None
            if eligible:
                delta = float(np.median(remaining) - np.median(other))
                if group == 'reference':
                    delta = -delta
            loo.append({'removed_sample_id': row['sample_id'], 'removed_from': group,
                        'eligible_min3': eligible, 'median_difference': delta,
                        'same_nonzero_sign': bool(eligible and sign(delta) != 0 and
                                                   sign(delta) == sign(difference))})
    result.update(loo=loo, loo_evaluable=all_eligible,
                  loo_all_same_nonzero_sign=bool(all_eligible and all(v['same_nonzero_sign'] for v in loo)),
                  loo_min_absolute_difference=min(abs(v['median_difference']) for v in loo)
                  if all_eligible else None)
    return result


def recurrence(per_date, dates):
    stats = [per_date[d] for d in dates]
    if any(s['median_difference'] is None or min(s['condition']['n_records'], s['reference']['n_records']) < 3
           for s in stats):
        return {'status': 'not_evaluable', 'direction': None, 'rule_passed': False,
                'reason': 'Missing condition/reference or fewer than three records.'}
    signs = [s['difference_sign'] for s in stats]
    if 0 in signs:
        return {'status': 'not_evaluable', 'direction': None, 'rule_passed': False,
                'reason': 'At least one date has a zero median difference.'}
    if len(set(signs)) != 1:
        return {'status': 'direction_inconsistent', 'direction': None, 'rule_passed': False,
                'reason': 'The two date-specific median differences have opposite signs.'}
    directional_delta = all(sign(s['cliff_delta']) == signs[0] and abs(s['cliff_delta']) >= 0.6 - 1e-12
                            for s in stats)
    loo_passed = all(s['loo_evaluable'] and s['loo_all_same_nonzero_sign'] for s in stats)
    passed = directional_delta and loo_passed
    return {'status': 'direction_ranking_consistent' if passed else 'same_direction_limited',
            'direction': signs[0], 'rule_passed': passed,
            'cliff_rule_passed': directional_delta, 'loo_rule_passed': loo_passed,
            'reason': 'Fixed descriptive rule passed.' if passed else
            'Direction agrees, but dominance or whole-record deletion criterion fails.'}


def condition_labels(rows):
    labels = {}
    for row in rows:
        label = row['scene_label'].split('：', 1)[-1].strip()
        labels.setdefault(row['original_condition'], label)
    return labels


def contrast_specs(rows, protocol):
    result = []
    for room, dates in protocol['primary_dates'].items():
        conditions = sorted({r['original_condition'] for r in rows
                             if r['environment_id'] == room and r['capture_date'] in dates})
        background = room + '_background'
        assert background in conditions
        others = [c for c in conditions if c != background]
        for condition in others:
            result.append({'environment_id': room, 'condition': condition, 'reference': background,
                           'comparison_family': 'primary', 'kitchen_targeted': False, 'dates': dates})
        for first, second in combinations(others, 2):
            condition, reference = second, first
            target = next((pair for pair in KITCHEN_TARGETED if set(pair) == {first, second}), None)
            if target:
                condition, reference = target
            result.append({'environment_id': room, 'condition': condition, 'reference': reference,
                           'comparison_family': 'secondary', 'kitchen_targeted': target is not None,
                           'dates': dates})
    assert Counter(r['comparison_family'] for r in result) == {'primary': 15, 'secondary': 24}
    assert sum(r['kitchen_targeted'] for r in result) == 4
    for row in result:
        row['contrast_id'] = row['condition'] + '__vs__' + row['reference']
    return result


def group_summary(rows, labels):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['capture_date'], row['environment_id'], row['original_condition'])].append(row)
    output, flat = [], []
    for (date, room, condition), group in sorted(groups.items()):
        for variant, (source, channel, exclude_flag) in VARIANTS.items():
            chosen = [r for r in group if not exclude_flag or not r[exclude_flag]]
            for feature in FEATURES:
                stats = describe([r['features'][source][channel][feature] for r in chosen])
                item = {'capture_date': date, 'environment_id': room, 'condition': condition,
                        'scene_label': labels[condition], 'primary_date': all(r['primary_date'] for r in group),
                        'variant': variant, 'feature': feature,
                        'sample_ids': [r['sample_id'] for r in chosen], **stats}
                output.append(item)
                flat.append(item)
    return output, flat, groups


def all_contrasts(specs, groups, labels):
    output, flat = [], []
    for spec in specs:
        room, dates = spec['environment_id'], spec['dates']
        for feature in FEATURES:
            variants = {}
            for variant in VARIANTS:
                daily = {date: per_date_stats(groups[(date, room, spec['condition'])],
                                               groups[(date, room, spec['reference'])], feature, variant)
                         for date in dates}
                variants[variant] = {'per_date': daily, 'recurrence': recurrence(daily, dates)}
            primary = variants['primary']['recurrence']
            robust = primary['rule_passed'] and all(
                variants[v]['recurrence']['rule_passed'] and
                variants[v]['recurrence']['direction'] == primary['direction'] for v in ROBUST_VARIANTS)
            failures = [v for v in ROBUST_VARIANTS if not variants[v]['recurrence']['rule_passed'] or
                        variants[v]['recurrence']['direction'] != primary['direction']]
            item = {**spec, 'condition_label': labels[spec['condition']],
                    'reference_label': labels[spec['reference']], 'feature': feature,
                    'variants': variants, 'primary_status': primary['status'],
                    'primary_direction': primary['direction'], 'sensitivity_robust': bool(robust),
                    'sensitivity_failures': failures,
                    'rx_directions': {ch: variants[ch]['recurrence']['direction'] for ch in ('rx1', 'rx2')},
                    'rx_status': {ch: variants[ch]['recurrence']['status'] for ch in ('rx1', 'rx2')}}
            output.append(item)
            for variant, v in variants.items():
                for date in dates:
                    s = v['per_date'][date]
                    flat.append({
                        'contrast_id': spec['contrast_id'], 'comparison_family': spec['comparison_family'],
                        'kitchen_targeted': spec['kitchen_targeted'], 'environment_id': room,
                        'condition': spec['condition'], 'condition_label': labels[spec['condition']],
                        'reference': spec['reference'], 'reference_label': labels[spec['reference']],
                        'feature': feature, 'variant': variant, 'capture_date': date,
                        'n_condition': s['condition']['n_records'], 'n_reference': s['reference']['n_records'],
                        'median_condition': s['condition']['median'], 'median_reference': s['reference']['median'],
                        'difference': s['median_difference'], 'relative_reference_pct': s['relative_reference_pct'],
                        'cliff_delta': s['cliff_delta'], 'loo_evaluable': s['loo_evaluable'],
                        'loo_same_nonzero_sign': s['loo_all_same_nonzero_sign'],
                        'loo_min_absolute_difference': s['loo_min_absolute_difference'],
                        'variant_recurrence': v['recurrence']['status'],
                        'variant_direction': v['recurrence']['direction'],
                        'primary_status': primary['status'], 'sensitivity_robust': bool(robust),
                        'condition_sample_ids': s['condition_sample_ids'], 'reference_sample_ids': s['reference_sample_ids'],
                        'condition_values': s['condition']['values'], 'reference_values': s['reference']['values'],
                        'loo_differences': [z['median_difference'] for z in s['loo']],
                    })
    assert len(output) == 78 and len(flat) == 78*len(VARIANTS)*2
    return output, flat


def background_drift(groups, protocol):
    output = []
    for room, dates in protocol['primary_dates'].items():
        condition = room + '_background'
        variants = {}
        for variant in VARIANTS:
            variants[variant] = {}
            for feature in FEATURES:
                stats = per_date_stats(groups[(dates[1], room, condition)],
                                       groups[(dates[0], room, condition)], feature, variant)
                variants[variant][feature] = {
                    'date1': dates[0], 'date2': dates[1], 'date1_distribution': stats['reference'],
                    'date2_distribution': stats['condition'],
                    'date2_minus_date1': stats['median_difference'],
                    'date2_relative_date1_pct': stats['relative_reference_pct'],
                    'date1_sample_ids': stats['reference_sample_ids'], 'date2_sample_ids': stats['condition_sample_ids'],
                }
        output.append({'environment_id': room, 'condition': condition, 'variants': variants,
                       'interpretation': 'Raw same-background drift; not a condition effect, calibration or equivalence test.'})
    return output


def symmetric_distance(a, b):
    denominator = 0.5*(np.linalg.norm(a) + np.linalg.norm(b))
    return float(100*np.linalg.norm(a-b)/denominator) if denominator > 0 else None


def distances(ids_a, ids_b, profiles, within=False):
    pairs = list(combinations(ids_a, 2)) if within else [(a, b) for a in ids_a for b in ids_b]
    values = [symmetric_distance(profiles[a], profiles[b]) for a, b in pairs]
    assert all(v is not None for v in values)
    stats = describe(values)
    stats['dependent_distance_pairs'] = stats.pop('n_records')
    stats['record_indices'] = [list(pair) for pair in pairs]
    stats['not_independent_replicates'] = True
    return stats


def profile_diagnostics(rows, profiles, protocol, specs):
    mask = np.setdiff1d(np.arange(996), protocol['fixed_excluded_subcarriers_zero_based'])
    raw = profiles[:, 2, :][:, mask].astype(np.float64)
    scales = np.median(raw, axis=1)
    assert np.all(scales > 0)
    shape = raw/scales[:, None]
    groups = defaultdict(list)
    for idx, row in enumerate(rows):
        groups[(row['capture_date'], row['environment_id'], row['original_condition'])].append(idx)
    group_out = []
    for (date, room, condition), idx in sorted(groups.items()):
        group_out.append({'date': date, 'environment_id': room, 'condition': condition,
                          'record_count': len(idx), 'record_indices': idx,
                          'within_raw': distances(idx, idx, raw, True),
                          'within_shape': distances(idx, idx, shape, True)})
    contrasts = []
    for spec in specs:
        daily, vectors = {}, []
        for date in spec['dates']:
            a = groups[(date, spec['environment_id'], spec['condition'])]
            b = groups[(date, spec['environment_id'], spec['reference'])]
            if not a or not b:
                daily[date] = {'available': False}
                continue
            delta = np.median(shape[a], axis=0)-np.median(shape[b], axis=0)
            vectors.append(delta)
            daily[date] = {'available': True, 'n_condition_records': len(a), 'n_reference_records': len(b),
                           'condition_record_indices': a, 'reference_record_indices': b,
                           'between_raw': distances(a, b, raw), 'between_shape': distances(a, b, shape),
                           'signed_condition_minus_reference_shape': delta.tolist(),
                           'signed_shape_difference_l2': float(np.linalg.norm(delta))}
        cosine = None
        if len(vectors) == 2:
            norm = np.linalg.norm(vectors[0])*np.linalg.norm(vectors[1])
            if norm > 0:
                cosine = float(np.clip(np.dot(vectors[0], vectors[1])/norm, -1, 1))
        contrasts.append({**spec, 'per_date': daily, 'cross_date_signed_shape_cosine': cosine})
    cross_date = []
    for room, dates in protocol['primary_dates'].items():
        conditions = sorted({r['original_condition'] for r in rows if r['environment_id'] == room and r['primary_date']})
        for condition in conditions:
            a, b = (groups[(date, room, condition)] for date in dates)
            if a and b:
                cross_date.append({'environment_id': room, 'condition': condition, 'dates': dates,
                                   'record_counts': [len(a), len(b)],
                                   'across_date_raw': distances(a, b, raw),
                                   'across_date_shape': distances(a, b, shape)})
    return {'record_sample_ids': [r['sample_id'] for r in rows], 'fixed980_indices': mask.tolist(),
            'scope': 'Secondary subcarrier-amplitude shape diagnostics; distances and carriers are not independent units.',
            'groups': group_out, 'contrasts': contrasts, 'same_condition_cross_date': cross_date}


def configure_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    candidates = []  # Portable English plots use Matplotlib's bundled font.
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'font.size': 10, 'axes.titlesize': 12,
                         'axes.labelsize': 10, 'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    return plt


def plot_records(rows, labels, out):
    plt = configure_plot()
    from matplotlib.lines import Line2D
    dates = sorted({r['capture_date'] for r in rows})
    colors = {'2026-11-07': '#3575A5', '2026-11-08': '#D17B38', '2026-11-09': '#308B74'}
    fig, axes = plt.subplots(4, 2, figsize=(15, 17), gridspec_kw={'height_ratios': [4, 3, 6, 6]})
    for ri, (room, room_name) in enumerate(ROOMS.items()):
        room_rows = [r for r in rows if r['environment_id'] == room]
        conditions = sorted({r['original_condition'] for r in room_rows}, key=lambda c: (not c.endswith('_background'), c))
        ylabels = []
        for ci, condition in enumerate(conditions):
            counts = []
            for di, date in enumerate(dates):
                chosen = sorted([r for r in room_rows if r['original_condition'] == condition and r['capture_date'] == date],
                                key=lambda r: r['start_local'])
                counts.append(str(len(chosen)) if chosen else '—')
                if not chosen:
                    continue
                offset = (di - 1)*0.20
                jitter = np.linspace(-0.055, 0.055, len(chosen)) if len(chosen) > 1 else np.array([0.0])
                for fi, feature in enumerate(FEATURES):
                    ax = axes[ri, fi]
                    values = [r['features']['target980']['joint'][feature] for r in chosen]
                    ax.plot([min(values), max(values)], [ci+offset]*2, color=colors[date], linewidth=0.9, alpha=0.45)
                    ax.scatter(values, ci+offset+jitter, s=25, color=colors[date], edgecolor='white', linewidth=.35, zorder=3)
                    for value, yy, r in zip(values, ci+offset+jitter, chosen):
                        if r['technical_flag']:
                            ax.scatter([value], [yy], s=60, facecolors='none', edgecolor='#B33040', linewidth=1.0, zorder=4)
                    median = float(np.median(values))
                    ax.plot([median, median], [ci+offset-.075, ci+offset+.075], color=colors[date], linewidth=1.8, zorder=4)
            ylabels.append(labels[condition] + '  [' + '/'.join(counts) + ']')
        for fi, feature in enumerate(FEATURES):
            ax = axes[ri, fi]
            ax.set_yticks(range(len(conditions)), ylabels)
            ax.set_ylim(len(conditions)-.5, -.5)
            ax.set_title(f'{room_name}({room}) · ' + ('Raw amplitude level L' if feature == 'L' else 'Absolute robust fluctuation Q'), loc='left', fontweight='bold')
            ax.set_xlabel('Joint amplitude, raw units')
            ax.grid(axis='x', color='#D9DFE5', linewidth=.6)
            ax.set_axisbelow(True)
            ax.margins(x=.10)
            ax.ticklabel_format(axis='x', style='plain', useOffset=False)
    handles = [Line2D([], [], marker='o', color=colors[d], linestyle='', label=d) for d in dates]
    handles += [Line2D([], [], marker='o', markerfacecolor='none', markeredgecolor='#B33040', color='none', label='Records with technical warnings')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, .973), ncol=4, frameon=False)
    fig.suptitle('Unoccupied recordings: full-record raw amplitude and robust fluctuation', fontsize=18, fontweight='bold', y=.998)
    fig.text(.02, .009, 'One point per approximately 60-s record; ticks show group medians. Brackets: record counts for 11.07 / 11.08 / 11.09.\n'
             'Primary specification: fixed target source, 980 carriers, joint RX amplitude. No same-day background in living room/kitchen on 11.09. Red circles retain known warnings.', fontsize=10)
    fig.tight_layout(rect=(0, .045, 1, .95), h_pad=2.0, w_pad=2.1)
    for suffix in ('png', 'svg'):
        fig.savefig(out/f'01-record-amplitude-and-fluctuation.{suffix}', dpi=220)
    plt.close(fig)


def result_label(item):
    if item['sensitivity_robust']:
        return 'Robust consistency', '#237B58'
    if item['primary_status'] == 'direction_ranking_consistent':
        return 'Consistent but sensitive', '#A46B1C'
    if item['primary_status'] == 'same_direction_limited':
        return 'Same direction, limited', '#6A7380'
    if item['primary_status'] == 'direction_inconsistent':
        return 'Opposite directions', '#AE3546'
    return 'Not evaluable', '#6A7380'


def plot_effects(contrasts, protocol, labels, out):
    plt = configure_plot()
    from matplotlib.lines import Line2D
    primary = [c for c in contrasts if c['comparison_family'] == 'primary']
    ids = list(dict.fromkeys(c['contrast_id'] for c in primary))
    assert len(ids) == 15
    lookup = {(c['contrast_id'], c['feature']): c for c in primary}
    fig, axes = plt.subplots(1, 2, figsize=(17, 11.7), sharey=True)
    ylabels = []
    for yi, cid in enumerate(ids):
        example = lookup[(cid, 'L')]
        ylabels.append(ROOMS[example['environment_id']] + ' · ' + labels[example['condition']])
        for fi, feature in enumerate(FEATURES):
            item, ax = lookup[(cid, feature)], axes[fi]
            status, status_color = result_label(item)
            for di, date in enumerate(item['dates']):
                s = item['variants']['primary']['per_date'][date]
                value = s['relative_reference_pct']
                if value is not None:
                    ax.scatter(value, yi+(-.12 if di == 0 else .12), s=43,
                               marker='o' if di == 0 else 'D', color=('#3575A5', '#D17B38')[di],
                               edgecolor='white', linewidth=.5, zorder=3)
                else:
                    ax.text(0, yi+(-.12 if di == 0 else .12), 'Undefined', va='center', fontsize=8)
            ax.text(1.015, yi, status, transform=ax.get_yaxis_transform(), va='center', fontsize=9,
                    color=status_color, fontweight='bold' if item['sensitivity_robust'] else 'normal')
    for fi, feature in enumerate(FEATURES):
        ax = axes[fi]
        ax.axvline(0, color='#69717E', linewidth=.9)
        ax.set_xscale('symlog', linthresh=10, linscale=1)
        ax.set_ylim(14.7, -.7)
        ax.set_yticks(range(15), ylabels)
        ax.tick_params(axis='y', labelleft=True)
        ax.set_title(('L / amplitude level' if feature == 'L' else 'Q / absolute robust fluctuation'), loc='left', fontweight='bold')
        ax.set_xlabel('Condition-median difference relative to same-day background (%)\nSymmetric log scale: linear between -10% and +10%')
        ax.grid(axis='x', color='#D9DFE5', linewidth=.6)
        ax.set_axisbelow(True)
        ax.margins(x=.18)
    for yi in (2.5, 4.5, 9.5):
        for ax in axes:
            ax.axhline(yi, color='#D5DCE2', linewidth=.8)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color='#3575A5', label='Day 1'),
                        Line2D([], [], marker='D', linestyle='', color='#D17B38', label='Day 2')],
               loc='upper center', bbox_to_anchor=(.5, .965), ncol=2, frameon=False)
    fig.suptitle('15 prespecified cross-date condition/background comparisons', y=.995, fontsize=18, fontweight='bold')
    fig.text(.025, .013, 'Points: relative differences of full-record group medians; days 1/2 = 11.07/11.08 except bedroom 11.08/11.09.\n'
             'Robust consistency requires matching directions, |Cliff delta| >= 0.6, leave-one-out stability and four sensitivity checks; descriptive rules, not significance or accuracy.\n'
             'Consistent but sensitive: primary specification only. Same direction, limited: primary rule unmet. Opposite directions: median differences have opposite signs. All 15 comparisons shown.', fontsize=10)
    fig.subplots_adjust(left=.18, right=.91, top=.91, bottom=.12, wspace=.94)
    for suffix in ('png', 'svg'):
        fig.savefig(out/f'02-cross-date-background-effects.{suffix}', dpi=220)
    plt.close(fig)


def self_check():
    assert cliff_delta([3, 4], [1, 2]) == 1
    assert cliff_delta([1, 2], [3, 4]) == -1
    assert cliff_delta([1, 1], [1, 1]) == 0
    def rows(values):
        return [{'sample_id': str(i), 'technical_flag': False, 'followup': False,
                 'features': {'target980': {'joint': {'L': v}}}} for i, v in enumerate(values)]
    strong = per_date_stats(rows([10, 11, 12, 13]), rows([1, 2, 3, 4]), 'L', 'primary')
    assert strong['loo_all_same_nonzero_sign']
    assert recurrence({'a': strong, 'b': strong}, ['a', 'b'])['rule_passed']
    borderline = per_date_stats(rows([1, 2, 3, 4]), rows([1, 2, 2, 4]), 'L', 'primary')
    assert not borderline['loo_all_same_nonzero_sign']
    small = per_date_stats(rows([10, 11, 12]), rows([1, 2, 3, 4]), 'L', 'primary')
    assert not small['loo_evaluable']
    assert not recurrence({'a': small, 'b': strong}, ['a', 'b'])['rule_passed']
    reverse = per_date_stats(rows([1, 2, 3, 4]), rows([10, 11, 12, 13]), 'L', 'primary')
    assert recurrence({'a': strong, 'b': reverse}, ['a', 'b'])['status'] == 'direction_inconsistent'
    assert symmetric_distance(np.array([1., 2.]), np.array([1., 2.])) == 0
    print('SELF-CHECK PASSED: dominance, ties, nonzero leave-one sign, sample threshold, reversed date, profile distance')


def main(out, plots=True):
    freeze = read_json(out/'freeze.json')
    for rel, expected in freeze['sha256'].items():
        assert sha(resolve_input(rel, ROOT)) == expected, f'Frozen source changed: {rel}'
    verification = read_json(out/'feature-extraction-verification.json')
    assert verification['no_original_data_modified']
    assert verification['records'] == verification['source_hashes_verified'] == 203
    for name in ('protocol', 'records', 'profiles'):
        suffix = 'npz' if name == 'profiles' else 'json'
        assert sha(out/f'{name}.{suffix}') == verification[f'{name}_sha256']
    protocol, rows = read_json(out/'protocol.json'), read_json(out/'records.json')
    assert len(rows) == len({r['sample_id'] for r in rows}) == 203
    assert sum(r['primary_date'] for r in rows) == 194
    with np.load(out/'profiles.npz', allow_pickle=False) as data:
        assert data['sample_ids'].tolist() == [r['sample_id'] for r in rows]
        profiles = data['target_profiles'].copy()
        assert profiles.shape == (203, 3, 996)
        assert data['all_profiles'].shape == profiles.shape
        assert data['one_second_medians'].shape == (203, 60, 3)
        assert np.all(np.isfinite(profiles))
    labels = condition_labels(rows)
    specs = contrast_specs(rows, protocol)
    group_rows, group_flat, groups = group_summary(rows, labels)
    contrasts, contrast_flat = all_contrasts(specs, groups, labels)
    backgrounds = background_drift(groups, protocol)
    profile_results = profile_diagnostics(rows, profiles, protocol, specs)
    write_json(out/'group-summary.json', group_rows)
    write_csv(out/'group-summary.csv', group_flat)
    write_json(out/'contrasts.json', contrasts)
    write_csv(out/'contrasts.csv', contrast_flat)
    write_json(out/'background-drift.json', backgrounds)
    write_json(out/'profile-diagnostics.json', profile_results)
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(rows),
               'primary_date_records': 194, 'extra_records_without_same_day_background': 9,
               'primary_comparisons': 15, 'secondary_comparisons': 24,
               'kitchen_targeted_secondary_comparisons': 4,
               'features': {}, 'secondary_features': {},
               'record_unit': 'One full approximately 60-second recording; no independent-day inference.',
               'classification_or_inferential_tests': False,
               'source_hashes': {'protocol': sha(out/'protocol.json'), 'records': sha(out/'records.json'),
                                 'profiles': sha(out/'profiles.npz'), 'analysis_script': sha(Path(__file__))},
               'python': sys.executable, 'numpy': np.__version__,
               'all_main_comparisons_reported': True,
               'figures': ['01-record-amplitude-and-fluctuation.png', '01-record-amplitude-and-fluctuation.svg',
                           '02-cross-date-background-effects.png', '02-cross-date-background-effects.svg'] if plots else []}
    for family, field in [('primary', 'features'), ('secondary', 'secondary_features')]:
        for feature in FEATURES:
            selected = [c for c in contrasts if c['comparison_family'] == family and c['feature'] == feature]
            summary[field][feature] = {
                'status_counts': dict(Counter(c['primary_status'] for c in selected)),
                'primary_rule_passed': [c['contrast_id'] for c in selected if c['primary_status'] == 'direction_ranking_consistent'],
                'sensitivity_robust': [c['contrast_id'] for c in selected if c['sensitivity_robust']],
                'same_direction_limited': [c['contrast_id'] for c in selected if c['primary_status'] == 'same_direction_limited'],
                'opposite_directions': [c['contrast_id'] for c in selected if c['primary_status'] == 'direction_inconsistent'],
            }
    if plots:
        plot_records(rows, labels, out)
        plot_effects(contrasts, protocol, labels, out)
    write_json(out/'analysis-summary.json', summary)
    print(json.dumps({'records': 203, 'main_comparisons': 15, 'secondary_comparisons': 24,
                      'features': summary['features'], 'output': str(out)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        self_check()
        main(args.out, not args.no_plots)
