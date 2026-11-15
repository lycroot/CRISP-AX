"""Render saved normalized-carrier diagnostics without recomputing statistics.

Run after mamba activate pytorch.  Does not alter existing analysis outputs.
"""
from __future__ import annotations
from paths import historical_cli_help
if __name__ == '__main__': historical_cli_help()

import hashlib
import json
from pathlib import Path

import numpy as np

from unoccupied_crossday_analysis import configure_plot, DEFAULT_OUT, ROOMS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = DEFAULT_OUT
    protected = [out/'profile-diagnostics.json', out/'contrasts.json',
                 out/'protocol.json', out/'analysis-summary.json']
    hashes = {str(path): digest(path) for path in protected}
    saved = json.loads((out/'profile-diagnostics.json').read_text(encoding='utf-8-sig'))
    contrasts = json.loads((out/'contrasts.json').read_text(encoding='utf-8-sig'))
    labels = {c['condition']: c['condition_label'] for c in contrasts}
    primary = [c for c in saved['contrasts'] if c['comparison_family'] == 'primary']
    assert len(primary) == 15
    ranked = sorted(primary, key=lambda c: c['cross_date_signed_shape_cosine']
                    if c['cross_date_signed_shape_cosine'] is not None else -2, reverse=True)
    shown = ranked[:2]
    assert [c['condition'] for c in shown] == ['E3_faucet', 'E1_heater_cloth_front']
    assert [round(c['cross_date_signed_shape_cosine'], 4) for c in shown] == [0.8754, 0.8359]
    indices = np.asarray(saved['fixed980_indices'])
    assert indices.shape == (980,)

    plt = configure_plot()
    fig = plt.figure(figsize=(18.2, 10.1))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.3], hspace=.45, wspace=.32)
    ax = fig.add_subplot(grid[:, 0])
    color = '#416B8D'
    ylabels = []
    for row, contrast in enumerate(primary):
        value = contrast['cross_date_signed_shape_cosine']
        ylabels.append(ROOMS[contrast['environment_id']] + ' · ' + labels[contrast['condition']])
        if value is not None:
            ax.plot([0, value], [row, row], color=color, linewidth=1.25, alpha=.65)
            ax.scatter([value], [row], s=42, color=color, edgecolors='white', linewidth=.45, zorder=3)
            ax.text(1.035, row, f'{value:.4f}', va='center', fontsize=9,
                    transform=ax.get_yaxis_transform(), color='#353C45')
        else:
            ax.text(1.035, row, 'Undefined', va='center', fontsize=9, transform=ax.get_yaxis_transform())
    ax.axvline(0, color='#6E7782', linewidth=.95)
    ax.set_xlim(-1, 1)
    ax.set_ylim(14.7, -.7)
    ax.set_yticks(range(15), ylabels)
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.set_xlabel('Cosine between condition-minus-background shape vectors across dates')
    ax.set_title('A  All 15 prespecified primary comparisons', loc='left', fontweight='bold')
    ax.grid(axis='x', color='#DCE2E8', linewidth=.6)
    ax.set_axisbelow(True)
    for boundary in (2.5, 4.5, 9.5):
        ax.axhline(boundary, color='#DCE2E8', linewidth=.65)

    for row, contrast in enumerate(shown):
        curve_ax = fig.add_subplot(grid[row, 1])
        for di, date in enumerate(contrast['dates']):
            values = np.asarray(contrast['per_date'][date]['signed_condition_minus_reference_shape'])
            assert values.shape == (980,) and np.all(np.isfinite(values))
            curve_ax.plot(indices, values, color=('#3575A5', '#D17B38')[di], linewidth=1.05,
                          alpha=.95, label=date)
        cosine = contrast['cross_date_signed_shape_cosine']
        name = ROOMS[contrast['environment_id']] + ' · ' + labels[contrast['condition']]
        curve_ax.set_title(f'{chr(66+row)}  {name}\nCross-date difference-vector cosine = {cosine:.4f}',
                           loc='left', fontweight='bold', pad=11)
        curve_ax.axhline(0, color='#707986', linewidth=.7)
        curve_ax.set_xlim(0, 995)
        curve_ax.set_xlabel('Zero-based carrier index (fixed 980-carrier subset)')
        curve_ax.set_ylabel('Normalized amplitude-profile difference\nCondition median minus background median')
        curve_ax.legend(loc='best', frameon=False, ncol=2, fontsize=9)
        curve_ax.grid(color='#E0E5EA', linewidth=.5, alpha=.85)
        curve_ax.set_axisbelow(True)
    fig.suptitle('Cross-date normalized carrier-amplitude structure', fontsize=19, fontweight='bold', y=.995)
    fig.text(.682, .945, 'Two highest cosines: exploratory illustration', ha='center', fontsize=12, color='#4C5663')
    fig.text(.025, .045, 'Normalize each temporal-median carrier profile by its own 980-carrier median, then calculate condition-minus-background group profiles per date.\n'
             'A shows all prespecified comparisons without a new classification threshold; B/C are exploratory examples ranked by saved cosine.\n'
             'Compares frequency structure after scale normalization; not raw-amplitude stability, recognition accuracy or an independent-repeat statistical test.',
             fontsize=10, color='#303943', va='center')
    fig.subplots_adjust(left=.195, right=.975, top=.88, bottom=.14)
    outputs = []
    for suffix in ('png', 'svg'):
        path = out/f'03-normalized-profile-cross-date.{suffix}'
        fig.savefig(path, dpi=220, facecolor='white')
        outputs.append(str(path))
    plt.close(fig)
    assert all(digest(Path(path)) == expected for path, expected in hashes.items())
    print(json.dumps({'rendered_from_saved_results': True, 'protected_inputs_unchanged': True,
                      'top_cosines': [c['cross_date_signed_shape_cosine'] for c in shown],
                      'outputs': outputs}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
