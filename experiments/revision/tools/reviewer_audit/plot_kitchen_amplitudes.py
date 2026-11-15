"""Read all 75 fixed kitchen records and draw amplitude comparisons.

Use mamba activate pytorch. Source DAT and earlier analysis files are read-only.
The packet curve is the fixed-980 carrier median, not a single carrier.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

from verify_unoccupied_crossday import EXCLUDED, digest, read_json, sequential_read

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get('CRISP_KITCHEN_OUTPUT',str(ROOT/'outputs/kitchen-hood-retrospective-20261110')))
OUT = BASE / 'amplitude-plots'
CHANNELS = ('rx1', 'rx2', 'joint')
CHANNEL_LABELS = ('RX1', 'RX2', 'Joint amplitude')
DATES = ('2026-06-07', '2026-11-07', '2026-11-08')
KEEP = [k for k in range(996) if k not in EXCLUDED]
COLORS = {'unknown': '#20262d', 'off': '#1671bb', 'on': '#e48122',
          'background': '#8d969e', 'hood_context': '#6e51a1'}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def selected_rows():
    m = read_json(BASE / 'signal-membership.json')
    june = {r['sample_id']: r for r in read_json(BASE / 'june-features.json')['records']}
    rows = []
    for original in m['june'] + m['november']:
        r = dict(original)
        is_june = r['date'] == DATES[0]
        r['path'] = r['dat_path'] if is_june else r['csi_path']
        r['expected_sha256'] = r['dat_sha256'] if is_june else r['output_csi_sha256']
        r['old_features'] = june[r['sample_id']]['features'] if is_june else r['features']['target980']
        rows.append(r)
    assert len(rows) == 75 and len({r['sample_id'] for r in rows}) == 75
    return rows


def extract_one(row):
    amp, times, target, meta, sha, _ = sequential_read(resolve_input(row['path'], ROOT), '00:16:ea:12:34:56')
    assert sha == row['expected_sha256'], row['sample_id']
    assert meta['all_packets'] == row['expected_packets']
    selected = amp[target]
    envelope = np.median(selected[:, :, KEEP], axis=2)
    time = times[target]
    values, checks = {}, {}
    for ch, name in enumerate(CHANNELS):
        level = float(np.median(envelope[:, ch]))
        mad = float(1.4826 * np.median(abs(envelope[:, ch] - level)))
        bound = float(8 * np.finfo(np.float32).eps * max(1., float(selected[:, ch].max())))
        values[name] = {'L': level, 'Q': mad}
        for key, val in values[name].items():
            tolerance = float(bound if key == 'L' else 2 * 1.4826 * bound + 8 * np.finfo(np.float32).eps * max(1., mad))
            err = abs(val - row['old_features'][name][key])
            checks[name + '/' + key] = {'absolute_error': err, 'tolerance': tolerance, 'passed': err <= tolerance}
    assert all(x['passed'] for x in checks.values()), row['sample_id']
    result = {k: row[k] for k in ('sample_id', 'date', 'task', 'recorded_hood_label', 'start_unix_ns')}
    result.update(source_dat_path=row['path'], sha256=sha, features=values, checks=checks, **meta)
    return result, time, envelope


def extract():
    OUT.mkdir(exist_ok=True)
    assert not (OUT / 'amplitude-records.json').exists(), 'Completed cache exists; use plot to redraw.'
    protocol = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'All 15 June and 60 November kitchen records in the existing fixed membership, no waveform selection.',
        'packet_envelope': 'Float64 magnitude; median over fixed980 carriers per packet for RX1/RX2 and joint sqrt(sum RX powers). Target MAC only; exact source SHA checks.',
        'time_axis': 'Unwrapped FTM time from first packet of each separate recording. Curves share elapsed-time coordinates, not synchronized physical events.',
        'plots': 'R001 examples use every packet with no time smoothing. All-five overview uses 0.1-s bin medians, no interpolation; empty bins are gaps. Level dots use full-packet L, not binned medians.',
        'centering': 'Residual plots subtract each full record own L; original raw amplitude figures are separate.',
        'axes': 'For a channel and figure, all dates and tasks share the same y limits; all time plots use the same time limits. No gain calibration or per-day amplitude rescaling.',
        'selection_of_examples': 'R001 of every task/date/available label, fixed by ID, not visual appearance. All five repetitions separately visible in overview and median dots.',
        'june_state': 'unknown; existing November recorded labels retained',
        'fixed_excluded_carriers_zero_based': list(EXCLUDED),
        'source_membership_sha256': digest(BASE / 'signal-membership.json'),
        'script_sha256': digest(Path(__file__)),
        'parser_sha256': digest(Path(__file__).with_name('verify_unoccupied_crossday.py')),
        'python': sys.executable,
    }
    write_json(OUT / 'amplitude-plot-protocol.json', protocol)
    rows, arrays, records = selected_rows(), {}, []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, (record, t, y) in enumerate(pool.map(extract_one, rows)):
            records.append(record)
            arrays[f't{i:02d}'] = t
            arrays[f'y{i:02d}'] = y
            print(f'AMPLITUDE {i+1}/75 {record["sample_id"]} verified', flush=True)
    arrays['sample_ids'] = np.array([r['sample_id'] for r in records])
    np.savez_compressed(OUT / 'amplitude-time-cache.npz', **arrays)
    write_json(OUT / 'amplitude-records.json', {'records': records, 'all_passed': True,
               'total_packets': sum(r['all_packets'] for r in records),
               'other_packets': sum(r['other_source_packets'] for r in records),
               'cache_sha256': digest(OUT / 'amplitude-time-cache.npz')})


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
                         'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12,
                         'figure.facecolor': '#ffffff', 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    records = read_json(OUT / 'amplitude-records.json')['records']
    with np.load(OUT / 'amplitude-time-cache.npz', allow_pickle=False) as cache:
        data = [(cache[f't{i:02d}'].copy(), cache[f'y{i:02d}'].copy()) for i in range(len(records))]
        assert cache['sample_ids'].tolist() == [r['sample_id'] for r in records]

    def group(date, task):
        return [i for i,r in enumerate(records) if r['date'] == date and r['task'] == task]

    def color(r):
        return COLORS[r['recorded_hood_label'] or 'unknown']

    def binned(t, y):
        bins = np.floor(t / .1).astype(int)
        ts = (np.arange(bins.max()+1)+.5)*.1
        vals = np.full(len(ts), np.nan)
        for b in np.unique(bins):
            vals[b] = np.median(y[bins==b])
        return ts, vals

    def save(fig, stem):
        fig.savefig(OUT / (stem+'.png'), dpi=180, facecolor='white')
        fig.savefig(OUT / (stem+'.pdf'), dpi=180, facecolor='white')
        plt.close(fig)

    handles = [Line2D([],[],color=COLORS[k],lw=2,label=v) for k,v in
               [('unknown','June: hood state unrecorded'),('off','November: hood off'),('on','November: hood on')]]
    handles += [Line2D([],[],color=COLORS['background'],linestyle='--',lw=1.5,label='Same-day background median')]
    tasks = [('kettle', 'Kettle boiling'), ('dry_pot', 'Empty-pot heating')]
    for ch,name in enumerate(CHANNEL_LABELS):
        for mode,stem,label in [('all',f'01-{name}-all-repeat-time-curves','All five repeats; median per 0.1 s'),
                                ('raw',f'02-{name}-R001-packet-amplitude','Fixed R001; every packet retained'),
                                ('centered',f'03-{name}-median-centered-fluctuation','All five repeats; each record centered by its own median')]:
            fig,axes=plt.subplots(2,3,figsize=(16,8.7),sharex=True,sharey=True)
            shown=[]
            for row,(task, task_label) in enumerate(tasks):
                for col,date in enumerate(DATES):
                    ax=axes[row,col]
                    ids=group(date,task)
                    if mode=='raw':ids=[i for i in ids if records[i]['sample_id'].endswith('_R001')]
                    for i in ids:
                        r=records[i]; t,y=data[i]; values=y[:,ch].copy()
                        if mode=='centered':values-=r['features'][CHANNELS[ch]]['L']
                        if mode!='raw':t,values=binned(t,values)
                        shown.extend(values[np.isfinite(values)].tolist())
                        ax.plot(t,values,color=color(r),lw=.65 if mode=='raw' else .85,
                                alpha=.75 if mode=='raw' else .55, rasterized=True)
                    if mode=='centered':
                        ax.axhline(0,color=COLORS['background'],ls='--',lw=1)
                    else:
                        bg=np.median([records[i]['features'][CHANNELS[ch]]['L'] for i in group(date,'background')])
                        shown.append(bg); ax.axhline(bg,color=COLORS['background'],ls='--',lw=1.5)
                    ax.set_title(f'{date}  |  {task_label}',loc='left',pad=10)
                    ax.grid(alpha=.15); ax.set_xlim(0,61)
                    if col==0:ax.set_ylabel('Amplitude change (raw units)' if mode=='centered' else 'Raw amplitude (uncalibrated units)')
                    if row==1:ax.set_xlabel('Time from first packet / s')
            low,high=min(shown),max(shown); padding=.06*(high-low or 1)
            if mode=='centered':
                peak=max(abs(low),abs(high))*1.06; low,high=-peak,peak; padding=0
            for ax in axes.ravel():ax.set_ylim(low-padding,high+padding)
            fig.suptitle(f'Kitchenamplitude comparison  |  {name}',x=.06,y=.98,ha='left',fontsize=21,fontweight='bold')
            fig.text(.06,.922,label+'; all panels in this figure share the same vertical scale',fontsize=13,color='#56616d')
            fig.legend(handles=handles if mode!='centered' else handles[:3],loc='upper left',bbox_to_anchor=(.055,.90),ncol=4,frameon=False,fontsize=12)
            foot='Amplitude = median over the fixed 980 carriers per packet; record-relative time does not imply synchronized physical events.'
            if mode=='raw':foot+=' R001 selected by its fixed identifier.'
            elif mode=='centered':foot+=' Translation only, without median division; one median per 0.1 s.'
            else:foot+=' Five lines per color; empty time bins are not interpolated.'
            fig.text(.06,.025,foot,fontsize=10,color='#56616d')
            fig.subplots_adjust(left=.065,right=.985,bottom=.11,top=.825,hspace=.30,wspace=.13)
            save(fig,stem)

    categories=[('background',None,'Background'),('hood_context','on','Hood only'),
                ('kettle','off','Kettle boiling / off'),('kettle','on','Kettle boiling / on'),
                ('dry_pot','off','Empty pot / off'),('dry_pot','on','Empty pot / on')]
    fig,axes=plt.subplots(3,3,figsize=(16,10.8),sharey='row')
    summary=[]
    for row,ch in enumerate(CHANNELS):
        for col,date in enumerate(DATES):
            ax=axes[row,col]
            cats=[('background',None,'Background'),('kettle',None,'Kettle boiling / unrecorded'),('dry_pot',None,'Empty pot / unrecorded')] if col==0 else categories
            for x,(task,hood,tick) in enumerate(cats):
                ids=[i for i in group(date,task) if records[i]['recorded_hood_label']==hood]
                assert len(ids)==5
                vals=np.array([records[i]['features'][ch]['L'] for i in ids])
                c=COLORS[task] if task in ('background','hood_context') else COLORS[hood or 'unknown']
                ax.scatter(x+np.linspace(-.12,.12,5),vals,s=27,color=c,alpha=.8,zorder=3)
                med=float(np.median(vals)); ax.plot([x-.25,x+.25],[med,med],color=c,lw=2.8)
                ax.annotate(f'{med:.2f}',(x,float(vals.max())),xytext=(0,7),textcoords='offset points',ha='center',fontsize=10,color=c)
                summary.append({'date':date,'task':task,'hood':hood,'channel':ch,'values':vals.tolist(),'median':med,'min':float(vals.min()),'max':float(vals.max())})
            ax.set_xticks(range(len(cats)),[v[2] for v in cats],rotation=25,ha='right',fontsize=10)
            ax.grid(axis='y',alpha=.16); ax.margins(y=.25,x=.09)
            if row==0:ax.set_title(date,loc='left',fontsize=16,fontweight='bold')
            if col==0:ax.set_ylabel(CHANNEL_LABELS[row]+' amplitude median',fontsize=13)
    fig.suptitle('Per-record amplitude median: June and two November batches',x=.065,y=.98,ha='left',fontsize=21,fontweight='bold')
    fig.text(.065,.936,'One point per full record; ticks = median of five records; each row shares a scale across three dates',fontsize=13,color='#56616d')
    fig.text(.065,.025,'Uncalibrated raw units: median across 980 carriers per packet, then over time; no date-wise rescaling.',fontsize=11,color='#56616d')
    fig.subplots_adjust(left=.07,right=.985,top=.89,bottom=.10,hspace=.47,wspace=.15)
    save(fig,'00-record-amplitude-comparison')
    write_json(OUT/'amplitude-group-summary.json',{'groups':summary})
    lines=['# Per-record amplitude median','', 'L: median across 980 carriers per packet, then over the record; Q: 1.4826 x MAD of that series. Raw uncalibrated units.','',
           '| Date | Condition | Record | RX1 L | RX2 L | Joint L | RX1 Q | RX2 Q | Joint Q |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        task={'background':'Background','hood_context':'Hood only','kettle':'Kettle boiling','dry_pot':'Empty pot'}[r['task']]
        state={'off':'Off','on':'On',None:'Not separately annotated' if r['task']=='background' else 'Unrecorded'}[r['recorded_hood_label']]
        vals=[r['features'][ch][k] for k in ('L','Q') for ch in CHANNELS]
        lines.append('| '+ ' | '.join([r['date'],task+' / '+state,r['sample_id'].rsplit('_',1)[1]]+[f'{v:.4f}' for v in vals])+' |')
    (OUT/'record-amplitude-and-fluctuation.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PLOTS COMPLETE: 10 figures, PNG/PDF and 75-record table',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['extract','plot']); args=ap.parse_args()
    if args.stage=='extract':extract()
    else:plotting()
