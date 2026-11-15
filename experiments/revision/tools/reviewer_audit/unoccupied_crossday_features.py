"""Frozen, read-only full-record CSI extraction for the R4-7 cross-day audit.

Run Python only after mamba activate pytorch. Does not modify data or labels.
"""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/r4-unoccupied-crossday-20261110'
PAIR = external("historical_paired_203") if __name__ == "__main__" else None
STRIDE, PAYLOAD, HEADER = 8240, 7968, 272
CHANNELS = ('rx1', 'rx2', 'joint')
sha = lambda b: hashlib.sha256(b).hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def prepare():
    assert not (OUT / 'freeze.json').exists(), 'Protocol already frozen'
    p = read_json(OUT / 'protocol.json')
    mapping = csv_rows(PAIR / 'manifests/sample_id_mapping.csv')
    index = {r['sample_id']: r for r in csv_rows(PAIR / 'manifests/archive_index.csv')}
    assert len(mapping) == len(index) == 203
    rows = []
    for r in mapping:
        sid = r['sample_id']
        meta_path = resolve_input(r['source_record_metadata_path'], ROOT)
        meta = read_json(meta_path)
        assert meta['sample_id'] == r['original_sample_id']
        assert meta['condition'] == r['original_condition']
        assert meta['status'] in ('completed', 'needs_review')
        local = datetime.fromtimestamp(meta['start_unix_ns']/1e9, timezone(timedelta(hours=8)))
        assert local.strftime('%Y-%m-%d') == r['capture_date']
        assert 59.9 < meta['effective_seconds'] < 60.1
        row = dict(r)
        row.update(csi_path=(PAIR / index[sid]['archive_csi_path']).relative_to(ROOT).as_posix(),
                   video_path=(PAIR / index[sid]['archive_video_path']).relative_to(ROOT).as_posix(),
                   source_metadata_sha256=sha(meta_path.read_bytes()),
                   source_raw_dat_sha256=meta['dat_sha256'],
                   start_unix_ns=meta['start_unix_ns'], start_local=local.isoformat(),
                   effective_seconds=meta['effective_seconds'],
                   expected_packets=(meta['effective_byte_end']-meta['effective_byte_start'])//STRIDE,
                   source_byte_start=meta['effective_byte_start'], source_byte_end=meta['effective_byte_end'],
                   recorded_max_gap_ms=meta['quality']['max_gap_ms'],
                   technical_flag=(int(r['known_other_source_packets_effective'] or 0)>0 or meta['quality']['max_gap_ms']>200),
                   followup=(r['capture_date']=='2026-11-09' and local.hour>=12),
                   primary_date=r['capture_date'] in p['primary_dates'][r['environment_id']])
        # Followup batches are identified by the source audit, not signal values.
        row['followup'] = r['capture_date']=='2026-11-09' and (
            r['environment_id'] in ('E1','E4') or
            r['original_sample_id'] in ('E2_heater_transition_R07','E2_heater_stable_R06','E2_heater_stable_R07'))
        rows.append(row)
    rows.sort(key=lambda r: (r['start_unix_ns'], r['sample_id']))
    assert len({r['sample_id'] for r in rows})==203
    assert sum(r['technical_flag'] for r in rows)==5
    assert sum(r['followup'] for r in rows)==12
    assert sum(r['primary_date'] for r in rows)==194
    write_json(OUT / 'analysis-membership.json', rows)
    source_paths = [OUT/'protocol.json', OUT/'analysis-membership.json',
                    PAIR/'manifests/sample_id_mapping.csv',PAIR/'manifests/archive_index.csv',
                    OUT/'membership-audit.json', Path(__file__)]
    freeze = {'created_utc':datetime.now(timezone.utc).isoformat(),
              'purpose':'Feature definitions, cohort, contrasts and thresholds frozen before full extraction; retrospective exploratory analysis.',
              'python':sys.executable, 'numpy':np.__version__,
              'sha256':{str(path.relative_to(ROOT)).replace('\\','/'):sha(path.read_bytes()) for path in source_paths}}
    write_json(OUT/'freeze.json',freeze)
    print('FROZEN: 203 records; 194 designated-date records; 5 quality flags; 12 follow-up records',flush=True)

def features(envelope, time):
    l = np.median(envelope,axis=0)
    q = 1.4826*np.median(np.abs(envelope-l),axis=0)
    assert np.all(l>0)
    seconds = np.array([np.median(envelope[(time>=s)&(time<s+1)],axis=0) for s in range(60)])
    assert np.all(np.isfinite(seconds))
    first = np.median(envelope[time<10],axis=0)
    last = np.median(envelope[time>=50],axis=0)
    values = {}
    for i,ch in enumerate(CHANNELS):
        values[ch] = {'L':float(l[i]),'Q':float(q[i]),'relative_Q_pct':float(100*q[i]/l[i]),
                      'one_second_range_pct':float(100*(np.percentile(seconds[:,i],95)-np.percentile(seconds[:,i],5))/l[i]),
                      'first10_L':float(first[i]),'last10_L':float(last[i]),
                      'last_minus_first_pct':float(100*(last[i]/first[i]-1))}
    return values, seconds.astype(np.float32)

def extract_one(row, protocol):
    sid=row['sample_id']; path=resolve_input(row['csi_path'], ROOT); before=path.stat()
    raw=path.read_bytes()
    assert sha(raw)==row['output_csi_sha256'],sid+' hash mismatch'
    assert len(raw)%STRIDE==0
    n=len(raw)//STRIDE
    assert n==row['expected_packets']
    h=np.ndarray((n,HEADER),dtype='u1',buffer=raw,strides=(STRIDE,1))
    lengths=np.ndarray((n,),dtype='<u4',buffer=raw,strides=(STRIDE,))
    carrier_n=np.ndarray((n,),dtype='<u4',buffer=raw,offset=52,strides=(STRIDE,))
    assert np.all(lengths==PAYLOAD) and np.all(carrier_n==996)
    assert np.all(h[:,46]==2) and np.all(h[:,47]==1)
    ftm=np.ndarray((n,),dtype='<u4',buffer=raw,offset=8,strides=(STRIDE,))
    dt=(np.diff(ftm.astype(np.int64))+(1<<32))%(1<<32)
    assert np.all((dt>0)&(dt<(1<<31)))
    time=np.r_[0,np.cumsum(dt*3.125e-9)]
    assert 59.5<time[-1]<60.5, (sid,float(time[-1]))
    mac=np.array([int(x,16) for x in protocol['expected_target_mac'].split(':')],dtype='u1')
    target=np.all(h[:,68:74]==mac,axis=1)
    assert target.sum()>0.9*n, (sid,int(target.sum()),n)
    extra=int((~target).sum())
    assert extra==int(row['known_other_source_packets_effective'] or 0), (sid,extra)
    iq=np.ndarray((n,2,996,2),dtype='<i2',buffer=raw,offset=272,strides=(STRIDE,3984,4,2))
    amp=np.hypot(iq[...,0].astype(np.float32),iq[...,1].astype(np.float32))
    joint=np.hypot(amp[:,0],amp[:,1])
    keep=np.setdiff1d(np.arange(996),protocol['fixed_excluded_subcarriers_zero_based'])
    env980=np.column_stack((np.median(amp[:,0,keep],axis=1),np.median(amp[:,1,keep],axis=1),np.median(joint[:,keep],axis=1)))
    env996=np.column_stack((np.median(amp[:,0],axis=1),np.median(amp[:,1],axis=1),np.median(joint,axis=1)))
    primary,seconds=features(env980[target],time[target])
    all_source,_=features(env980,time)
    all996,_=features(env996[target],time[target])
    target_profiles=np.stack((np.median(amp[target,0],axis=0),np.median(amp[target,1],axis=0),np.median(joint[target],axis=0)))
    all_profiles=np.stack((np.median(amp[:,0],axis=0),np.median(amp[:,1],axis=0),np.median(joint,axis=0)))
    mac_counts=Counter(':'.join(f'{int(x):02x}' for x in m) for m in h[:,68:74])
    target_byte41=Counter(int(x) for x in h[target,41])
    gap_ms=dt*3.125e-6
    result=dict(row)
    result.update(all_packets=n,target_packets=int(target.sum()),other_source_packets=extra,
                  other_source_indices_zero_based=np.flatnonzero(~target).tolist(),
                  ftm_span_s=float(time[-1]),target_first_s=float(time[target][0]),target_last_s=float(time[target][-1]),
                  max_gap_ms=float(gap_ms.max()),target_max_gap_ms=float(np.diff(time[target]).max()*1000),
                  gaps_over_100ms=int((gap_ms>100).sum()),gaps_over_200ms=int((gap_ms>200).sum()),
                  source_counts=dict(mac_counts),target_byte41_counts=dict(target_byte41),
                  target_byte41_transitions=int(np.count_nonzero(np.diff(h[target,41].astype(int)))),
                  rx2_to_rx1_L=primary['rx2']['L']/primary['rx1']['L'],
                  features={'target980':primary,'all980':all_source,'target996':all996},
                  source_sha256_verified=True)
    assert result['technical_flag']==(extra>0 or result['max_gap_ms']>200)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    write_json(OUT/'features'/(sid+'.json'),result)
    np.savez_compressed(OUT/'features'/(sid+'.npz'),target_profiles=target_profiles,all_profiles=all_profiles,one_second_medians=seconds)
    return result

def extract(workers):
    freeze=read_json(OUT/'freeze.json')
    for rel,digest in freeze['sha256'].items():
        assert sha((resolve_input(rel, ROOT)).read_bytes())==digest, 'frozen source changed: '+rel
    protocol=read_json(OUT/'protocol.json');rows=read_json(OUT/'analysis-membership.json')
    (OUT/'features').mkdir(exist_ok=True)
    results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(extract_one,row,protocol):row['sample_id'] for row in rows}
        for future in as_completed(futures):
            result=future.result();results.append(result)
            print(f'FEATURE {len(results)}/{len(rows)} {result["original_pair_id"]}',flush=True)
    lookup={r['sample_id']:r for r in results};results=[lookup[r['sample_id']] for r in rows]
    write_json(OUT/'records.json',results)
    targets=[];alls=[];seconds=[]
    for row in rows:
        with np.load(OUT/'features'/(row['sample_id']+'.npz'),allow_pickle=False) as z:
            targets.append(z['target_profiles']);alls.append(z['all_profiles']);seconds.append(z['one_second_medians'])
    np.savez_compressed(OUT/'profiles.npz',sample_ids=np.asarray([r['sample_id'] for r in rows]),
                        target_profiles=np.stack(targets),all_profiles=np.stack(alls),one_second_medians=np.stack(seconds))
    flat=[]
    for r in results:
        x={k:r[k] for k in ('sample_id','capture_date','original_sample_id','environment_id','original_condition','scene_label','start_local','technical_flag','followup','primary_date','all_packets','target_packets','other_source_packets','max_gap_ms','rx2_to_rx1_L')}
        for variant in r['features']:
            for ch,metrics in r['features'][variant].items():
                for name,value in metrics.items():x[f'{variant}_{ch}_{name}']=value
        flat.append(x)
    with (OUT/'record-features.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    summary={'records':len(results),'source_hashes_verified':len(results),
             'all_packets':sum(r['all_packets'] for r in results),'target_packets':sum(r['target_packets'] for r in results),
             'other_source_packets':sum(r['other_source_packets'] for r in results),
             'technical_flag_records':sum(r['technical_flag'] for r in results),
             'all_span_s_min':min(r['ftm_span_s'] for r in results),'all_span_s_max':max(r['ftm_span_s'] for r in results),
             'protocol_sha256':sha((OUT/'protocol.json').read_bytes()),
             'records_sha256':sha((OUT/'records.json').read_bytes()),'profiles_sha256':sha((OUT/'profiles.npz').read_bytes()),
             'no_original_data_modified':True}
    write_json(OUT/'feature-extraction-verification.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','extract']);ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    if args.stage=='prepare':prepare()
    else:extract(args.workers)
