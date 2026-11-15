"""Recompute historical unoccupied/kitchen statistics from archived features."""
from pathlib import Path
import argparse,hashlib,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'revision/tools/reviewer_audit'))
import unoccupied_crossday_analysis as u
import compare_kitchen_hood_history as k
DATE_GROUPS={}

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def normalize_fields(value):
    if isinstance(value,dict):
        return {('acquisition_day_group' if k=='capture_date' else k):
                (DATE_GROUPS.get(v,v) if k=='capture_date' else normalize_fields(v)) for k,v in value.items()}
    if isinstance(value,list):return [normalize_fields(v) for v in value]
    return value
def numeric_equal(a,b,path='root'):
    if isinstance(a,dict):
        assert set(a)==set(b),(path,'keys')
        for key in a:numeric_equal(a[key],b[key],path+'/'+key)
    elif isinstance(a,list):
        assert len(a)==len(b),(path,'length')
        for i,(x,y) in enumerate(zip(a,b)):numeric_equal(x,y,path+'/'+str(i))
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(path,a,b)
    elif isinstance(a,bool) or a is None:assert a==b,(path,a,b)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plots',action='store_true')
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    hashes=read(ROOT/'docs/SAVED_INPUTS_SHA256.json')
    for rel,expected in hashes.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
    out=args.output;out.mkdir(parents=True)
    source=ROOT/'revision/outputs/r4-unoccupied-crossday-20261110'
    protocol=read(source/'protocol.json');rows=read(source/'records.json')
    # The archived analysis groups by calendar date. The processed records
    # retain start_local for these historical experiments but renamed the
    # grouping field; restore the alias in memory without changing evidence.
    for row in rows:
        row['capture_date']=row['start_local'][:10]
        DATE_GROUPS[row['capture_date']]=row['acquisition_day_group']
    assert len(rows)==203
    with np.load(source/'profiles.npz',allow_pickle=False) as data:
        assert data['sample_ids'].tolist()==[r['sample_id'] for r in rows]
        profiles=data['target_profiles'].copy()
    u.self_check()
    labels=u.condition_labels(rows);specs=u.contrast_specs(rows,protocol)
    groups,flat,lookup=u.group_summary(rows,labels)
    contrasts,contrast_flat=u.all_contrasts(specs,lookup,labels)
    outputs={'group-summary.json':groups,'contrasts.json':contrasts,
             'background-drift.json':u.background_drift(lookup,protocol),
             'profile-diagnostics.json':u.profile_diagnostics(rows,profiles,protocol,specs)}
    for name,value in outputs.items():
        numeric_equal(normalize_fields(value),read(source/name),name)
        u.write_json(out/name,normalize_fields(value))
    u.write_csv(out/'group-summary.csv',flat);u.write_csv(out/'contrasts.csv',contrast_flat)
    if args.plots:u.plot_records(rows,labels,out);u.plot_effects(contrasts,protocol,labels,out)
    kitchen=ROOT/'revision/outputs/kitchen-hood-retrospective-20261110'
    membership=read(kitchen/'signal-membership.json');nov=membership['november']
    lookup={r['sample_id']:i for i,r in enumerate(rows)}
    raw,norm=k.views(profiles[[lookup[r['sample_id']] for r in nov]])
    june=read(kitchen/'june-features.json')['records']
    with np.load(kitchen/'june-features.npz',allow_pickle=False) as data:
        assert data['sample_ids'].tolist()==[r['sample_id'] for r in june]
        june_raw,june_norm=k.views(data['target_profiles'])
    results={'signal-crossday-validation.json':('blocks',k.validation(nov,raw,norm)),
             'signal-direction-ranking.json':('comparisons',k.direction_checks(nov,raw,norm)),
             'signal-june-comparisons.json':('comparisons',k.june_comparisons(june,june_raw,june_norm,nov,raw,norm))}
    for name,(key,value) in results.items():
        numeric_equal(value,read(kitchen/name)[key],name)
        u.write_json(out/name,{key:value})
    result={'unoccupied_records':203,'kitchen_june_records':15,'numerical_result_files_verified':7,
            'tolerance':1e-12,'original_raw_data_read':False,'new_training':False}
    u.write_json(out/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
