"""Package completed diagnostic evidence; retain large trained weights on the GPU host."""
from __future__ import annotations
from paths import external, resolve_input, historical_cli_help
if __name__ == '__main__': historical_cli_help()

import csv
import hashlib
import json
import tarfile
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root=external("context_task_root")
    completed=json.loads((root/'completed.json').read_text())
    assert completed['formal_runs']==30
    assert (root/'formal-exit-code.txt').read_text().strip()=='0'
    checkpoints=[]
    for p in sorted((root/'runs').glob('*/best_model.pt')):
        checkpoints.append({'run_id':p.parent.name,'remote_path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)})
    assert len(checkpoints)==30
    with (root/'checkpoint-inventory.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(checkpoints[0]));writer.writeheader();writer.writerows(checkpoints)
    selected=[]
    for folder in ('plan','code','runs','smoke','logs'):
        selected.extend(p for p in (root/folder).rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.png','.py','.sh','.txt','.log'))
    selected.extend(p for p in root.iterdir() if p.is_file() and p.suffix in ('.csv','.json','.txt'))
    # A prior export manifest is replaced only after all original evidence is read.
    selected=sorted(set(p for p in selected if p.name!='export-manifest.json'))
    manifest={str(p.relative_to(root)):{'bytes':p.stat().st_size,'sha256':digest(p)} for p in selected}
    (root/'export-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=root/'result-export.tar.gz'
    with tarfile.open(archive,'w:gz') as bundle:
        for p in selected+[root/'export-manifest.json']:
            bundle.add(p,arcname=str(p.relative_to(root)),recursive=False)
    print(json.dumps({'path':str(archive),'bytes':archive.stat().st_size,'sha256':digest(archive),
                      'files':len(selected)+1,'checkpoints_retained_remotely':len(checkpoints)},indent=2),flush=True)


if __name__=='__main__':
    main()
