"""Explicit external inputs for historical raw-data audits.

Use --path-map PATH.json (or CRISP_PATH_MAP). Keys are logical names or
historical-source/source-ref identifiers; values are existing local paths.
The map is local configuration and must not contain credentials.
"""
import json, os, sys
from pathlib import Path

def mapping():
    name=os.environ.get('CRISP_PATH_MAP')
    if '--path-map' in sys.argv:
        i=sys.argv.index('--path-map')
        if i+1>=len(sys.argv):raise SystemExit('--path-map requires a JSON file')
        name=sys.argv[i+1];os.environ['CRISP_PATH_MAP']=name
        del sys.argv[i:i+2]
    return json.loads(Path(name).read_text(encoding='utf-8')) if name else {}

def external(key):
    values=mapping()
    if key not in values:
        raise ValueError(f'External input {key!r} is required. Supply --path-map with this key; see docs/PATHS.md.')
    p=Path(values[key]).expanduser().resolve()
    if not p.exists():raise FileNotFoundError(f'Configured input {key!r} does not exist: {p}')
    return p

def resolve_input(value, root=None):
    s=str(value)
    values=mapping()
    if s in values:return external(s)
    if s.startswith(('historical-source:', 'source-ref/')):return external(s)
    p=Path(s)
    p=p if p.is_absolute() else (root or Path.cwd())/p
    if not p.exists():raise FileNotFoundError(f'Input unavailable: {s}. Supply its path in --path-map.')
    return p

def historical_cli_help():
    if '--help' in sys.argv or '-h' in sys.argv:
        print(__doc__)
        print('Historical raw audits need the original inputs/caches/checkpoints named in the script.\nFor saved-result reproduction use tools/recompute_saved_analyses.py; no historical workspace is needed.')
        raise SystemExit(0)
