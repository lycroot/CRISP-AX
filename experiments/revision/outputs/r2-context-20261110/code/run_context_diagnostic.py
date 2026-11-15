"""Compatibility entry point; use revision/tools/reviewer_audit/run_context_diagnostic.py."""
from pathlib import Path
import runpy
if __name__=='__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[3]/'tools/reviewer_audit/run_context_diagnostic.py'),run_name='__main__')
