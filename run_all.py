"""Reproduce the main analyses.

Install numpy>=2.0, pandas>=2.2, scipy and pyarrow, then run:
    python run_all.py

Data source: OpenAlex snapshot of 23 September 2026. Inputs are aggregate
Parquet panels from the cleaned, English-text analytic sample. Result tables appear in
each research question's reproduced/ directory. Individual scripts can also
be run in the order shown below. No network or external database is needed.
"""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
scripts = {
    '01_diffusion': ['diffusion.py'],
    '02_disciplinary_composition': ['standardize.py'],
    '03_scientific_advantage': ['dyads.py','subfields.py','allocation.py','catchup.py'],
}
if __name__ == '__main__':
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    for part, names in scripts.items():
        for name in names:
            print(f'Running {part}/{name}',flush=True)
            subprocess.run([sys.executable,str(root/part/name)],env=env,check=True)

