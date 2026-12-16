"""Run the E6 comparison inside a new results directory; no installation or downloads."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--helix',type=Path,required=True,help='Official Git checkout at the pinned commit.')
    p.add_argument('--helix-python',type=Path,required=True,help='Python executable of a separate Helix environment.')
    p.add_argument('--out',type=Path,required=True,help='A fresh directory. Existing evidence is never replaced.')
    p.add_argument('--pkgs',type=Path,help='Optional existing Helix dependency directory.')
    a = p.parse_args()
    if a.out.exists():
        p.error('Choose a new output directory.')
    planner = sys.executable
    # Do not resolve a virtualenv symlink into the base Python executable.
    simulator = str(a.helix_python.absolute())
    args=['--helix',str(a.helix.resolve()),'--out',str(a.out.resolve())]
    simargs=args+(['--pkgs',str(a.pkgs.resolve())]if a.pkgs else [])
    def run(exe,file,*extra):
        subprocess.run([exe,'-B',str(HERE/file),*extra],check=True,
                       env={**os.environ,'PYTHONHASHSEED':'0','PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'})
    run(planner,'plan.py',*args)
    run(simulator,'replay.py',*simargs)
    run(planner,'sensitivity.py','plan',*args)
    run(simulator,'sensitivity.py','replay',*simargs)
    run(planner,'summarize.py','--out',str(a.out.resolve()))

if __name__=='__main__':
    main()
