"""Solve a real nonuniform case and check its placement, links and exact objectives."""
from pathlib import Path
from fractions import Fraction as F
import sys,json
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'src'))
import study,nonuniform
from a4_oracle import verify_solution
s,k,p,_=study.instance(7,40,0)
result=nonuniform.solve_new(s,k,p,study.Router)
got=verify_solution(s,k,p,result)
f=next((R/'records/E1_prefix/trials').glob('s07_a40_b00_r1.json'))
saved=json.loads(f.read_text(encoding='utf-8'))['raw']
expected=verify_solution(s,k,p,saved)
assert got==expected
print('7 sites, asymmetric background. Verified exact multiplier, U, Phi and B:',*map(str,got))
