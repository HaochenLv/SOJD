"""Check the standalone planning package. No trial files are written."""
from itertools import permutations, product
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run without -O")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import study
import nonuniform
import e2
import e3
from telemetry import Meter
from arms import solve_arms
from a4_oracle import verify_solution


def check_paths():
    for n in range(7,13):
        spec, k, paths, _ = study.instance(n)
        sites = {g["site"] for g in spec["gpus"].values()}
        assert len(sites)==n and len(spec["gpus"])==18 and k==14
        hubs = {s: sorted(l["dst"] for l in spec["links"].values() if l["src"]==s)
                for s in sites}
        assert set(paths)==set(permutations(sites,2))
        for (s,t), menu in paths.items():
            assert len(hubs[s])==len(hubs[t])==2
            if hubs[s]==hubs[t]:
                seqs = [(s,h,t) for h in hubs[s]]
            else:
                seqs = [(s,a,b,c,t) for a,b,c in product(hubs[s],("K1","K2"),hubs[t])]
            rebuilt = tuple(tuple(f"{u}->{v}" for u,v in zip(seq,seq[1:])) for seq in seqs)
            assert rebuilt==menu and all(e in spec["links"] for path in menu for e in path)


def main():
    check_paths()
    spec,k,paths,_ = study.instance(7,40,0)
    old = study.old.solve_bounded(spec,k,paths,study.Router)
    new = nonuniform.solve_new(spec,k,paths,study.Router)
    assert verify_solution(spec,k,paths,old)==verify_solution(spec,k,paths,new)
    study.verify(spec,k,paths,new)
    spec,k,paths,ref = study.instance(7)
    uniform = study.orig.solve_prefix(spec,k,paths,study.Router)
    assert all(study.F(q)==study.F(ref[key]) for key,q in study.objectives(uniform,spec).items())
    assert len(e2.grid())==32 and len(e3.grid())==378
    spec,k,paths = e2.inputs(e2.grid()[26])
    with Meter() as meter:
        routed = nonuniform.solve_new(spec,k,paths,study.Router)
    verify_solution(spec,k,paths,routed)
    assert meter.summary()["cp_calls"]>0
    solutions = solve_arms(*e3.instance(e3.grid()[0]))
    assert len(solutions)==4 and all(x["status"]=="OPTIMAL" for x in solutions.values())
    for folder in ("src","archived","A4_oracle","E2_audit","E3_fixed"):
        for path in (ROOT/folder).glob("*.py"):
            if path.stem in sys.modules:
                assert Path(sys.modules[path.stem].__file__).resolve()==path
    print("Path catalogs and isolated planning checks passed for E1, E2 and E3.")


if __name__=="__main__":
    main()
