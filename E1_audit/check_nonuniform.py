"""Cross-check both SOJD searches against raw deployment enumeration."""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path[:0] = [str(REV/"src"), str(HERE), str(REV/"A4_oracle")]
from e1_fixtures import FAMILIES, REPLICATES, SEED, make_suite, wire
from a4_oracle import enumerate_exact, verify_solution, make_cases


def require(condition, description):
    if not condition:
        raise ValueError(description)


def pin():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(1 << 6)):
            raise ctypes.WinError(ctypes.get_last_error())


def sha(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def truth_for(case):
    return enumerate_exact(*case)


def rank(row, order):
    return -row[0], *row[1:], order


class BoundsAudit:
    """Check each observable bound against the best reachable completion."""
    def __init__(self, name, truth):
        self.name = name
        self.rows = truth["best_by_order"]
        self.counts = Counter()
        self.best = min((rank(v,o) for o,v in self.rows.items()), default=None)
        self.queries = set()
        self.greatest_delta = None
        self.last_inc = None
        self.saw_phase2 = False

    def observe(self,prefix,phase,lower,incumbent):
        prefix = tuple(prefix)
        label = f"{self.name} {prefix} phase {phase}"
        available = [(o,v) for o,v in self.rows.items() if o[:len(prefix)]==prefix]
        self.counts[f"p{phase}_observed"] += 1
        self.queries.add((prefix, phase))
        if phase==1:
            require(lower>=0, label)
            if incumbent is not None:
                require(self.best and incumbent>=F(1)/(-self.best[0]), label+" unachievable bottleneck")
                if self.greatest_delta is not None:
                    require(incumbent<=self.greatest_delta, label+" worsened bottleneck")
                self.greatest_delta = incumbent
                if self.saw_phase2:
                    require(incumbent == F(1)/(-self.best[0]), label+" wrong final capacity")
            if available:
                attainable = min(F(1)/v[0] for _,v in available)
                require(lower<=attainable, f"{label} bound {lower} > exact {attainable}")
                self.counts["p1_nonempty"] += 1
                self.counts["p1_tight"] += int(lower==attainable)
                self.counts["p1_strict_prune_nonempty"] += int(incumbent is not None and lower>incumbent)
            else:
                self.counts["p1_empty"] += 1
        elif phase==2:
            require(self.best is not None, label+" no feasible plan")
            self.saw_phase2 = True
            tied = [(o,v) for o,v in available if v[0]==-self.best[0]]
            require(len(lower)==4 and lower[-1]==prefix, label+" prefix tie key")
            if incumbent is not None:
                require(incumbent>=self.best[1:], label+" unachievable incumbent")
                if self.last_inc is not None:
                    require(incumbent<=self.last_inc, label+" worsened incumbent")
                self.last_inc = incumbent
            if tied:
                attainable = min(rank(v,o)[1:] for o,v in tied)
                require(lower<=attainable, f"{label} bound {lower} > exact {attainable}")
                self.counts["p2_nonempty"] += 1
                self.counts["p2_tight"] += int(lower==attainable)
                self.counts["p2_prune_nonempty"] += int(incumbent is not None and lower>=incumbent)
            else:
                self.counts["p2_empty_at_optimal_rate"] += 1
        else:
            raise ValueError(label)


def check_case(name,case,old,new,factory):
    fixture_hash = sha256(json.dumps(wire(*case),sort_keys=True).encode()).hexdigest()
    truth = truth_for(case)
    obs = BoundsAudit(name,truth)
    original = old(*deepcopy(case),factory)
    revised = new(*deepcopy(case),factory,observe=obs.observe)
    for version,answer in (("original",original),("new",revised)):
        if obs.best is None:
            require(answer["status"]=="INFEASIBLE" and answer.get("witness") is None,
                    f"{name} {version} infeasibility mismatch")
        else:
            actual = verify_solution(*case,answer)
            expected = truth["objectives"]
            order = tuple(answer["witness"]["sites"])
            require(rank(actual,order)==obs.best,
                    f"{name} {version}: {rank(actual,order)} differs from {obs.best}")
            require(actual==expected, f"{name} {version}: four-objective mismatch")
    counts = obs.counts
    counts["unique_prefix_phase_pairs"] = len(obs.queries)
    counts["joint_plans"] = truth["counts"].get("joint_plans",0)
    counts["routable_orders"] = len(obs.rows)
    counts["feasible"] = int(bool(obs.rows))
    if obs.rows:
        tied = [v for v in obs.rows.values() if v[0]==-obs.best[0]]
        counts["capacity_tie"] = int(len(tied)>1)
        counts["tied_different_u"] = int(len({q[1] for q in tied})>1)
        tied = [v for v in tied if v[1]==obs.best[1]]
        counts["tied_different_phi"] = int(len({q[2] for q in tied})>1)
        tied = [v for v in tied if v[2]==obs.best[2]]
        counts["tied_different_busy"] = int(len({q[3] for q in tied})>1)
        counts["all_four_tied"] = int(sum(v[3]==obs.best[3] for v in tied)>1)
        counts["reference_overload"] = int(obs.best[1]>1)
    stats = revised.get("statistics",{})
    for key in ("deferred_prefixes","stage_two_route_calls","stage_two_rate_infeasible",
                "stage_two_gpu_queries","stage_one_bound_pruned","stage_two_bound_pruned",
                "queued_branches_cut","above_capacity_frontier"):
        counts["cases_"+key] = int(stats.get(key,0)>0)
    return dict(fixture_sha256=fixture_hash, status=revised["status"],
                objective=truth["objectives"], order=obs.best[-1] if obs.best else None,
                old_match=True,new_match=True,counts=dict(counts))


def summarize(rows):
    total = Counter()
    for row in rows.values():
        total.update(row["counts"])
    return {"cases":len(rows),"infeasible":len(rows)-total["feasible"],**total}


def main():
    parser=ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    target = HERE/args.output if args.output else None
    if target:
        require(target.resolve().parent==HERE and not target.exists(),"new file in E1_audit required")
    pin()
    import study,nonuniform,ortools
    inputs = [Path(x) for x in (nonuniform.__file__,study.__file__,study.old.__file__,
              study.orig.__file__,HERE/"e1_fixtures.py",__file__,
              REV/"A4_oracle/a4_oracle.py",REV/"A4_oracle/a4_cases.py")]
    hashes = {p.relative_to(REV).as_posix():sha(p) for p in inputs}
    tests = make_suite()
    rows = {}
    for name,case in tests.items():
        rows[name] = check_case(name,case,study.old.solve_bounded,nonuniform.solve_new,study.Router)
    require(len(rows)==len({r["fixture_sha256"] for r in rows.values()})==len(FAMILIES)*REPLICATES,
            "duplicate cases")
    regression = {name:check_case(name,case,study.orig.solve_prefix,nonuniform.solve_new,study.Router)
                  for name,case in make_cases().items()}
    require(all(sha(REV/p)==h for p,h in hashes.items()),"source mutated during checks")
    summary = summarize(rows)
    families = {f:summarize({n:r for n,r in rows.items() if n.startswith(f+"/")}) for f in FAMILIES}
    for key in ("tied_different_u","tied_different_phi","tied_different_busy","all_four_tied",
                "p1_nonempty","p2_nonempty","cases_deferred_prefixes","cases_stage_two_route_calls",
                "p2_prune_nonempty","reference_overload","infeasible"):
        require(summary[key]>0,"missing coverage for "+key)
    data = dict(status="PASS",python=platform.python_version(),ortools=ortools.__version__,seed=SEED,
                replicates=REPLICATES,sha256=hashes, summary=summary,families=families,rows=rows,
                a4_regression_summary=summarize(regression),a4_regression=regression)
    if target:
        with target.open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2,default=str)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
