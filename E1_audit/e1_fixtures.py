"""Fixed-seed adversarial correctness suite, separate from the scale runs."""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import sys
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "A4_oracle"))
from a4_cases import _instance, _route, q

FAMILIES = ("tied_capacity", "shared_routes", "hop_ties", "gpu_ties",
            "scarce_residual", "many_groups", "sparse_kv", "almost_equal")
SEED = 4789622
REPLICATES = 20


def link(case, edge, c, bg):
    case[0]["links"][edge].update(capacity_bps=c, background_bps=bg)


def _case(family, i, r):
    if family == "tied_capacity":
        # Three site orders all give gamma=5/3. Two have the better physical
        # peak even though their residual utilization is strictly higher.
        x = _instance("ABCDE", 6, 3, (20,), (r.choice((0, 1, 2)),))
        worse = r.choice("BCD")
        for site in "BCD":
            if site == worse:
                _route(x, "A"+site, 100, r.randrange(39, 46))
            else:
                _route(x, "A"+site, 40)
            _route(x, site+"E", r.randrange(70,101))
        _route(x, "EA")
    elif family == "shared_routes":
        # Alternative shared directed physical links across consecutive
        # handoffs. Some cases make one of the choices mandatory.
        x = _instance("ABCE", 6, 3, (r.randrange(6,11), r.randrange(4,9)), (q(1,3),q(1,4)))
        for src, dst in ("AB","AC","BE","CE"):
            _route(x, src+"XY"+dst)
            if src+dst != "AC" or i % 3:
                _route(x, src+"VW"+dst)
        _route(x, "EXYA")
        if i % 4 == 0:
            _route(x, "EA")
        link(x,"X->Y",r.randrange(33,56),r.randrange(10,23))
        link(x,"V->W",r.randrange(17,41),r.randrange(0,10))
    elif family == "hop_ties":
        # Fixed network peak from an idle link, equal max rate. The total
        # bit-hop rate distinguishes the best candidate orders.
        x = _instance("AABCE", 8, 4, (r.randrange(4,10),),(1,))
        for a,b in permutations("ABCE",2):
            if a!="E" and b!="A":
                _route(x,a+b, r.randrange(40,100))
                if (a+b in ("AB","AE","BE")) and i % 2:
                    _route(x,a+"YX"+b)
        _route(x,"EA")
        x[0]["links"]["H->J"] = dict(src="H",dst="J",capacity_bps=100,background_bps=r.randrange(71,99))
    elif family == "gpu_ties":
        # A common, mandatory link determines U and gamma, equal path
        # lengths make B and then the order itself decide the tie.
        x = _instance("ABCDE", 6, 3, (r.randrange(14,18),),(0,))
        g = x[0]["groups"]["g0"]
        g["busy_per_layer_by_kind"] = {"f":q(17,100),"s":q(3,10)}
        x[0]["gpus"][r.choice(("B_1","C_2","D_3"))]["kind"] = "s"
        for s in "BCD":
            _route(x,"AXY"+s)
            _route(x,s+"XYE")
        link(x,"X->Y",r.randrange(36,43),r.randrange(2,8))
    elif family == "scarce_residual":
        # Three handoffs, rational transfer rates, nonuniform directional
        # capacities, different hop counts, and occasional saturation.
        x = _instance("ABCDE", 7, 4, (q(r.randrange(22,43),3),),(q(2,5),))
        for idx, (a,b) in enumerate(permutations("ABCDE",2)):
            if a!="E" and b!="A":
                _route(x,a+b,r.randrange(12,34),r.randrange(1,11))
                if idx % 2 == 0 or r.random() < 0.45:
                    _route(x,a+"XY"+b,r.randrange(11,24),r.randrange(0,9))
        _route(x,"EA")
        link(x,"X->Y",r.randrange(14,26),r.randrange(2,13))
        for gpu in x[0]["gpus"].values():
            gpu.update(max_loaded_layers=r.choice([2,3]),kind=r.choice(("f","s")))
    elif family == "many_groups":
        # Multiple paths overlap in a shared first edge. Labelled groups
        # exercise both equal-rate aggregation and unequal-rate handling.
        rates = (5,5,5) if i % 2 else (q(9,2),q(19,4),q(r.randrange(17,26),5))
        x = _instance("AE",4,2,rates,(q(1,3),q(1,7),0))
        for path in ("AXE","AXYE","APE","AQRE"):
            _route(x,path,r.randrange(16,35),r.randrange(2,12))
        _route(x,"EA")
        if i % 5 == 0:
            _route(x,"EXYA")
    elif family == "sparse_kv":
        # A duplicate GPU site, KV-page rounding, sparse path menus,
        # type quotas, missing feedback and infeasible deployments.
        x = _instance("AABCE",6,3,(r.randrange(8,18),),(1,))
        for path in ("AE","AB","BE","AC","CE"):
            if path != "AC" or i % 3:
                _route(x,path,r.randrange(32,61),r.randrange(1,27))
        if i % 5:
            _route(x,"EA")
        for name, gpu in x[0]["gpus"].items():
            gpu.update(memory_bytes=r.randrange(25,51),kind=r.choice(("s","f")),
                       capacity_blocks_by_resident_layers={"1":4, "2":2, "3":r.choice([1,2])})
        if i % 4 == 0:
            x[0]["max_active_gpus_by_kind"] = {"f":1}
        if i % 7 == 0:
            x[0]["gpus"]["E_4"]["memory_bytes"] = 8
    elif family == "almost_equal":
        # U_AB = 3/5, U_AC = 3/5 +/- 1/(40*d); both compute-limited.
        # At equality even the final site-order tie break is observable.
        x = _instance("ABCE", 6, 3)
        _route(x,"AB",100,40)
        _route(x,"BE",71+i)
        d = r.randrange(10_000_001,999_999_999)
        _route(x,"AC",40,q(4*d+(i%3)-1,d))
        _route(x,"CE")
    else:
        raise KeyError(family)
    return x


def wire(spec,k,paths):
    return {"spec":spec,"cards":k,"paths":[[a,b,m] for (a,b),m in sorted(paths.items())]}


def make_suite():
    examples = {}
    for j, family in enumerate(FAMILIES):
        for i in range(REPLICATES):
            seed = SEED + j * 100 + i
            case = _case(family, i, Random(seed))
            ratios = set()
            for row in case[0]["links"].values():
                bg = row["background_bps"]
                bg = F(**bg) if isinstance(bg,dict) else F(bg)
                ratios.add(bg/row["capacity_bps"])
            if len(ratios)<2:
                raise ValueError("uniform utilization entered the nonuniform suite")
            examples[f"{family}/{seed}"] = case
    return examples
