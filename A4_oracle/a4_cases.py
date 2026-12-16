"""Small, deterministic oracle fixtures. Rates in bit/s, memories in bytes."""

from copy import deepcopy
from fractions import Fraction
from itertools import permutations
import json
from pathlib import Path
from random import Random


def q(a, b=1):
    v = Fraction(a, b)
    return {"numerator": v.numerator, "denominator": v.denominator}


def _instance(devices="AE", layers=4, cards=2, loads=(20,), feedback=(0,)):
    gpus = {}
    for k, site in enumerate(devices):
        gpus[f"{site}_{k}"] = dict(site=site, kind="f", memory_bytes=1000,
            weights_bytes=[3] * layers, kv_bytes_per_token=[1] * layers,
            workspace_bytes=1, block_tokens=4, max_loaded_layers=layers)
    groups = {}
    for k, (a, f) in enumerate(zip(loads, feedback, strict=True)):
        groups[f"g{k}"] = dict(activation_bps=a, feedback_bps=f, resident_sequences=1,
            context_tokens=5, entry_sites=["A"], exit_sites=["E"],
            busy_per_layer_by_kind={"f": q(3, 10 * len(loads)), "s": q(2, 5 * len(loads))})
    return dict(num_layers=layers, gpus=gpus, links={}, groups=groups,
                max_active_gpus=cards, allow_overlap=False), cards, {}


def _route(case, nodes, capacity=100, background=0):
    spec, _, paths = case
    path = []
    for i, (a, b) in enumerate(zip(nodes, nodes[1:])):
        edge = f"{a}->{b}"
        if edge not in spec["links"]:
            spec["links"][edge] = dict(src=a, dst=b, capacity_bps=capacity if i == 0 else 100,
                                       background_bps=background if i == 0 else 0)
        path.append(edge)
    pair = (nodes[0], nodes[-1])
    paths[pair] = (*paths.get(pair, ()), tuple(path))


def _controlled():
    cases = {}
    x = _instance()
    _route(x, "APE", 100, 40)
    _route(x, "AQE", 40)
    # R(P)=1/3 < R(Q)=1/2, both below B=3/5. U(P)=3/5 > U(Q)=1/2.
    cases["two_paths_capacity_tie"] = x
    y = deepcopy(x)
    y[0]["links"]["A->Q"]["capacity_bps"] = 30
    # Lower U from Q would lose capacity, so P must be retained.
    cases["capacity_floor_binds"] = y
    y = deepcopy(x)
    y[0]["links"]["A->P"]["background_bps"] = 0
    cases["zero_background"] = y
    y = deepcopy(y)
    for link in y[0]["links"].values():
        link["background_bps"] = link["capacity_bps"] // 4
    cases["uniform_nonzero"] = y
    y = deepcopy(x)
    y[0]["links"]["X->Y"] = dict(src="X", dst="Y", capacity_bps=100, background_bps=95)
    cases["unused_background_peak"] = y
    x = _instance("ABCE", 6, 3)
    _route(x, "AB", 100, 40)
    _route(x, "BE")
    _route(x, "AC", 40)
    _route(x, "CE")
    # AB and AC achieve the same capacity, with different peak loads.
    cases["two_orders_capacity_tie"] = x
    y = deepcopy(x)
    y[0]["links"]["A->C"]["capacity_bps"] = 100
    y[0]["links"]["A->C"]["background_bps"] = 40
    cases["tie_all_four_objectives"] = y
    x = _instance("ABE", 6, 3)
    _route(x, "AXYB")
    _route(x, "BXYE")
    x[0]["links"]["X->Y"].update(capacity_bps=60, background_bps=10)
    cases["mandatory_edge_two_handoffs"] = x
    y = deepcopy(x)
    y[0]["links"]["X->Y"]["capacity_bps"] = 35
    cases["reference_overload_allowed"] = y
    y = deepcopy(x)
    del y[2]["B", "E"]
    cases["missing_forward_path"] = y
    y = deepcopy(x)
    y[0]["groups"]["g0"]["feedback_bps"] = 1
    cases["missing_feedback_path"] = y
    x = _instance("AABE", 6, 3, (9, 8, 3), (q(1,3), q(1,5), 0))
    _route(x, "APB", 100, 40)
    _route(x, "AQB", 40)
    _route(x, "BE")
    _route(x, "EA")
    cases["three_unequal_groups"] = x
    y = deepcopy(x)
    _route(y, "AE", 100, 40)
    # Force a local handoff inside A and heterogeneous widths.
    y[0]["gpus"]["A_0"].update(max_loaded_layers=1)
    y[0]["gpus"]["A_1"].update(kind="s", capacity_blocks_by_resident_layers={"1":6,"2":6,"3":5})
    y[0]["gpus"]["B_2"].update(memory_bytes=8)
    y[0]["groups"]["g2"]["busy_per_layer_by_kind"]["f"] = [q(1,10)]*5 + [q(1,20)]
    cases["kv_quota_and_local_handoff"] = y
    z = deepcopy(y)
    z[0]["max_active_gpus_by_kind"] = {"s":0}
    cases["no_feasible_kind_quota"] = z
    z = deepcopy(y)
    z[0]["gpus"]["A_1"]["capacity_blocks_by_resident_layers"] = {"1":5,"2":5,"3":5}
    cases["kv_pages_infeasible"] = z
    x = _instance("AE", 3, 2, (q(17,3),q(13,4)), (0,q(1,7)))
    _route(x, "AE", 27, 9)
    _route(x, "AXYE", 52, 22)
    _route(x, "EA")
    _route(x, "EXA", 22, 0)
    cases["feedback_competes_for_link"] = x
    # Sharing the activation edge X->Y on the second feedback option.
    _route(x, "EXYA")
    return cases


def _sample(seed):
    """Layer-specific loads, shared paths, asymmetric background, optional sites."""
    r = Random(seed)
    L, K = r.choice([5, 6, 7]), r.choice([3, 4])
    x = _instance("AABCE", L, K, (q(r.randrange(5, 18), 2), q(r.randrange(3, 15), 3)), (1, q(1, 2)))
    spec = x[0]
    for i, card in enumerate(spec["gpus"].values()):
        card.update(kind="s" if i % 2 else "f", weights_bytes=[r.randrange(3,9) for _ in range(L)],
                    memory_bytes=r.randrange(46, 108), max_loaded_layers=r.choice([2, 3, 4]))
    for g in spec["groups"].values():
        g["busy_per_layer_by_kind"] = {
            "f": [q(r.randrange(4, 12),100) for _ in range(L)],
            "s": [q(r.randrange(6, 17),100) for _ in range(L)]}
    for a,b in permutations("ABCE", 2):
        if (a != "E" and b != "A") or (a,b)==("E","A"):
            _route(x, a+b, r.randrange(17,75), r.randrange(0,16))
            if r.random() < 0.70:
                _route(x, a+"XY"+b, r.randrange(21, 72), r.randrange(0,20))
    if "X->Y" in spec["links"]:
        spec["links"]["X->Y"].update(capacity_bps=r.randrange(14, 50),background_bps=r.randrange(1,12))
    if seed % 3 == 0:
        spec["max_active_gpus_by_kind"] = {"s":1}
    return x


def make_cases():
    fixtures = _controlled()
    for seed in range(16):
        fixtures[f"seed_{seed:02d}"] = _sample(seed)
    return fixtures


def archive_cases(root):
    """Independently construct all directed simple paths on 26 archived graphs."""
    cases = {}
    source = Path(root) / "joint_enum_benchmark_20261119" / "CASES.json"
    for name, row in json.loads(source.read_bytes()).items():
        spec = row["spec"]
        sites = sorted({g["site"] for g in spec["gpus"].values()})
        def paths(a, b, visited=()):
            if a == b:
                yield ()
            else:
                for edge, link in sorted(spec["links"].items()):
                    if link["src"] == a and link["dst"] not in (*visited, a):
                        for suffix in paths(link["dst"], b, (*visited, a)):
                            yield (edge, *suffix)
        catalog = {}
        for a,b in permutations(sites,2):
            menu = tuple(paths(a,b))
            if menu:
                catalog[a,b] = menu
        cases[name] = spec, row["exact_cards"], catalog
    return cases
