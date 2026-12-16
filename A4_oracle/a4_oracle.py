"""Independent small-instance and witness checks for the SOJD deployment model.

Only the Python standard library is used. A supplied solver is called *after*
the reference is computed. The objective tuple is (multiplier, U, Phi, B);
only its first component is maximized. Inputs use zero-based half-open cuts.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations, groupby, pairwise, permutations, product
from math import comb, perm, prod


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _q(x):
    if isinstance(x, dict):
        return F(x["numerator"], x["denominator"])
    return F(str(x)) if isinstance(x, float) else F(x)


def _ledger(spec):
    capacities, backgrounds = {}, {}
    for edge, data in spec["links"].items():
        capacities[edge] = _q(data["capacity_bps"])
        backgrounds[edge] = _q(data.get("background_bps", 0))
        _require(0 <= backgrounds[edge] < capacities[edge], f"bad link {edge}")
    return capacities, backgrounds


def _check_path(spec, source, dest, path):
    cursor = source
    _require(path and len(set(path)) == len(path), f"empty or repeated edge {path}")
    for edge in path:
        link = spec["links"].get(edge)
        _require(link and link["src"] == cursor, f"disconnected edge {edge}, expected {cursor}")
        cursor = link["dst"]
    _require(cursor == dest, f"route terminates at {cursor}, expected {dest}")


def _stage(spec, gpu_name, left, right):
    """Directly evaluate the layer interval from the raw per-layer fields."""
    gpu = spec["gpus"][gpu_name]
    width = right - left
    if not (0 <= left < right <= spec["num_layers"]) or width > gpu.get("max_loaded_layers", spec["num_layers"]):
        return None
    weights = sum(gpu["weights_bytes"][left:right])
    page = gpu["block_tokens"]
    size = page * sum(gpu["kv_bytes_per_token"][left:right])
    n_pages, busy = 0, F()
    for g in spec["groups"].values():
        n_pages += g["resident_sequences"] * -(-g["context_tokens"] // page)
        profile = g["busy_per_layer_by_kind"].get(gpu["kind"])
        if profile is None:
            return None
        if isinstance(profile, (list, tuple)):
            _require(len(profile) == spec["num_layers"], "per-layer profile size")
            busy += sum(_q(x) for x in profile[left:right])
        else:
            busy += width * _q(profile)
    workspace, capacity = gpu["workspace_bytes"], gpu["memory_bytes"]
    if (menu := gpu.get("capacity_blocks_by_resident_layers")) is not None:
        limit = menu.get(width, menu.get(str(width)))
        if limit is None or (size > 0 and n_pages > limit):
            return None
        workspace = max(workspace, capacity - weights - limit * size)
    total = workspace + weights + size * n_pages
    if busy > 1 or total > capacity:
        return None
    return dict(site=gpu["site"], kind=gpu["kind"], weight_bytes=weights,
                workspace_bytes=workspace, kv_bytes=size * n_pages,
                total_memory_bytes=total, memory_capacity_bytes=capacity, busy_fraction=busy)


def _order(spec, devices):
    gpus = spec["gpus"]
    if len(devices) > spec.get("max_active_gpus", len(gpus)):
        return None
    if any(d not in gpus for d in devices) or len(set(devices)) != len(devices):
        return None
    counts = Counter(gpus[d]["kind"] for d in devices)
    if any(counts[k] > limit for k, limit in spec.get("max_active_gpus_by_kind", {}).items()):
        return None
    sites = tuple(k for k, _ in groupby(gpus[d]["site"] for d in devices))
    if len(sites) != len(set(sites)):
        return None
    for g in spec["groups"].values():
        if sites[0] not in g.get("entry_sites", sites) or sites[-1] not in g.get("exit_sites", sites):
            return None
    return sites


def _messages(spec, order):
    for key, group in spec["groups"].items():
        rate = _q(group["activation_bps"])
        feedback = _q(group.get("feedback_bps", 0))
        _require(min(rate, feedback) >= 0, "negative traffic")
        if rate:
            for a, b in pairwise(order):
                yield key, a, b, "activation", rate
        if feedback and order[0] != order[-1]:
            yield key, order[-1], order[0], "feedback", feedback


def verify_solution(spec, cards, paths, result):
    """Rebuild a solver witness, including every link ledger entry. No search.

    Accepts the result from solve_bounded or solve_prefix. This validates
    feasibility and objective values for a concrete plan, not optimality.
    """
    _require(result["status"] == "OPTIMAL", "expected a solution with a witness")
    witness = result["witness"]
    compute, route = witness["compute"], witness["routing"]
    _require(compute["status"] == route["status"] == "OPTIMAL", "subproblem status")
    stages = compute["stages"]
    _require(len(stages) == cards == compute["card_count"] and cards > 0, "GPU count")
    order = _order(spec, tuple(row["gpu"] for row in stages))
    _require(order is not None and order == tuple(witness["sites"]), "invalid GPU or site order")
    position, busy = 0, F()
    for row in stages:
        _require(row["start"] == position, "gap or overlap in layer partition")
        stage = _stage(spec, row["gpu"], position, row["stop"])
        _require(stage is not None, f"infeasible stage at layer {position}")
        for k, v in stage.items():
            actual = _q(row[k]) if k == "busy_fraction" else row[k]
            _require(actual == v, f"incorrect GPU receipt {row['gpu']} {k}")
        _require(row.get("interval", f"{position}:{row['stop']}") == f"{position}:{row['stop']}", "interval")
        busy = max(busy, stage["busy_fraction"])
        position = row["stop"]
    _require(position == spec["num_layers"], "model not fully covered")
    _require(busy > 0, "positive compute demand required")
    caps, bg = _ledger(spec)
    transfers = route["group_transfers"]
    _require(set(transfers) == set(spec["groups"]), "wrong request groups")
    required = Counter(_messages(spec, order))
    carried = Counter()
    for key, messages in transfers.items():
        for msg in messages:
            a, b, path, rate = msg["src"], msg["dst"], tuple(msg["route"]), _q(msg["bps"])
            identity = (key, a, b, msg["phase"], rate)
            _require(required[identity] > 0, f"unexpected or split transfer {identity}")
            required[identity] -= 1
            _require(path in map(tuple, paths.get((a, b), ())), f"path outside catalog {a}->{b}")
            _check_path(spec, a, b, path)
            for edge in path:
                carried[edge] += rate
    _require(not +required, "missing transfer")
    _require(set(route["per_edge"]) == set(caps), "missing or surplus physical links")
    loads, residual = {}, F()
    for edge, c in caps.items():
        q, b = carried[edge], bg[edge]
        loads[edge] = (b + q) / c
        residual = max(residual, q / (c - b))
        receipt = route["per_edge"][edge]
        for label in ("src", "dst"):
            _require(receipt[label] == spec["links"][edge][label], f"{edge} {label}")
        for label, value in dict(inference_bps=q, background_bps=b, total_bps=q+b,
                                 utilization=loads[edge], capacity_bps=c).items():
            _require(_q(receipt[label]) == value, f"incorrect {label} for {edge}")
    peak = max(loads.values(), default=F())
    bit_hops = sum(carried.values(), F())
    gamma = F(1) / max(busy, residual)
    _require(set(route["hottest_edges"]) == {e for e in caps if loads[e] == peak}, "peak links")
    _require(_q(route["peak"]) == _q(result["peak"]) == peak, "peak mismatch")
    _require(_q(route["bit_hops"]) == _q(result["bit_hops"]) == bit_hops, "bit-hop mismatch")
    _require(_q(result["max_gpu_busy"]) == busy, "busy mismatch")
    for key in ("selected_sustainable_multiplier", "reference_sustainable_multiplier",
                "required_sustainable_multiplier"):
        if key in result:
            _require(_q(result[key]) == gamma, f"{key} mismatch")
    return gamma, peak, bit_hops, busy


def enumerate_exact(spec, cards, paths, *, limit=2_000_000):
    """Enumerate physical GPU permutations × cut vectors × labelled routes.

    This intentionally does not collapse equal GPUs, equal request rates,
    or candidate orders. The small-case cap is a guard against accidental use
    on large instances. Hitting the cap raises, without returning a result.
    """
    _require(type(cards) is int and cards > 0, "positive integer K required")
    L, n = spec["num_layers"], len(spec["gpus"])
    _require(not spec.get("allow_overlap", False), "overlapping layers unsupported")
    _require(perm(n, cards) * comb(L-1, cards-1) <= limit, "too large for a physical oracle")
    if cards > L or cards > n:
        return {"objectives": None, "counts": {}, "best_by_order": {}, "best_plan": None}
    cap, bg = _ledger(spec)
    for (a, b), menu in paths.items():
        for path in menu:
            _check_path(spec, a, b, path)
    counts, best_by_order = Counter(), {}
    best_key = best_plan = None
    stage_cache = {}
    for devices in permutations(sorted(spec["gpus"]), cards):
        counts["physical_gpu_permutations"] += 1
        order = _order(spec, devices)
        if order is None:
            continue
        counts["permitted_gpu_permutations"] += 1
        messages = tuple(_messages(spec, order))
        menus = [paths.get((a, b), ()) for _, a, b, _, _ in messages]
        choices = prod(map(len, menus))
        for cuts in combinations(range(1, L), cards - 1):
            counts["cut_gpu_pairs"] += 1
            stages = []
            for name, (left, right) in zip(devices, pairwise((0, *cuts, L)), strict=True):
                key = name, left, right
                if key not in stage_cache:
                    stage_cache[key] = _stage(spec, *key)
                stages.append(stage_cache[key])
            if None in stages:
                continue
            counts["feasible_compute_plans"] += 1
            busy = max(stage["busy_fraction"] for stage in stages)
            _require(busy > 0, "positive compute demand required")
            _require(counts["joint_plans"] + choices <= limit, "too many labelled joint plans")
            for selected in product(*menus):
                counts["joint_plans"] += 1
                flow = defaultdict(int)
                hops = F()
                for msg, path in zip(messages, selected, strict=True):
                    hops += msg[-1] * len(path)
                    for edge in path:
                        flow[edge] += msg[-1]
                # Directly minimize all physical resource limits, rather than
                # reusing the optimizer's residual-graph transformation.
                gamma = F(1) / busy
                for edge, traffic in flow.items():
                    gamma = min(gamma, (cap[edge] - bg[edge]) / traffic)
                peak = max(((bg[e] + flow.get(e, 0)) / cap[e] for e in cap), default=F())
                key = (-gamma, peak, hops, busy)
                if order not in best_by_order or key < best_by_order[order]:
                    best_by_order[order] = key
                if best_key is None or key < best_key:
                    best_key = key
                    best_plan = dict(devices=devices, cuts=cuts, sites=order, routes=selected)
    def answer(k):
        return (-k[0], *k[1:]) if k is not None else None
    counts["routable_orders"] = len(best_by_order)
    return {"objectives": answer(best_key), "counts": dict(counts),
            "best_by_order": {s: answer(k) for s, k in best_by_order.items()}, "best_plan": best_plan}


def run_checks(solver, factory, cases=None):
    """Check exact statuses, all four objectives and feasibility of each witness."""
    if cases is None:
        cases = make_cases()
    rows = {}
    for name, inputs in cases.items():
        oracle = enumerate_exact(*inputs)
        expected = oracle["objectives"]
        result = solver(*deepcopy(inputs), factory)
        status = "INFEASIBLE" if expected is None else "OPTIMAL"
        _require(result["status"] == status, f"{name}: {result['status']} vs {status}")
        if expected is None:
            _require(result.get("witness") is None, f"{name}: unexpected deployment")
            actual = None
        else:
            actual = verify_solution(*inputs, result)
            _require(actual == expected, f"{name}: {actual} vs {expected}")
        orders = oracle["best_by_order"]
        tied = [q for q in orders.values() if expected and q[0] == expected[0]]
        rows[name] = dict(status=status, objectives=actual, counts=oracle["counts"],
                          tied_capacity_orders=len(tied),
                          distinct_peaks_at_tied_capacity=len({q[1] for q in tied}),
                          selected_order=tuple(result["witness"]["sites"]) if expected else None,
                          stage_two_calls=result.get("statistics", {}).get("stage_two_route_calls", 0))
    return rows


def make_cases():
    from a4_cases import make_cases as build
    return build()
