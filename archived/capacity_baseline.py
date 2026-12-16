"""Helix-inspired max sustainable rate on one nonoverlapping pipeline.

The objective follows source-flow maximization in Helix (ASPLOS 2025,
https://doi.org/10.1145/3669940.3707215). The matched comparison retains the
shared model's fixed GPU count, one compute order and indivisible route groups.
It uses the same profiled GPU work, physical path catalog and edge accounting as
the other arms. It does not execute Helix or its per-request pipeline scheduler.
"""

from fractions import Fraction

from optimized_joint import bounded_site_orders, pack, prepare_compute


def rational(value):
    return Fraction(**value) if isinstance(value, dict) else Fraction(str(value))


def stored(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def residual_network(spec):
    """Give the capacity optimizer the physical headroom left by background."""
    links = {}
    for edge, link in spec["links"].items():
        capacity = rational(link["capacity_bps"])
        background = rational(link.get("background_bps", 0))
        if not 0 <= background < capacity:
            raise ValueError(f"Capacity comparison requires positive residual bandwidth on {edge}")
        links[edge] = {**link, "capacity_bps": stored(capacity - background), "background_bps": 0}
    return {**spec, "links": links}


def rescore_offered_route(spec, residual_route):
    """Keep the selected paths and restore the original capacity/background ledger."""
    loads, per_edge = {}, {}
    for edge, link in spec["links"].items():
        inference = rational(residual_route["per_edge"][edge]["inference_bps"])
        capacity = rational(link["capacity_bps"])
        background = rational(link.get("background_bps", 0))
        total = inference + background
        loads[edge] = total / capacity
        per_edge[edge] = {
            "src": link["src"],
            "dst": link["dst"],
            "capacity_bps": stored(capacity),
            "background_bps": stored(background),
            "inference_bps": stored(inference),
            "total_bps": stored(total),
            "utilization": stored(loads[edge]),
        }
    peak = max(loads.values(), default=Fraction())
    return {
        **residual_route,
        "per_edge": per_edge,
        "peak": stored(peak),
        "hottest_edges": sorted(edge for edge, load in loads.items() if load == peak),
    }


def solve_capacity_first(spec, cards, paths, router_factory):
    """Maximize the estimated sustainable multiplier of the offered workload.

    On a fixed site order, the GPU DP minimizes busiest GPU work B. The common
    exact router minimizes residual utilization R = max_e Q_e / (C_e - b_e).
    Both use the original offered rate to compute work, which scales linearly.
    The supported multiplier is 1/max(B,R). Minimize (max(B,R), B, R, Phi,
    sites) to define all inter-order ties. The returned witness is scored at the
    original offered rate and retains the capacity optimizer's chosen paths.
    """
    if type(cards) is not int or cards < 1:
        raise ValueError("Exact card count must be a positive integer")

    residual = residual_network(spec)
    router = router_factory(residual, paths)
    planner = prepare_compute(spec, cards)
    orders = tuple(bounded_site_orders(spec, cards))
    statistics = {"physical_site_orders": len(orders), "route_calls": 0,
                  "routable_feasible_site_orders": 0}
    best_key, best = None, None

    for sites in orders:
        compute = planner.lowest_busy_plan(sites)
        if compute["status"] == "INFEASIBLE":
            continue
        if compute["status"] != "OPTIMAL":
            raise ValueError(f"GPU planner returned no optimum: {compute['status']}")
        busy = max(rational(stage["busy_fraction"]) for stage in compute["stages"])

        statistics["route_calls"] += 1
        route = router.score(residual, sites)
        if route["status"] == "NO_PATH":
            continue
        if route["status"] != "OPTIMAL":
            raise ValueError(f"Router returned no optimum: {route['status']}")
        statistics["routable_feasible_site_orders"] += 1

        residual_peak, hops = rational(route["peak"]), rational(route["bit_hops"])
        key = (max(busy, residual_peak), busy, residual_peak, hops, sites)
        if best_key is None or key < best_key:
            best_key = key
            best = {"sites": sites, "compute": compute, "routing": route}

    diagnostics = {"statistics": {**statistics, **planner.statistics},
                   "router_statistics": dict(router.statistics)}
    if best is None:
        return pack(None, **diagnostics)

    inverse_capacity, busy, residual_peak, _, _ = best_key
    best["routing"] = rescore_offered_route(spec, best["routing"])
    return pack(
        best,
        **diagnostics,
        capacity_multiplier=stored(1 / inverse_capacity) if inverse_capacity else None,
        inverse_capacity_multiplier=stored(inverse_capacity),
        capacity_gpu_busy=stored(busy),
        capacity_residual_peak=stored(residual_peak),
    )
