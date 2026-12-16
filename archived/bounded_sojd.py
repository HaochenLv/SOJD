"""Exact two-objective deployment with lower bounds on each site order."""

from dataclasses import dataclass
from fractions import Fraction

from capacity_baseline import residual_network, rescore_offered_route
from optimized_joint import bounded_site_orders, pack, prepare_compute
from route_bounds import NetworkBounds
from throughput_floor import FloorRouter, TwoPathRouter, pair, rational, sustainable


@dataclass(frozen=True, slots=True)
class CapacityWitness:
    order: tuple
    compute: dict
    route: dict
    peak_bound: Fraction
    hops_bound: Fraction
    busy: Fraction

    def floor_key(self):
        return self.peak_bound, self.hops_bound, self.busy, self.order

    def plan(self, route):
        return {"sites": self.order, "compute": self.compute, "routing": route}


def _floor_optimum(spec, paths, factory, contenders, rate, statistics):
    """Search the throughput-optimal orders, where their capacity routes are feasible."""
    incumbent_key, incumbent = None, None
    for candidate in contenders:
        route = rescore_offered_route(spec, candidate.route)
        key = (rational(route["peak"]), rational(route["bit_hops"]),
               candidate.busy, candidate.order)
        if key[0] < candidate.peak_bound:
            raise ValueError("Offered load violates a certified peak lower bound")
        if incumbent_key is None or key < incumbent_key:
            incumbent_key, incumbent = key, candidate.plan(route)

    router = None
    for candidate in sorted(contenders, key=CapacityWitness.floor_key):
        if candidate.floor_key() >= incumbent_key:
            statistics["stage_two_bound_pruned"] += 1
            continue
        if router is None:
            router = FloorRouter(spec, paths, rate)
            if factory is not TwoPathRouter:
                router.enumeration_limit = 4096
        statistics["stage_two_route_calls"] += 1
        route = router.score(spec, candidate.order)
        if route["status"] != "OPTIMAL":
            raise ValueError(f"Throughput-optimal order lost its feasible route: {route['status']}")
        key = (rational(route["peak"]), rational(route["bit_hops"]),
               candidate.busy, candidate.order)
        if key < incumbent_key:
            incumbent_key, incumbent = key, candidate.plan(route)
    return incumbent, dict(router.statistics) if router is not None else {}


def solve_bounded(spec, cards, paths, factory, *, planner_factory=prepare_compute):
    """Maximize sustainable rate, then minimize peak, bit-hops and GPU busy exactly."""
    if type(cards) is not int or cards < 1:
        raise ValueError("Exact card count must be a positive integer")
    residual = residual_network(spec)
    background_ratios = {
        rational(row.get("background_bps", 0)) / rational(row["capacity_bps"])
        for row in spec["links"].values()
    }
    uniform = next(iter(background_ratios)) if len(background_ratios) == 1 else None
    bounds = NetworkBounds(spec, paths, factory)
    statistics = dict.fromkeys((
        "physical_site_orders", "pathless_orders", "stage_one_bound_pruned", "gpu_queries",
        "compute_infeasible_orders", "stage_one_busy_pruned", "stage_one_route_calls",
        "stage_one_unroutable_orders", "stage_two_rate_tied_orders", "stage_two_bound_pruned",
        "stage_two_route_calls",
    ), 0)
    ordered = []
    for order in bounded_site_orders(spec, cards):
        statistics["physical_site_orders"] += 1
        lower = bounds.for_order(order)
        if lower is None:
            statistics["pathless_orders"] += 1
            continue
        ordered.append((*lower, order))

    planner, router = None, None
    contenders, best_key, best_inverse = [], None, None
    for lower_residual, lower_peak, lower_hops, order in sorted(ordered):
        if best_inverse is not None and (
            lower_residual > best_inverse
            or (uniform is not None
                and (lower_residual, lower_residual, lower_hops, 0, order) >= best_key)
        ):
            statistics["stage_one_bound_pruned"] += 1
            continue

        if planner is None:
            planner = planner_factory(spec, cards)
        statistics["gpu_queries"] += 1
        compute = planner.lowest_busy_plan(order)
        if compute["status"] == "INFEASIBLE":
            statistics["compute_infeasible_orders"] += 1
            continue
        if compute["status"] != "OPTIMAL":
            raise ValueError(f"GPU planner returned no optimum: {compute['status']}")
        busy = max(rational(stage["busy_fraction"]) for stage in compute["stages"])
        inverse_bound = max(busy, lower_residual)
        # Equal capacities can still improve the final objective. For uniform
        # background all terms of the combined ranking have valid bounds.
        if best_inverse is not None and (
            inverse_bound > best_inverse
            or (uniform is not None
                and (inverse_bound, lower_residual, lower_hops, busy, order) >= best_key)
        ):
            statistics["stage_one_busy_pruned"] += 1
            continue

        if router is None:
            router = factory(residual, paths)
        statistics["stage_one_route_calls"] += 1
        route = router.score(residual, order)
        if route["status"] == "NO_PATH":
            statistics["stage_one_unroutable_orders"] += 1
            continue
        if route["status"] != "OPTIMAL":
            raise ValueError(f"Residual routing returned no optimum: {route['status']}")
        residual_peak, hops = rational(route["peak"]), rational(route["bit_hops"])
        if residual_peak < lower_residual or hops < lower_hops:
            raise ValueError("Route violates a certified lower bound")
        inverse = max(busy, residual_peak)
        candidate = CapacityWitness(order, compute, route, lower_peak, lower_hops, busy)

        if uniform is not None:
            # U = h + (1 - h)R for uniform per-link background ratio h.
            # One exact residual route therefore gives both routing optima.
            key = inverse, residual_peak, hops, busy, order
            if best_key is None or key < best_key:
                best_key, best_inverse, contenders = key, inverse, [candidate]
        elif best_inverse is None or inverse <= best_inverse:
            if best_inverse is None or inverse < best_inverse:
                contenders = []
                best_inverse = inverse
            contenders.append(candidate)

    diagnostics = {
        "statistics": statistics,
        "placement_statistics": dict(planner.statistics) if planner is not None else {},
        "bounds_statistics": dict(getattr(bounds, "statistics", {})),
        "stage_one_router_statistics": dict(router.statistics) if router is not None else {},
        "stage_two_router_statistics": {},
        "uniform_background_ratio": pair(uniform) if uniform is not None else None,
    }
    if not contenders:
        return pack(None, **diagnostics)

    rate = 1 / best_inverse
    if uniform is not None:
        candidate = contenders[0]
        route = rescore_offered_route(spec, candidate.route)
        if rational(route["peak"]) < candidate.peak_bound:
            raise ValueError("Offered load violates a certified peak lower bound")
        best = candidate.plan(route)
    else:
        statistics["stage_two_rate_tied_orders"] = len(contenders)
        best, diagnostics["stage_two_router_statistics"] = _floor_optimum(
            spec, paths, factory, contenders, rate, statistics,
        )
    result = pack(best, **diagnostics, loss_budget=pair(Fraction(0)),
                  reference_sustainable_multiplier=pair(rate), required_sustainable_multiplier=pair(rate))
    achieved = sustainable(result, spec)
    if rational(achieved) != rate:
        raise ValueError("Selected deployment does not preserve the proven maximum rate")
    return {**result, "selected_sustainable_multiplier": achieved}
