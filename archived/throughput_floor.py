"""Minimize physical peak with a fixed estimated sustainable-throughput floor."""
from collections import defaultdict
from fractions import Fraction
from math import lcm

from run_external_wan import TwoPathRouter, pair, rational, rank, sustainable
from capacity_baseline import solve_capacity_first
from counted_router import _compositions
from folded_routing import SAFE_CP_LIMIT, cp_model
from optimized_joint import bounded_site_orders, pack, prepare_compute



class RateInfeasible(Exception):
    """The current compute order has no routing witness at the rate floor."""


class FloorRouter(TwoPathRouter):
    """Keep the counted router's exact ratio arithmetic and physical witnesses."""

    def __init__(self, spec, paths, required):
        super().__init__(spec, paths)
        self._rate = required
        self._total_bps_cap = {
            edge: background + (self.capacity[edge] - background) / required
            for edge, background in self.background.items()
        }

    def score(self, spec, sites):
        try:
            route = super().score(spec, sites)
        except RateInfeasible:
            return {"status": "RATE_INFEASIBLE"}
        if route["status"] == "OPTIMAL" and any(
                rational(row["total_bps"]) > self._total_bps_cap[edge]
                for edge, row in route["per_edge"].items()):
            return {"status": "RATE_INFEASIBLE"}
        return route

    def _optimize(self, pending, variable_base, floor):
        # Match CountedRouter's integer scale for the physical-peak objective.
        capacities = self.capacity
        scale = lcm(floor.denominator, *((load / capacities[edge]).denominator
                                        for edge, load in variable_base),
                    *((rate / capacities[edge]).denominator
                      for rate, options in pending for option in options for edge in option))
        self._scaled_caps = [
            int(scale * self._total_bps_cap[edge] / capacities[edge])
            for edge, _ in variable_base
        ]
        if any(int(scale * bps / capacities[edge]) > cap
               for (edge, bps), cap in zip(variable_base, self._scaled_caps, strict=True)):
            raise RateInfeasible()
        return super()._optimize(pending, variable_base, floor)

    def _enumerate(self, rows, base, floor):
        caps = self._scaled_caps
        best, winner = None, None
        assignments = []
        for total, options, hops in rows:
            variants = []
            for counts in _compositions(total, len(options)):
                changes = defaultdict(int)
                cost = 0
                for count, option, hop in zip(counts, options, hops, strict=True):
                    if count:
                        cost += count * hop
                        for edge, coefficient in option:
                            changes[edge] += count * coefficient
                variants.append((counts, tuple(changes.items()), cost))
            assignments.append(variants)
        partial = []

        def visit(group, hops):
            nonlocal best, winner
            if group == len(rows):
                self.statistics["enumerated_count_assignments"] += 1
                objective = max(floor, *base), hops
                if best is None or objective < best:
                    best, winner = objective, tuple(partial)
                return
            for counts, changes, hop_cost in assignments[group]:
                if any(base[edge] + coefficient > caps[edge] for edge, coefficient in changes):
                    continue
                if best is not None and any(base[edge] + coefficient > best[0]
                                            for edge, coefficient in changes):
                    continue
                for edge, coefficient in changes:
                    base[edge] += coefficient
                partial.append(counts)
                visit(group + 1, hops + hop_cost)
                partial.pop()
                for edge, coefficient in changes:
                    base[edge] -= coefficient

        visit(0, 0)
        if best is None:
            raise RateInfeasible()
        return *best, winner

    def _solve_counts(self, rows, base, floor, constant_hops):
        model = cp_model.CpModel()
        counts, terms = [], defaultdict(list)
        upper = list(base)
        for group, (multiplicity, options, _) in enumerate(rows):
            indicators = tuple(model.new_int_var(0, multiplicity, f"count[{group},{option}]")
                               for option in range(len(options)))
            model.add(sum(indicators) == multiplicity)
            counts.append(indicators)
            incidence = defaultdict(list)
            coefficients = {}
            for count, option in zip(indicators, options, strict=True):
                for edge, coefficient in option:
                    incidence[edge].append(count)
                    coefficients[edge] = coefficient
            for edge, included in incidence.items():
                if len(included) == 1:
                    used = included[0]
                else:
                    used = model.new_int_var(0, multiplicity, f"edge_count[{group},{edge}]")
                    model.add(used == sum(included))
                terms[edge].append(coefficients[edge] * used)
                upper[edge] += multiplicity * coefficients[edge]
        if max(floor, *upper) > SAFE_CP_LIMIT:
            raise OverflowError("Exact throughput-floor network coefficients exceed CP-SAT range")
        peak = model.new_int_var(max(floor, *base), max(floor, *upper), "peak")
        for edge, additions in terms.items():
            load = base[edge] + sum(additions)
            model.add(load <= peak)
            if self._scaled_caps[edge] < upper[edge]:
                model.add(load <= self._scaled_caps[edge])
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        model.minimize(peak)
        self.statistics["solver_cp_calls"] += 1
        status = solver.solve(model)
        if status == cp_model.INFEASIBLE:
            raise RateInfeasible()
        if status != cp_model.OPTIMAL:
            raise RuntimeError(f"Exact throughput-floor solve was {solver.status_name(status)}. {model.validate()}")
        best_peak = solver.value(peak)
        if not constant_hops:
            if sum(multiplicity * sum(hops) for multiplicity, _, hops in rows) > SAFE_CP_LIMIT:
                raise OverflowError("Exact throughput-floor hop coefficients exceed CP-SAT range")
            model.add(peak == best_peak)
            model.minimize(sum(hop * count for (_, _, hops), row in zip(rows, counts, strict=True)
                               for hop, count in zip(hops, row, strict=True)))
            self._solve(model, solver)
        values = tuple(tuple(solver.value(count) for count in row) for row in counts)
        hops = sum(hop * count for (_, _, costs), row in zip(rows, values, strict=True)
                   for hop, count in zip(costs, row, strict=True))
        return best_peak, hops, values


def solve_throughput_floor(spec, cards, paths, *, loss=Fraction(1, 20),
                           reference_plan=None, router_factory=TwoPathRouter, peak_plan=None,
                           _prepared_compute=None):
    """Optimize old SOJD's lexicographic objectives subject to an exact rate floor.

    Rate is measured as a multiplier of the offered fixed-mix workload. The
    caller may reuse exact maximum-rate or old SOJD witnesses for this same
    case. Only routing and compute jointly satisfying the floor qualify.
    """
    loss = rational(loss)
    if not 0 <= loss < 1:
        raise ValueError("The tolerated rate loss must belong to [0, 1)")
    if reference_plan is None:
        reference_plan = solve_capacity_first(spec, cards, paths, router_factory)
    if reference_plan["status"] != "OPTIMAL":
        return pack(None, loss_budget=pair(loss), capacity_reference_status=reference_plan["status"])
    reference = rational(reference_plan["capacity_multiplier"])
    if reference <= 0 or rational(sustainable(reference_plan, spec)) != reference:
        raise ValueError("The exact reference capacity witness is inconsistent")
    required = (1 - loss) * reference
    extra = {"required_sustainable_multiplier": pair(required),
             "reference_sustainable_multiplier": pair(reference), "loss_budget": pair(loss)}
    if peak_plan is not None and peak_plan["status"] == "OPTIMAL":
        achieved = sustainable(peak_plan, spec)
        if rational(achieved) >= required:
            return pack(peak_plan["witness"], **extra, reused_global_peak_optimum=True,
                        selected_sustainable_multiplier=achieved)

    compute = prepare_compute(spec, cards) if _prepared_compute is None else _prepared_compute
    router = FloorRouter(spec, paths, required)
    if router_factory is not TwoPathRouter:
        router.enumeration_limit = 4096
    winner = reference_plan["witness"]
    best_key = (*rank(reference_plan), tuple(winner["sites"]))
    surviving_orders = 0
    for sites in bounded_site_orders(spec, cards):
        compute_result = compute.lowest_busy_plan(sites)
        if compute_result["status"] == "INFEASIBLE":
            continue
        if compute_result["status"] != "OPTIMAL":
            raise ValueError("The GPU planner did not prove the fixed-order minimum busy result")
        busy = max(rational(row["busy_fraction"]) for row in compute_result["stages"])
        if busy * required > 1:
            continue
        route = router.score(spec, sites)
        if route["status"] in ("NO_PATH", "RATE_INFEASIBLE"):
            continue
        if route["status"] != "OPTIMAL":
            raise ValueError("The routing planner did not prove the fixed-order throughput-constrained optimum")
        surviving_orders += 1
        objective = (rational(route["peak"]), rational(route["bit_hops"]), busy, tuple(sites))
        if objective < best_key:
            best_key = objective
            winner = {"sites": sites, "compute": compute_result, "routing": route}
    if not surviving_orders:
        raise ValueError("No constrained order reproduced the feasible exact throughput witness")
    result = pack(winner, **extra, reused_global_peak_optimum=False, rate_feasible_orders=surviving_orders,
                  router_statistics=dict(router.statistics))
    achieved = sustainable(result, spec)
    if not required <= rational(achieved) <= reference:
        raise ValueError("The chosen deployment missed its rate floor or exceeded verified maximum")
    return {**result, "selected_sustainable_multiplier": achieved}
