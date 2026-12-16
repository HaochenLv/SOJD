"""SOJD with exact best-first pruning of partial site orders."""

from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from math import perm
from time import perf_counter_ns
from bounded_sojd import (NetworkBounds, pack, pair, prepare_compute, rational,
                          residual_network, rescore_offered_route, solve_bounded, sustainable)


ZERO = Fraction()
ENTRY = "A"
EXIT = "E"


class PrefixBounds(NetworkBounds):
    """Reuse isolated-handoff bounds and accumulate only committed traffic."""

    def __init__(self, spec, paths, factory, sites, max_hops):
        super().__init__(spec, paths, factory)
        self.legs = {(source, target): self.leg(source, target, "activation")
                     for source in sites if source != EXIT
                     for target in sites if target not in (ENTRY, source)}
        # For an admissible suffix bound, allow revisits and minimize the two
        # metrics separately. EXIT is absorbing and only finishes the suffix.
        self.suffix = [{EXIT: (ZERO, ZERO)}]
        for _ in range(max_hops):
            prior = self.suffix[-1]
            level = {}
            for source in sites:
                choices = []
                for target, (suffix_r, suffix_hops) in prior.items():
                    leg = self.legs.get((source, target))
                    if leg is not None:
                        choices.append((max(leg[0], suffix_r), leg[2] + suffix_hops))
                if choices:
                    level[source] = (min(r for r, _ in choices), min(h for _, h in choices))
            self.suffix.append(level)

    def leg(self, source, target, phase):
        if not self.integer_classes[phase]:
            return ZERO, self.background_peak, ZERO, {}
        return self._handoff(source, target, phase)

    def extend(self, state, leg):
        r, hops, loads = state
        leg_r, _, leg_hops, mandatory = leg
        r = max(r, leg_r)
        if mandatory:
            loads = loads.copy()
            for edge, bps in mandatory.items():
                loads[edge] = loads.get(edge, ZERO) + bps
                r = max(r, loads[edge] / self.residual[edge])
        return r, hops + leg_hops, loads

    def suffix_lower(self, current, min_hops, max_hops):
        options = [self.suffix[count][current] for count in range(min_hops, max_hops + 1)
                   if current in self.suffix[count]]
        if not options:
            return None
        return min(r for r, _ in options), min(h for _, h in options)


def layout(spec, cards):
    endpoints = {(tuple(row["entry_sites"]), tuple(row["exit_sites"]))
                 for row in spec["groups"].values()}
    if endpoints != {((ENTRY,), (EXIT,))}:
        raise ValueError("SOJD fixes compute entry at A and exit at E")
    counts = Counter(row["site"] for row in spec["gpus"].values())
    cap = min(spec["num_layers"], len(spec["gpus"]), spec.get("max_active_gpus", len(spec["gpus"])))
    if not {ENTRY, EXIT}.issubset(counts) or not 2 <= cards <= cap:
        return counts, -1
    return counts, min(len(counts) - 2, cards - 2)


def solve_prefix(spec, cards, paths, factory, *, progress=None):
    """Return the exact SOJD result using prefix bounds for uniform background."""
    started = perf_counter_ns()
    if type(cards) is not int or cards < 1:
        raise ValueError("Exact card count must be a positive integer")
    ratios = {rational(row.get("background_bps", 0)) / rational(row["capacity_bps"])
              for row in spec["links"].values()}
    if len(ratios) != 1:
        return solve_bounded(spec, cards, paths, factory)
    uniform, = ratios
    counts, max_middle = layout(spec, cards)
    if max_middle < 0:
        return pack(None)
    middle = tuple(sorted(set(counts) - {ENTRY, EXIT}))

    timing = dict.fromkeys(("initialization_ns", "bounds_ns", "gpu_ns", "routing_ns",
                            "queue_ns", "finalization_ns", "total_ns"), 0)
    statistics = dict.fromkeys(("nominal_site_orders", "prefixes_expanded", "prefixes_generated",
                                 "generated_bound_pruned", "queued_branches_cut",
                                 "complete_orders_generated", "complete_orders_checked", "gpu_queries",
                                 "compute_infeasible_orders", "stage_one_busy_pruned",
                                 "stage_one_route_calls", "stage_one_unroutable_orders",
                                 "peak_queue_size"), 0)
    statistics["nominal_site_orders"] = sum(perm(len(middle), k) for k in range(max_middle + 1))
    queue, best, best_key = [], None, None
    last_checkpoint = started
    planner = router = None

    def report(phase, *, force=False):
        nonlocal last_checkpoint
        now = perf_counter_ns()
        if progress is not None and (force or now - last_checkpoint >= 2_000_000_000):
            progress({"phase": phase, "elapsed_ns": now - started,
                      "statistics": dict(statistics), "timing_ns": dict(timing),
                      "router_statistics": dict(router.statistics) if router is not None else {}})
            last_checkpoint = now

    report("prepare", force=True)
    residual = residual_network(spec)
    timing["initialization_ns"] = perf_counter_ns() - started
    begin = perf_counter_ns()
    bounds = PrefixBounds(spec, paths, factory, (*middle, ENTRY, EXIT), max_middle + 1)
    feedback = bounds.leg(EXIT, ENTRY, "feedback")
    timing["bounds_ns"] = perf_counter_ns() - begin

    def push(order, state, remaining, card_capacity, suffix):
        lower_r, lower_hops, _ = state
        if suffix is not None:
            lower_r = max(lower_r, suffix[0])
            lower_hops += suffix[1]
        # A proper tuple prefix is lexicographically below each of its completions.
        key = (lower_r, lower_r, lower_hops, ZERO, order)
        if best_key is not None and key >= best_key:
            statistics["generated_bound_pruned"] += 1
            return
        start_push = perf_counter_ns()
        heappush(queue, (key, state, remaining, card_capacity))
        timing["queue_ns"] += perf_counter_ns() - start_push
        statistics["peak_queue_size"] = max(statistics["peak_queue_size"], len(queue))

    def push_prefix(order, state, remaining, card_capacity):
        statistics["prefixes_generated"] += 1
        max_extra_sites = min(len(remaining), max_middle - (len(order) - 1))
        deficit = cards - card_capacity
        min_extra_sites = 0
        if deficit > 0:
            for count in sorted((counts[s] for s in remaining), reverse=True)[:max_extra_sites]:
                deficit -= count
                min_extra_sites += 1
                if deficit <= 0:
                    break
            if deficit > 0:
                return
        suffix = bounds.suffix_lower(order[-1], min_extra_sites + 1, max_extra_sites + 1)
        if suffix is not None:
            push(order, state, remaining, card_capacity, suffix)

    if feedback is not None:
        begin = perf_counter_ns()
        push_prefix((ENTRY,), bounds.extend((ZERO, ZERO, {}), feedback), middle,
                    counts[ENTRY] + counts[EXIT])
        timing["bounds_ns"] += perf_counter_ns() - begin - timing["queue_ns"]

    report("search", force=True)
    while queue:
        if best_key is not None and queue[0][0] >= best_key:
            statistics["queued_branches_cut"] = len(queue)
            break
        begin = perf_counter_ns()
        key, state, remaining, card_capacity = heappop(queue)
        timing["queue_ns"] += perf_counter_ns() - begin
        lower_r, _, lower_hops, _, order = key
        report("search")
        if order[-1] != EXIT:
            statistics["prefixes_expanded"] += 1
            begin = perf_counter_ns()
            queue_before = timing["queue_ns"]
            final_leg = bounds.legs.get((order[-1], EXIT))
            if final_leg is not None and card_capacity >= cards:
                statistics["complete_orders_generated"] += 1
                push((*order, EXIT), bounds.extend(state, final_leg), (), card_capacity, None)
            if len(order) - 1 < max_middle:
                for site in remaining:
                    leg = bounds.legs.get((order[-1], site))
                    if leg is not None:
                        push_prefix((*order, site), bounds.extend(state, leg),
                                    tuple(s for s in remaining if s != site),
                                    card_capacity + counts[site])
            timing["bounds_ns"] += perf_counter_ns() - begin - (timing["queue_ns"] - queue_before)
            continue

        statistics["complete_orders_checked"] += 1
        statistics["gpu_queries"] += 1
        begin = perf_counter_ns()
        if planner is None:
            planner = prepare_compute(spec, cards)
        compute = planner.lowest_busy_plan(order)
        planner.orders.pop(order, None)
        timing["gpu_ns"] += perf_counter_ns() - begin
        if compute["status"] == "INFEASIBLE":
            statistics["compute_infeasible_orders"] += 1
            continue
        if compute["status"] != "OPTIMAL":
            raise ValueError(f"GPU planner returned no optimum: {compute['status']}")
        busy = max(rational(stage["busy_fraction"]) for stage in compute["stages"])
        compute_bound = (max(busy, lower_r), lower_r, lower_hops, busy, order)
        if best_key is not None and compute_bound >= best_key:
            statistics["stage_one_busy_pruned"] += 1
            continue
        begin = perf_counter_ns()
        if router is None:
            router = factory(residual, paths)
        route = router.score(residual, order)
        statistics["stage_one_route_calls"] += 1
        timing["routing_ns"] += perf_counter_ns() - begin
        if route["status"] == "NO_PATH":
            statistics["stage_one_unroutable_orders"] += 1
            continue
        if route["status"] != "OPTIMAL":
            raise ValueError(f"Residual routing returned no optimum: {route['status']}")
        peak, hops = rational(route["peak"]), rational(route["bit_hops"])
        if peak < lower_r or hops < lower_hops:
            raise ValueError("Exact routing violates a lower bound")
        candidate = (max(busy, peak), peak, hops, busy, order)
        if best_key is None or candidate < best_key:
            best_key = candidate
            best = {"sites": order, "compute": compute, "routing": route}

    begin = perf_counter_ns()
    diagnostics = {"statistics": statistics, "timing_ns": timing, "bounds_statistics": bounds.statistics,
                   "placement_statistics": planner.statistics if planner is not None else {},
                   "stage_one_router_statistics": router.statistics if router is not None else {},
                   "stage_two_router_statistics": {}, "uniform_background_ratio": pair(uniform)}
    if best is None:
        result = pack(None, **diagnostics)
    else:
        rate = 1 / best_key[0]
        best["routing"] = rescore_offered_route(spec, best["routing"])
        result = pack(best, **diagnostics, loss_budget=pair(ZERO),
                      reference_sustainable_multiplier=pair(rate), required_sustainable_multiplier=pair(rate))
        achieved = sustainable(result, spec)
        if rational(achieved) != rate:
            raise ValueError("Selected deployment missed the exact sustainable rate")
        result["selected_sustainable_multiplier"] = achieved
    timing["finalization_ns"] = perf_counter_ns() - begin
    timing["total_ns"] = perf_counter_ns() - started
    report("complete", force=True)
    return result
