"""Exact, nested resource-release ablation under the Capacity-first rate.

Import with SOJD_rev/src on sys.path. Only uses the local revision snapshot.
Frozen widths are ordered by layer, not by GPU identifier or site.
"""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from itertools import accumulate

import study
import nonuniform
from a4_oracle import verify_solution
from capacity_baseline import solve_capacity_first, rational
from optimized_joint import bounded_site_orders, pack, prepare_compute
from throughput_floor import FloorRouter, pair


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def widths(plan):
    return tuple(row["stop"]-row["start"] for row in plan["witness"]["compute"]["stages"])


def fixed_width_planner(spec, cards, frozen):
    """Retain exactly the allowable frozen intervals in the GPU minimax DP."""
    stops = tuple(accumulate(frozen))
    _check(len(stops)==cards and min(frozen)>0 and stops[-1]==spec["num_layers"],
           "Invalid frozen cut vector")
    permitted = tuple(zip((0,*stops[:-1]),stops,strict=True))
    planner = prepare_compute(spec,cards)
    for site,classes in planner.classes.items():
        planner.classes[site] = tuple(
            replace(c,stops={a:(b,) for a,b in permitted if b in c.stops.get(a,())})
            for c in classes)
    return planner


class _Menu:
    """For sparse test graphs the original router expects a missing path as None."""
    def _menu(self,src,dst):
        if not self.paths.get((src,dst)):
            return None
        return super()._menu(src,dst)


class _CapacityRouter(_Menu,study.Router):
    pass


class _RateRouter(_Menu,FloorRouter):
    def __init__(self,s,p,rate):
        super().__init__(s,p,rate)
        self.enumeration_limit = 4096


def _rate_solution(plan,rate,method,**stats):
    return pack(plan,selected_sustainable_multiplier=pair(rate),
                reference_sustainable_multiplier=pair(rate),required_sustainable_multiplier=pair(rate),
                loss_budget=pair(Fraction()),ablation_method=method,**stats)


def _route_only(s,p,base,rate):
    anchor = base["witness"]
    router = _RateRouter(s,p,rate)
    route = router.score(s,tuple(anchor["sites"]))
    _check(route["status"]=="OPTIMAL","Anchor routes must meet the rate floor")
    return _rate_solution({"sites":tuple(anchor["sites"]),"compute":deepcopy(anchor["compute"]),
                           "routing":route},rate,"routing_at_anchor",router_statistics=dict(router.statistics))


def _fixed(s,k,p,base,full,rate):
    frozen = widths(base)
    if widths(full)==frozen:
        # The unrestricted optimum is feasible in this nested restriction.
        # The exact lower and upper bounds on the restricted optimum coincide.
        return _rate_solution(deepcopy(full["witness"]),rate,"unrestricted_witness")
    planner = fixed_width_planner(s,k,frozen)
    router = _RateRouter(s,p,rate)
    best_key = best = None
    stats = dict(orders=0,rate_feasible_orders=0,route_calls=0)
    for order in bounded_site_orders(s,k):
        stats["orders"] += 1
        comp = planner.lowest_busy_plan(order)
        planner.orders.pop(tuple(order),None)
        if comp["status"]=="INFEASIBLE":
            continue
        _check(comp["status"]=="OPTIMAL","Uncertified fixed-width compute solution")
        busy = max(rational(x["busy_fraction"]) for x in comp["stages"])
        if busy*rate>1:
            continue
        stats["route_calls"] += 1
        route = router.score(s,order)
        if route["status"] in ("NO_PATH","RATE_INFEASIBLE"):
            continue
        _check(route["status"]=="OPTIMAL","Uncertified restricted route")
        stats["rate_feasible_orders"] += 1
        key = rational(route["peak"]),rational(route["bit_hops"]),busy,tuple(order)
        if best_key is None or key<best_key:
            best_key = key
            best = dict(sites=tuple(order),compute=comp,routing=route)
    _check(best is not None,"Frozen partition lost its feasible Capacity-first witness")
    return _rate_solution(best,rate,"exact_restricted_search",statistics=stats,
                          router_statistics=dict(router.statistics),
                          placement_statistics=dict(planner.statistics))


def solve_arms(s,k,p):
    """Return base, routing, fixed and full plan dictionaries. Unknown status raises."""
    base = solve_capacity_first(s,k,p,_CapacityRouter)
    full = nonuniform.solve_new(s,k,p,study.Router)
    if base["status"]=="INFEASIBLE":
        _check(full["status"]=="INFEASIBLE","Solvers disagree on infeasibility")
        return {"base":base,"routing":pack(None),"fixed":pack(None),"full":full}
    _check(base["status"]==full["status"]=="OPTIMAL","Uncertified capacity or full optimum")
    rate = rational(base["capacity_multiplier"])
    base["selected_sustainable_multiplier"] = pair(rate)
    routing = _route_only(s,p,base,rate)
    fixed = _fixed(s,k,p,base,full,rate)
    arms = dict(base=base,routing=routing,fixed=fixed,full=full)
    _check(routing["witness"]["compute"]==base["witness"]["compute"] and
           tuple(routing["witness"]["sites"])==tuple(base["witness"]["sites"]),
           "Routing-only changed the pipeline")
    _check(widths(fixed)==widths(base),"Fixed split changed the ordered cuts")
    previous = None
    for name,plan in arms.items():
        gamma,u,h,b = verify_solution(s,k,p,plan)
        _check(gamma==rate,f"{name} did not preserve the exact capacity")
        rank = u,h,b
        _check(previous is None or rank<=previous,f"{name} worsens the nested objective")
        previous = rank
    return arms
