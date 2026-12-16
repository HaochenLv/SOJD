"""Exact fixed-site routing with mandatory edges folded and residual reuse."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

from ortools.sat.python import cp_model
from compile_candidates import ident, network, ratio, rational, simple_routes


SAFE_CP_LIMIT = (1 << 62) - 1


@dataclass(frozen=True, slots=True)
class PathMenu:
    mandatory: tuple
    residual_options: tuple
    original_by_residual: dict


@dataclass(frozen=True, slots=True)
class Transfer:
    group: str
    src: str
    dst: str
    phase: str
    rate: Fraction
    menu: PathMenu

    @property
    def residual_record(self):
        return self.rate, self.menu.residual_options


def _pair_menu(paths):
    mandatory = set(paths[0]).intersection(*paths[1:])
    originals = {}
    for path in paths:
        remaining = tuple(sorted(edge for edge in path if edge not in mandatory))
        originals.setdefault(remaining, path)
    return PathMenu(tuple(sorted(mandatory)), tuple(sorted(originals)), originals)


class FoldedRouter:
    """Case-local exact router for repeated calls on one physical network."""

    def __init__(self, spec, *, reuse_signatures=True):
        if type(reuse_signatures) is not bool:
            raise ValueError("reuse_signatures must be a boolean")
        self.spec = spec
        self.reuse_signatures = reuse_signatures
        sites = {card["site"] for card in spec.get("gpus", {}).values()}
        self.links, nodes, adjacency, reverse = network(spec, sites)
        self.domain = {"nodes": nodes, "adjacency": adjacency, "reverse": reverse}
        self.capacity = {edge: rational(row["capacity_bps"]) for edge, row in self.links.items()}
        self.background = {edge: rational(row.get("background_bps", 0)) for edge, row in self.links.items()}
        self.rates = {group: (rational(row["activation_bps"]), rational(row.get("feedback_bps", 0)))
                      for group, row in sorted(spec["groups"].items())}
        self.catalog = {}
        self.solutions = {}
        self.statistics = dict.fromkeys((
            "order_calls", "distinct_endpoint_pairs", "path_catalog_hits", "signature_hits", "signature_misses",
            "exact_residual_optimizations", "solver_cp_calls", "fixed_only_orders", "constant_hops_optimizations",
        ), 0)

    def _menu(self, src, dst):
        pair = src, dst
        if pair in self.catalog:
            self.statistics["path_catalog_hits"] += 1
        else:
            paths = (simple_routes(self.domain, src, dst) if src in self.domain["nodes"]
                     and dst in self.domain["nodes"] else ())
            self.catalog[pair] = _pair_menu(paths) if paths else None
            self.statistics["distinct_endpoint_pairs"] = len(self.catalog)
        return self.catalog[pair]

    def _all_transfers(self, sites):
        handoffs = tuple((a, b) for a, b in zip(sites, sites[1:]) if a != b)
        transfers = []
        for group, (activation, feedback) in self.rates.items():
            messages = [(a, b, "activation", activation) for a, b in handoffs]
            if sites[0] != sites[-1]:
                messages.append((sites[-1], sites[0], "feedback", feedback))
            for src, dst, phase, rate in messages:
                if not rate:
                    continue
                menu = self._menu(src, dst)
                if menu is None:
                    return None, {"group": group, "src": src, "dst": dst, "phase": phase}
                transfers.append(Transfer(group, src, dst, phase, rate, menu))
        return transfers, None

    def _solve(self, model, solver):
        self.statistics["solver_cp_calls"] += 1
        result = solver.solve(model)
        if result != cp_model.OPTIMAL:
            raise RuntimeError(f"Exact residual solve was {solver.status_name(result)}. {model.validate()}")

    def _optimize(self, pending, variable_base, floor):
        """Return exact peak, residual hops, and option indices in canonical order."""
        self.statistics["exact_residual_optimizations"] += 1
        model = cp_model.CpModel()
        choose = []
        use_terms = defaultdict(list)
        for number, (rate, options) in enumerate(pending):
            selected = [model.new_bool_var(f"route[{number},{i}]") for i in range(len(options))]
            choose.append(selected)
            model.add_exactly_one(selected)
            incidence = defaultdict(list)
            for option, indicator in zip(options, selected, strict=True):
                for edge in option:
                    incidence[edge].append(indicator)
            for edge, indicators in incidence.items():
                if len(indicators) == 1:
                    used = indicators[0]
                else:
                    used = model.new_bool_var(f"uses[{number},{edge}]")
                    model.add(used == sum(indicators))
                use_terms[edge].append((rate / self.capacity[edge], used))

        base = {edge: bps / self.capacity[edge] for edge, bps in variable_base}
        scale = lcm(floor.denominator, *(x.denominator for x in base.values()),
                    *(x.denominator for terms in use_terms.values() for x, _ in terms))
        lower = max(floor, *base.values())
        upper = max(lower, *(base[edge] + sum(x for x, _ in terms) for edge, terms in use_terms.items()))
        bound = int(upper * scale)
        if bound > SAFE_CP_LIMIT:
            raise OverflowError("Exact network coefficients exceed the CP-SAT integer range")
        peak = model.new_int_var(int(lower * scale), bound, "peak")
        for edge, terms in use_terms.items():
            model.add(int(base[edge] * scale) + sum(int(x * scale) * use for x, use in terms) <= peak)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        model.minimize(peak)
        self._solve(model, solver)
        best_peak = solver.value(peak)

        if all(len({len(option) for option in options}) == 1 for _, options in pending):
            self.statistics["constant_hops_optimizations"] += 1
        else:
            hop_scale = lcm(*(rate.denominator for rate, _ in pending))
            hop_coeff = [[int(rate * len(option) * hop_scale) for option in options]
                         for rate, options in pending]
            if sum(sum(row) for row in hop_coeff) > SAFE_CP_LIMIT:
                raise OverflowError("Exact hop coefficients exceed the CP-SAT integer range")
            hops = sum(cost * choice for row, indicators in zip(hop_coeff, choose, strict=True)
                       for cost, choice in zip(row, indicators, strict=True))
            model.add(peak == best_peak)
            model.minimize(hops)
            self._solve(model, solver)

        choices = tuple(next(i for i, selected in enumerate(row) if solver.value(selected)) for row in choose)
        hop_cost = sum(rate * len(options[choice])
                       for (rate, options), choice in zip(pending, choices, strict=True))
        return Fraction(best_peak, scale), hop_cost, choices

    def score(self, spec, sites):
        """Match the existing route-solver callback and detailed witness schema."""
        if spec is not self.spec and spec != self.spec:
            raise ValueError("A route cache must stay within its original planning input")
        sites = tuple(map(ident, sites))
        if not sites:
            raise ValueError("The compute order must contain at least one site")
        self.statistics["order_calls"] += 1
        transfers, unreachable = self._all_transfers(sites)
        if unreachable is not None:
            return {"status": "NO_PATH", "peak": None, "bit_hops": None, "hottest_edges": [],
                    "per_edge": {}, "group_transfers": {}, "unreachable_transfer": unreachable}

        fixed = Counter()
        residuals = []
        option_by_transfer = {}
        for i, transfer in enumerate(transfers):
            fixed.update({e: transfer.rate for e in transfer.menu.mandatory})
            if len(transfer.menu.residual_options) <= 1:
                option_by_transfer[i] = transfer.menu.residual_options[0]
            else:
                residuals.append((transfer.residual_record, i))
        fixed_hops = sum(fixed.values())
        expected = None
        if residuals:
            residuals.sort()
            pending = tuple(signature for signature, _ in residuals)
            variable_edges = {edge for _, options in pending for option in options for edge in option}
            variable_base = tuple((edge, self.background[edge] + fixed[edge]) for edge in sorted(variable_edges))
            floor = max(((self.background[e] + fixed[e]) / c for e, c in self.capacity.items()
                         if e not in variable_edges), default=Fraction())
            key = pending, variable_base, floor
            solution = self.solutions.get(key) if self.reuse_signatures else None
            if solution is None:
                self.statistics["signature_misses"] += 1
                solution = self._optimize(pending, variable_base, floor)
                if self.reuse_signatures:
                    self.solutions[key] = solution
            else:
                self.statistics["signature_hits"] += 1
            peak, hop_cost, choices = solution
            expected = peak, fixed_hops + hop_cost
            for ((_, options), i), index in zip(residuals, choices, strict=True):
                option_by_transfer[i] = options[index]
        else:
            self.statistics["fixed_only_orders"] += 1
        return self._witness(transfers, option_by_transfer, expected)

    __call__ = score

    def _witness(self, transfers, option_by_transfer, expected):
        foreground = Counter()
        witnesses = {group: [] for group in self.rates}
        for i, transfer in enumerate(transfers):
            path = transfer.menu.original_by_residual[option_by_transfer[i]]
            foreground.update({e: transfer.rate for e in path})
            witnesses[transfer.group].append({
                "src": transfer.src, "dst": transfer.dst, "phase": transfer.phase,
                "bps": ratio(transfer.rate), "route": list(path),
            })
        totals = {edge: self.background[edge] + foreground[edge] for edge in self.links}
        utilization = {edge: totals[edge] / self.capacity[edge] for edge in self.links}
        peak = max(utilization.values(), default=Fraction())
        hops = sum(foreground.values())
        if expected is not None and (peak, hops) != expected:
            raise RuntimeError("Physical route witness disagrees with the exact folded objective")
        per_edge = {
            edge: {
                "src": row["src"], "dst": row["dst"], "capacity_bps": ratio(self.capacity[edge]),
                "background_bps": ratio(self.background[edge]), "inference_bps": ratio(foreground[edge]),
                "total_bps": ratio(totals[edge]), "utilization": ratio(utilization[edge]),
            }
            for edge, row in self.links.items()
        }
        return {"status": "OPTIMAL", "peak": ratio(peak), "bit_hops": ratio(hops),
                "hottest_edges": [edge for edge, load in utilization.items() if load == peak],
                "per_edge": per_edge, "group_transfers": witnesses}
