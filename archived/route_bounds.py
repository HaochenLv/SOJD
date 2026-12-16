"""Exact per-handoff relaxations for the station-order network objectives."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, lcm, prod


def _fraction(value):
    return Fraction(**value) if isinstance(value, dict) else Fraction(str(value))


def _stored(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


class NetworkBounds:
    """Lower bounds cached for one fixed input and physical-path catalog."""

    def __init__(self, spec, paths, factory):
        self.spec, self.paths, self.factory = spec, paths, factory
        self.capacity = {edge: _fraction(row["capacity_bps"]) for edge, row in spec["links"].items()}
        self.background = {
            edge: _fraction(row.get("background_bps", 0)) for edge, row in spec["links"].items()
        }
        if any(not 0 <= self.background[edge] < cap for edge, cap in self.capacity.items()):
            raise ValueError("Network bounds require positive residual capacity on every physical link")
        self.residual = {edge: cap - self.background[edge] for edge, cap in self.capacity.items()}
        ratios = {self.background[edge] / cap for edge, cap in self.capacity.items()}
        self.background_peak = max(ratios, default=Fraction())
        self.uniform_background = next(iter(ratios), Fraction()) if len(ratios) <= 1 else None
        self.rates, self.integer_classes, self.rate_scales = {}, {}, {}
        for phase in ("activation", "feedback"):
            rates = {group: _fraction(row.get(phase + "_bps", 0))
                     for group, row in spec["groups"].items()}
            if any(rate < 0 for rate in rates.values()):
                raise ValueError("Network bounds require nonnegative traffic")
            self.rates[phase] = rates
            self.rate_scales[phase] = lcm(*(rate.denominator for rate in rates.values()))
            self.integer_classes[phase] = Counter(
                int(rate * self.rate_scales[phase]) for rate in rates.values() if rate
            )
        self._menus, self._bounds, self._fallbacks = {}, {}, {}
        self._ratios = {phase: defaultdict(dict) for phase in self.rates}
        self.statistics = dict.fromkeys((
            "order_bounds", "unreachable_orders", "handoff_cache_hits", "single_path_handoffs",
            "enumerated_handoffs", "enumerated_handoff_configurations", "solver_handoffs", "solver_calls",
        ), 0)

    def _menu(self, source, target):
        pair = source, target
        if pair not in self._menus:
            options = tuple(dict.fromkeys(tuple(path) for path in self.paths.get(pair, ())))
            for option in options:
                if not option or len(set(option)) != len(option) or any(e not in self.capacity for e in option):
                    raise ValueError(f"Invalid physical path in menu {pair}")
            self._menus[pair] = options
        return self._menus[pair]

    def _max_ratios(self, units_by_edge, phase):
        scale, tables = self.rate_scales[phase], self._ratios[phase]
        residual_peak, physical_peak = Fraction(), self.background_peak
        for edge, units in units_by_edge.items():
            row = tables[edge]
            pair = row.get(units)
            if pair is None:
                traffic = Fraction(units, scale)
                pair = traffic / self.residual[edge], (self.background[edge] + traffic) / self.capacity[edge]
                row[units] = pair
            edge_residual, edge_physical = pair
            residual_peak = max(residual_peak, edge_residual)
            if self.uniform_background is None:
                physical_peak = max(physical_peak, edge_physical)
        if self.uniform_background is not None:
            q = self.uniform_background
            physical_peak = q + (1 - q) * residual_peak
        return residual_peak, physical_peak

    def _enumerate_pair(self, options, phase, space):
        classes = self.integer_classes[phase]
        by_class = tuple(combinations_with_replacement(options, count) for count in classes.values())
        best_r = best_u = None
        for assignment in product(*by_class):
            load = Counter()
            for rate, paths in zip(classes, assignment, strict=True):
                for path in paths:
                    for edge in path:
                        load[edge] += rate
            peak_r, peak_u = self._max_ratios(load, phase)
            best_r = peak_r if best_r is None else min(best_r, peak_r)
            best_u = peak_u if best_u is None else min(best_u, peak_u)
        self.statistics["enumerated_handoffs"] += 1
        self.statistics["enumerated_handoff_configurations"] += space
        return best_r, best_u

    def _fallback(self, source, target, phase):
        # Use the common exact router on an isolated scope. Its activation leg
        # represents this handoff, including when the original leg is feedback.
        if phase not in self._fallbacks:
            groups = {group: {**row, "activation_bps": _stored(self.rates[phase][group]), "feedback_bps": 0}
                      for group, row in self.spec["groups"].items()}
            physical_spec = {**self.spec, "groups": groups}
            residual_links = {
                edge: {**row, "capacity_bps": _stored(self.residual[edge]), "background_bps": 0}
                for edge, row in self.spec["links"].items()
            }
            residual_spec = {**physical_spec, "links": residual_links}
            routers = [(residual_spec, self.factory(residual_spec, self.paths))]
            if self.uniform_background is None:
                routers.append((physical_spec, self.factory(physical_spec, self.paths)))
            self._fallbacks[phase] = routers
        peaks = []
        for spec, router in self._fallbacks[phase]:
            routed = router.score(spec, (source, target))
            self.statistics["solver_calls"] += 1
            if routed["status"] != "OPTIMAL":
                raise ValueError(f"Handoff relaxation was not solved exactly: {routed['status']}")
            peaks.append(_fraction(routed["peak"]))
        self.statistics["solver_handoffs"] += 1
        if self.uniform_background is None:
            return tuple(peaks)
        r, = peaks
        q = self.uniform_background
        return r, q + (1 - q) * r

    def _handoff(self, source, target, phase):
        key = source, target, phase
        if key in self._bounds:
            self.statistics["handoff_cache_hits"] += 1
            return self._bounds[key]
        options = self._menu(source, target)
        if not options:
            self._bounds[key] = None
            return None

        total = sum(self.rates[phase].values())
        mandatory = set(options[0]).intersection(*options[1:])
        class_counts = self.integer_classes[phase]
        space = prod(comb(n + len(options) - 1, n) for n in class_counts.values())
        if len(options) == 1:
            self.statistics["single_path_handoffs"] += 1
            units = sum(rate * n for rate, n in class_counts.items())
            peaks = self._max_ratios(dict.fromkeys(mandatory, units), phase)
        elif space <= 4096:
            peaks = self._enumerate_pair(options, phase, space)
        else:
            peaks = self._fallback(source, target, phase)
        entry = *peaks, total * min(map(len, options)), {e: total for e in mandatory}
        self._bounds[key] = entry
        return entry

    def for_order(self, order):
        """Return (residual ratio, physical peak, bit-hops) bounds, or no path."""
        sites = tuple(order)
        if not sites:
            raise ValueError("The compute order must contain a site")
        self.statistics["order_bounds"] += 1
        handoffs = [(a, b, "activation") for a, b in zip(sites, sites[1:]) if a != b]
        if sites[0] != sites[-1]:
            handoffs.append((sites[-1], sites[0], "feedback"))

        r, u, phi = Fraction(), self.background_peak, Fraction()
        mandatory = Counter()
        for source, target, phase in handoffs:
            if not self.integer_classes[phase]:
                continue
            bound = self._handoff(source, target, phase)
            if bound is None:
                self.statistics["unreachable_orders"] += 1
                return None
            r_leg, u_leg, phi_leg, fixed = bound
            r, u, phi = max(r, r_leg), max(u, u_leg), phi + phi_leg
            mandatory.update(fixed)
        for edge, bps in mandatory.items():
            r = max(r, bps / self.residual[edge])
            u = max(u, (self.background[edge] + bps) / self.capacity[edge])
        return r, u, phi
