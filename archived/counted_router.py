"""Exact physical routing with indistinguishable residual transfers counted once."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain
from math import comb, lcm, prod

from folded_routing import FoldedRouter, SAFE_CP_LIMIT, cp_model


def _compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for count in range(total + 1):
        for rest in _compositions(total - count, parts - 1):
            yield (count, *rest)


class CountedRouter(FoldedRouter):
    """Keep fixed paths per original group while removing label symmetry in the solve."""

    def __init__(self, spec, *, reuse_signatures=True, enumeration_limit=4096):
        super().__init__(spec, reuse_signatures=reuse_signatures)
        if type(enumeration_limit) is not int or enumeration_limit < 0:
            raise ValueError("enumeration_limit must be a nonnegative integer")
        self.enumeration_limit = enumeration_limit
        self.statistics.update(dict.fromkeys((
            "counted_enumerations", "counted_cp_optimizations", "enumerated_count_assignments",
            "variable_transfers", "distinct_variable_records",
        ), 0))

    def _optimize(self, pending, variable_base, floor):
        self.statistics["exact_residual_optimizations"] += 1
        # FoldedRouter sorts the incoming records. Keep that order when expanding count witnesses.
        groups = tuple(Counter(pending).items())
        self.statistics["variable_transfers"] += len(pending)
        self.statistics["distinct_variable_records"] += len(groups)

        edges = {edge: i for i, (edge, _) in enumerate(variable_base)}
        base = tuple(bps / self.capacity[edge] for edge, bps in variable_base)
        weight = tuple({edges[edge]: rate / self.capacity[edge] for option in options for edge in option}
                       for (rate, options), _ in groups)
        scale = lcm(floor.denominator, *(value.denominator for value in base),
                    *(value.denominator for row in weight for value in row.values()))
        integer_base = [int(value * scale) for value in base]
        integer_floor = int(floor * scale)
        hop_scale = lcm(*(rate.denominator for (rate, _), _ in groups))
        rows = tuple((multiplicity,
                      tuple(tuple((edges[e], int(weights[edges[e]] * scale)) for e in option)
                            for option in options),
                      tuple(int(rate * len(option) * hop_scale) for option in options))
                     for ((rate, options), multiplicity), weights in zip(groups, weight, strict=True))
        constant_hops = all(len(set(hops)) == 1 for _, _, hops in rows)
        if constant_hops:
            self.statistics["constant_hops_optimizations"] += 1

        space = prod(comb(multiplicity + len(options) - 1, len(options) - 1)
                     for multiplicity, options, _ in rows)
        if space <= self.enumeration_limit:
            self.statistics["counted_enumerations"] += 1
            peak, hops, counts = self._enumerate(rows, integer_base, integer_floor)
        else:
            self.statistics["counted_cp_optimizations"] += 1
            peak, hops, counts = self._solve_counts(rows, integer_base, integer_floor, constant_hops)

        choices = tuple(chain.from_iterable(
            (option for option, count in enumerate(group_counts) for _ in range(count))
            for group_counts in counts
        ))
        return Fraction(peak, scale), Fraction(hops, hop_scale), choices

    def _enumerate(self, rows, base, floor):
        best, winner = None, None
        partial = []

        def visit(group, hops):
            nonlocal best, winner
            if group == len(rows):
                self.statistics["enumerated_count_assignments"] += 1
                candidate = max(floor, *base), hops
                if best is None or candidate < best:
                    best, winner = candidate, tuple(partial)
                return

            multiplicity, options, hop_costs = rows[group]
            for counts in _compositions(multiplicity, len(options)):
                added_hops = 0
                for count, option, hop in zip(counts, options, hop_costs, strict=True):
                    if count:
                        added_hops += count * hop
                        for edge, coefficient in option:
                            base[edge] += count * coefficient
                partial.append(counts)
                visit(group + 1, hops + added_hops)
                partial.pop()
                for count, option in zip(counts, options, strict=True):
                    if count:
                        for edge, coefficient in option:
                            base[edge] -= count * coefficient

        visit(0, 0)
        return *best, winner

    def _solve_counts(self, rows, base, floor, constant_hops):
        model = cp_model.CpModel()
        counts, terms = [], defaultdict(list)
        upper = list(base)
        for group, (multiplicity, options, _) in enumerate(rows):
            row = tuple(model.new_int_var(0, multiplicity, f"count[{group},{i}]") for i in range(len(options)))
            model.add(sum(row) == multiplicity)
            counts.append(row)
            incidence = defaultdict(list)
            coefficients = {}
            for count, option in zip(row, options, strict=True):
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
            raise OverflowError("Exact counted network coefficients exceed the CP-SAT integer range")
        peak = model.new_int_var(max(floor, *base), max(floor, *upper), "peak")
        for edge, additions in terms.items():
            model.add(base[edge] + sum(additions) <= peak)
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = 0
        model.minimize(peak)
        self._solve(model, solver)
        best_peak = solver.value(peak)

        if not constant_hops:
            if sum(multiplicity * sum(hops) for multiplicity, _, hops in rows) > SAFE_CP_LIMIT:
                raise OverflowError("Exact counted hop coefficients exceed the CP-SAT integer range")
            model.add(peak == best_peak)
            model.minimize(sum(hop * count for (_, _, hops), row in zip(rows, counts, strict=True)
                               for hop, count in zip(hops, row, strict=True)))
            self._solve(model, solver)

        values = tuple(tuple(solver.value(count) for count in row) for row in counts)
        hops = sum(hop * count for (_, _, costs), row in zip(rows, values, strict=True)
                   for hop, count in zip(costs, row, strict=True))
        return best_peak, hops, values
