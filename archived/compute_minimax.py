"""Exact shared-pipeline GPU feasibility and minimum worst GPU utilization."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import accumulate
from cached_oracle import _prepare_intervals


@dataclass(frozen=True, slots=True)
class CardClass:
    members: tuple
    stops: dict
    kind_slot: int


def _compress(menus):
    """Merge only cards with identical legal intervals and interval costs."""
    by_site = defaultdict(dict)
    for bounds, candidates in menus.items():
        for row in candidates:
            by_site[row.site].setdefault(row.gpu, {})[bounds] = row

    result = {}
    for site, physical_cards in sorted(by_site.items()):
        signatures = defaultdict(list)
        for _, intervals in sorted(physical_cards.items()):
            first = next(iter(intervals.values()))
            signature = first.kind, tuple(sorted(
                (start, stop, row.busy) for (start, stop), row in intervals.items()
            ))
            signatures[signature].append(intervals)
        classes = []
        for (_, signature), members in signatures.items():
            stops = defaultdict(list)
            for start, stop, _ in signature:
                stops[start].append(stop)
            classes.append(CardClass(tuple(members), dict(stops), next(iter(members[0].values())).capped_kind))
        result[site] = tuple(classes)
    return result, sum(len(cards) for cards in by_site.values())


def _infeasible():
    return {"status": "INFEASIBLE", "card_count": None, "stages": []}


class SiteOrder:
    def __init__(self, classes, layers, count, caps, scale, statistics):
        self.classes = classes
        self.layers = layers
        self.count = count
        self.scale = scale
        self.statistics = statistics
        self.last = len(classes) - 1
        self.zeros = tuple((0,) * len(row) for row in classes)
        totals = [sum(len(group.members) for group in row) for row in classes]
        self.future_cards = tuple(reversed(tuple(accumulate(reversed(totals)))))
        self.start = (0, 0, self.zeros[0], caps, count)
        self.feasible = {}
        self.optimum = {}
        self.choice = {}

    def _terminal(self, state):
        """True/False for settled states; None when more decisions remain."""
        site, start, used, _, slots = state
        taken_here = sum(used)
        if start == self.layers:
            return site == self.last and taken_here > 0 and slots == 0
        if slots == 0 or slots > self.future_cards[site] - taken_here:
            return False
        if slots > self.layers - start or slots < self.last - site + (taken_here == 0):
            return False
        return None

    def _moves(self, state):
        site, start, used, caps, slots = state
        if site < self.last and any(used):
            yield None, (site + 1, start, self.zeros[site + 1], caps, slots)
        for index, group in enumerate(self.classes[site]):
            consumed = used[index]
            if consumed == len(group.members):
                continue
            ends = group.stops.get(start)
            if not ends:
                continue
            kind = group.kind_slot
            if kind >= 0:
                if caps[kind] == 0:
                    continue
                next_caps = (*caps[:kind], caps[kind] - 1, *caps[kind + 1:])
            else:
                next_caps = caps
            next_used = (*used[:index], consumed + 1, *used[index + 1:])
            gpu = group.members[consumed]
            for stop in ends:
                yield gpu[start, stop], (site, stop, next_used, next_caps, slots - 1)

    def _can_fit(self, state):
        if state in self.feasible:
            return self.feasible[state]
        self.statistics["feasibility_state_visits"] += 1
        outcome = self._terminal(state)
        if outcome is None:
            outcome = any(self._can_fit(next_state) for _, next_state in self._moves(state))
        self.feasible[state] = outcome
        return outcome

    def can_fit(self):
        return self._can_fit(self.start)

    def _minimax(self, state):
        if state in self.optimum:
            return self.optimum[state]
        self.statistics["minimax_state_visits"] += 1
        terminal = self._terminal(state)
        if terminal is not None:
            cost = 0 if terminal else None
        elif self.feasible.get(state) is False:
            cost = None
        else:
            cost = None
            for interval, next_state in self._moves(state):
                local = 0 if interval is None else interval.busy
                if cost is not None and local >= cost:
                    continue
                tail = self._minimax(next_state)
                if tail is None:
                    continue
                candidate = max(local, tail)
                if cost is None or candidate < cost:
                    cost = candidate
                    self.choice[state] = interval, next_state
        self.optimum[state] = cost
        return cost

    def lowest_busy_plan(self):
        cost = self._minimax(self.start)
        if cost is None:
            return _infeasible()
        path = []
        state = self.start
        while state in self.choice:
            interval, state = self.choice[state]
            if interval is not None:
                path.append(interval)
        if len(path) != self.count or self._terminal(state) is not True or max(row.busy for row in path) != cost:
            raise RuntimeError("Reconstructed GPU witness disagrees with the minimax result")
        return {"status": "OPTIMAL", "card_count": self.count,
                "stages": [row.receipt(self.scale) for row in path]}


class ComputePlanner:
    def __init__(self, spec, count):
        if type(count) is not int or count < 1:
            raise ValueError("Exact card count must be a positive integer")
        groups = tuple(spec["groups"].values())
        if not groups:
            raise ValueError("At least one request group is required")
        kinds = sorted(spec.get("max_active_gpus_by_kind", {}))
        slots = {kind: index for index, kind in enumerate(kinds)}
        self.caps = tuple(spec["max_active_gpus_by_kind"][kind] for kind in kinds)
        if any(type(cap) is not int or cap < 0 for cap in self.caps):
            raise ValueError("Inventory cap must be a nonnegative integer")
        self.layers, self.count = spec["num_layers"], count
        if count <= min(self.layers, len(spec["gpus"]), spec.get("max_active_gpus", len(spec["gpus"]))):
            self.scale, menus = _prepare_intervals(spec, groups, slots)
        else:
            self.scale, menus = 1, {}
        self.classes, cards = _compress(menus)
        self.statistics = {
            "gpu_eligible_intervals": sum(map(len, menus.values())), "eligible_physical_cards": cards,
            "equivalent_card_classes": sum(map(len, self.classes.values())),
            "feasibility_queries": 0, "minimax_queries": 0, "feasibility_state_visits": 0, "minimax_state_visits": 0,
        }
        self.orders = {}

    def _get_order(self, site_order):
        given = tuple(site_order)
        if not given or len(set(given)) != len(given):
            raise ValueError("The site order must contain distinct sites")
        if given not in self.orders:
            if len(given) <= self.count and all(site in self.classes for site in given):
                self.orders[given] = SiteOrder(
                    tuple(self.classes[site] for site in given), self.layers, self.count,
                    self.caps, self.scale, self.statistics,
                )
            else:
                self.orders[given] = None
        return self.orders[given]

    def can_fit(self, site_order):
        self.statistics["feasibility_queries"] += 1
        order = self._get_order(site_order)
        return order.can_fit() if order is not None else False

    def lowest_busy_plan(self, site_order):
        self.statistics["minimax_queries"] += 1
        order = self._get_order(site_order)
        return order.lowest_busy_plan() if order is not None else _infeasible()


def prepare_compute(spec, exact_cards):
    """Preprocess legal physical intervals once for a fixed deployment query."""
    return ComputePlanner(spec, exact_cards)
