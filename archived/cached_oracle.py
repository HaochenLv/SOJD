"""Per-card interval and cost preparation for the minimax DP."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from math import lcm


def _rate(value):
    if isinstance(value, bool):
        raise ValueError("Boolean values do not represent a capacity or offered rate")
    result = Fraction(**value) if isinstance(value, dict) else Fraction(str(value))
    if result < 0:
        raise ValueError("Expected nonnegative capacities and rates")
    return result


def _pair(value):
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator}


@dataclass(frozen=True, slots=True)
class Interval:
    gpu: str
    gpu_bit: int
    site: str
    site_bit: int
    kind: str
    capped_kind: int
    start: int
    stop: int
    weight: int
    workspace: int
    kv: int
    capacity: int
    busy: int

    def receipt(self, scale):
        return {
            "gpu": self.gpu, "site": self.site, "kind": self.kind, "start": self.start, "stop": self.stop,
            "interval": f"{self.start}:{self.stop}", "weight_bytes": self.weight,
            "workspace_bytes": self.workspace, "kv_bytes": self.kv,
            "total_memory_bytes": self.weight + self.workspace + self.kv,
            "memory_capacity_bytes": self.capacity, "busy_fraction": _pair(Fraction(self.busy, scale)),
        }


def _busy_prefix(spec, groups):
    layers = spec["num_layers"]
    costs = {}
    for kind in sorted({card["kind"] for card in spec["gpus"].values()}):
        values = [Fraction()] * layers
        for group in groups:
            raw = group["busy_per_layer_by_kind"].get(kind)
            if raw is None:
                break
            if isinstance(raw, (list, tuple)):
                if len(raw) != layers:
                    raise ValueError("Expected one planning compute coefficient per layer")
                values = [total + _rate(cost) for total, cost in zip(values, raw, strict=True)]
            else:
                scalar = _rate(raw)
                values = [total + scalar for total in values]
        else:
            costs[kind] = values
    scale = lcm(*(value.denominator for profile in costs.values() for value in profile))
    prefix = {kind: tuple(accumulate((int(value * scale) for value in profile), initial=0))
              for kind, profile in costs.items()}
    return scale, prefix


def _prepare_intervals(spec, groups, kind_slot):
    """Cache only individual GPU-interval facts, independent of other assignments."""
    layers = spec["num_layers"]
    scale, costs = _busy_prefix(spec, groups)
    sites = sorted({card["site"] for card in spec["gpus"].values()})
    site_bits = {site: 1 << i for i, site in enumerate(sites)}
    entrants, exits = (set(sites), set(sites))
    for group in groups:
        entrants.intersection_update(group.get("entry_sites", sites))
        exits.intersection_update(group.get("exit_sites", sites))
    menus = defaultdict(list)
    for i, (gpu, card) in enumerate(sorted(spec["gpus"].items())):
        kind, site = card["kind"], card["site"]
        if kind not in costs:
            continue
        slot = kind_slot.get(kind, -1)
        if slot >= 0 and spec["max_active_gpus_by_kind"][kind] == 0:
            continue
        if len(card["weights_bytes"]) != layers or len(card["kv_bytes_per_token"]) != layers:
            raise ValueError("Expected one weight and KV coefficient per model layer")
        if any(value < 0 for v in ("weights_bytes", "kv_bytes_per_token") for value in card[v]):
            raise ValueError("Weight and KV memory costs must be nonnegative")
        weights = tuple(accumulate(card["weights_bytes"], initial=0))
        kv = tuple(accumulate(card["kv_bytes_per_token"], initial=0))
        page = card["block_tokens"]
        if page <= 0:
            raise ValueError("KV page size must be positive")
        pages = sum(group["resident_sequences"] * ((group["context_tokens"] + page - 1) // page)
                    for group in groups)
        q = costs[kind]
        workspace, capacity = card["workspace_bytes"], card["memory_bytes"]
        native_caps = card.get("capacity_blocks_by_resident_layers")
        depth_limit = card.get("max_loaded_layers", layers)
        for start in range(layers):
            if start == 0 and site not in entrants:
                continue
            for stop in range(start + 1, min(layers, start + depth_limit) + 1):
                if stop == layers and site not in exits:
                    continue
                weight = weights[stop] - weights[start]
                page_bytes = page * (kv[stop] - kv[start])
                allocated_kv = pages * page_bytes
                busy = q[stop] - q[start]
                if weight + workspace + allocated_kv > capacity or busy > scale:
                    break
                reserved = workspace
                if native_caps is not None:
                    depth = stop - start
                    page_cap = native_caps.get(str(depth), native_caps.get(depth))
                    if page_cap is None:
                        continue
                    reserved = max(workspace, capacity - weight - page_cap * page_bytes)
                    if weight + reserved + allocated_kv > capacity:
                        continue
                menus[start, stop].append(Interval(
                    gpu, 1 << i, site, site_bits[site], kind, slot, start, stop, weight, reserved, allocated_kv,
                    capacity, busy,
                ))
    return scale, menus
