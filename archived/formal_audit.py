"""Audit formal deployments against raw resource, workload and network ledgers."""

from collections import Counter
from fractions import Fraction
from itertools import groupby
from compute_minimax import prepare_compute
from optimized_joint import bounded_site_orders


def _exact(value):
    if isinstance(value, dict):
        return Fraction(value["numerator"], value["denominator"])
    return Fraction(str(value)) if isinstance(value, float) else Fraction(value)


def _receipt(value):
    value = Fraction(value)
    return {"numerator": value.numerator, "denominator": value.denominator}


def _check(condition, problem):
    if not condition:
        raise ValueError(problem)


def _check_fields(actual, expected, label):
    for field, value in expected.items():
        observed = actual[field]
        if isinstance(value, Fraction):
            observed = _exact(observed)
        _check(observed == value, f"{label} has incorrect {field}: {observed!r} rather than {value!r}")


def _gpu_resources(card, groups, start, stop):
    width = stop - start
    _check(width <= card.get("max_loaded_layers", len(card["weights_bytes"])),
           "A chosen layer width exceeds the GPU's profiled limit")
    weight = sum(card["weights_bytes"][start:stop])
    block = card["block_tokens"]
    page_bytes = block * sum(card["kv_bytes_per_token"][start:stop])
    pages = sum(row["resident_sequences"] * ((row["context_tokens"] + block - 1) // block)
                for row in groups)
    kv = pages * page_bytes
    capacity, workspace = card["memory_bytes"], card["workspace_bytes"]
    native = card.get("capacity_blocks_by_resident_layers")
    if native is not None:
        page_cap = native.get(str(width), native.get(width))
        _check(page_cap is not None, "A chosen layer width lacks a native KV profile")
        workspace = max(workspace, capacity - weight - page_cap * page_bytes)
    total = weight + kv + workspace
    _check(total <= capacity, "A chosen interval exceeds the GPU's usable memory")

    busy = Fraction()
    for group in groups:
        coefficients = group["busy_per_layer_by_kind"][card["kind"]]
        if isinstance(coefficients, (list, tuple)):
            busy += sum(map(_exact, coefficients[start:stop]))
        else:
            busy += width * _exact(coefficients)
    _check(0 <= busy <= 1, "A chosen GPU's modeled busy fraction lies outside [0, 1]")
    return {
        "weight_bytes": weight,
        "workspace_bytes": workspace,
        "kv_bytes": kv,
        "total_memory_bytes": total,
        "memory_capacity_bytes": capacity,
        "busy_fraction": busy,
    }


def _check_compute(spec, cards, sites, compute):
    _check(compute["status"] == "OPTIMAL" and compute["card_count"] == cards,
           "The compute witness has an incorrect status or card count")
    stages = compute["stages"]
    _check(len(stages) == cards <= spec.get("max_active_gpus", len(spec["gpus"])),
           "The compute witness exceeds the active-card budget")
    _check(len({row["gpu"] for row in stages}) == cards, "A physical GPU is reused")
    layers = spec["num_layers"]
    groups = tuple(spec["groups"].values())
    actual_sites = [site for site, _ in groupby(row["site"] for row in stages)]
    _check(actual_sites == list(sites) and len(actual_sites) == len(set(actual_sites)),
           "The stated site order differs from the ordered, nonrepeating compute blocks")
    for group in groups:
        _check(sites[0] in group["entry_sites"] and sites[-1] in group["exit_sites"],
               "A compute endpoint is unavailable to a request group")

    cursor = 0
    checked = []
    kind_counts = Counter()
    for row in stages:
        start, stop = row["start"], row["stop"]
        _check(type(start) is int and type(stop) is int and start == cursor < stop <= layers,
               "The intervals omit, repeat or misorder model layers")
        card = spec["gpus"][row["gpu"]]
        _check_fields(row, {"site": card["site"], "kind": card["kind"], "interval": f"{start}:{stop}"}, row["gpu"])
        resources = _gpu_resources(card, groups, start, stop)
        _check_fields(row, resources, row["gpu"])
        checked.append({
            "gpu": row["gpu"], "site": card["site"], "kind": card["kind"], "start": start, "stop": stop,
            **{key: _receipt(value) if isinstance(value, Fraction) else value for key, value in resources.items()},
            "memory_slack_bytes": resources["memory_capacity_bytes"] - resources["total_memory_bytes"],
        })
        kind_counts[card["kind"]] += 1
        cursor = stop
    _check(cursor == layers, "The compute intervals do not cover the complete model")
    for kind, cap in spec.get("max_active_gpus_by_kind", {}).items():
        _check(kind_counts[kind] <= cap, f"The deployment exceeds its budget for {kind}")
    return checked


def memory_check(spec, cards):
    """Check exact-card memory feasibility without applying compute rates or requiring paths."""
    kinds = {card["kind"] for card in spec["gpus"].values()}
    memory_groups = {
        name: {**row, "busy_per_layer_by_kind": dict.fromkeys(kinds, 0)}
        for name, row in spec["groups"].items()
    }
    memory_spec = {**spec, "groups": memory_groups}
    planner = prepare_compute(memory_spec, cards)
    checked_orders = 0
    for sites in bounded_site_orders(memory_spec, cards):
        checked_orders += 1
        if not planner.can_fit(sites):
            continue
        result = planner.lowest_busy_plan(sites)
        audited = _check_compute(memory_spec, cards, sites, result)
        return {
            "exact_cards_feasible": True,
            "checked_site_orders": checked_orders,
            "sites": list(sites),
            "widths": [stage["stop"] - stage["start"] for stage in audited],
            "stages": audited,
        }
    return {"exact_cards_feasible": False, "checked_site_orders": checked_orders,
            "sites": [], "widths": [], "stages": []}


def _route_loads(spec, sites, routing):
    _check(routing["status"] == "OPTIMAL", "The routing witness lacks a certified route score")
    links = spec["links"]
    _check(set(routing["per_edge"]) == set(links), "The physical-link receipt has a different edge set")
    _check(set(routing["group_transfers"]) == set(spec["groups"]), "The routing witness has different groups")
    demand = Counter()
    transfer_count = 0
    traversals = 0
    for name, group in spec["groups"].items():
        activation, feedback = _exact(group["activation_bps"]), _exact(group.get("feedback_bps", 0))
        expected = [(src, dst, "activation", activation) for src, dst in zip(sites, sites[1:]) if activation]
        if feedback and sites[-1] != sites[0]:
            expected.append((sites[-1], sites[0], "feedback", feedback))
        actual = routing["group_transfers"][name]
        _check(len(actual) == len(expected), f"{name} has missing or extra transfers")
        for row, (src, dst, phase, rate) in zip(actual, expected, strict=True):
            _check_fields(row, {"src": src, "dst": dst, "phase": phase, "bps": rate}, name)
            current, visited = src, {src}
            for edge in row["route"]:
                link = links[edge]
                _check(link["src"] == current and link["dst"] not in visited,
                       f"{name} follows a disconnected or nonsimple physical path")
                current = link["dst"]
                visited.add(current)
                demand[edge] += rate
                traversals += 1
            _check(current == dst, f"{name} did not reach its declared transfer destination")
            transfer_count += 1

    loads = {}
    for edge, row in links.items():
        background, capacity = _exact(row.get("background_bps", 0)), _exact(row["capacity_bps"])
        _check(capacity > 0, f"Physical link {edge} has a nonpositive capacity")
        total = background + demand[edge]
        loads[edge] = total / capacity
        _check_fields(routing["per_edge"][edge], {
            "src": row["src"], "dst": row["dst"], "capacity_bps": capacity, "background_bps": background,
            "inference_bps": Fraction(demand[edge]), "total_bps": total, "utilization": loads[edge],
        }, edge)
    peak = max(loads.values(), default=Fraction())
    hops = Fraction(sum(demand.values()))
    hottest = sorted(edge for edge, load in loads.items() if load == peak)
    _check(sorted(routing["hottest_edges"]) == hottest, "The stored peak links do not match the loads")
    _check_fields(routing, {"peak": peak, "bit_hops": hops}, "route score")
    return peak, hops, hottest, transfer_count, traversals


def verify_plan(spec, cards, result):
    """Independently reconstruct a returned plan's eligibility and ranking scores."""
    if result["status"] == "INFEASIBLE":
        _check(all(result[key] is None for key in ("witness", "peak", "bit_hops", "max_gpu_busy")),
               "A plan marked infeasible still has a witness or objective")
        return {"status": "INFEASIBLE", "witness_verified": False}

    _check(result["status"] == "OPTIMAL", "Expected an optimal plan or an explicit infeasible status")
    witness = result["witness"]
    sites = witness["sites"]
    checked = _check_compute(spec, cards, sites, witness["compute"])
    peak, hops, hottest, transfers, traversals = _route_loads(spec, sites, witness["routing"])
    busy = max(_exact(stage["busy_fraction"]) for stage in checked)
    _check_fields(result, {"peak": peak, "bit_hops": hops, "max_gpu_busy": busy}, "deployment rank")
    return {
        "status": "OPTIMAL", "witness_verified": True,
        "rank": {"peak": _receipt(peak), "bit_hops": _receipt(hops), "max_gpu_busy": _receipt(busy),
                 "sites": list(sites)},
        "hottest_edges": hottest,
        "network_capacity_sufficient": peak <= 1,
        "stages_checked": len(checked),
        "transfers_checked": transfers,
        "link_traversals_checked": traversals,
        "edge_records_checked": len(spec["links"]),
    }
