"""Shared site-order generation, plan receipts and GPU solver interface."""
from fractions import Fraction
from itertools import permutations
from compute_minimax import prepare_compute


def peak_busy(compute):
    return max(Fraction(**stage["busy_fraction"]) for stage in compute["stages"])


def to_fraction_pair(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def pack(plan, **extras):
    if plan is None:
        return {"status": "INFEASIBLE", "peak": None, "bit_hops": None, "max_gpu_busy": None,
                "witness": None, **extras}
    return {"status": "OPTIMAL", "peak": plan["routing"]["peak"], "bit_hops": plan["routing"]["bit_hops"],
            "max_gpu_busy": to_fraction_pair(peak_busy(plan["compute"])), "witness": plan, **extras}


def bounded_site_orders(spec, exact_cards):
    """Generate every allowed order that can use at most the available cards."""
    endpoints = {(tuple(group["entry_sites"]), tuple(group["exit_sites"]))
                 for group in spec["groups"].values()}
    if endpoints != {(("A",), ("E",))}:
        raise ValueError("This protocol fixes compute entry at A and exit at E")
    sites = {gpu["site"] for gpu in spec["gpus"].values()}
    card_bound = min(exact_cards, spec["num_layers"], len(spec["gpus"]),
                     spec.get("max_active_gpus", len(spec["gpus"])))
    if card_bound < exact_cards or not {"A", "E"}.issubset(sites) or card_bound < 2:
        return
    middle = sorted(sites - {"A", "E"})
    # Each distinct compute site must execute at least one stage on its own GPU.
    max_middle = min(len(middle), card_bound - 2)
    for count in range(max_middle + 1):
        for sequence in permutations(middle, count):
            yield ("A", *sequence, "E")
