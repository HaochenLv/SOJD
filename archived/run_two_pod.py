"""Hierarchical path menus and physical witness checks."""
from fractions import Fraction
from counted_router import CountedRouter
from folded_routing import _pair_menu
from formal_audit import _check_compute, verify_plan


class HierarchicalRouter(CountedRouter):
    def __init__(self, spec, paths):
        super().__init__(spec)
        self.paths = paths

    def _menu(self, src, dst):
        pair = src, dst
        if pair in self.catalog:
            self.statistics["path_catalog_hits"] += 1
        else:
            self.catalog[pair] = _pair_menu(self.paths[pair])
            self.statistics["distinct_endpoint_pairs"] = len(self.catalog)
        return self.catalog[pair]


def exact(receipt):
    return Fraction(**receipt)


def audit(spec, cards, result, paths):
    verification = verify_plan(spec, cards, result)
    if not verification["witness_verified"]:
        raise ValueError("Expected a feasible planned deployment")
    witness = result["witness"]
    for transfers in witness["routing"]["group_transfers"].values():
        for transfer in transfers:
            pair = transfer["src"], transfer["dst"]
            if tuple(transfer["route"]) not in paths[pair]:
                raise ValueError("A selected transfer violated the shared hierarchical route policy")
    if "stage_one_witness" in witness:
        shadow = witness["stage_one_witness"]
        initial = _check_compute(spec, cards, shadow["sites"], shadow["compute"])
        final = witness["compute"]["stages"]
        if ([stage["stop"] for stage in initial] != [stage["stop"] for stage in final]
                or max(exact(stage["busy_fraction"]) for stage in initial)
                != exact(result["stage_one_gpu_busy"])):
            raise ValueError("The staged method did not preserve its compute-optimal widths")
        verification["stage_one_witness_verified"] = True
    return verification
