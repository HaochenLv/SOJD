"""Two-path enumeration limit and exact rate calculations."""
from fractions import Fraction
from run_two_pod import HierarchicalRouter
from counted_router import CountedRouter
from capacity_baseline import rational


def pair(value):
    q = Fraction(value)
    return {"numerator": q.numerator, "denominator": q.denominator}


class TwoPathRouter(HierarchicalRouter):
    """Reuse exact counted enumeration with room for 5**6 two-path allocations."""

    def __init__(self, spec, paths):
        CountedRouter.__init__(self, spec, enumeration_limit=5**6)
        self.paths = paths


def sustainable(plan, spec):
    by_edge = plan["witness"]["routing"]["per_edge"]
    residual_peak = max(rational(row["inference_bps"]) /
                        (rational(spec["links"][name]["capacity_bps"])
                         - rational(spec["links"][name].get("background_bps", 0)))
                        for name, row in by_edge.items())
    inverse = max(rational(plan["max_gpu_busy"]), residual_peak)
    return pair(Fraction(1, 1) / inverse)


def rank(plan):
    return tuple(rational(plan[key]) for key in ("peak", "bit_hops", "max_gpu_busy"))
