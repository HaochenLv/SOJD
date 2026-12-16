"""Controlled-rate workload using the 2023 Azure Code planning population."""
from __future__ import annotations

import csv
import hashlib
import io
import random
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "code1536.csv"
FILTERED_SHA256 = "06a462daefd4d945c20dee95ba480b1c9645eeda6fa8160273ee6b4fcc791c3b"
N, STRATA = 4503, 32
MINUTE_NS = 60_000_000_000
# LLaMA-1 30B L4, per-layer prefill times (ms) at 0, 250, ..., 1750 tokens.
PREFILL_MS = (0, 8, 13, 19, 24, 29, 35, 40)
DECODE_BATCH4_NS = 4_700_000


def work_ns(prompt, output):
    """Reference L4 per-layer work, counting the first output token in prefill."""
    j, rem = divmod(prompt, 250)
    prefill = (250 - rem) * PREFILL_MS[j] + rem * PREFILL_MS[j + 1]
    return prefill * 4_000 + (output - 1) * (DECODE_BATCH4_NS // 4)


@lru_cache(maxsize=1)
def population():
    """Rank by profiled work, resolving exact ties by original CSV line."""
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FILTERED_SHA256:
        raise ValueError("Unexpected filtered CSV. Run reconstruct.py to rebuild.")
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    next(reader)
    rows = [tuple(map(int, r)) for r in reader]
    return tuple(sorted(rows, key=lambda r: (work_ns(r[1], r[2]), r[0])))


@lru_cache(maxsize=12)
def permutation(rep, epoch=0):
    """One permutation of source lines and paired lengths per replicate and epoch."""
    if rep not in (0, 1, 2) or type(rep) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("rep must be 0, 1 or 2 and epoch must be a nonnegative integer")
    rng = random.Random(rep + 3 * epoch)
    ranked = population()
    pools = [list(ranked[j*N//STRATA:(j+1)*N//STRATA]) for j in range(STRATA)]
    for pool in pools:
        rng.shuffle(pool)
    rows = []
    while len(rows) < N:
        block = [j for j, pool in enumerate(pools) if pool]
        rng.shuffle(block)
        rows.extend(pools[j].pop() for j in block)
    return tuple(rows)


def _schedule(rpm, rep, duration):
    """Yield arrival ns, source line number and paired lengths over [0, duration)."""
    rate, seconds = Fraction(str(rpm)), Fraction(str(duration))
    if not 0 < rate <= MINUTE_NS or seconds < 0:
        raise ValueError("Expected 0 < rpm <= 60e9 and duration >= 0 seconds")
    interval = MINUTE_NS / rate
    count = rate * seconds / 60
    n = -(-count.numerator // count.denominator)
    for i in range(n):
        epoch, offset = divmod(i, N)
        if offset == 0:
            rows = permutation(rep, epoch)
        yield (i * interval.numerator // interval.denominator, *rows[offset])


def arrivals(rpm, rep, duration):
    """List of integer (arrival_ns, prompt_tokens, output_tokens) triples.

    Duration is measured in seconds. Seeds 0, 1 and 2 share no generator state.
    Rates and durations may be decimal strings, integers, floats or Fractions.
    """
    return [(t, p, o) for t, _, p, o in _schedule(rpm, rep, duration)]
