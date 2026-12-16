"""Audit E4 workload composition and repeatability. No serving model is run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from fractions import Fraction
from statistics import fmean

from arrivals import (HERE, N, STRATA, SOURCE, FILTERED_SHA256, work_ns,
                      population, permutation, arrivals, _schedule)
from reconstruct import URL, ORIGINAL_SHA256, LF_SHA256

GRIDS = {
    "compute": (222.90324893142815, [.1, .15, .2, .25, .3, .35, .4, .45, .5,
                                    .6, .7, .8, .9, .95, 1, 1.05, 1.2]),
    "link": (40.87495806010767, [.25, .4, .5, .6, .7, .8, .9, .95, 1, 1.05, 1.2]),
}


def digest_rows(rows):
    data = "".join(",".join(map(str, r)) + "\n" for r in rows).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def means(rows):
    """All statistics are per request, with output including the first token."""
    return dict(prompt=fmean(p for _, p, o in rows),
                output=fmean(o for _, p, o in rows),
                activation=fmean(p + o - 1 for _, p, o in rows),
                feedback=fmean(o - 1 for _, p, o in rows),
                work_l4_ms=fmean(work_ns(p, o) for _, p, o in rows) / 1e6)


def validate_population():
    ranked = population()
    assert len(ranked) == len({r[0] for r in ranked}) == N
    assert all(p > 0 and o > 0 and p + o <= 1536 for _, p, o in ranked)
    strata = {r[0]: j for j in range(STRATA)
              for r in ranked[j*N//STRATA:(j+1)*N//STRATA]}
    fixture_path = HERE.parent / "E4_inputs" / "bg60.json"
    if fixture_path.exists():
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        c = fixture["case"]
        assert (c["model"], c["cards"], c["trace"]) == ("30b", 10, "code")
        cal = fixture["calibration"]
        knots = fixture["profile"]["prompt_knots_ns_by_kind"]["l4"]
        batch = fixture["profile"]["decode_ns_by_kind_and_batch"]["l4"][4]
        total = 0
        for _, p, o in ranked:
            t = next(a + Fraction((b-a)*(p-x), y-x)
                     for (x, a), (y, b) in zip(knots, knots[1:]) if x <= p <= y)
            total += t
            assert work_ns(p, o) == t + Fraction((o-1)*batch, 4)
        assert cal["prompt_ns"]["l4"] == total
        assert sum(o-1 for _, p, o in ranked) == cal["feedback"]
        assert sum(p+o-1 for _, p, o in ranked) == cal["activation"]
    hashes = {}
    for rep in range(3):
        perm = permutation(rep)
        assert sorted(perm) == sorted(ranked)
        for i in range(0, N, STRATA):
            rows = perm[i:i+STRATA]
            assert len({strata[r[0]] for r in rows}) == len(rows)
        hashes[rep] = digest_rows(perm)
        assert arrivals(60, rep, N+1)[-1] == (N*10**9, *permutation(rep, 1)[0][1:])
        assert arrivals(60, rep, 0) == []
        assert len(arrivals(Fraction(9, 5), rep, 600)) == 18
    assert len(set(hashes.values())) == 3
    return hashes


def report(duration=600, warmup=120, extra_compute=(), extra_link=(), stem="audit"):
    if not 0 <= warmup < duration:
        raise ValueError("Expected 0 <= warmup < duration")
    hashes = validate_population()
    ref = means(population())
    table = []
    for case, (capacity, grid) in GRIDS.items():
        extra = extra_compute if case == "compute" else extra_link
        for factor in sorted(set(grid).union(extra)):
            rpm = capacity * round(factor * 100, 9) / 100
            for rep in range(3):
                seq = list(_schedule(rpm, rep, duration))
                triples = arrivals(rpm, rep, duration)
                assert [(t, p, o) for t, _, p, o in seq] == triples
                assert all(0 <= t < duration*10**9 for t, _, _ in triples)
                assert all(a[0] < b[0] for a, b in zip(seq, seq[1:]))
                assert len(seq) <= N and len({r[1] for r in seq}) == len(seq)
                for start in sorted({0, warmup}):
                    subset = [r for r in seq if r[0] >= start*10**9]
                    rows = [r[1:] for r in subset]
                    stats = means(rows)
                    table.append(dict(case=case, factor=factor, rpm=rpm, rep=rep,
                                      start_s=start, stop_s=duration, n=len(rows),
                                      **stats, **{k+"_dev_pct": 100*(v/ref[k]-1)
                                                  for k, v in stats.items()},
                                      source_rows_sha256=digest_rows(rows),
                                      triples_sha256=digest_rows((r[0], *r[2:]) for r in subset)))
    with (HERE / (stem+".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    sections = {}
    for case in GRIDS:
        for start in sorted({0, warmup}):
            part = [r for r in table if r["case"] == case and r["start_s"] == start]
            keys = ["n", *[k+"_dev_pct" for k in ref]]
            sections[f"{case}_{start}_{duration}"] = {
                "runs": len(part),
                "ranges": {k: [min(r[k] for r in part), max(r[k] for r in part)] for k in keys}}
    files = ["arrivals.py", "reconstruct.py", "audit.py", stem+".csv"]
    manifest = dict(python=platform.python_version(), input_url=URL, raw_sha256=ORIGINAL_SHA256,
                    lf_sha256=LF_SHA256, filtered_file=SOURCE.name, filtered_sha256=FILTERED_SHA256,
                    n=N, means=ref, strata=STRATA, permutations_sha256=hashes, windows=sections,
                    files_sha256={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    (HERE / (stem+".json")).write_text(json.dumps(manifest, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--extra-compute", type=float, nargs="*", default=[])
    parser.add_argument("--extra-link", type=float, nargs="*", default=[])
    parser.add_argument("--stem", default="audit", help="Base name for the CSV and JSON outputs")
    params = parser.parse_args()
    if not params.stem.replace("_", "").isalnum():
        parser.error("--stem must use only letters, numbers and underscores")
    report(**vars(params))
