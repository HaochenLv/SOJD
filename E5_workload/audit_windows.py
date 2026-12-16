"""Audit input sizes, timing and deterministic thinning. No simulation."""
import argparse
import csv
import json
import statistics as st
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from rebuild import URL, PREFIX_DIGEST, SIZE, RANGE
from windows import HERE, SOURCE, DIGEST, DURATION, SHARES, records, arrivals

NS = 10**9
T0 = datetime.fromisoformat("2024-05-10T00:00:00.009930+00:00")
RAW_COUNTS = [8758, 8166, 8724, 7968]


def check_prefix(path):
    """Cross-check the derivative against source rows with separate time parsing."""
    with path.open("rb") as f:
        raw = f.read(SIZE)
    assert sha256(raw).hexdigest() == PREFIX_DIGEST
    lines = raw.splitlines()
    assert len(lines) == 50902 and not raw.endswith(b"\n")
    counts = [0] * 4
    previous = -1
    cohorts = [[] for _ in range(4)]
    for line, row in enumerate(lines[1:-1], 2):
        ts, p, o = row.decode("ascii").split(",")
        sec, us = ts.removesuffix("+00:00").split(" ")[1].split(".")
        assert ts.startswith("2024-05-10 ") and len(us) <= 9
        hh, mm, ss = map(int, sec.split(":"))
        ns = (hh*3600 + mm*60 + ss)*NS + int(us.ljust(9, "0")) - 9_930_000
        assert ns >= previous
        previous = ns
        w, t = divmod(ns, DURATION*NS)
        if w >= 4:
            break
        counts[w] += 1
        p, o = int(p), int(o)
        if p > 0 and o > 0 and p + o <= 1536:
            cohorts[w].append((line, t, p, o))
    assert counts == RAW_COUNTS and line == 33618
    for w, cohort in enumerate(cohorts):
        for share in SHARES:
            filtered = [r for r in cohort if
                        int(sha256(b"SOJD-E5:" + str(r[0]).encode()).hexdigest(), 16) % 100 < share]
            assert filtered == list(records(w, share))


def digest(rows):
    return sha256("".join(",".join(map(str, r)) + "\n" for r in rows).encode("ascii")).hexdigest()


def cv(values):
    return st.pstdev(values)/st.fmean(values)


def analyze(win, share):
    sample = list(records(win, share))
    triples = arrivals(win, share)
    n = len(sample)
    assert [r[1:] for r in sample] == triples
    assert all(type(x) is int for r in triples for x in r)
    assert all(0 <= t < DURATION*NS and p > 0 and o > 0 and p+o <= 1536 for t, p, o in triples)
    assert all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(sample, sample[1:]))
    gaps = [(y[0]-x[0])/1e6 for x, y in zip(triples, triples[1:])]
    start = T0 + timedelta(seconds=win * DURATION)
    stats = dict(win=win, share=share, start_utc=start.isoformat(),
                 stop_utc=(start+timedelta(seconds=DURATION)).isoformat(),
                 raw_n=RAW_COUNTS[win], eligible_n=len(arrivals(win, 100)), n=n,
                 realized_pct=100*n/len(arrivals(win, 100)), rpm=n*60/DURATION,
                 first_ns=triples[0][0], last_ns=triples[-1][0],
                 first_line=sample[0][0], last_line=sample[-1][0],
                 mean_gap_ms=st.fmean(gaps), interarrival_cv=cv(gaps),
                 max_gap_ms=max(gaps), ties=gaps.count(0),
                 mean_prompt=st.fmean(p for t, p, o in triples),
                 mean_output=st.fmean(o for t, p, o in triples),
                 mean_activation=st.fmean(p+o-1 for t, p, o in triples))
    for seconds in (1, 10, 60):
        bins = [0] * (DURATION // seconds)
        for t, _, _ in triples:
            bins[t//(seconds*NS)] += 1
        stats.update({f"counts_{seconds}s_cv": cv(bins),
                      f"counts_{seconds}s_peak": max(bins),
                      f"counts_{seconds}s_min": min(bins),
                      f"counts_{seconds}s_fano": st.pvariance(bins)/st.fmean(bins)})
    stats.update(records_sha256=digest(sample), triples_sha256=digest(triples))
    return stats


def main():
    table = [analyze(w, s) for w in range(4) for s in SHARES]
    for w in range(4):
        low, middle, full = [set(r[0] for r in records(w, s)) for s in SHARES]
        assert low < middle < full
    with (HERE/"window_stats.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    aggregate = {}
    for share in SHARES:
        part = [row for row in table if row["share"] == share]
        metrics = ("rpm", "interarrival_cv", "counts_10s_cv", "counts_60s_min",
                   "counts_60s_peak", "realized_pct", "mean_prompt", "mean_output")
        aggregate[share] = dict(requests=sum(r["n"] for r in part),
                                pooled_rpm=sum(r["n"] for r in part)*60/(4*DURATION),
                                ranges={k: [min(r[k] for r in part), max(r[k] for r in part)]
                                        for k in metrics})
    info = dict(source="Microsoft Azure LLM Inference Dataset 2024, Code", url=URL,
                asset_id=436400338, full_bytes=691989454,
                full_sha256_from_release="71de5c55cbc35f8f1ed0b6b7806b4cd1e9764b0058469725a6aac98023a1448f",
                full_sha256_verified_locally=False, http_range=RANGE, prefix_bytes=SIZE,
                archived_response=206, prefix_sha256=PREFIX_DIGEST,
                complete_data_rows_in_prefix=50900, discarded_partial_rows=1,
                t0_utc=T0.isoformat(), duration_s=DURATION, windows=4, original_rows=sum(RAW_COUNTS),
                original_lines_inclusive=[2, 33617], eligible_csv=SOURCE.name,
                eligible_csv_lf_sha256=DIGEST, shares=aggregate,
                files={f: sha256((HERE/f).read_bytes()).hexdigest() for f in
                       ("windows.py", "rebuild.py", "audit_windows.py", "window_stats.csv")})
    (HERE/"provenance.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(info["shares"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional raw prefix or full CSV for direct cross-check")
    args = parser.parse_args()
    if args.source:
        check_prefix(args.source)
    main()
