"""Recover Table 9 from the 30B trace replays. Add --with-data to recompute TTFT."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "records" / "E5"
NS = 10**9


def check(group, jobs, with_data):
    name, method, share = group["name"], group["method"], int(group["share"])
    runs = [job for job in jobs if (job["name"], job["method"], job["share"]) == (name, method, share)]
    assert sorted(j["win"] for j in runs) == [0, 1, 2, 3]
    measured = complete = 0
    times = []
    for job in runs:
        for key in ("hot", "quiet", "forecast", "actual", "early", "step"):
            assert job[key] == int(group[key])
        with gzip.open(DATA / "trials" / (job["key"] + ".json.gz"), "rt", encoding="utf8") as f:
            run = json.load(f)
        assert run["key"] == job["key"]
        metrics = run["metrics"]
        measured += metrics["arrivals"]
        complete += metrics["in_cohort_complete"]
        if with_data:
            from windows import arrivals
            cohort = [(t, first, last) for (t, _, _), (_, first, last) in zip(
                arrivals(job["win"], share), run["receipts"], strict=True) if 60*NS <= t < 360*NS]
            assert len(cohort) == metrics["arrivals"]
            assert sum(last < 360*NS for _, _, last in cohort) == metrics["in_cohort_complete"]
            times.extend((first - t) / NS for t, first, _ in cohort)
    assert measured == int(group["arrivals"]) and complete == int(group["timely"])
    p95 = float(group["p95_ttft"])
    if with_data:
        assert sorted(times)[(95*len(times) + 99)//100 - 1] == p95
    return measured, complete, p95


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true", help="Use rebuilt E5_workload/eligible.csv")
    args = parser.parse_args()
    if args.with_data:
        sys.path.insert(0, str(ROOT / "E5_workload"))
    jobs = json.loads((DATA / "protocol.json").read_bytes())["jobs"]
    with (DATA / "summary.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    results = {}
    for row in rows:
        if (row["hot"], row["quiet"], row["share"], row["actual"]) != ("200", "300", "8", "60"):
            continue
        key = (int(row["early"]), int(row["step"]), int(row["forecast"]), row["method"])
        if key[:2] not in ((60, 0), (90, 90)):
            continue
        assert key not in results
        results[key] = check(row, jobs, args.with_data)
    print("Table 9 | Actual (%) | Estimated (%) | Completed | P95 TTFT (s)")
    for early, step, estimates in [(60, 0, [40, 50, 60]), (60, 0, [70, 80]), (90, 90, [60])]:
        for method, label in [("capacity", "Capacity-first"), ("sojd", "SOJD")]:
            outcomes = {results[early, step, est, method] for est in estimates}
            assert len(outcomes) == 1
            n, complete, p95 = outcomes.pop()
            print(label, "90 -> 60" if step else "60", ", ".join(map(str, estimates)),
                  f"{complete}/{n}", f"{p95:.2f}", sep=" | ")


if __name__ == "__main__":
    main()
