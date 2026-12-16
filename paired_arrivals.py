"""Verify the paired arrival-rate sweep and print the six rows of Table 8.

--verify DIR uses only paired.json and paired.csv in DIR.
--replay DIR also runs both archived deployments on the same arrival streams.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
METHODS = {"capacity": "Capacity-first", "sojd": "SOJD"}
LINKS = {"compute": "200, 300", "link": "24, 24"}
MINUTES = 8


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"], row["pct"]].append(row)
    assert len(groups) == 29
    assert [sum(s == scene for s, _ in groups) for scene in LINKS] == [17, 12]
    result = {}
    for (scene, pct), runs in sorted(groups.items()):
        assert sorted(r["seed"] for r in runs) == [0, 1, 2]
        rpm = runs[0]["rpm"]
        assert all(r["rpm"] == rpm and r["arrivals"] > 0 for r in runs)
        row = dict(scene=scene, pct=pct, rpm=rpm)
        for key in METHODS:
            passes = 0
            for r in runs:
                m = r[key]
                assert m["completed"] >= 0 and 0 <= m["peak_load"] <= 1
                limit = max(5, 0.05 * r["arrivals"])
                net = r["arrivals"] - m["completed"]
                passes += max(net, MINUTES * m["growth_rpm"]) <= limit
            row[key + "_passes"] = passes
            row[key + "_served_rpm"] = median(r[key]["completed"] / MINUTES for r in runs)
            row[key + "_peak_load"] = median(r[key]["peak_load"] for r in runs)
        result[scene, pct] = row
    return result


def replay_all(rows):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "E4_workload")]
    from arrivals import arrivals
    from dynamic import replay

    plans = {s: json.loads((ROOT / "records" / "E4" / (s + ".json")).read_bytes())
             for s in LINKS}

    def check(row):
        scene, rpm, seed = row["scene"], row["rpm"], row["seed"]
        stream = arrivals(rpm, seed, 600)
        for key in METHODS:
            metrics, _ = replay(plans[scene], key, stream, 600, 120)
            assert metrics["arrivals"] == row["arrivals"] and not metrics["rejected"]
            for field in ("completed", "growth_rpm", "peak_load"):
                assert metrics[field] == row[key][field], (scene, rpm, seed, key, field)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for i, _ in enumerate(workers.map(check, rows), 1):
            if i % 10 == 0 or i == len(rows):
                print(f"Replayed {i}/{len(rows)} paired trials", flush=True)


def rounded(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", type=Path, metavar="DIR")
    group.add_argument("--replay", type=Path, metavar="DIR")
    args = parser.parse_args()
    directory = args.verify or args.replay
    rows = json.loads((directory / "paired.json").read_bytes())
    summary = summarize(rows)
    with (directory / "paired.csv").open(encoding="ascii", newline="") as f:
        reference = list(csv.DictReader(f))
    assert reference == [{k: str(v) for k, v in r.items()} for r in summary.values()]
    if args.replay:
        replay_all(rows)
    print("Verified 29 arrival rates and three paired runs per rate.")
    print("Planner | Ingresses (Mb/s) | Arrival (req/min) | Throughput (req/min) | Peak (%) | Passes")
    for label in [("compute", 40), ("compute", 45), ("link", 85)]:
        row = summary[label]
        for method, name in METHODS.items():
            print(name, LINKS[row["scene"]], rounded(row["rpm"]),
                  rounded(row[method + "_served_rpm"]), rounded(100 * row[method + "_peak_load"]),
                  row[method + "_passes"], sep=" | ")


if __name__ == "__main__":
    main()
