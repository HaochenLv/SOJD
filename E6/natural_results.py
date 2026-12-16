"""Reduce paired Helix runs to Table 10 or verify the distributed measurements."""
import argparse
import csv
import math
from pathlib import Path

ARMS = ("helix", "sojd")
COLUMNS = ["sample", "window", "index"] + [
    f"{arm}_{key}" for arm in ARMS for key in ("completed", "ttft_s", "tpot_s")
]


def require(valid, message):
    if not valid:
        raise ValueError(message)


def reduce_runs(folder):
    import e6_common as e
    batches = e.read(folder / "slices.json")
    meta = e.read(folder / "replay_metadata.json")
    require(e.sha(folder / "slices.json") == meta["slices_sha256"], "Wrong trace slices")
    require(e.sha(e.HERE / "replay.py") == meta["replay_sha256"] and
            e.COMMIT == meta["commit"], "Wrong replay program")
    plan = e.read(folder / "plan_012.json")
    require(plan["audit"]["witness_verified"], "Unverified plan")
    chain = [e.gpu_idx(s["gpu"]) for s in plan["solution"]["witness"]["compute"]["stages"]]
    allowed = set(meta["layout_checks"]["helix"]["connected"])
    output, seen = [], set()
    for g in range(4):
        for w in range(4):
            key = f"g{g}_w{w}"
            events = batches[key]["events"]
            runs = [e.read(folder / f"{arm}_{key}.json") for arm in ARMS]
            for run in runs:
                require(run["status"] == "COMPLETE" and run["win"] == w and
                        run["window_s"] == 360, f"Invalid run {key}")
            i = 0
            for ev, h, s in zip(events, runs[0]["rows"], runs[1]["rows"], strict=True):
                t = ev["arrival_ns"] / 1e9
                require(0 <= t < 360 and ev["line"] not in seen, f"Invalid arrival {key}")
                seen.add(ev["line"])
                require(s["physical_chain"] == chain and set(h["physical_chain"]) <= allowed,
                        f"Unexpected placement {key}")
                data = [g, w, i]
                for row in (h, s):
                    require(all(row[k] == v for k, v in ev.items()), f"Unpaired event {key}")
                    times = row["sink_times_s"]
                    require(len(times) == ev["o"] > 0 and times == sorted(times)
                            and t <= times[0] and math.isfinite(times[-1]), f"Bad timing {key}")
                    data.extend([int(times[-1] <= 360), times[0] - t,
                                 (times[-1] - times[0]) / (len(times)-1) if len(times) > 1 else ""])
                if t >= 60:
                    output.append(dict(zip(COLUMNS, map(str, data), strict=True)))
                    i += 1
    require(len(seen) == 1064, "Unexpected workload size")
    return output


def p95(values):
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def summarize(rows):
    samples, windows = [], []
    require(len(rows) == 893, "Wrong measurement count")
    for row in rows:
        require(bool(row["sojd_tpot_s"]) == bool(row["helix_tpot_s"]), "Mismatched TPOT cohort")
        for arm in ARMS:
            require(row[arm+"_completed"] in ("0", "1"), "Invalid completion flag")
            for k in ("ttft_s", "tpot_s"):
                x = row[arm+"_"+k]
                require((k == "tpot_s" and x == "") or 0 <= float(x) < math.inf, "Invalid time")

    def stats(batch, **labels):
        for arm in ARMS:
            tt = [float(v[arm+"_ttft_s"]) for v in batch]
            tp = [float(v[arm+"_tpot_s"]) for v in batch if v[arm+"_tpot_s"]]
            yield {**labels, "layout": arm, "arrivals": len(tt),
                   "completed": sum(int(v[arm+"_completed"]) for v in batch),
                   "n_tpot": len(tp), "p95_ttft_s": p95(tt), "p95_tpot_s": p95(tp)}

    for g, count in enumerate([228, 232, 227, 206]):
        group = [r for r in rows if r["sample"] == str(g)]
        require(len(group) == count, f"Sample {g} has unexpected size")
        samples.extend(stats(group, sample=g))
        require(all(r["window"] in ("0", "1", "2", "3") for r in group), "Invalid window")
        for w in range(4):
            batch = [r for r in group if r["window"] == str(w)]
            require([int(r["index"]) for r in batch] == list(range(len(batch))), "Wrong pairing")
            windows.extend(stats(batch, sample=g, window=w))
    pooled = list(stats(rows))
    return {"table10.csv": pooled, "by_sample.csv": samples, "by_window.csv": windows}


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def compare(expected, actual, label):
    require(len(expected) == len(actual), f"Wrong row count in {label}")
    for i, (a, b) in enumerate(zip(expected, actual)):
        require(a.keys() == b.keys(), f"Different columns in {label}")
        for k, value in a.items():
            if str(value) != str(b[k]):
                require(k.endswith("_s") and math.isclose(float(value), float(b[k]),
                        abs_tol=1e-8, rel_tol=1e-10), f"Mismatch in {label}, row {i+1}, {k}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Fresh replay directory")
    src.add_argument("--verify", type=Path, help="Directory of compact measurements")
    dst = parser.add_mutually_exclusive_group()
    dst.add_argument("--output", type=Path, help="New directory for reduced CSV files")
    dst.add_argument("--check-against", type=Path, help="Reference CSV directory")
    args = parser.parse_args()
    if bool(args.input) != bool(args.output or args.check_against):
        parser.error("Use --verify alone or --input with --output or --check-against")
    rows = read(args.verify / "measurements.csv") if args.verify else reduce_runs(args.input)
    tables = summarize(rows)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in {"measurements.csv": rows, **tables}.items():
            with (args.output / name).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    else:
        ref = args.verify or args.check_against
        if args.input:
            compare(read(ref / "measurements.csv"), rows, "measurements.csv")
        for name, table in tables.items():
            compare(read(ref / name), table, name)
    for row in tables["table10.csv"]:
        print("Table 10 | {layout} | {completed}/{arrivals} | P95 TTFT {p95_ttft_s:.2f} s"
              " | P95 TPOT {p95_tpot_s:.2f} s/token".format(**row))


if __name__ == "__main__":
    main()
