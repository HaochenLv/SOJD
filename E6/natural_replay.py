"""Replay four disjoint 2% streams at their original arrival times in Helix."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import e6_common as E

sys.path.insert(0, str(E.REV / "E5_workload"))
import windows as W

RECORDS = E.REV / "records" / "E6"
PLACEMENT = {
    "deployment.json": "5ddafd8ec10f0778707115e1a00a55bcde987b2fb3bedcb1a6b91c4f8c352dbe",
    "plan_012.json": "76c8ee118d342e1eedd76f58f747ebf9f7bb88e1f807c93fa18c2772d91e5d92",
}
SLICES = "1bbb072470dc6a4591183419d316681bd34e732013e003fef7005ebdaefd8331"


def make_batches():
    batches, seen, counts = {}, set(), [0] * 4
    for group in range(4):
        for win in range(4):
            rows = [r for r in W.records(win, 8) if W.bucket(r[0]) // 2 == group]
            if group == 0 and rows != list(W.records(win, 2)):
                raise ValueError("First stream differs from the 2% workload")
            events = []
            for line, t, p, o in rows:
                if line in seen or not (0 <= t < 360 * 10**9 and p > 0 and o > 0 and p + o <= 1536):
                    raise ValueError(f"Invalid or repeated request on source line {line}")
                if events and t < events[-1]["arrival_ns"]:
                    raise ValueError(f"Unordered requests in window {win}")
                seen.add(line)
                counts[group] += t >= 60 * 10**9
                events.append(dict(line=line, arrival_ns=t, p=p, o=o))
            batches[f"g{group}_w{win}"] = dict(
                win=win, window_s=360, rpm=len(events) / 6, events=events)
    if counts != [228, 232, 227, 206] or len(seen) != 1064:
        raise ValueError(f"Unexpected measured counts {counts} or total arrivals {len(seen)}")
    return batches


def prepare(helix, out):
    E.check(helix)
    ref = E.read(RECORDS / "replay_metadata.json")
    if ref["commit"] != E.COMMIT or ref["replay_sha256"] != E.sha(E.HERE / "replay.py"):
        raise ValueError("Helix version or replay program differs from the reference")
    for name, digest in PLACEMENT.items():
        if E.sha(RECORDS / name) != digest:
            raise ValueError(f"Unexpected deployment input: {name}")
    if E.read(RECORDS / "deployment.json")["winner"] != "012" or not E.read(
            RECORDS / "plan_012.json")["audit"]["witness_verified"]:
        raise ValueError("Expected the verified SOJD placement 012")
    if not W.SOURCE.is_file():
        raise FileNotFoundError("First regenerate E5_workload/eligible.csv with E5_workload/rebuild.py")
    batches = make_batches()
    out.mkdir(parents=True, exist_ok=False)
    (out / "work").mkdir()
    for name in PLACEMENT:
        shutil.copyfile(RECORDS / name, out / name)
    E.dump(out / "slices.json", batches)
    if E.sha(out / "slices.json") != SLICES:
        raise ValueError("Reconstructed streams differ from the original replay inputs")
    return batches


def verify_replay(out, batches):
    ref = E.read(RECORDS / "replay_metadata.json")
    meta = E.read(out / "replay_metadata.json")
    if meta["slices_sha256"] != SLICES or any(meta[k] != ref[k] for k in
                                             ("commit", "replay_sha256", "layout_checks")):
        raise ValueError("Unexpected replay inputs or layout checks")
    failed = []
    for key, batch in batches.items():
        for arm in ("helix", "sojd"):
            path = out / f"{arm}_{key}.json"
            result = E.read(path) if path.is_file() else {}
            if result.get("status") != "COMPLETE" or len(result.get("rows", [])) != len(batch["events"]):
                failed.append(path.name)
    if failed:
        raise RuntimeError("Missing or incomplete replays: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helix", type=Path, required=True, help="Pinned official Helix checkout")
    parser.add_argument("--helix-python", type=Path, required=True, help="Helix Python executable")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--pkgs", type=Path, help="Optional directory of Helix dependencies")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new output directory")
    if not args.helix_python.is_file() or (args.pkgs and not args.pkgs.is_dir()):
        parser.error("Check the Helix Python executable and dependency directory")
    helix, out = args.helix.resolve(), args.out.resolve()
    batches = prepare(helix, out)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    # Preserve the virtual environment when the executable is a symlink.
    cmd = [str(args.helix_python.absolute()), "-B", str(E.HERE / "replay.py"),
           "--helix", str(helix), "--out", str(out)]
    if args.pkgs:
        cmd.extend(["--pkgs", str(args.pkgs.resolve())])
    subprocess.run(cmd, check=True, env=env)
    verify_replay(out, batches)
    subprocess.run([sys.executable, "-B", str(E.HERE / "natural_results.py"),
                    "--input", str(out), "--check-against", str(RECORDS / "natural")],
                   check=True, env=env)


if __name__ == "__main__":
    main()
