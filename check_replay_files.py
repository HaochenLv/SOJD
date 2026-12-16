"""Compare portable sources and optionally regenerated outputs with recorded hashes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fingerprint(path, mode):
    raw = path.read_bytes()
    if mode == "sha256_lf":
        raw = raw.replace(b"\r\n", b"\n")
    if mode == "plan":
        data = json.loads(raw)
        for method in data["plans"].values():
            method.pop("timing_ns", None)
        raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-data", action="store_true", help="Also check the two generated inputs")
    parser.add_argument("--with-results", action="store_true", help="Also check the generated plans and tables")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "replay_hashes.json").read_bytes())
    keys = ["portable"]
    if args.with_data:
        keys.append("workloads")
    if args.with_results:
        keys.append("results")
    for name in keys:
        for rel, rule in manifest[name].items():
            if fingerprint(ROOT / rel, rule["mode"]) != rule["digest"]:
                raise SystemExit("Different content in " + rel)
        print(name, len(manifest[name]), "checks passed")


if __name__ == "__main__":
    main()
