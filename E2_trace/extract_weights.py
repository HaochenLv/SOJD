"""Rebuild or verify the E2 traffic aggregates. No raw trace is retained."""
from pathlib import Path
from fractions import Fraction
from hashlib import sha256
from urllib.request import urlopen
import argparse
import csv
import io
import json

HERE = Path(__file__).resolve().parent
COMMIT = "215becdacba1ce682c7368642ce97d5a332de7a6"
URL = ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
       f"{COMMIT}/data/AzureLLMInferenceTrace_conv.csv")
ORIGINAL = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
NORMALIZED = "be1f42e58b67bd9dd19681e7cba0c1d79ef83bd99669322ec5b439acb7360035"
WEIGHTS = "3dca2d9c613c5a693e107b331a10380883a9835a66c69f7414327c8db5e79409"


def aggregate(raw):
    assert sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == NORMALIZED
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    selected = []
    for line, row in enumerate(records, 2):
        p, o = int(row["ContextTokens"]), int(row["GeneratedTokens"])
        if p>0 and o>0 and p+o<=1536:
            selected.append((p+o, line, o))
    selected.sort()
    n = len(selected)
    assert len(records) == 19366 and n == 14011
    def totals(rows):
        return dict(activation=sum(t-1 for t, _, o in rows),
                    feedback=sum(o-1 for t, _, o in rows), count=len(rows))
    total = totals(selected)
    assert total == dict(activation=12125128, feedback=2883938, count=n)
    bins = {str(k): [totals(selected[i*n//k:(i+1)*n//k]) for i in range(k)]
            for k in (1,2,4,8,16)}
    for site_count in range(7,13):
        fixture = json.loads((HERE.parent/f"data/s{site_count}.json").read_bytes())
        for key, size in (("activation",16386), ("feedback",2)):
            expected = Fraction(6*8*size*total[key],60*n)
            actual = sum(Fraction(**g[key+"_bps"]) for g in fixture["spec"]["groups"].values())
            assert expected == actual
    data = (json.dumps(bins, indent=2)+"\n").encode("ascii")
    assert sha256(data).hexdigest() == WEIGHTS
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks")
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--source", type=Path, help="Path to AzureLLMInferenceTrace_conv.csv")
    method.add_argument("--download", action="store_true", help="Use the pinned Microsoft CSV")
    args = parser.parse_args()
    if args.download:
        with urlopen(URL, timeout=60) as src:
            data = aggregate(src.read())
    else:
        data = aggregate(args.source.read_bytes())
    output = HERE/"weights.json"
    if output.exists():
        if output.read_bytes() != data:
            raise ValueError("Existing weights.json differs from the pinned aggregate")
    else:
        output.write_bytes(data)
    print(f"weights.json verified  SHA-256 {WEIGHTS}")
