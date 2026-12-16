"""Rebuild the length-only input from Microsoft Azure Code, using Python stdlib."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

from arrivals import FILTERED_SHA256, N, SOURCE, work_ns

COMMIT = "215becdacba1ce682c7368642ce97d5a332de7a6"
URL = ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
       f"{COMMIT}/data/AzureLLMInferenceTrace_code.csv")
ORIGINAL_SHA256 = "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6"
LF_SHA256 = "f52ab08fbecc4c765b9ef424bb4d80b041ad8b789b6f96b9c2979ac72037e9ff"


def reconstruct(raw):
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != LF_SHA256:
        raise ValueError("Azure Code data mismatch. Check the source and release.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    rows = [(i, int(r["ContextTokens"]), int(r["GeneratedTokens"]))
            for i, r in enumerate(reader, start=2)]
    pairs = [(i, p, o) for i, p, o in rows if p > 0 and o > 0 and p + o <= 1536]
    observed = (len(rows), len(pairs), sum(p + o - 1 for _, p, o in pairs),
                sum(o - 1 for _, _, o in pairs), sum(work_ns(p, o) for _, p, o in pairs))
    if observed != (8819, N, 2_978_781, 111_390, 202_015_898_000):
        raise ValueError(f"Planning calibration mismatch {observed}")
    data = ("line,prompt_tokens,output_tokens\n" +
            "".join(f"{i},{p},{o}\n" for i, p, o in pairs)).encode("ascii")
    if hashlib.sha256(data).hexdigest() != FILTERED_SHA256:
        raise ValueError("Filtered CSV hash mismatch")
    if not SOURCE.exists() or SOURCE.read_bytes() != data:
        SOURCE.write_bytes(data)
    print(f"Input SHA-256 {hashlib.sha256(raw).hexdigest()}")
    print(f"{SOURCE.name} SHA-256 {FILTERED_SHA256}, {N} records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--source", type=Path, help="Local AzureLLMInferenceTrace_code.csv")
    method.add_argument("--download", action="store_true", help="Use the Azure public CSV")
    args = parser.parse_args()
    if args.download:
        with urlopen(URL, timeout=60) as stream:
            reconstruct(stream.read())
    else:
        reconstruct(args.source.read_bytes())
