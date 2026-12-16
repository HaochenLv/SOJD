"""Prepare the first four full six-minute windows from the Azure Code prefix."""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from windows import SOURCE, DIGEST, DURATION

URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/"
       "dataset-llm-2024/AzureLLMInferenceTrace_code_1week.csv")
SIZE = 2**21
RANGE = f"bytes=0-{SIZE-1}"
PREFIX_DIGEST = "87a8c4727b1d9866ffcb500a89dff3ee8cbfa61e00a9ad8c3bd621cbd57a6795"


def build(raw):
    if len(raw) != SIZE or sha256(raw).hexdigest() != PREFIX_DIGEST:
        raise ValueError("The source prefix does not match the pinned Azure Code release")
    lines = raw.splitlines(keepends=True)
    if not lines[-1].endswith(b"\n"):
        lines.pop()
    if len(lines) != 50901 or lines[0].strip() != b"TIMESTAMP,ContextTokens,GeneratedTokens":
        raise ValueError("Unexpected CSV schema or record count")
    data = ["window,line,arrival_ns,prompt_tokens,output_tokens\n"]
    previous = -1
    for i, row in enumerate(lines[1:], start=2):
        stamp, a, b = row.decode("ascii").strip().split(",")
        d = datetime.fromisoformat(stamp)
        if i == 2:
            start = d
        elapsed = (d-start) // timedelta(microseconds=1) * 1_000
        if elapsed < previous:
            raise ValueError(f"Out-of-order timestamp on line {i}")
        previous = elapsed
        w, offset = divmod(elapsed, DURATION * 10**9)
        if w >= 4:
            break
        p, o = int(a), int(b)
        if p > 0 and o > 0 and p + o <= 1536:
            data.append(f"{w},{i},{offset},{p},{o}\n")
    encoded = "".join(data).encode("ascii")
    if sha256(encoded).hexdigest() != DIGEST or i != 33618:
        raise ValueError("Unexpected window coverage or derived CSV")
    if not SOURCE.exists() or SOURCE.read_bytes() != encoded:
        SOURCE.write_bytes(encoded)
    print(f"{SOURCE.name}  {len(data)-1} rows  SHA256 {DIGEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--source", type=Path, help="Local raw CSV or 2 MiB prefix")
    method.add_argument("--download", action="store_true", help="Fetch only the pinned prefix")
    args = parser.parse_args()
    if args.download:
        request = Request(URL, headers={"Range": RANGE, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != "bytes 0-2097151/691989454":
                raise ValueError("Expected HTTP partial content. Provide a local CSV instead.")
            build(response.read(SIZE))
    else:
        with args.source.open("rb") as source:
            build(source.read(SIZE))
