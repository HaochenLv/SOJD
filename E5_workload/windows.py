"""Fixed six-minute Azure 2024 Code windows. Python 3 standard library only."""
import csv
import io
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "eligible.csv"
DIGEST = "fab86577707d3c3af8db3288cc0117197a940dd4f72949bacad2b3234d85db9c"
DURATION = 360
SHARES = (2, 8, 100)


def bucket(line):
    """Use the physical CSV line, including the header as line 1."""
    key = f"SOJD-E5:{line}".encode("ascii")
    return int.from_bytes(sha256(key).digest(), "big") % 100


@lru_cache(maxsize=1)
def _load():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected eligible.csv. Regenerate with rebuild.py.")
    reader = csv.reader(io.StringIO(raw.decode("ascii")))
    next(reader)
    records = [[] for _ in range(4)]
    for row in reader:
        win, line, t, p, o = map(int, row)
        records[win].append((bucket(line), line, t, p, o))
    return tuple(tuple(r) for r in records)


def records(win, share):
    """Yield physical source line, relative nanoseconds, prompt and output tokens."""
    if type(win) is not int or not 0 <= win < 4:
        raise ValueError("win must be 0, 1, 2 or 3")
    if type(share) is not int or share not in SHARES:
        raise ValueError("share must be 2, 8 or 100")
    for key, line, t, p, o in _load()[win]:
        if key < share:
            yield line, t, p, o


def arrivals(win, share):
    """Return a new list of integer (arrival_ns, prompt_tokens, output_tokens) triples."""
    return [(t, p, o) for _, t, p, o in records(win, share)]
