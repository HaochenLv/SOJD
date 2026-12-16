"""Checks and units shared by the two isolated E6 interpreters."""
from __future__ import annotations
import argparse, ast, configparser, hashlib, json, os, sys
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations

HERE = Path(__file__).resolve().parent
REV = HERE.parent
COMMIT = '8639497a4aaf1eb3b7594614cb0bbd376c1342b3'
POOL = {'A100':4, 'L4':8, 'T4':12}
CLUSTER = Path('artifact_evaluation/distributed_clusters')
LAYOUT = CLUSTER/'layout_llama70b/ilp'
REGIONS = (tuple(range(4)),tuple(range(4,14)),tuple(range(14,24)))
MODEL = Path('simulator/model_manager/llama2_70b')

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def dump(path,x):
    with Path(path).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(x,f,default=str,indent=1,ensure_ascii=False)
        f.write("\n")

def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()

def parse(replay=False):
    if not __debug__ or os.environ.get("PYTHONHASHSEED")!="0":
        raise RuntimeError("Set PYTHONHASHSEED=0 and leave assertions enabled")
    p=argparse.ArgumentParser()
    p.add_argument("--helix",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    if replay:
        p.add_argument("--pkgs",type=Path)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.helix=a.helix.resolve()
    if replay and a.pkgs:
        a.pkgs=a.pkgs.resolve()
    check(a.helix)
    return a

def check(helix):
    for rel,expected in read(HERE/'helix_inputs_sha256.json').items():
        # Official artifacts are byte-pinned, including their profile formats.
        if hashlib.sha256((helix/rel).read_bytes()).hexdigest()!=expected:
            raise ValueError("Unexpected upstream input at "+rel)

def ini(path=None):
    c=configparser.ConfigParser(interpolation=None)
    if path:
        with Path(path).open(encoding="utf-8") as f:c.read_file(f)
    return c

def with_unit(row,field,unit):
    number,star,label=row[field].split()
    assert star=='*' and label==unit
    return F(number)

def gpu(i):
    return f"compute_node_{i+2}"

def gpu_idx(g):
    return int(g.split('_')[-1])-2

def pair(full,i,j):
    if type(i)==type(j)==int:i,j=sorted((i,j))
    return full[f"Link-{i}-{j}"]

def cap(full,i,j):
    z=with_unit(pair(full,i,j),'bandwidth','mbps')*8_000_000
    assert z.denominator==1
    return int(z)
