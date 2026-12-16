"""Portable 30B planning inputs and exact deployment pair for the E4/E5 replay studies."""
from __future__ import annotations
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent/'src') not in sys.path:
    sys.path.insert(0, str(HERE.parent/'src'))
import study
from nonuniform import solve_new
from capacity_baseline import solve_capacity_first

DIGEST='278741e11c7dc5972a0376428e032041e48172bd5d69ba393f8f54582e608fca'
HOT='pop-E->E'
QUIET='F->E'
RPM=F(11257500000,101007949)

def _bps(value):
    if isinstance(value,bool):
        raise ValueError('Expected a finite rate in decimal Mb/s')
    exact=F(str(value))*1_000_000
    if exact<0:
        raise ValueError('Rates must be nonnegative')
    # The archived simulator accepts integer bits/s. Ties round to even.
    return round(exact)

def original():
    raw=(HERE/'bg60.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('The frozen 30B input differs from the source snapshot')
    data=json.loads(raw)
    c=data['case']
    if (c['model'],c['trace'],c['cards'],c['hot_link'],c['quiet_alternate_link'],F(**c['rpm']))!=('30b','code',10,HOT,QUIET,RPM):
        raise ValueError('The original case is not the expected 30B Code layout')
    return data

def load(hot=200,quiet=300,bg=120):
    """Plan both arms using directed ingress capacities and a predicted background in Mb/s.

    Only the two forward entries and their background rates are overwritten. The
    two reverse edges retain the archived values. Returned dictionaries are fresh.
    Decimal inputs are interpreted in Mb/s and rounded to the nearest bit/s.
    """
    data=original()
    c=data['case']
    spec=c['spec']
    links=spec['links']
    a,b,h=map(_bps,(hot,quiet,bg))
    if b<1 or h>=a:
        raise ValueError('Require positive access capacities and 0 <= bg < hot')
    links[HOT].update(capacity_bps=a,background_bps=h)
    links[QUIET].update(capacity_bps=b,background_bps=0)
    paths={(r['src'],r['dst']):tuple(tuple(p) for p in r['paths']) for r in c['paths']}
    args=spec,c['cards'],paths,study.old.TwoPathRouter
    plans=dict(capacity=solve_capacity_first(*args),sojd=solve_new(*args))
    objectives={}
    for name,plan in plans.items():
        if plan['status']!='OPTIMAL':
            raise ValueError(f'Uncertified plan for {name}: {plan["status"]}')
        study.verify(spec,c['cards'],paths,plan)
        objectives[name]=study.objectives(plan,spec,RPM)
    if objectives['capacity']['sustainable_rpm']!=objectives['sojd']['sustainable_rpm']:
        raise ValueError('Estimated capacity mismatch across arms')
    if (a,b,h)==(200_000_000,300_000_000,120_000_000):
        for name,plan in plans.items():
            old=data['original'][name]
            # Match physical IDs, layer cuts, selected per-group paths and full ledgers.
            if objectives[name]!=study.objectives(old,spec,RPM) or json.loads(json.dumps(plan['witness']))!=old['witness']:
                raise ValueError(f'Witness differs from frozen bg60 for {name}')
    return dict(spec=spec,plans=plans,profile=data['profile'],hot=HOT,quiet=QUIET,
                rpm=float(RPM),delay_ns={key:r['propagation_ns'] for key,r in links.items()})

if __name__=='__main__':
    for cfg in [(200,300,120),(123.75,76.125,42.123456),(200,300,0)]:
        payload=load(*cfg)
        print(cfg,{k:study.objectives(p,payload['spec'],RPM) for k,p in payload['plans'].items()},flush=True)
