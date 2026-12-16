"""E3. Recheck frozen deployments and recompute exact unrestricted and fixed-width optima."""
from __future__ import annotations
import csv, gzip, hashlib, io, json, os, sys, time, threading, traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path
from statistics import median
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

O=Path(__file__).resolve().parent
REV=O.parent
REF=O/'legacy_reference.zip'
NEW=O/'recomputed.zip'
TIMEOUT=180
TABLE=O/'paired_results.csv'
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
def blob(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),default=str).encode('utf-8')
def hash_(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rat(v):
    return F(**v) if isinstance(v,dict) else F(v)
def widths(p):
    return [s['stop']-s['start'] for s in p['witness']['compute']['stages']]
def put(z,key,data):
    info=ZipInfo(key+'.json',date_time=(1980,1,1,0,0,0))
    z.writestr(info,blob(data),compress_type=ZIP_DEFLATED,compresslevel=2)
def mini(p):
    return {k:p[k] for k in ('status','peak','bit_hops','max_gpu_busy','witness','capacity_multiplier',
        'selected_sustainable_multiplier','reference_sustainable_multiplier','required_sustainable_multiplier','loss_budget') if k in p}

def prepare():
    global study,nu,ortools
    sys.path.insert(0,str(REV/'src'))
    import study
    import nonuniform as nu
    import ortools
    assert ortools.__version__=='9.15.6755',ortools.__version__

def solve_fixed(spec,k,paths,base):
    frozen=widths(base)
    cuts=tuple(accumulate(frozen))
    edges=dict(zip((0,*cuts[:-1]),cuts,strict=True))
    def planner(s,c):
        obj=study.old.prepare_compute(s,c)
        obj.classes={site:tuple(replace(group,stops={a:(b,) for a,b in edges.items() if b in group.stops.get(a,())})
                                 for group in classes) for site,classes in obj.classes.items()}
        return obj
    with patch.object(nu,'prepare_compute',planner),patch.object(study.orig,'prepare_compute',planner):
        res=nu.solve_new(spec,k,paths,study.old.TwoPathRouter)
    assert res['status']=='OPTIMAL' and widths(res)==frozen
    return res

def objective(spec,k,paths,rpm,plan):
    assert plan['status']=='OPTIMAL'
    study.verify(spec,k,paths,plan)
    raw=study.objectives(plan,spec,rpm)
    obj=list(map(F,[raw[key] for key in ('sustainable_rpm','peak','bit_hops','max_gpu_busy')]))
    ledger=plan['witness']['routing']['per_edge']
    rho=max(rat(e['inference_bps'])/(rat(e['capacity_bps'])-rat(e['background_bps'])) for e in ledger.values())
    assert obj[0]==rpm/max(rho,obj[-1])
    for field in ('capacity_multiplier','selected_sustainable_multiplier','required_sustainable_multiplier'):
        if field in plan: assert rat(plan[field])*rpm==obj[0]
    return {**raw,'residual_peak':str(rho),'sites':list(plan['witness']['sites']),'widths':widths(plan)}

def solve(key):
    with ZipFile(REF) as z:
        row=json.loads(z.read(key+'.json'))
    c=row['case']
    assert hashlib.sha256(json.dumps({'spec':c['spec'],'paths':c['paths']},sort_keys=True,separators=(',',':')).encode()).hexdigest()==c['instance_sha256']
    s,k,rpm=c['spec'],c['cards'],rat(c['rpm'])
    assert len(s['groups'])==4 and len(s['gpus'])==18
    assert (s['num_layers'],k)=={'30b':(60,10),'70b':(80,14)}[c['model']]
    paths={(i['src'],i['dst']):tuple(tuple(p) for p in i['paths']) for i in c['paths']}
    assert max(map(len,paths.values()))<=2
    plans=row['plans']
    reference={arm:objective(s,k,paths,rpm,plan) for arm,plan in plans.items()}
    assert len(set(v['sustainable_rpm'] for v in reference.values()))==1
    assert widths(plans['base'])==widths(plans['fixed'])
    if 'route' in plans:
        assert plans['route']['witness']['compute']['stages']==plans['base']['witness']['compute']['stages']
    out={}
    for arm in ('full','fixed'):
        t=time.perf_counter()
        res=nu.solve_new(s,k,paths,study.old.TwoPathRouter) if arm=='full' else solve_fixed(s,k,paths,plans['base'])
        elapsed=time.perf_counter()-t
        actual=objective(s,k,paths,rpm,res)
        checks={v:actual[v]==reference[arm][v] for v in ('sustainable_rpm','peak','bit_hops','max_gpu_busy')}
        out[arm]=dict(objective=actual,checks=checks,plan=mini(res),diagnostic_seconds=elapsed)
    return dict(id=key,model=c['model'],trace=c['trace'],labels=row['labels'],rpm=str(rpm),instance_sha256=c['instance_sha256'],archived=reference,computed=out,
                status='MATCH' if all(all(o['checks'].values()) for o in out.values()) else 'MISMATCH')

def worker(key):
    # Each process handles one case at a time. The watchdog marks an unresolved batch as failed.
    watchdog=threading.Timer(TIMEOUT,os._exit,args=(124,))
    watchdog.daemon=True
    watchdog.start()
    try:
        return solve(key)
    except Exception:
        return dict(id=key,status='ERROR',details=traceback.format_exc())
    finally:
        watchdog.cancel()

def run(pilot):
    refhash=json.loads((O/'source_hashes.json').read_bytes())['reference_sha256']
    assert hash_(REF)==refhash
    with ZipFile(REF) as z:
        keys=[Path(n).stem for n in z.namelist()]
    if pilot:
        prepare()
        for key in ('abilene__bg40','access__abilene__D__50mbps','geant2012__native__12','fat_tree__restricted__03'):
            start=time.perf_counter()
            row=worker(key)
            print(key,row['status'],round(time.perf_counter()-start,3),row.get('details',''),flush=True)
            assert row['status']=='MATCH'
        return
    with ZipFile(NEW,'x') as z, ProcessPoolExecutor(max_workers=3,initializer=prepare) as pool:
        counts=Counter()
        for n,row in enumerate(pool.map(worker,keys),1):
            put(z,row['id'],row)
            counts[row['status']]+=1
            if row['status']!='MATCH':
                print(row['id'],row['status'],row.get('details',''),flush=True)
            if n%20==0 or n==len(keys):print('completed',n,dict(counts),flush=True)
        assert counts=={'MATCH':219}, counts

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    if len(sys.argv)!=2: raise SystemExit('Use recheck.py pilot or recheck.py run')
    mode=sys.argv[1]
    if mode in ('pilot','run'):run(mode=='pilot')
    else:raise ValueError(mode)
