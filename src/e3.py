"""Registered E3 stress grid. Use the submitted 70B four-region paths."""
import sys,itertools,json,gzip,hashlib,os
from pathlib import Path
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'E3_fixed'),str(R/'src')]
W=R/'E3'
def grid():
    cases=[]
    for (b,c),res,end in itertools.product([(6,0),(6,2),(6,4),(6,6),(4,4),(2,6),(0,6)],[16,192],[16,24,100]):
        for hot,pct in [('none',0)]+list(itertools.product('BC',[20,40,60,80])):
            cases.append(dict(index=len(cases),B_L4=b,C_L4=c,reserved=res,E_mbps=end,loaded=hot,percent=pct))
    return cases
def instance(j):
    import study
    s,k,paths,_=study.instance(7)
    assert k==14
    pool={}
    for u,n,l in [('A',4,4),('B',6,j['B_L4']),('C',6,j['C_L4']),('E',4,4)]:
        for i in range(n):
            kind='l4' if i<l else 't4'
            pool[f'{u}_{kind}_{i+1:02d}']={**deepcopy(s['gpus'][f'A_{kind}_01']),'site':u}
    s['gpus']=pool
    for g in s['groups'].values():g['resident_sequences']=j['reserved']//4
    p={(a,b):(x[0],x[-1]) for (a,b),x in paths.items() if a in 'ABCE' and b in 'ABCE'}
    assert len(p)==12
    used={e for menu in p.values() for route in menu for e in route}
    s['links']={e:v for e,v in s['links'].items() if e in used}
    for e,v in s['links'].items():
        u=v['dst']
        cap={'B':50,'C':50,'E':j['E_mbps']}.get(u,100)
        v['capacity_bps']=cap*1_000_000
        v['background_bps']=cap*10_000*j['percent'] if u==j['loaded'] else 0
    return s,k,p
def worker(j):
    from arms import solve_arms
    f=W/'trials'/('a%03d.json.gz'%j['index'])
    if f.exists():return
    s,k,p=instance(j)
    out=solve_arms(s,k,p)
    raw=json.dumps(dict(config=j,solutions=out),separators=(',',':'),default=str).encode()
    with f.open('xb') as stream:stream.write(gzip.compress(raw,compresslevel=4,mtime=0))
def main():
    (W/'trials').mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),R/'E3_fixed/arms.py',R/'src/nonuniform.py',R/'data/s7.json']
    pr=dict(description='Four sites, 2 disjoint end-to-end routes per pair from the four-region catalogue. 20 GPUs, 14 active, A and E have four L4 each, B and C six L4/T4 each. 70B, 6 rpm, equal groups. Both ingresses of the specified middle site carry the same fraction. Every other edge has zero background. B/C ingresses 50 Mb/s, E per setting, others 100. All combinations including symmetric controls. Compare exact objectives in nested feasible sets. Report all and rate multiplier >=1. No timing claims.',grid=grid(),sources={f.relative_to(R).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    reg=W/'protocol.json'
    if not reg.exists():reg.write_text(json.dumps(pr,indent=2),encoding='utf-8')
    else:assert json.loads(reg.read_text())==pr
    assert len(grid())==378
    if '--register' in sys.argv:return
    with ProcessPoolExecutor(max_workers=3) as executor:
        for i,z in enumerate(executor.map(worker,grid())):
            if i%40==0 or i==377:print(i+1,flush=True)
if __name__=='__main__':main()
