"""One-factor and joint stress tests for SOJD's routing and GPU planner."""
import sys,os,time,hashlib,math,json,itertools,statistics,collections,csv
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
R=Path(__file__).resolve().parents[1]
W=R/'E2'
sys.path.insert(0,str(R/'E2_audit'))
def inputs(j):
    import study
    from bounded_sojd import rational as rat,pair
    s,k,p,_=study.instance(7,40,0)
    n,k,g,paths,mode=[j[key] for key in ['inventory','cards','groups','paths','mode']]
    pool=s['gpus']
    for device in ['A_t4_01','E_t4_01','A_l4_05','E_l4_03'][:max(0,18-n)]:del pool[device]
    for device in ['A_l4_01','E_t4_01','C_l4_01','C_t4_02'][:max(0,n-18)]:
        pool[device+'_copy']=deepcopy(pool[device])
    assert len(pool)==n
    s['max_active_gpus']=k
    order=[0,7,2,5,1,6,3,4]
    p={pair_:tuple(opts[i] for i in order if i<len(opts))[:paths] for pair_,opts in p.items()}
    assert max(map(len,p.values()))==paths
    base=s['groups']['g1']
    assert all(v==base for v in s['groups'].values())
    act=4*rat(base['activation_bps'])
    fb=4*rat(base['feedback_bps'])
    if mode=='equal':
        rows=[dict(activation=1,feedback=1,count=1)]*g
    else:
        rows=json.loads((R/'E2_trace'/'weights.json').read_text(encoding='utf-8-sig'))[str(g)]
        assert act==F(8*16386*sum(v['activation'] for v in rows),10*sum(v['count'] for v in rows))
        assert fb==F(8*2*sum(v['feedback'] for v in rows),10*sum(v['count'] for v in rows))
    w=lambda key:[F(a[key],sum(q[key] for q in rows)) for a in rows]
    s['groups']={}
    for i,(ar,fr,cr) in enumerate(zip(w('activation'),w('feedback'),w('count'),strict=True)):
        s['groups'][f'g{i+1:02d}']={**base,'resident_sequences':16//g,'activation_bps':pair(act*ar),'feedback_bps':pair(fb*fr),
            'busy_per_layer_by_kind':{kind:pair(4*rat(beta)*cr) for kind,beta in base['busy_per_layer_by_kind'].items()}}
    assert len(s['groups'])==g and sum(rat(r['activation_bps']) for r in s['groups'].values())==act
    assert sum(rat(r['feedback_bps']) for r in s['groups'].values())==fb
    assert sum(r['resident_sequences'] for r in s['groups'].values())==16
    assert all(sum(rat(r['busy_per_layer_by_kind'][h]) for r in s['groups'].values())==4*rat(beta)
               for h,beta in base['busy_per_layer_by_kind'].items())
    return s,k,p
def worker(j,out,log):
    import study,nonuniform,ortools
    from telemetry import Meter
    from a4_oracle import verify_solution
    if sys.platform=='win32':study.timing_affinity(True)
    s,k,p=inputs(j)
    info=dict(distinct_activation_rates=len({str(a['activation_bps']) for a in s['groups'].values()}),
              path_counts=dict(collections.Counter(map(len,p.values()))),
              avg_distinct_edges=sum(len(set(e for a in menu for e in a)) for menu in p.values())/len(p))
    def msg(phase,**kw):
        with open(log,'a',encoding='utf-8') as f: print(json.dumps(dict(phase=phase,time=time.time(),pid=os.getpid(),**kw),default=str),file=f)
    last=0
    def cb(stats):
        nonlocal last
        if time.monotonic()-last>=.5:
            msg('routing',stats=stats,info=info)
            last=time.monotonic()
    m=Meter(callback=cb)
    msg('start',ortools=ortools.__version__,info=info)
    start=time.perf_counter()
    try:
        with m:
            res=nonuniform.solve_new(s,k,p,study.Router)
    except (OverflowError,RuntimeError,ValueError) as exc:
        res=dict(status='OVERFLOW' if isinstance(exc,OverflowError) else 'UNRESOLVED',error=repr(exc))
    elapsed=time.perf_counter()-start
    mem=study.mem()
    msg('audit',stats=m.summary())
    result=dict(**j,seconds=elapsed,peak_MiB=mem,status=res['status'],raw=res,stats=m.summary(),info=info)
    if res['status']=='OPTIMAL':
        result['objective']=list(map(str,verify_solution(s,k,p,res)))
    study.put(out,result)
def grid():
    cases=[]
    def add(case):
        if case not in cases:cases.append(case)
    for n in (14,16,18,20,22): add((n,14,4,2,'equal'))
    for k in (10,12,14,16,18):add((18,k,4,2,'equal'))
    for mode in ('equal','trace'):
        for g in (1,2,4,8,16):add((18,14,g,2,mode))
        for p in (1,2,4,8):add((18,14,4,p,mode))
        for g,p in [(8,4),(8,8),(16,4),(16,8)]:add((18,14,g,p,mode))
    return [dict(inventory=n,cards=k,groups=g,paths=p,mode=m) for n,k,g,p,m in cases]
def run():
    from run import runjob
    W.mkdir(exist_ok=True)
    protocol=dict(grid=grid(),repetitions=3,limit=20,memory=1536,
        rules='7 sites; 70B; 40/0; total reference 6 rpm; activation, feedback, layer busy totals and 16 resident reservations fixed; 2 paths reference; nested first and last cross-region routes first; all events within the planning window. CPU 2.',
        sources={str(q.relative_to(R)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),R/'src'/'nonuniform.py',R/'E2_audit/telemetry.py',R/'E2_trace/weights.json',R/'data/s7.json']})
    pr=W/'protocol.json'
    if pr.exists():assert protocol==json.loads(pr.read_text())
    else:pr.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    for rep in range(1,4):
        for ix,exp in enumerate(grid()):
            job=dict(**exp,repeat=rep,case=ix)
            runjob(W/'trials',f'x{ix:02d}_{rep}',job,20,1536,'e2.py')
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:worker(json.loads(sys.argv[1]),sys.argv[2],sys.argv[3])
