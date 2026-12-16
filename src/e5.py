"""Frozen-forecast deployment, longer timestamp-preserving windows."""
from e5plan import *
from concurrent.futures import ThreadPoolExecutor
import gzip
sys.path.insert(0,str(R/'E5_workload'))
def setup():
    from windows import arrivals
    replay_jobs={}
    manifest=[]
    for j in scenarios():
        d=json.loads((W/'plans'/(tag(j)+'.json')).read_text())
        for method,sol in d['plans'].items():
            kw=dict(actual=j['hot']*j['actual']/100,early=j['hot']*j['early']/100,switch=j['step'])
            w=sol['witness']
            # Per-request trajectory depends on the actual calendar, selected stages and routes.
            plan=[[(u['gpu'],u['site'],u['kind'],u['start'],u['stop']) for u in w['compute']['stages']],
                {g:[m['route'] for m in path] for g,path in w['routing']['group_transfers'].items()}]
            physical={e:{**v,'background_bps':round(kw['actual']*10**6) if e==d['hot'] else v['background_bps']} for e,v in d['spec']['links'].items()}
            for share in [2,8,100]:
                for win in range(4):
                    arr=arrivals(win,share)
                    key=hashlib.sha256(json.dumps([kw,plan,physical,d['profile'],arr],sort_keys=True).encode()).hexdigest()
                    if key not in replay_jobs:replay_jobs[key]=(d,method,arr,kw)
                    manifest.append(dict(**j,method=method,share=share,win=win,total=len(arr),forecast_hot_groups=sum(d['hot'] in m['route'] for path in w['routing']['group_transfers'].values() for m in path),key=key))
    files=[R/'src'/x for x in ['e5plan.py','e5.py','dynamic.py','replay.cjs']]+[R/'E5_workload/windows.py']+list((W/'plans').glob('*.json'))
    pr=dict(rule='First four successive 360s windows, first 60s warm-up. Count completions during the 300s measurement window and separately report timely completions among arrivals within that window. Pool drained TTFT/TPOT for those arrivals only. Same forecast throughout each replay. A 90s initial level covers warm-up plus 30s. Background values are percentages of the forward pop-E access rate. No preceding or future trace data used in planning. Equivalent service inputs simulated once per distinct key.',scenarios=scenarios(),jobs=manifest,unique=len(replay_jobs),sources={x.relative_to(R).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in files})
    f=W/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==pr
    else:f.write_text(json.dumps(pr,indent=1))
    return replay_jobs
def worker(item):
    key,(d,method,arr,kw)=item
    f=W/'trials'/(key+'.json.gz')
    if f.exists():return
    res,times=replay(d,method,arr,360,60,**kw)
    body=json.dumps(dict(key=key,metrics=res,receipts=times),separators=(',',':')).encode()
    with f.open('xb') as stream:stream.write(gzip.compress(body,mtime=0))
if __name__=='__main__':
    (W/'trials').mkdir(parents=True,exist_ok=True)
    tasks=setup()
    print('Unique replay inputs',len(tasks),flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,_ in enumerate(pool.map(worker,tasks.items()),1):
            if i%10==0 or i==len(tasks):print(i,flush=True)
