"""E4 registered capacity sweep. Forecast is used for arrival pacing only."""
from dynamic import *
from concurrent.futures import ThreadPoolExecutor
import gzip,itertools
sys.path[:0]=[str(R/'E4_inputs'),str(R/'E4_workload')]
W=R/'E4'
def jobs():
    cases=[]
    for scene,levels,control in [('compute',[10,15,20,25,30,35,40,45,50,60,70,80,90,95,100,105,120],50),('link',[25,40,50,60,70,80,90,95,100,105,120],80)]:
        for rep in range(3):
            for level in levels:
                cases.append(dict(scene=scene,percent=level,rep=rep,variant='reference',settings={}))
            for variant,settings in [('half-slots',dict(slots=2)),('batch-one',dict(batch=1)),('half-activation',dict(act=.5)),('double-activation',dict(act=2)),('zero-propagation',dict(prop=0)),('double-propagation',dict(prop=2))]:
                cases.append(dict(scene=scene,percent=control,rep=rep,variant=variant,settings=settings))
    return cases
def save_plans():
    from prepare import load
    for key,config in [('compute',(200,300,120)),('link',(24,24,0))]:
        f=W/(key+'.json')
        if not f.exists():
            d=load(*config)
            f.write_text(json.dumps(d,indent=1,default=str))
def register():
    fs=['src/dynamic.py','src/replay.cjs','src/e4.py','E4_inputs/bg60.json','E4_inputs/prepare.py','E4_workload/arrivals.py','E4_workload/code1536.csv','E4/compute.json','E4/link.json']
    protocol=dict(duration=600,warmup=120,replications=3,samples=17,windows='[120,600) seconds. Drained TTFT/TPOT for arrivals during measurement. TPOT per sequence with O>=2. Completions count any final output during measurement. No dropping, truncation or pacing by service model.',
      threshold='Pass if both total backlog change and OLS growth (17 equally spaced samples over measurement) <= max(5 requests,5% of observation arrivals). Classify a load by majority of 3 seeds. Report mixed seeds, highest passing and next failing tested loads. Refine at midpoint of last pass/next fail if separation > 5 percentage points. If non-monotonic, report uncertainty and do not interpolate across it.',
      controls='At 50% of compute and 80% of link forecast, vary one of group slots (4 to 2), batch cap (4 to 1), forward bits/token (x0.5 or x2), WAN propagation (x0 or x2, host unchanged). Same placement, paths, service tables and input stream as reference.',
      cases=jobs(),sources={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in fs})
    reg=W/'protocol.json'
    if not reg.exists():reg.write_text(json.dumps(protocol,indent=2))
    else:assert json.loads(reg.read_text())==protocol
def worker(job):
    from arrivals import arrivals
    from fractions import Fraction
    f=W/'trials'/('{scene}_{variant}_{percent}_{rep}.json.gz'.format(**job))
    if f.exists():return
    d=json.loads((W/(job['scene']+'.json')).read_text())
    forecast=d['rpm']*float(Fraction(**d['plans']['sojd']['selected_sustainable_multiplier']))
    rpm=forecast*job['percent']/100
    arr=arrivals(rpm,job['rep'],600)
    res,times=replay(d,'sojd',arr,600,120,**job['settings'])
    threshold=max(5,.05*res['arrivals'])
    passed=max(res['backlog_change'],res['growth_rpm']*8)<=threshold
    body=json.dumps(dict(**job,forecast=forecast,rpm=rpm,passed=passed,tolerance=threshold,metrics=res,receipts=times),separators=(',',':')).encode()
    with f.open('xb') as stream:stream.write(gzip.compress(body,mtime=0))
def run(js):
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,_ in enumerate(pool.map(worker,js),1):
            if not i%10 or i==len(js):print(i,'/',len(js),flush=True)
if __name__=='__main__':
    (W/'trials').mkdir(parents=True,exist_ok=True)
    check()
    save_plans()
    register()
    run(jobs())
