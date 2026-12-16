"""Plan once per forecast, with no access to the actual calendar or trace."""
from dynamic import *
from concurrent.futures import ProcessPoolExecutor
W=R/'E5'
def scenarios():
    v=[('wide',10000,10000,0,0,0),('moderate',496,496,0,0,0),('moderate',496,496,60,60,60)]
    for actual in [20,60]:
        for bias in [-20,-10,0,10,20]:
            v.append(('pressure',200,300,actual+bias,actual,actual))
    v.append(('step',200,300,60,60,90))
    return [dict(name=f's{i:02d}',family=t,hot=a,quiet=b,forecast=h,actual=x,early=e,step=90 if e!=x else 0) for i,(t,a,b,h,x,e) in enumerate(v)]
def tag(j):return 'p{hot}_{quiet}_{forecast}'.format(**j)
def plan(j):
    sys.path.insert(0,str(R/'E4_inputs'))
    from prepare import load
    f=W/'plans'/(tag(j)+'.json')
    if not f.exists():
        d=load(j['hot'],j['quiet'],j['hot']*j['forecast']/100)
        f.write_text(json.dumps(d,default=str,indent=1))
    d=json.loads(f.read_text())
    labels=[]
    for k,q in d['plans'].items():
        w=q['witness']
        labels.append((k,''.join(w['sites']),sum(d['hot'] in x['route'] for r in w['routing']['group_transfers'].values() for x in r)))
    print(tag(j),labels,flush=True)
if __name__=='__main__':
    (W/'plans').mkdir(parents=True,exist_ok=True)
    cfg=list({tag(j):j for j in scenarios()}.values())
    with ProcessPoolExecutor(max_workers=3) as pp:list(pp.map(plan,cfg))
