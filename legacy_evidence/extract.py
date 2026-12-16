"""Optional provenance extractor for custodians of the historical experiment tree.
The distributed frozen records can be used without this tree or this script.
"""
from pathlib import Path
from fractions import Fraction as F
import csv,gzip,hashlib,json,sys
OUT=Path(__file__).resolve().parent
D,X=map(Path,sys.argv[1:3])
G=X/'ext_fig5_capacity_greedy_20261121'
E=X/'ext_fig5_prefix_sojd_20261122'
B=D/'ext_cn_throughput_replay_20261120'
def sha(x):return hashlib.sha256(x).hexdigest()
def pack(o):return json.dumps(o,separators=(',',':')).encode()
def rat(o):return F(**o) if isinstance(o,dict) else F(o)
files={}
def read(p):
    b=p.read_bytes()
    files[p.parent.name+'/'+p.name]=(len(b),sha(b))
    return json.loads(b)
data=dict(plans={},replays={},timings={},profiles=read(D/'cut_replay_20261118/RUNTIME_PROFILES.json')['models'])
def put(fig,name,x,arms,**extra):
    q=dict(spec=x['spec'],paths=x['paths'],cards=x['cards'],rpm=str(rat(x.get('rpm',x.get('r0_rpm',6)))),model=x.get('model','30b'),plans={},**extra)
    for arm,p in arms.items():
        obj=p.get('objectives',p)
        v={k:str(rat(obj[t])) for k,t in [('peak','peak'),('bit_hops','bit_hops'),('busy','B' if 'B' in obj else 'max_gpu_busy')]}
        if 'witness' in p:
            w=p['witness']
            v['witness']=dict(compute={'stages':w['compute']['stages']},routing={'group_transfers':w['routing']['group_transfers']})
        if 'selected_sustainable_multiplier' in p:v['rpm']=str(rat(p['selected_sustainable_multiplier'])*F(q['rpm']))
        for key in ('sustainable_rpm','estimated_sustainable_rpm'):
            if key in obj:v['rpm']=str(rat(obj[key]))
        if 'rate_multiplier' in p:v['rpm']=str(rat(p['rate_multiplier'])*F(q['rpm']))
        q['plans'][arm]=v
    data['plans'].setdefault(fig,{})[name]=q
A=D/'ext_cn_bandwidth_scan_20261120'
src=read(A/'BANDWIDTH_CASES.json')['cases']
res=read(A/'BANDWIDTH_RESULTS.json')['cases']
for k,x in src.items():
    if k.startswith('access__abilene__D__'):
        p=res[k]['plans']
        put('1',k,x,dict(compute=p['staged'],capacity=p['capacity'],sojd=p['floor0']),mbps=x['cap_mbps'])
early=read(E/'FIG5_EARLY_PREFIX_RESULTS.json')['sizes']
late=read(E/'PREFIX_RESULTS.json')['cases']
g=read(G/'FIG5_GREEDY_RESULTS.json')['cases']
more=read(X/'ext_fig6_baselines_20261122/FIG6_BASELINES_RESULTS.json')['cases']
baseline={k:read(D/f'ext_cn_{k}_site_scaling_20261121'/f'{label}SITE_SCALING_RESULTS.json')['cases'] for k,label in [('exhaustive',''),('capacity','CAPACITY_'),('peak','PEAK_')]}
for n in range(7,13):
    k=str(n)
    sets={'sojd':early[k]['trials'] if n<10 else late[k]}
    if n<=10:sets.update(greedy=g[k]['greedy'],**{m:[v[k]] for m,v in baseline.items()})
    else:sets.update({m:[v] for m,v in more[k].items()})
    timings=data['timings'][k]={}
    a={}
    for m,rr in sets.items():
        row=rr[0]
        timings[m]=dict(status=row.get('status','OPTIMAL_VERIFIED'),ns=[v.get('elapsed_ns') for v in rr])
        if 'elapsed_wall_s' in row:timings[m]['wall_s']=row['elapsed_wall_s']
        if 'objectives' in row:
            assert all(v['objectives']==row['objectives'] for v in rr)
            a[m]=row.get('result',row)
    timings['sojd']['search']=a['sojd']['statistics']
    put('5-6',k,dict(read(OUT.parent/'data'/f's{k}.json'),model='70b'),a)
for fig,source,results in [('7',X/'sojd_ingress_imbalance_20261121/CASES.json',X/'sojd_ingress_imbalance_20261121/RESULTS.json'),('8',D/'ext_cn_strategy_sweep_20261121/STRATEGY_CASES.json',X/'ext_fig7_capacity_greedy_20261121/FIG7_GREEDY_RESULTS.json'),('10',X/'sojd_cross_topology_design_20261121/CROSS_TOPOLOGY_CASES.json',X/'sojd_cross_topology_design_20261121/RESULTS.json')]:
    src=read(source)['cases']
    for k,v in read(results)['cases'].items():
        x=src[k]
        assert v.get('meta',v)['instance_sha256']==x['instance_sha256']
        if fig=='7':put(fig,k,x,dict(capacity=v['capacity_first'],sojd=v['sojd']),background=x['background_pct'])
        if fig=='8':put(fig,k,x,v['plans'],background=x['hotspot_background_pct'])
        if fig=='10':put(fig,k,x,{m:r['plan'] for m,r in v['arms'].items()},controls=x['controlled_links'])
M=D/'ext_cn_mechanism_ablation_20261121'
src=read(M/'MECHANISM_ABLATION_CASES.json')['cases']
res=read(M/'MECHANISM_ABLATION_RESULTS.json')['cases']
for i,k in zip('CD',['access__abilene__D__50mbps','geant2012__native__12']):
    p=res[k]['plans']
    put('9',i,src[k]['case'],dict(capacity=p['capacity_first'],routes=p['routes_free'],fixed=p['cut_fixed'],sojd=p['sojd']),source=k)
tr=read(D/'ext_cn_transport_replay_20261120/INDEPENDENT_COHORTS.json')
data['clips']={}
for k,v in tr['ranges'].items():
    if k.startswith('code'):
        cohort=tr['cohorts'][k]
        data['clips'][k]={**v,'source_window_ns':cohort['source_window_ns']}
def clip(r,inp):
    receipts=r['metrics']['request_receipts']
    assert len(receipts)==128
    times=[[v['admitted_ns'],v['first_output_ns'],v['last_output_ns']] for v in receipts]
    arr=[[x['arrival_ns'],x['prompt_tokens'],x['output_tokens']] for x in inp['requests']]
    assert arr==[[v['arrival_ns'],v['prompt_tokens'],v['output_tokens']] for v in receipts]
    return dict(timing_sha256=sha(pack(times)),arrival_sha256=sha(pack(arr)),ttft_ns=[v['first_output_ns']-v['arrival_ns'] for v in receipts],completion_ns=[v['last_output_ns'] for v in receipts])
for fig,s in [('11','replay'),('12','burst')]:
    folder=D/f'ext_cn_dual_ingress_{s}_sweep_20261121'
    stem='DUAL_INGRESS_'+s.upper()+'_SWEEP_'
    inp,res,summ=[read(folder/(stem+n+'.json')) for n in ('INPUTS','RESULTS','SUMMARY')]
    if fig=='11':
        for k,v in inp['cases'].items():
            put('11',k,v['case'],v['plans'])
        for i,k in zip('AB',['abilene__bg40','abilene__bg60']):
            v=inp['cases'][k];p=v['plans']
            put('9',i,v['case'],dict(capacity=p['capacity'],routes=p['sojd'],fixed=p['sojd'],sojd=p['sojd']),source=k,nested=True)
    for k,rr in res['runs'].items():
        for a in ['capacity','sojd']:
            block=summ['cases'][k]['methods'][a]
            data['replays'][f'{fig}/{k}/{a}']=dict(cutoff_ns=60*10**9,n=block['completed_by_60s'],p95=block['p95_ttft_s'],bins=block['hot_link_actual_bins']['5s'],clips={r['cohort']:clip(r['methods'][a],inp['cohorts'][r['cohort']]) for r in rr})
inp,plans,res,summ=[read(B/(n+'.json')) for n in ['REPLAY_INPUTS','REPLAY_PLANNING','THROUGHPUT_REPLAY_RESULTS','THROUGHPUT_REPLAY_SUMMARY']]
for k,x in inp['cases'].items():
    p=plans['cases'][k]['plans']
    delays={e:r['propagation_ns'] for e,r in next(iter(res['cases'][k].values()))['methods']['capacity']['metrics']['per_edge'].items()}
    put('70B',k,x,dict(capacity=p['capacity'],sojd=p['floor_strict']),delay_ns=delays)
    for a,orig in [('capacity','capacity'),('sojd','floor_strict')]:
        v=summ['case_comparison'][k][orig]
        data['replays'][f'70B/{k}/{a}']=dict(cutoff_ns=102864491449,n=v['window_completions'],p95=float(rat(v['ttft_p95_ns'])/10**9),clips={n:clip(r['methods'][orig],inp['workloads'][n]['workload']) for n,r in res['cases'][k].items()})
raw=pack(data)
assert b'Users' not in raw and b':\\\\' not in raw and b'request_id' not in raw and b'source_timestamp' not in raw
(OUT/'records.json.gz').write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))
with (OUT/'sources.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['source_id','bytes','sha256'])
    for k,v in sorted(files.items()):w.writerow([k,*v])
print(len(raw),len(files),len(data['replays']))
