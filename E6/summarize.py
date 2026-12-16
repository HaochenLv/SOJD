"""Reconcile every paired record, verify physical chain continuity, report pooled latency."""
from e6_common import *
import csv, math
from collections import Counter

def q(series,p):
    # Nearest rank as used by summarize_e5.py and the manuscript's original replay.
    return sorted(series)[math.ceil(len(series)*p)-1]

def interpolated(series,p):
    # Additional sensitivity only.
    series=sorted(series)
    x=p*(len(series)-1)
    i=int(x)
    return series[i]+(series[min(i+1,len(series)-1)]-series[i])*(x-i)

def metrics(rows,window):
    tt=[r['sink_times_s'][0]-r['arrival_ns']/1e9 for r in rows]
    tp=[(r['sink_times_s'][-1]-r['sink_times_s'][0])/(r['o']-1)for r in rows if r['o']>1]
    chains=Counter(tuple(x['physical_chain'])for x in rows)
    return dict(arrivals=len(rows),within_window=sum(x['sink_times_s'][-1]<=window for x in rows),
         within_window_outputs=sum(t<=window for x in rows for t in x['sink_times_s']),
         total_output_tokens=sum(x['o']for x in rows),
         p50_ttft_s=q(tt,.50),p95_ttft_s=q(tt,.95),p50_tpot_s=q(tp,.50),p95_tpot_s=q(tp,.95),
         n_tpot=len(tp),distinct_chains=len(chains),used_gpus=len(set(i for path in chains for i in path)),
         min_cards_per_query=min(map(len,chains)),max_cards_per_query=max(map(len,chains)),
         linear_p95_ttft_s=interpolated(tt,.95),linear_p95_tpot_s=interpolated(tp,.95))

def extract(base):
    deploy=read(base/'deployment.json')
    for name,expected in deploy['planning_inputs'].items():
        assert sha(REV/name)==expected,name
    primary=read(base/'replay_metadata.json')
    supplement=read(base/'sensitivity_metadata.json')
    assert sha(base/'slices.json')==primary['slices_sha256']
    assert sha(HERE/'replay.py')==primary['replay_sha256']
    assert sha(HERE/'sensitivity.py')==supplement['driver_sha']
    assert primary['layout_checks']['helix']['connected']==supplement['layout']['connected']
    assert primary['layout_checks']['helix']['isolated']==[9,12,23]
    assert set(deploy['order_results'])=={''.join(k)for k in permutations('012')}
    assert len(set(tuple(k.values())for k in deploy['order_results'].values()))==1
    assert deploy['winner']=='012'
    for tag in list(deploy['order_results'])+['matched210']:
        plan=read(base/f'plan_{tag}.json')
        assert plan['solution']['status']=='OPTIMAL'
        assert plan['audit']['witness_verified']
        assert plan['order']==list(map(int,tag[-3:]))
        if tag!='matched210':assert plan['obj']==deploy['order_results'][tag]
    assert read(base/'plan_matched210.json')['original_audit']['witness_verified']
    batches=read(base/'slices.json')
    assert len(batches)==6
    sys.path.insert(0,str(REV/'E5_workload'))
    import windows
    fixed={}
    for name,tag in [('sojd','012'),('matched','matched210')]:
        plan=read(base/f'plan_{tag}.json')
        steps=plan['solution']['witness']['compute']['stages']
        fixed[name]=[gpu_idx(s['gpu'])for s in steps]
        assert [i for s in steps for i in range(s['start'],s['stop'])]==list(range(80))
    assert set(fixed['matched'])==set(primary['layout_checks']['helix']['connected'])
    assert fixed['matched'][0]==19 and fixed['matched'][-1]==1
    assert set(fixed['sojd'])==set(range(24))
    pooled,details,paths=[],[],[]
    for rate in (6,12):
        duration=1440//rate
        for arm in ('helix','sojd','matched'):
            allrows=[]
            for window in range(3):
                key=f'w{window}_r{rate}'
                batch=batches[key]
                x=read(base/f'{arm}_{key}.json')
                assert x['status']=='COMPLETE'
                assert x['rpm']==rate and x['win']==window and x['window_s']==duration
                source=list(windows.records(window,2))[:25]
                assert len(x['rows'])==len(batch['events'])==24
                for r,event,(line,t,p,o) in zip(x['rows'],batch['events'],source[:24],strict=True):
                    assert all(r[k]==v for k,v in event.items())
                    assert (r['line'],r['p'],r['o'])==(line,p,o)
                    assert r['arrival_ns']==(t-source[0][1])*duration*10**9//(source[24][1]-source[0][1])
                    ts=r['sink_times_s']
                    assert len(ts)==o and all(a<=b for a,b in zip(ts,ts[1:]))
                    assert ts[0]>=r['arrival_ns']/1e9
                    assert all(j!=duration for j in ts)
                    if arm=='helix':
                        assert set(r['physical_chain'])<=set(primary['layout_checks']['helix']['connected'])
                        assert r['physical_chain'][0]==19 and r['physical_chain'][-1]==1
                    else:assert r['physical_chain']==fixed[arm]
                allrows.extend(x['rows'])
                details.append(dict(rpm=rate,arm=arm,window=window,window_s=duration,**metrics(x['rows'],duration)))
            assert len(set(r['line']for r in allrows))==72
            for chain,n in Counter(tuple(r['physical_chain'])for r in allrows).items():
                paths.append(dict(rpm=rate,arm=arm,requests=n,physical_chain=' '.join(map(str,chain))))
            pooled.append(dict(rpm=rate,arm=arm,windows=3,window_s=duration,**metrics(allrows,duration)))
    return {'summary':pooled,'per_window':details,'used_chains':paths}

def main():
    if not __debug__: raise RuntimeError("Use Python without -O")
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    for key,rows in extract(a.out).items():
        dest=a.out/f'{key}.csv'
        if dest.exists():
            with dest.open(encoding='utf8',newline='') as stream:
                assert list(csv.DictReader(stream))==[{k:str(v)for k,v in row.items()}for row in rows]
        else:
            with dest.open('x',encoding='utf8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        if key=='summary':
            for r in rows:
                print(r['arm'],r['rpm'],r['within_window'],r['within_window_outputs'],round(r['p95_ttft_s'],5),round(r['p95_tpot_s'],5))
    print('PASS: 6 primary plans, 1 sensitivity plan and 18 paired replays.')
if __name__=='__main__':main()
