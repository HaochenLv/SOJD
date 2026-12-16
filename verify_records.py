"""Verify the packaged results, independently of external source trees and trace downloads."""
import csv,gzip,hashlib,json,math,collections,statistics,sys
from fractions import Fraction
import subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
p=root/'records'
def read(f):
    return json.loads((gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes()).decode('utf-8-sig'))
def rows(f):
    with (p/f).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def main():
    assert __debug__, 'Please enable Python assertions'
    if not (root/'SHA256.json').is_file():
        raise SystemExit('Extract SOJD_Reproducibility.zip and run this command in its SOJD directory.')
    manifest=read(root/'SHA256.json')
    for k,h in manifest.items():
        assert hashlib.sha256((root/k).read_bytes()).hexdigest()==h,k
    print('Verified package digests',len(manifest))
    a=rows('E1/trials.csv')
    assert len(a)==180
    for label,expected in [('original',54),('prefix',90)]:
        trials=[read(f) for f in (p/('E1_'+label)/'trials').glob('*.json')]
        assert len(trials)==90 and sum(r['status']=='OPTIMAL' for r in trials)==expected
        assert sum(r['status']=='TIME_LIMIT' for r in trials)==90-expected
        if label=='prefix':assert len({(r['n'],r['a'],r['b']) for r in trials})==30
    print('E1: 54/90 complete with original search, 90/90 with prefix search')
    b=[read(f) for f in (p/'E2/trials').glob('*.json')]
    assert len(b)==96 and all(j['status']==('INFEASIBLE' if j['cards']==10 else 'OPTIMAL') for j in b)
    assert sum(j['stats']['cp_calls'] for j in b)==1548 and sum(j['stats']['enum_calls'] for j in b)==2298
    assert max(j['stats']['max_lcm'] for j in b)==3362640000000
    assert all(j['stats']['overflows']==0 and set(j['stats']['cp_status'])<={'INFEASIBLE','OPTIMAL'} for j in b)
    print('E2: 96 trials, 1548 CP-SAT solves, 2298 enumerations')
    c=[read(f) for f in (p/'E3/trials').glob('*.gz')]
    counts=collections.Counter()
    for r in c:
        v=[r['solutions'][k] for k in ['base','routing','fixed','full']]
        objectives=[tuple(Fraction(**j[f]) for f in ['selected_sustainable_multiplier','peak','bit_hops','max_gpu_busy']) for j in v]
        assert len({z[0] for z in objectives})==1 and objectives[0][0]>=1
        assert objectives==sorted(objectives,reverse=True)
        counts[next((i for i in range(4) if objectives[-1][i]!=objectives[-2][i]),'tie')]+=1
    assert counts=={1:12,2:6,'tie':360}
    l=read(p/'E3_legacy/summary.json')['all216']
    assert (l['peak_improved'],l['phi_improved'])==(0,23)
    print('E3: legacy and 378 controlled cases verified')
    d=[read(f) for f in (p/'E4/trials').glob('*.gz')]
    assert len(d)==123
    for j in d:
        m=j['metrics']
        assert m['completed']==sum(120*10**9<=z<600*10**9 for x,y,z in j['receipts'])
        assert m['total']==m['drained']==len(j['receipts'])
        assert m['backlog_change']==m['arrivals']-m['completed']
        assert j['passed']==(max(m['backlog_change'],m['growth_rpm']*8)<=max(5,.05*m['arrivals']))
    for scene,goal in [('compute',102.625),('link',34.625)]:
        v=[r['metrics']['served_rpm'] for r in d if r['scene']==scene and r['percent']==100 and r['variant']=='reference']
        assert len(v)==3 and statistics.median(v)==goal
    print('E4: 123 dynamic replays verified')
    e={f.name.split('.')[0]:read(f) for f in (p/'E5/trials').glob('*.gz')}
    tasks=read(p/'E5/protocol.json')['jobs']
    assert len(e)==120 and len(tasks)==336
    for j in tasks:
        m=e[j['key']]['metrics'];t=e[j['key']]['receipts']
        assert sum(60*10**9<=z<360*10**9 for x,y,z in t)==m['completed']
        assert len(t)==m['total']==j['total']
    for a in rows('E5/summary.csv'):
        ms=[e[j['key']]['metrics'] for j in tasks if all(str(j[k])==a[k] for k in ['name','method','share'])]
        assert len(ms)==4
        for name,col in [('arrivals','arrivals'),('in_cohort_complete','timely'),('completed','completed')]:
            assert sum(z[name] for z in ms)==int(a[col])
    print('E5: 336 labels, 120 distinct physical simulations')
    summaries=rows('E6/summary.csv')
    assert len(summaries)==6
    for j in summaries:
        w=[read(f) for f in (p/'E6').glob(j['arm']+'_w*_r'+j['rpm']+'.json')]
        events=[t for x in w for t in x['measurements']]
        assert len(events)==72 and sum(t['complete_in_window'] for t in events)==int(j['within_window'])
        for col in ('ttft','tpot'):
            vals=sorted(t[col] for t in events if t[col]!=None)
            assert math.isclose(vals[math.ceil(.95*len(vals))-1],float(j['p95_'+col+'_s']))
    print('E6: verified 18 official-engine replays including the supplementary arm')
    for args in (['paired_arrivals.py', '--verify', 'records/paired'],
                 ['background_replay.py'],
                 ['E6/natural_results.py', '--verify', 'records/E6/natural']):
        sys.stdout.flush()
        subprocess.run([sys.executable, '-B', *args], cwd=root, check=True)
if __name__=='__main__':main()
