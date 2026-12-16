import sys,json,gzip,csv,hashlib,itertools,statistics,collections
from fractions import Fraction as F
from e3 import R,W,grid
reg=json.loads((W/'protocol.json').read_text())
assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in reg['sources'].items())
rows=[]
table=[]
for j in grid():
    data=json.loads(gzip.decompress((W/'trials'/('a%03d.json.gz'%j['index'])).read_bytes()))
    assert data['config']==j
    row={**j}
    vals={}
    for key,x in data['solutions'].items():
        assert x['status']=='OPTIMAL'
        gam,u,h,b=vals[key]=tuple(F(**x[label]) for label in ('selected_sustainable_multiplier','peak','bit_hops','max_gpu_busy'))
        w=x['witness']
        stages=w['compute']['stages']
        table.append(dict(**j,method=key,rpm=float(gam*6),peak_percent=float(100*u),Mbit_hop_s=float(h/10**6),busy_percent=float(100*b),order=''.join(w['sites']),widths=' '.join(str(st['stop']-st['start']) for st in stages),cards=' '.join(st['gpu'] for st in stages),exact=' '.join(map(str,vals[key]))))
    assert len(set(t[0] for t in vals.values()))==1
    row.update(rpm=float(gam*6),ref_ok=gam>=1)
    for key1,key2 in (('base','routing'),('routing','fixed'),('fixed','full'),('base','full')):
        a=vals[key1]
        b=vals[key2]
        assert a[1:]>=b[1:]
        row[key1+'_'+key2]=next((t for i,t in enumerate(['rate','peak','hops','busy']) if a[i]!=b[i]),'tie')
    x=vals['fixed'];y=vals['full']
    row.update(reduction_pp=float((x[1]-y[1])*100),hops_change_pct=float(100*(y[2]/x[2]-1)),busy_change_pp=float(100*(y[3]-x[3])))
    rows.append(row)
for filename,rs in [('arms.csv',table),('effects.csv',rows)]:
    with (W/filename).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0])
        w.writeheader()
        w.writerows(rs)
def counts(rs):
    return {k:dict(collections.Counter(x[k] for x in rs)) for k in ('base_routing','routing_fixed','fixed_full','base_full')}
def stats(xs):
    return [f(xs) for f in (min,statistics.median,max)]
win=[r for r in rows if r['fixed_full']=='peak']
hop=[r for r in rows if r['fixed_full']=='hops']
out=dict(all=counts(rows),n=len(rows),ref=sum(x['ref_ok'] for x in rows),ref_only=counts([r for r in rows if r['ref_ok']]),reservation={q:counts([r for r in rows if r['reserved']==q]) for q in (16,192)},peak_gain_pp=stats([r['reduction_pp'] for r in win]),hop_cost_at_peak_gain=stats([r['hops_change_pct'] for r in win]),busy_pp_at_peak_gain=stats([r['busy_change_pp'] for r in win]),hops_at_tie=stats([r['hops_change_pct'] for r in hop]),peak_ids=[r['index'] for r in win],hops_ids=[r['index'] for r in hop])
(W/'verified.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(out)
for r in win:print(*list(r.values())[:7],r['reduction_pp'])
