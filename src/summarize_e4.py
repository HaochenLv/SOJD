from e4 import *
import csv,collections
from statistics import median
def read():
    rr=[json.loads(gzip.decompress(p.read_bytes())) for p in sorted((W/'trials').glob('*.gz'))]
    for r in rr:
        m=r['metrics']
        assert len(r['receipts'])==m['drained']==m['total']
        assert m['backlog_change']==m['arrivals']-m['completed']
        assert m['peak_pages']<=m['reserved_pages']
        assert m['waiting']+m['resident']==m['backlog_end']
    return rr
def boundaries(rows):
    ranges={}
    for scene in ('compute','link'):
        d=collections.defaultdict(list)
        for r in rows:
            if r['scene']==scene and r['variant']=='reference':d[r['percent']].append(r)
        valid=[p for p in sorted(d) if sum(j['passed'] for j in d[p])>=2]
        reject=sorted(set(d)-set(valid))
        assert max(valid)<min(reject)
        ranges[scene]=[max(valid),min(reject)]
    return ranges
def csvout(name,rows):
    with (W/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def main():
    rr=read()
    assert len(rr)>=120
    gap=boundaries(rr)
    add=[]
    for scene,(left,right) in gap.items():
        if right-left>5:
            add.extend(dict(scene=scene,percent=(left+right)/2,rep=rep,variant='reference',settings={}) for rep in range(3))
    if add:
        with (W/'refinement.json').open('x') as f:json.dump(add,f,indent=2)
        run(add)
        rr=read()
        gap=boundaries(rr)
    print(gap)
    rows=[]
    for r in rr:
        rows.append({**{k:r[k] for k in ('scene','variant','percent','rep','forecast','rpm','passed')},**{k:v for k,v in r['metrics'].items() if not isinstance(v,(dict,list))}})
    csvout('trials',rows)
    summary=[]
    for (scene,v,pct),it in itertools.groupby(sorted(rows,key=lambda r:(r['scene'],r['variant'],r['percent'])),key=lambda r:(r['scene'],r['variant'],r['percent'])):
        group=list(it)
        assert len(group)==3 and {r['rep'] for r in group}=={0,1,2}
        common=[k for k in group[0] if k not in ['scene','percent','rep','variant','passed','input_sha256']]
        z=dict(scene=scene,variant=v,percent=pct,passes=sum(r['passed'] for r in group),**{k:median(r[k] for r in group) for k in common})
        summary.append(z)
        if v!='reference' or pct in gap[scene]+[50,80,100] or z['passes'] in [1,2]:
            print(scene,v,pct,z['passes'],*(round(z[k],3) for k in ('rpm','served_rpm','backlog_change','p95_ttft','mean_batch','mean_active','mean_pages','peak_gpu','peak_load')))
    csvout('summary',summary)
    import matplotlib as m
    m.use('Agg')
    import matplotlib.pyplot as plt
    m.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(7.5,4.05),sharex='col')
    for ix,(scene,head) in enumerate([('compute','(a) Compute-limited estimate'),('link','(b) Link-limited estimate')]):
        data=[z for z in summary if z['scene']==scene and z['variant']=='reference']
        x=[r['rpm'] for r in data];forecast=data[0]['forecast']
        for row,metric,color in [(0,'served_rpm','#195988'),(1,'backlog_change','#aa4721')]:
            ax=axs[row,ix]
            ax.grid(axis='y',color='#d8dee7',lw=.55)
            ax.axvline(forecast,ls=':',c='#504785',lw=1.5)
            ax.axvspan(*[t*forecast/100 for t in gap[scene]],color='#dceee7',alpha=.95)
            for rep in range(3):
                a=sorted((r['rpm'],r[metric]) for r in rows if r['scene']==scene and r['variant']=='reference' and r['rep']==rep)
                ax.plot(*zip(*a),c=color,lw=.7,alpha=.35)
            ax.plot(x,[r[metric] for r in data],color=color,marker='o',ms=3.1,lw=1.25)
            if row==0:
                ax.set_title(head,fontsize=10)
                ax.plot([0,max(x)],[0,max(x)],color='#505c66',lw=.95,ls='--')
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0,lw=.6,color='#555')
                ax.set_xlabel('Offered requests/min')
            ax.set_xlim(left=0)
    axs[0,0].set_ylabel('Completions/min')
    axs[1,0].set_ylabel('Backlog change')
    fig.tight_layout(pad=.35)
    for ext in ('png','pdf'):fig.savefig(W/('capacity.'+ext),dpi=165,bbox_inches='tight',pad_inches=.05)
if __name__=='__main__':main()
