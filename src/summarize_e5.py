"""Pool the four measurement windows after excluding the 60 s warm-up."""
from e5 import *
from windows import arrivals
import csv,collections,itertools
def dump(name,rows):
    with (W/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
def summarise():
    manifest=json.loads((W/'protocol.json').read_text())
    assert len(manifest['jobs'])==336
    assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in manifest['sources'].items())
    raw={f.name.split('.')[0]:json.loads(gzip.decompress(f.read_bytes())) for f in (W/'trials').glob('*.gz')}
    assert len(raw)==manifest['unique']
    out=[];flat=[];paired=[]
    for config in scenarios():
        for share in [2,8,100]:
            for method in ['capacity','sojd']:
                a=[j for j in manifest['jobs'] if (j['name'],j['share'],j['method'])==(config['name'],share,method)]
                assert len(a)==4
                tt=[];tp=[];ms=[]
                for j in a:
                    r=raw[j['key']];m=r['metrics'];times=r['receipts']
                    assert r['key']==j['key']
                    arr=arrivals(j['win'],share)
                    assert len(times)==len(arr)==m['total']==m['drained']
                    assert m['completed']==sum(60*NS<=z<360*NS for x,y,z in times)
                    assert m['backlog_change']==m['arrivals']-m['completed']
                    for (t,p,o),(x,y,z) in zip(arr,times):
                        if t<60*NS:continue
                        tt.append((y-t)/NS)
                        if o>1:tp.append((z-y)/(NS*(o-1)))
                    ms.append(m)
                    flat.append({**j,**{k:v for k,v in m.items() if not isinstance(v,(list,dict))}})
                q=lambda v,p:sorted(v)[math.ceil(len(v)*p)-1]
                total=lambda k:sum(m[k] for m in ms)
                assert len(tt)==total('arrivals')
                out.append(dict(**config,share=share,method=method,used_hot=a[0]['forecast_hot_groups'],error_pp=config['forecast']-config['actual'],
                       arrivals=len(tt),offered_rpm=len(tt)/20,completed=total('completed'),served_rpm=total('completed')/20,
                       timely=total('in_cohort_complete'),fraction=total('in_cohort_complete')/len(tt),backlog_end=total('backlog_end'),net_growth=total('backlog_change'),
                       p50_ttft=q(tt,.50),p95_ttft=q(tt,.95),p50_tpot=q(tp,.5),p95_tpot=q(tp,.95),n_tpot=len(tp),
                       mean_peak_load=total('peak_load')/4,mean_hot_load=total('hot_load')/4))
            u,v=out[-2:]
            paired.append(dict(**config,share=share,delta_completed=v['completed']-u['completed'],delta_ttft=v['p95_ttft']-u['p95_ttft'],delta_load_pp=100*(v['mean_peak_load']-u['mean_peak_load'])))
    dump('summary',out);dump('trials',flat);dump('paired',paired)
    for u,v in zip(out[::2],out[1::2]):
        if u['error_pp']==0 or u['share']==8:
            print(u['name'],u['share'],u['arrivals'],u['completed'],v['completed'],u['timely'],v['timely'],*(round(x,3) for x in (u['p95_ttft'],v['p95_ttft'],u['mean_peak_load'],v['mean_peak_load'])))
    return out
def plot(rows):
    import matplotlib as m
    m.use('Agg')
    import matplotlib.pyplot as plt
    m.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(7.3,4.2),sharex=True)
    for n,actual in enumerate((20,60)):
        data=[r for r in rows if r['family']=='pressure' and r['actual']==actual]
        for k,(sh,metric) in enumerate([(8,'p95_ttft'),(100,'completed')]):
            ax=axs[k,n]
            ax.grid(axis='y',lw=.5,color='#dde2e7')
            ax.set_xticks([-20,-10,0,10,20])
            for method,label,color,ls,mark in [('capacity','Capacity-first','#bf4a18','--','s'),('sojd','SOJD','#164b71','-','o')]:
                a=[r for r in data if r['share']==sh and r['method']==method]
                ax.plot([r['error_pp'] for r in a],[r[metric] for r in a],ls=ls,lw=1.3,c=color,marker=mark,ms=5 if ls=='--' else 3.1,mfc='white' if ls=='--' else color,label=label)
            ax.ticklabel_format(style='plain',useOffset=False,axis='y')
            if k==0:ax.set_title(f"Actual background {actual}%",fontsize=10)
            else:ax.set_xlabel('Forecast error (percentage points)')
    axs[0,0].set_ylabel('P95 TTFT (s), 8%')
    axs[1,0].set_ylabel('Completions, 100%')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.065,1,1),pad=.7)
    for ext in ('png','pdf'):fig.savefig(W/('error.'+ext),dpi=165,bbox_inches='tight',pad_inches=.05)
if __name__=='__main__':plot(summarise())
