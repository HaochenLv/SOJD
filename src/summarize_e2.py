"""Regenerate the routing stress tables and plot from the complete trial records."""
from pathlib import Path
import json,csv,hashlib,statistics as stat,collections
from itertools import combinations
R=Path(__file__).resolve().parents[1]
W=R/'E2'
read=lambda f:json.loads(f.read_text(encoding='utf8'))
pr=read(W/'protocol.json')
for k,h in pr['sources'].items():assert hashlib.sha256((R/k.replace('\\','/')).read_bytes()).hexdigest()==h
rr=[read(f) for f in sorted((W/'trials').glob('*.json'))]
assert len(rr)==len(pr['grid'])*3
def save(file,rows):
    with (W/file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def overlap(p):
    acc=[]
    for item in read(R/'data/s7.json')['paths']:
        pats=item['paths']
        opts=[set(pats[i]) for i in (0,7,2,5,1,6,3,4) if i<len(pats)][:p]
        acc.extend(len(a&b)/len(a|b) for a,b in combinations(opts,2))
    return stat.mean(acc) if acc else ''
c=collections.Counter()
flat=[]
summary=[]
for i,case in enumerate(pr['grid']):
    a=[r for r in rr if r['case']==i]
    assert [r['repeat'] for r in a]==[1,2,3] and all(r[k]==v for r in a for k,v in case.items())
    assert len({str(r.get('objective')) for r in a})==1
    assert all(r['status']==('INFEASIBLE' if case['cards']==10 else 'OPTIMAL') for r in a)
    for r in a:
        s=r['stats']
        c.update(s['cp_status'])
        assert sum(s['cp_status'].values())==s['cp_calls']==s['cp_optimizations']
        assert s['cp_calls']==s['full_cp_calls']+s['isolated_cp_calls']
        assert s['enum_calls']==s['full_enum_calls']+s['isolated_enum_calls']
        assert s['cp_inflight']==s['overflows']==0
        flat.append(dict(case=i,**case,repeat=r['repeat'],status=r['status'],seconds=r['seconds'],peak_MiB=r['peak_MiB'],**r['info'],**s,objective=r.get('objective','')))
    s=a[0]['stats']
    assert all({k:v for k,v in r['stats'].items() if k!='cp_seconds'}=={k:v for k,v in s.items() if k!='cp_seconds'} for r in a)
    summary.append(dict(case=i,**case,status=a[0]['status'],median_s=stat.median(r['seconds'] for r in a),min_s=min(r['seconds'] for r in a),max_s=max(r['seconds'] for r in a),peak_MiB=max(r['peak_MiB'] for r in a),**a[0]['info'],path_edge_jaccard=overlap(case['paths']),**{k:v for k,v in s.items() if k!='cp_seconds'},median_cp_s=stat.median(r['stats']['cp_seconds'] for r in a)))
save('trials.csv',flat)
save('summary.csv',summary)
out=dict(trials=len(flat),plans=collections.Counter(r['status'] for r in flat),cp_trials=sum(bool(r['cp_calls']) for r in flat),calls=c, totals={k:sum(r[k] for r in flat) for k in ['cp_calls','full_cp_calls','isolated_cp_calls','cp_seconds','enum_calls','full_enum_calls','isolated_enum_calls','overflows']},maxima={k:max(r[k] for r in flat) for k in ['max_lcm','max_cp_coeff','max_cp_expr_abs','cp_bound_ratio','peak_MiB']})
(W/'verified.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(out)
print([(s['case'],round(s['median_s'],4),s['path_counts'],s['path_edge_jaccard']) for s in summary if s['case'] in (22,25,26,27,30,31)])
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
f,axs=plt.subplots(1,4,figsize=(9,2.55),sharey=True)
for n,(ax,x,label,rows) in enumerate(zip(axs,['inventory','cards','groups','paths'],['Candidate GPUs','Active GPUs $K$','Request groups','Path cap per pair'],[[[0,1,2,3,4]],[[5,6,2,7,8]],[[9,10,2,11,12],[20,21,22,23,24]],[[13,2,14,15],[25,22,26,27],[12,18,19],[24,30,31]]])):
    ax.set_yscale('log')
    ax.grid(which='major',axis='y',color='#d8dee7',lw=.6)
    ax.set_ylim(.017,26)
    ax.set_xticks(range(len(rows[0])),[summary[q][x] for q in rows[0]])
    ax.set_xlabel(label)
    ax.set_title('('+chr(97+n)+')',y=.96,fontsize=10,fontweight='semibold')
    for j,ix in enumerate(rows):
        xx=[rows[0].index(next(k for k in rows[0] if summary[k][x]==summary[q][x])) for q in ix]
        yy=[summary[q]['median_s'] for q in ix]
        ax.plot(xx,yy,marker=['o','s','^','D'][j],ms=4,ls='-' if j<2 else '--',color=['#174879','#c04d19','#377c72','#725196'][j],lw=1.4,label=['Equal','Trace','Equal, 16 groups','Trace, 16 groups'][j])
        if n==1:ax.text(.08,yy[0]*1.25,'Infeasible',fontsize=8)
    ax.tick_params(which='minor',left=False)
axs[0].set_ylabel('Planning time (s)')
axs[0].set_yticks([.02,.1,.5,2,10],['0.02','0.1','0.5','2','10'])
f.legend(*axs[-1].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.51,0),fontsize=8.5)
f.subplots_adjust(bottom=.34,top=.87,left=.08,right=.98,wspace=.19)
for ext in ('png','pdf'):f.savefig(W/('sensitivity.'+ext),dpi=160,bbox_inches='tight',pad_inches=.04)
