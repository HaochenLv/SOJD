"""Runtime figure. Input is the audited summary only. No synthetic fill-ins."""
from pathlib import Path
import json,math
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator,FuncFormatter
from statistics import median
R=Path(__file__).resolve().parents[1]
def setup():
    mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
        'font.size':8,'axes.labelsize':8,'axes.titlesize':8.8,'axes.titleweight':'bold',
        'axes.edgecolor':'#64748b','axes.linewidth':.55,'axes.labelcolor':'#142b3f',
        'xtick.color':'#263443','ytick.color':'#263443','axes.spines.right':False,'axes.spines.top':False})
def figure(data):
    setup()
    grid={(r['algorithm'],r['sites'],r['a'],r['b']):r for r in data}
    ns=range(7,13)
    tf=((0,0),(20,0),(40,0),(60,0),(20,20))
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.91),gridspec_kw=dict(width_ratios=[1,1.26]))
    fig.subplots_adjust(left=.09,right=.99,top=.79,bottom=.205,wspace=.30)
    ax,tab=axs
    navy,orange,blue='#183958','#b64523','#006f72'
    ax.set_title('(a)  One ingress at 40%',loc='left',pad=22)
    ax.set_xlabel('Candidate GPU sites')
    ax.set_ylabel('Planning time (s, log scale)')
    ax.set_yscale('log')
    ax.set_xlim(6.65,12.35)
    ax.set_xticks(list(ns))
    ax.set_ylim(.065,86)
    ax.set_yticks([.1,.3,1,3,10,45])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,i:f'{x:g}'))
    ax.minorticks_off()
    ax.grid(True,which='major',axis='y',color='#d3dee6',lw=.45)
    ax.tick_params(length=2.3,pad=3)
    handles=[]
    for m,col,mk,label in [('original',orange,'s','Full orders'),('prefix',blue,'o','Prefixes')]:
        y=[]
        for n in ns:
            row=grid[m,n,40,0]
            y.append(row['median_s'] if row['completed']==3 else float('nan'))
            if row['completed']!=3:
                sym='T' if row['timeout']==3 else ('M' if row['memory_limit']==3 else '*')
                ax.text(n,45,sym,ha='center',va='center',fontweight='bold',color=col,
                        bbox=dict(facecolor='white',edgecolor='none',pad=.6))
        line,=ax.plot(list(ns),y,marker=mk,color=col,markersize=4.0,lw=1.25,label=label)
        handles.append(line)
    ax.legend(handles=handles,ncol=2,frameon=False,fontsize=7.2,loc='lower left',
              bbox_to_anchor=(0,1),borderaxespad=.1,handlelength=1.6,columnspacing=1.0)
    tab.set_title('(b)  Prefix search across background loads',loc='left',pad=22)
    tab.set_xlim(-.5,4.5)
    tab.set_ylim(5.5,-.5)
    tab.set_xticks(range(5),[f'{a}/{b}' for a,b in tf])
    tab.set_yticks(range(6),list(ns))
    tab.set_ylabel('Sites')
    tab.set_xlabel('Background on the two ingresses (%)')
    tab.tick_params(length=0,pad=3)
    tab.spines[['bottom','left']].set_visible(False)
    tab.text(0,1.038,'Median planning time (s), three trials per cell',transform=tab.transAxes,fontsize=7.25,color=navy)
    for i,n in enumerate(ns):
        for j,(a,b) in enumerate(tf):
            row=grid['prefix',n,a,b]
            dur=row['median_s']
            val=0 if dur==None else min(1,max(0,(math.log10(dur)+1)/1.7))
            fc=mpl.colormaps['GnBu'](.075+.82*val)
            tab.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=fc,edgecolor='white',lw=1))
            label=f'{dur:.2f}' if row['completed']==3 else ('T' if row['timeout']==3 else 'M' if row['memory_limit']==3 else '*')
            tab.text(j,i,label,ha='center',va='center',color='white' if val>.70 else '#0d2638',fontsize=7.5)
    fig.savefig(R/'E1'/'runtime.pdf',bbox_inches='tight',pad_inches=.03)
    fig.savefig(R/'E1'/'runtime.png',dpi=180,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
if __name__=='__main__':figure(json.loads((R/'E1'/'verified.json').read_text())['records'])
