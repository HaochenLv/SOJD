"""Verify frozen physical witnesses and derived tables without external packages or traces."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from statistics import median
import csv,gzip,hashlib,io,itertools,json,math,sys
HERE=Path(__file__).resolve().parent
def rat(x):return F(**x) if isinstance(x,dict) else F(x)
def table(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    dest=HERE/(name+'.csv')
    if '--write' in sys.argv:dest.write_bytes(buf.getvalue().encode())
    else:assert dest.read_text('utf8')==buf.getvalue(),name
def check(x,p):
    w=p['witness']
    s=x['spec']
    stages=w['compute']['stages']
    assert len(stages)==len({t['gpu'] for t in stages})==x['cards']
    cards=s['gpus'];groups=s['groups'];links=s['links']
    paths={(a.get('src',a.get('source')),a.get('dst',a.get('destination'))):a['paths'] for a in x['paths']}
    sites=[];stop=busy=0
    for t in stages:
        g=cards[t['gpu']]
        assert g['site']==t['site'] and g['kind']==t['kind'] and stop==t['start']
        if not sites or sites[-1]!=g['site']:sites.append(g['site'])
        stop=t['stop'];depth=stop-t['start'];sl=slice(t['start'],stop)
        assert 1<=depth<=g['max_loaded_layers']
        page=g['block_tokens']
        requested=sum(v['resident_sequences']*math.ceil(v['context_tokens']/page) for v in groups.values())
        assert requested<=g['capacity_blocks_by_resident_layers'][str(depth)]
        weights=sum(g['weights_bytes'][sl]);kv=requested*page*sum(g['kv_bytes_per_token'][sl])
        assert kv==t['kv_bytes'] and weights==t['weight_bytes']
        assert g['workspace_bytes']<=t['workspace_bytes'] and weights+kv+t['workspace_bytes']<=g['memory_bytes']
        cost=sum(rat(v['busy_per_layer_by_kind'][g['kind']])*depth for v in groups.values())
        assert cost==rat(t['busy_fraction'])
        busy=max(busy,cost)
    assert len(sites)==len(set(sites)) and stop==s['num_layers']
    assert busy==F(p['busy'])
    use=Counter()
    for group,rule in groups.items():
        messages=w['routing']['group_transfers'][group]
        assert len(messages)==len(sites)
        assert sites[0] in rule['entry_sites'] and sites[-1] in rule['exit_sites']
        for i,msg in enumerate(messages):
            a,b=sites[i],sites[(i+1)%len(sites)]
            phase='feedback' if i==len(sites)-1 else 'activation'
            assert (msg['src'],msg['dst'],msg['phase'])==(a,b,phase)
            assert msg['route'] in paths[a,b]
            rate=rat(rule[phase+'_bps'])
            assert rat(msg['bps'])==rate
            for e in msg['route']:
                edge=links[e]
                assert a==edge['src']
                a=edge['dst'];use[e]+=rate
            assert a==b
    r=max(use[k]/(rat(v['capacity_bps'])-rat(v['background_bps'])) for k,v in links.items())
    peak=max((use[k]+rat(v['background_bps']))/rat(v['capacity_bps']) for k,v in links.items())
    rate=F(x['rpm'])/max(busy,r)
    assert peak==F(p['peak']) and sum(use.values())==F(p['bit_hops'])
    if 'rpm' in p:assert F(p['rpm'])==rate
    return rate,r,sites
def main():
    raw=(HERE/'records.json.gz').read_bytes()
    if '--write' not in sys.argv:
        for line in (HERE/'sha256.txt').read_text().splitlines():
            h,n=line.split()
            assert hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h,n
    data=json.loads(gzip.decompress(raw));plans=data['plans']
    table('ranges',[dict(clip=k,**v) for k,v in sorted(data['clips'].items())])
    out=[];physical=0
    for fig,block in plans.items():
        for name,x in sorted(block.items()):
            for m,p in x['plans'].items():
                if 'witness' in p:
                    rate,r,sites=check(x,p)
                    physical+=1
                    width=' '.join(t['gpu']+'='+str(t['stop']-t['start']) for t in p['witness']['compute']['stages'])
                    path=' | '.join(k+' '+','.join(str(next(q['paths'].index(a['route'])+1 for q in x['paths'] if (q.get('src',q.get('source')),q.get('dst',q.get('destination')))==(a['src'],a['dst']))) for a in arr) for k,arr in p['witness']['routing']['group_transfers'].items())
                else:
                    assert fig=='5-6' and m in ('capacity','peak')
                    rate=F(p['rpm']);r=None;sites=[];width=path=''
                p['rate']=rate
                out.append(dict(figure=fig,case=name,model=x['model'],method=m,reference_rpm=float(F(x['rpm'])),estimated_rpm=float(rate),peak_pct=float(100*F(p['peak'])),residual_pct='' if r is None else float(r*100),busy_pct=float(100*F(p['busy'])),mbit_hops_per_s=float(F(p['bit_hops'])/10**6),sites=' '.join(sites),gpu_layers=width,path_indices=path))
    table('deployments',out)
    assert round(float(plans['1']['access__abilene__D__50mbps']['plans']['compute']['rate']),2)==34.60
    examples=[]
    for fig,idx,branches,a,b in [('3',1,'C via P',20,0),('3',2,'C via Q',0,20),('3',3,'B via X-Y',0,0)]+[('4',i,''.join(ch),sum(s for s,v in zip((9,8,3),ch) if v=='P'),sum(s for s,v in zip((9,8,3),ch) if v=='Q')) for i,ch in enumerate(itertools.product('PQ',repeat=3),1)]:
        r=max(a/60,b/40,.2) if a+b else .8
        u=max((40+a)/100,b/40,.2) if a+b else 50/60
        examples.append(dict(figure=fig,plan=idx,choice=branches,p_mbps=a,q_mbps=b,residual=r,peak=u,busy=.6,rate=60/max(r,.6)))
    table('examples',examples)
    timing=[]
    for k,methods in data['timings'].items():
        n=int(k)-2
        total=lambda j:sum(math.perm(j,i) for i in range(j+1))
        s=methods['sojd']['search']
        assert s['nominal_site_orders']==total(n)
        for m,t in methods.items():
            stop=t['status'] in ('STOPPED_AT_USER_DIRECTION','TIME_LIMIT')
            timing.append(dict(sites=k,method=m,status=t['status'],completed_seconds='' if stop else median(t['ns'])/1e9,elapsed_seconds=' '.join(str(n/1e9) for n in t['ns'] if n) or t.get('wall_s'),full_orders=total(n),conditional_orders=total(n-1)+1,generated=s['complete_orders_generated'] if m=='sojd' else '',exact_route_calls=s['stage_one_route_calls'] if m=='sojd' else ''))
    table('scaling',timing)
    assert (s['complete_orders_generated'],s['stage_one_route_calls'])==(120,97)
    peak=lambda p:F(p['peak'])
    assert sum(peak(x['plans']['sojd'])<peak(x['plans']['capacity']) for x in plans['7'].values())==29
    gains=[]
    for x in plans['8'].values():
        a,b=x['plans']['sojd'],x['plans']['greedy']
        assert a['rate']==b['rate'] and peak(a)==peak(b)
        gains.append(1-F(a['bit_hops'])/F(b['bit_hops']))
    assert len(gains)==45 and min(gains)>0 and round(float(median(gains)),4)==.4
    for k,x in plans['9'].items():
        a=x['plans'];u=a['sojd'];b=a['fixed']
        assert len(set(t['rate'] for t in a.values()))==1
        assert peak(b)==peak(u) and F(b['bit_hops'])==F(u['bit_hops'])
        if k in 'AB':assert u['witness']['compute']==a['capacity']['witness']['compute']
    counts=Counter()
    for k,x in plans['10'].items():
        a=x['plans'];u=a['sojd'];p=a['peak_first']
        factor,side=k.split('__')[-2:]
        if factor=='background_floor':counts[factor,side]+=peak(u)<peak(a['capacity_first'])
        elif factor=='rate_floor':counts[factor,side]+=peak(p)<peak(u) and p['rate']<u['rate']
        elif side=='control':
            z=plans['10'][k.replace('__control','__treatment')]['plans']['sojd']
            assert z['rate']==u['rate']
            counts['bypass']+=peak(u)<peak(z)
    assert [counts[f,t] for f in ('background_floor','rate_floor') for t in ('control','treatment')]+[counts['bypass']]==[3,14,2,15,11]
    med=[]
    for fig in ('7','8','10'):
        labels={}
        for k,x in plans[fig].items():
            if fig=='7':label='/'.join(str(v) for v in x['background'].values())
            if fig=='8':label=str(x['background'])
            if fig=='10':
                family,model,seed,factor,side=k.split('__')
                label='/'.join((factor,side,model,'all' if factor=='rate_floor' else family))
            labels[k]=label
        for label in sorted(set(labels.values())):
            for m in next(iter(plans[fig].values()))['plans']:
                a=[r for r in out if r['figure']==fig and r['method']==m and labels[r['case']]==label]
                med.append(dict(figure=fig,condition=label,method=m,count=len(a),**{k:median(z[k] for z in a) for k in ['estimated_rpm','peak_pct','mbit_hops_per_s']}))
    table('medians',med)
    rec=[];bins=[]
    for key,r in data['replays'].items():
        fig,name,arm=key.split('/')
        ttft=[];completed=[]
        for k,c in sorted(r['clips'].items()):
            assert len(c['completion_ns'])==len(c['ttft_ns'])==128
            completed.append(sum(t<r['cutoff_ns'] for t in c['completion_ns']))
            ttft.extend(c['ttft_ns'])
        assert len(ttft)==512 and sum(completed)==r['n'] and sorted(ttft)[486]/1e9==r['p95']
        rec.append(dict(figure=fig,case=name,method=arm,window_ns=r['cutoff_ns'],completions_by_clip=' '.join(map(str,completed)),total=sum(completed),p95_ttft_s=r['p95']))
        for b in r.get('bins',[]):
            assert abs(100*float(rat(b['mean_total_fraction_exact']))-b['mean_total_pct'])<1e-9
            bins.append(dict(figure=fig,case=name,method=arm,**{k:b[k] for k in ['start_s','end_s','background_mbps','mean_foreground_mbps','mean_total_pct']}))
    table('replays',rec);table('ingress_bins',bins)
    for fig,k,expected in [('11','abilene__bg60',[460,469]),('12','early180',[426,469]),('70B','abilene_d_access_50',[378,383]),('70B','abilene_d_access_10000',[372,370]),('70B','four_region_b_hotspot',[321,321])]:
        assert [data['replays'][fig+'/'+k+'/'+arm]['n'] for arm in ('capacity','sojd')]==expected
    print(len(out),'plan rows,',physical,'physical checks,',len(rec)*512,'replay records verified')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    main()
