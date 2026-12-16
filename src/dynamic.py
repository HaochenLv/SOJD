"""Trace adapter and window statistics for the fixed-deployment simulator."""
import sys,os,subprocess,pathlib,json,bisect,shutil,math,statistics,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
NS=10**9
def prefill(knots):
    y=[0]
    for (u,a),(v,b) in zip(knots,knots[1:]):
        y.extend(a+((t-u)*(b-a)+v-u-1)//(v-u) for t in range(u+1,min(1536,v)+1))
    assert len(y)==1537
    return y
def quantile(a,p):
    if not a:return None
    a=sorted(a)
    x=p*(len(a)-1);i=int(x)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)
def replay(d,method,arr,duration,warm=0,slots=4,act=1,prop=1,batch=4,actual=None,early=None,switch=0):
    # The calendar gives the deployed edge's actual rate, independent of its forecast.
    begin=int(warm*NS);end=int(duration*NS);span=end-begin
    assert span>0 and all(0<=a<end and 0<p and 0<o and p+o<=1536 for a,p,o in arr)
    assert all(a[0]<=b[0] for a,b in zip(arr,arr[1:])) and arr and 1<=slots<=4 and 1<=batch<=4
    w=d['plans'][method]['witness'];devices=w['compute']['stages'];n=len(devices)
    menus=w['routing']['group_transfers']
    edges=sorted(d['spec']['links']);network=[]
    for e in edges:
        r=d['spec']['links'][e]
        rate=r['background_bps'] if e!=d['hot'] or actual is None else round(actual*1e6)
        before=rate if early is None or e!=d['hot'] else round(early*1e6)
        assert max(rate,before)<r['capacity_bps'] and min(rate,before)>=0
        network.append([r['capacity_bps'],rate,round(d['delay_ns'][e]*prop),round(switch*NS),before])
    network += [[10**10,0,50000,0,0] for _ in range(2*n)]
    pr=d['profile']
    hdr=[begin,end,slots,round(act*8*pr['activation_wire_bytes_per_token']),8*pr['feedback_wire_bytes_per_token'],n,len(menus),len(network),len(arr),batch]
    payload=[hdr]
    for gpu in devices:
        kind=gpu['kind']
        payload.extend([[gpu['stop']-gpu['start']],prefill(pr['prompt_knots_ns_by_kind'][kind]),pr['decode_ns_by_kind_and_batch'][kind]])
    payload.extend(network)
    for name in sorted(menus):
        it=iter(menus[name])
        for i,g in enumerate(devices):
            j=(i+1)%n
            path=[]
            if g['site']!=devices[j]['site']:
                m=next(it)
                assert m['src']==g['site'] and m['dst']==devices[j]['site'] and m['phase']==('feedback' if j==0 else 'activation')
                path=[edges.index(e) for e in m['route']]
            payload.append([len(edges)+2*i,*path,len(edges)+2*j+1])
        assert next(it,None) is None
    payload.extend(arr)
    input_='\n'.join(' '.join(map(str,row)) for row in payload)+'\n'
    cmd=['node',str(R/'src/replay.cjs')]
    lines=subprocess.run(cmd,input=input_.encode(),stdout=subprocess.PIPE,check=True,timeout=150).stdout.decode().splitlines()
    live,logical,peak_live,peak_pages,drain=map(int,lines[0].split())
    hist=list(map(int,lines[1].split()));busy=list(map(int,lines[2].split()))
    bits=list(map(float,lines[3].split()))
    times=[tuple(map(int,r.split())) for r in lines[4:]]
    assert len(arr)==len(times) and len(network)==len(bits)
    assert all(a<=x<=t<=z for (a,p,o),(x,t,z) in zip(arr,times))
    loads={}
    for i,e in enumerate(edges):
        c,b,_,sw,alt=network[i]
        total=b+(alt-b)*max(0,min(end,sw)-begin)/span
        loads[e]=(total+bits[i]*NS/span)/c
        assert loads[e]<=1.000001
    def gauge(t):
        received=sum(a<t for a,p,o in arr)
        admitted=sum(x<t for x,y,z in times)
        done=sum(z<t for x,y,z in times)
        return [received,admitted,done,received-admitted,admitted-done,received-done]
    samples=[gauge(begin+span*i//16) for i in range(17)]
    first,last=samples[0],samples[-1]
    offered,admitted,completed=[last[t]-first[t] for t in range(3)]
    slope=sum((i-8)*v[-1] for i,v in enumerate(samples))/sum((i-8)**2 for i in range(17))*16
    delta=last[-1]-first[-1]
    cohort=[((y-a)/NS, (z-y)/(NS*(o-1)) if o>1 else None) for (a,p,o),(x,y,z) in zip(arr,times) if begin<=a<end]
    ttft=[q[0] for q in cohort];tpot=[q[1] for q in cohort if q[1] is not None]
    scale=60*NS/span
    out=dict(total=len(arr),arrivals=offered,admitted=admitted,completed=completed,in_cohort_complete=sum(a>=begin and z<end for (a,_,_),(x,y,z) in zip(arr,times)),
         rejected=0,drained=len(times),last_output_s=drain/NS,offered_rpm=offered*scale,served_rpm=completed*scale,
         backlog_start=first[-1],backlog_end=last[-1],backlog_change=delta,growth_rpm=slope*scale,
         waiting=last[3],resident=last[4],mean_active=live/span,peak_active=peak_live,mean_pages=logical/span,peak_pages=peak_pages,reserved_pages=slots*len(menus)*96,
         mean_batch=sum(i*v for i,v in enumerate(hist))/max(1,sum(hist)),batch_counts=hist,
         p50_ttft=quantile(ttft,.5),p95_ttft=quantile(ttft,.95),p50_tpot=quantile(tpot,.5),p95_tpot=quantile(tpot,.95),n_tpot=len(tpot),
         peak_gpu=max(busy)/span,gpu_util=[t/span for t in busy],peak_load=max(loads.values()),hot_load=loads[d['hot']],loads=loads,
         samples=samples,input_sha256=hashlib.sha256(input_.encode()).hexdigest())
    assert completed==offered-delta and out['resident']<=len(menus)*slots
    return out,times
def check():
    fixture=R/'E4_oracle/E4_reference.json'
    if not fixture.is_file():
        fixture=R/'E4_inputs/synthetic.json'
        print('Using synthetic regression inputs. Original trace receipts are excluded.')
    tests=json.loads(fixture.read_text(encoding='utf-8-sig'))['runs']
    v=json.loads((R/'E4_inputs/bg60.json').read_text())
    spec=v['case']['spec']
    d=dict(spec=spec,plans=v['original'],hot='pop-E->E',profile=v['profile'],delay_ns={k:x['propagation_ns'] for k,x in spec['links'].items()})
    for n,x in tests.items():
        r=x['requests']
        arr=[(a['arrival_ns'],a['prompt_tokens'],a['output_tokens']) for a in r]
        out,t=replay(d,'sojd',arr,60)
        ref=[(a['admitted_ns'],a['first_output_ns'],a['last_output_ns']) for a in r]
        print(n,'matched',sum(a==b for a,b in zip(t,ref)),'/',len(t),'first differences',[(i,a,b) for i,(a,b) in enumerate(zip(t,ref)) if a!=b][:2])
        assert t==ref
if __name__=='__main__':
    check()
