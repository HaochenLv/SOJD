"""Create the common replay inputs and solve all six endpoint pairs using SOJD."""
from e6_common import *
import csv, math, bisect, collections, platform
sys.path.insert(0,str(REV/'src'))
from study import orig,Router,verify,objectives
import ortools

def rat(x):
    return dict(numerator=x.numerator,denominator=x.denominator)

def curve(file):
    with file.open() as f: xy=[(int(n),F(y)) for n,y in csv.reader(f)]
    xs,ys=zip(*xy)
    assert xy[0]==(0,0) and all(a<b for a,b in zip(xs,xs[1:]))
    def ns(n):
        j=bisect.bisect_left(xs,n)
        assert 0<j<len(xs)
        return math.ceil(10**6*(ys[j-1]+(ys[j]-ys[j-1])*F(n-xs[j-1],xs[j]-xs[j-1])))
    return ns

def workload(path):
    with path.open() as f:
        raw=csv.reader(f)
        next(raw)
        rows=[(int(p),int(o))for _,p,o in raw]
    assert len(rows)==4503 and all(p>0 and o>0 and p+o<=1536 for p,o in rows)
    return rows

def layer_profile(folder,k,rows):
    code=ast.parse((folder/f'llama2_70b_{k}.py').read_text())
    val={v.target.id:ast.literal_eval(v.value) for v in ast.walk(code)
         if isinstance(v,ast.AnnAssign) and isinstance(v.target,ast.Name) and v.target.id in ('max_num_layers','vllm_num_blocks_dict')}
    pre=curve(folder/'prompt_bs2time.csv')
    dec=curve(folder/'decode_bs2time.csv')
    time=sum(n*pre(p) for p,n in collections.Counter(p for p,o in rows).items())
    time+=F(dec(4),4)*sum(o-1 for p,o in rows)
    busy=F(6,60*4*len(rows)*10**9)*time
    return {'max_loaded_layers':val['max_num_layers'],
            'capacity_blocks_by_resident_layers':{str(i):v for i,v in val['vllm_num_blocks_dict'].items()}},rat(busy)

def record_batch():
    sys.path.insert(0,str(REV/'E5_workload'))
    import windows
    output={}
    for n in range(3):
        original=list(windows.records(n,2))[:25]
        assert len(original)==25
        t0=original[0][1]
        span=original[-1][1]-t0
        for r in (6,12):
            window=24*60//r
            events=[dict(line=i,arrival_ns=(t-t0)*window*10**9//span,p=p,o=o) for i,t,p,o in original[:24]]
            assert events[-1]['arrival_ns']<window*10**9
            assert all(row['o']>=1 and row['o']+row['p']<=1536 for row in events)
            output[f'w{n}_r{r}']=dict(win=n,rpm=r,window_s=window,raw_span_ns=span,events=events)
    return output

def main():
    a=parse()
    a.out.mkdir(exist_ok=False,parents=True)
    h=a.helix
    full=ini(h/CLUSTER/'config/3cluster24.ini')
    machine=ini(h/CLUSTER/'config/machine_profiles.ini')
    base=read(REV/'data/s7.json')['spec']
    template=next(iter(base['gpus'].values()))
    assert template['block_tokens']==16 and len(template['weights_bytes'])==80
    rows=workload(REV/'E4_workload/code1536.csv')
    profiles,coeff={},{}
    for kind in POOL:
        k=kind.lower()
        profiles[k],coeff[k]=layer_profile(h/MODEL/k,k,rows)
    rate=F(6,60*4*len(rows))
    group=dict(activation_bps=rat(8*16386*rate*sum(p+o-1 for p,o in rows)),
               feedback_bps=rat(8*2*rate*sum(o-1 for p,o in rows)),
               resident_sequences=4,context_tokens=1536,entry_sites=['A'],exit_sites=['E'],
               busy_per_layer_by_kind=coeff)
    pairs={}
    for x,y in permutations(range(3),2):
        pairs[x,y]=min(cap(full,i,j) for i in REGIONS[x] for j in REGIONS[y])
    pair_epochs=[]
    for seq in permutations(range(3)):
        zones=dict(zip('ABE',seq))
        gpus={}
        for site,reg in zones.items():
            for i in REGIONS[reg]:
                kind=full[f'ComputeNode-{i}']['type']
                memory=with_unit(machine[kind],'vram_size','GB')*10**9
                assert memory.denominator==1
                gpus[gpu(i)]={**template,**profiles[kind.lower()],"site":site,"kind":kind.lower(),"memory_bytes":int(memory)}
        assert collections.Counter(v['kind'].upper()for v in gpus.values())==POOL
        links={f'{i}->{j}':dict(src=i,dst=j,capacity_bps=pairs[zones[i],zones[j]],background_bps=0)
               for i,j in permutations('ABE',2)}
        paths={(i,j):((f'{i}->{j}',),)for i,j in permutations('ABE',2)}
        spec=dict(num_layers=80,gpus=gpus,links=links,groups={f'g{i}':group for i in range(1,5)},max_active_gpus=24,allow_overlap=False)
        result=orig.solve_prefix(spec,24,paths,Router)
        assert result['status']=='OPTIMAL'
        cert=verify(spec,24,paths,result)
        obj=objectives(result,spec,rpm=6)
        key=(-F(obj['sustainable_rpm']),F(obj['peak']),F(obj['bit_hops']),F(obj['max_gpu_busy']),seq)
        print('verified',seq,obj,flush=True)
        tag=''.join(map(str,seq))
        rec=dict(tag=tag,order=seq,obj=obj,spec=spec,paths=[dict(src=i,dst=j,paths=v)for (i,j),v in paths.items()],audit=cert,solution=result)
        dump(a.out/f'plan_{tag}.json',rec)
        pair_epochs.append((key,tag,obj))
    best=min(pair_epochs)
    result=read(a.out/f'plan_{best[1]}.json')
    steps=result['solution']['witness']['compute']['stages']
    assert len(steps)==len({s['gpu']for s in steps})==24
    assert [j for s in steps for j in range(s['start'],s['stop'])]==list(range(80))
    meta=dict(python=platform.python_version(),ortools=ortools.__version__,commit=COMMIT,
              winner=best[1],official_endpoint_regions='210',order_results={tag:obj for _,tag,obj in pair_epochs},
              planning_inputs={str(f.relative_to(REV).as_posix()):sha(f)for f in
                [REV/'data/s7.json',REV/'E4_workload/code1536.csv',REV/'E5_workload/eligible.csv',REV/'E5_workload/windows.py',
                 REV/'src/study.py',REV/'archived/prefix_sojd.py',HERE/'plan.py',HERE/'e6_common.py',HERE/'protocol.md']},
              stages=[{j:s[j]for j in ['gpu','kind','start','stop','site']}for s in steps])
    dump(a.out/'deployment.json',meta)
    dump(a.out/'slices.json',record_batch())
    print('selected',best[1],flush=True)

if __name__=='__main__':main()
