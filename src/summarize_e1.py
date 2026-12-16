"""Verify E1 physical witnesses independently and summarize every trial including resource limits."""
from pathlib import Path
from fractions import Fraction as F
from statistics import median
import hashlib,json,sys,csv,collections,math
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'A4_oracle'))
from a4_oracle import verify_solution
dest=R/'E1'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def table(f,rows):
    with f.open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def audit():
    dest.mkdir(exist_ok=True)
    rows=[]
    grouped=collections.defaultdict(list)
    keys={}
    ref_keys={}
    cert=read(R/'E1_audit'/'E1_certificates.json')
    certmap={(r['n'],r['a'],r['b']):tuple(map(F,r['lower'])) for r in cert['records']}
    assert len(certmap)==30
    for method in ['original','prefix']:
        folder=R/f'E1_{method}'
        params=read(folder/'protocol.json')
        assert params['limit_s']==45 and params['memory_MiB']==1536
        assert len(params['jobs'])==len(list((folder/'trials').glob('*.json')))==90
        for file,h in params['inputs'].items():
            assert hashlib.sha256((R/'data'/file).read_bytes()).hexdigest()==h
        for job in params['jobs']:
            n,a,b=key=tuple(job[x] for x in ('n','a','b'))
            f=folder/'trials'/('s{n:02d}_a{a:02d}_b{b:02d}_r{repeat}.json'.format(**job))
            data=read(f)
            assert all(data[k]==v for k,v in job.items())
            inp=read(R/'data'/f's{n}.json')
            spec=inp['spec']
            for edge,pct in [('R4a->E',a),('R4b->E',b)]:
                spec['links'][edge]['background_bps']=240000*pct
            paths={(r['source'],r['destination']):tuple(map(tuple,r['paths'])) for r in inp['paths']}
            trail=[json.loads(s) for s in f.with_suffix('.jsonl').read_text().splitlines() if s.strip()]
            assert trail[0]['ortools']=='9.15.6755' and trail[0]['pid']>0
            status=data['status']
            assert status in ('OPTIMAL','TIME_LIMIT','MEMORY_LIMIT')
            complete=status=='OPTIMAL'
            elapsed=data['seconds']
            assert data['peak_MiB']>=trail[0]['memory']-1
            if complete:
                raw=data['raw']
                g,u,phi,busy=verify_solution(spec,inp['cards'],paths,raw)
                answer=6*g,u,phi,busy
                assert answer==tuple(map(F,data['obj'].values()))
                assert keys.setdefault(key,answer)==answer
                assert (1/g,u,phi,busy)==certmap[key], (f,answer,certmap[key])
                zero=tuple(F(inp['reference'][k]) for k in ('sustainable_rpm','peak','bit_hops','max_gpu_busy'))
                assert zero[0]>=6*g and (-zero[0],*zero[1:])<=(-6*g,u,phi,busy)
                if not a:assert answer==zero
                ref_keys[key]=answer==zero
                s=data['stats']
                assert not raw['bounds_statistics']['solver_calls']
                cp=sum(raw[k].get('solver_cp_calls',0) for k in ['stage_one_router_statistics','stage_two_router_statistics'])
                assert elapsed<=45.1 and data['peak_MiB']<=1536.01
                if method=='prefix' or not a:
                    gen=s['complete_orders_generated']
                else:gen=s['physical_site_orders']
            else:
                if status=='TIME_LIMIT':assert 45<=elapsed<47
                if status=='MEMORY_LIMIT':assert data['peak_MiB']>=1536
                s={}
                gen=cp=None
            r=dict(algorithm=method,sites=n,ingress_a_pct=a,ingress_b_pct=b,trial=data['repeat'],status=status,
                elapsed_until_stop_s=elapsed,completed_s=elapsed if complete else None,peak_process_MiB=data['peak_MiB'],
                orders=gen,gpu_queries=s.get('gpu_queries'),stage1=s.get('stage_one_route_calls'),stage2=s.get('stage_two_route_calls',0) if complete else None,
                cp_calls=cp,cut_prefixes=s.get('stage_two_bound_pruned'),last_phase=trail[-1]['phase'],
                last_checkpoint_s=trail[-1].get('elapsed'),last_orders=trail[-1]['info'].get('orders',trail[-1]['info'].get('physical_site_orders')),
                last_gpu_queries=trail[-1]['info'].get('gpu_queries'),last_stage1=trail[-1]['info'].get('stage_one_route_calls'),
                objective_verified=complete,rate_rpm=float(6*g) if complete else None,peak_pct=float(100*u) if complete else None,
                bit_hops_mbps=float(phi/1000000) if complete else None,gpu_busy_pct=float(100*busy) if complete else None)
            rows.append(r)
            grouped[method,n,a,b].append(r)
    table(dest/'trials.csv',rows)
    summary=[]
    for (m,n,a,b),rr in grouped.items():
        assert len(rr)==3
        ok=[r for r in rr if r['completed_s'] is not None]
        ts=[r['completed_s'] for r in ok]
        counts=collections.Counter(r['status'] for r in rr)
        def stat(k):
            x=[r[k] for r in ok if r[k]!=None]
            return median(x) if x else None
        summary.append(dict(algorithm=m,sites=n,a=a,b=b,completed=len(ts),timeout=counts['TIME_LIMIT'],memory_limit=counts['MEMORY_LIMIT'],
            median_s=median(ts) if ts else None,min_s=min(ts,default=None),max_s=max(ts,default=None),
            peak_process_MiB=max(r['peak_process_MiB'] for r in rr),
            generated=stat('orders'),gpu_dp=stat('gpu_queries'),stage1=stat('stage1'),stage2=stat('stage2'),cp_calls=stat('cp_calls'),
            rate_rpm=stat('rate_rpm'),peak_pct=stat('peak_pct'),bit_hops_mbps=stat('bit_hops_mbps'),gpu_busy_pct=stat('gpu_busy_pct')))
    table(dest/'summary.csv',summary)
    original={ (x['sites'],x['a'],x['b']) for x in summary if x['algorithm']=='original' and x['completed']}
    revised={ (x['sites'],x['a'],x['b']) for x in summary if x['algorithm']=='prefix' and x['completed']}
    result=dict(certified_runs={m:dict(collections.Counter(r['status'] for r in rows if r['algorithm']==m)) for m in ('original','prefix')},common=len(original&revised),common_nonuniform=sum(k[1]>0 for k in original&revised),same_as_zero=sum(ref_keys.values()),objectives={str(k):list(map(str,v)) for k,v in keys.items()},records=summary)
    (dest/'verified.json').write_text(json.dumps(result,indent=1),encoding='utf-8')
    print(result['certified_runs'],result['common'],result['same_as_zero'])
    return summary

def report(data):
    desc=['# E1　非均匀背景下的规划时间与求解状态','',
    '零背景沿用原统一利用率前缀分支。其余四档只在 E 入口设置背景，20/20 与 40/0 的总背景相同。每种方法每档独立运行三次。规划含生成下界、枚举或搜索、GPU 动态规划和两阶段选路。排除读取输入、构建公共路径目录和事后审计。45 秒与 1536 MiB 是每次运行共同的停止预算，不是最优求解时间。M 表示工作集限制，T 表示时间限制。','']
    for method,title in [('original','投稿算法'),('prefix','改进算法')]:
        desc+=['## '+title,'','表内为已完成运行的中位秒数。部分完成的单元格单列状态。','',
         '| 站数 | 0/0 | 20/0 | 40/0 | 60/0 | 20/20 |','|---:|---:|---:|---:|---:|---:|']
        for n in range(7,13):
            cells=[str(n)]
            for r in data:
                if r['algorithm']!=method or r['sites']!=n:continue
                vals=[f"{r['median_s']:.3f}"] if r['completed'] else []
                if r['timeout']:vals.append(str(r['timeout'])+'T')
                if r['memory_limit']:vals.append(str(r['memory_limit'])+'M')
                cells.append(' · '.join(vals))
            desc.append('| '+' | '.join(cells)+' |')
        desc.append('')
    desc+=['## 单入口 40% 的搜索工作量','','仅用有最优证书的试验计算次数中位数。未完成的试验保留在 trials.csv。最后快照可能早于终止时刻。','',
        '| 站数 | 版本 | 完成 | 完整站序 | GPU DP | 第一阶段选路 | 第二阶段选路 | 最大工作集 MiB |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in data:
        if r['a']==40:
            vals=[r['sites'],r['algorithm'],str(r['completed'])+'/3',*[r[k] if r[k]!=None else '—' for k in ['generated','gpu_dp','stage1','stage2']],round(r['peak_process_MiB'],1)]
            desc.append('| '+' | '.join(map(str,vals))+' |')
    desc+=['','计数指整条站序上的路由请求，孤立交接下界和 CP-SAT 内部调用另计。判定最优要同时满足算法的精确求解条件和具体见证检查。资源受限的记录不能解释为无解。','']
    (dest/'E1_summary.md').write_text('\n'.join(desc),encoding='utf-8')
if __name__=='__main__':report(audit())
