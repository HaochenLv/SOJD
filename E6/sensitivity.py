"""Supplementary 21-card endpoint-matched placement on the same slices, after the primary comparison."""
from e6_common import *
from copy import deepcopy
from replay import export_chain, audit_layout, loop

TAG='matched210'

def planner(a):
    from plan import orig,Router,verify,objectives
    full=ini(a.helix/CLUSTER/'config/3cluster24.ini')
    published=ini(a.helix/LAYOUT/'simulator_cluster.ini')
    audit=read(a.out/'replay_metadata.json')['layout_checks']['helix']
    assert audit['isolated']==[9,12,23]
    assert len(audit['connected'])==21
    official_edges=[published[k] for k in ast.literal_eval(published['Links']['names'])]
    assert {v[x] for v in official_edges for x in ('in','out') if v[x] not in ['source','sink']}==set(gpu(i)for i in audit['connected'])
    src,=[x['out']for x in official_edges if x['in']=='source']
    dst,=[x['in']for x in official_edges if x['out']=='sink']
    assert (src,dst)==(gpu(19),gpu(1))
    original=read(a.out/'plan_210.json')
    spec=original['spec']
    spec['max_active_gpus']=21
    cards=spec['gpus']
    for i in audit['isolated']:
        assert cards.pop(gpu(i))['kind']=='t4'
    assert set(cards)=={gpu(i)for i in audit['connected']}
    # Recompute the same capacity rule on precisely the 21 reachable GPUs.
    reduced={site:[gpu_idx(k)for k,v in cards.items()if v['site']==site]for site in 'ABE'}
    for edge in spec['links'].values():
        edge['capacity_bps']=min(cap(full,i,j)for i in reduced[edge['src']]for j in reduced[edge['dst']])
    paths={(i,j):((f'{i}->{j}',),)for i,j in permutations('ABE',2)}
    first=orig.solve_prefix(spec,21,paths,Router)
    assert first['status']=='OPTIMAL'
    before=verify(spec,21,paths,first)
    result=deepcopy(first)
    stages=result['witness']['compute']['stages']
    swaps=[]
    for idx,desired in ((0,src),(-1,dst)):
        current=stages[idx]['gpu']
        if current==desired:continue
        # Only swap exactly interchangeable physical identifiers within the same region/type.
        assert cards[current]==cards[desired]
        other,=[x for x in stages if x['gpu']==desired]
        stages[idx]['gpu'],other['gpu']=desired,current
        swaps.append((current,desired))
    cert=verify(spec,21,paths,result)
    obj=objectives(result,spec,rpm=6)
    assert obj==objectives(first,spec,rpm=6)
    assert (stages[0]['gpu'],stages[-1]['gpu'])==(src,dst)
    dump(a.out/f'plan_{TAG}.json',dict(tag=TAG,order=[2,1,0],obj=obj,spec=spec,paths=original['paths'],
        audit=cert,solution=result,original_witness=first['witness'],original_audit=before,swaps=swaps,
        input_description="Supplementary, post-primary 21-card matched endpoints. Not the primary 24-card comparison."))
    print(obj,swaps)

def replay(a):
    os.chdir(a.out)
    sys.path.insert(0,str(a.helix))
    if a.pkgs:sys.path.insert(1,str(a.pkgs))
    os.environ.update(TEMP=str(a.out),TMP=str(a.out),MPLCONFIGDIR=str(a.out/'mplconfig'),MPLBACKEND='Agg')
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[k]='1'
    from simulator.model_manager.model_manager import ModelManager,ModelName
    manager=ModelManager(model_name=ModelName.LLaMa70B,machine_num_dict=POOL)
    full=ini(a.helix/CLUSTER/'config/3cluster24.ini')
    loc=export_chain(a,full,manager,TAG)
    check_layout=audit_layout(loc,full,manager)
    primary=read(a.out/'replay_metadata.json')
    assert check_layout['connected']==primary['layout_checks']['helix']['connected']
    assert sha(a.out/'slices.json')==primary['slices_sha256']
    assert sha(HERE/'replay.py')==primary['replay_sha256']
    dump(a.out/'sensitivity_metadata.json',dict(layout=check_layout,driver_sha=sha(Path(__file__))))
    loop(a,{'matched':loc})

if __name__=='__main__':
    mode=sys.argv.pop(1)
    assert mode in ('plan','replay')
    if mode=='plan':planner(parse())
    else:replay(parse(True))
