"""Replay an official Helix layout and a fixed SOJD placement in one official engine."""
from e6_common import *
from collections import Counter
import gc, platform, random, importlib.metadata, traceback

def each_link(config):
    for key in ast.literal_eval(config['Links']['names']):
        edge=config[key]
        yield key,edge['in'],edge['out']

def write_cfg(path,conf):
    with path.open('x',encoding='ascii',newline='\n') as stream:
        conf.write(stream,space_around_delimiters=False)

def export_chain(a,full,manager,tag):
    result=read(a.out/f'plan_{tag}.json')
    stages=result['solution']['witness']['compute']['stages']
    cards=result['spec']['gpus']
    nodes=[s['gpu'] for s in stages]
    assert len(set(nodes))==len(cards)==len(stages)
    origin=ini(a.helix/LAYOUT/'simulator_cluster.ini')
    layout=ini()
    layout['Settings']={'offset':'2'}
    layout['Solution']={}
    origin['ComputeNodes']['names']=str(sorted(nodes,key=gpu_idx))
    for s in stages:
        name=s['gpu']
        g=cards[name]
        kind=ast.literal_eval(origin[name]['machine_type'])
        assert kind.lower()==g['kind']
        w=s['stop']-s['start']
        layout['Solution'][name]=str(list(range(s['start'],s['stop'])))
        kv=manager.get_kv_cache_capacity(machine_type=kind,num_on_node_layers=w)
        assert kv==w*16*g['capacity_blocks_by_resident_layers'][str(w)]
        origin[name]['kv_cache_capacity']=str(kv)
        assert sum(manager.get_model_params()[s['start']:s['stop']])<=g['memory_bytes']
    for key,x,y in list(each_link(origin)):
        del origin[key]
    for ix in range(24):
        if gpu(ix) not in nodes:del origin[gpu(ix)]
    links=[]
    for x,y in zip(['source']+nodes,nodes+['sink']):
        i='source' if x=='source' else gpu_idx(x)
        j='sink' if y=='sink' else gpu_idx(y)
        e=pair(full,i,j)
        name='link_'+x+'_'+y
        origin[name]={'in':x,'out':y,'latency':e['latency'],'bandwidth':e['bandwidth']}
        links.append(name)
    origin['Links']['names']=str(links)
    loc=a.out/('layout_'+tag)
    loc.mkdir()
    write_cfg(loc/'ilp_sol.ini',layout)
    write_cfg(loc/'simulator_cluster.ini',origin)
    return loc

def audit_layout(loc,full,manager):
    c=ini(loc/'simulator_cluster.ini')
    s=ini(loc/'ilp_sol.ini')['Solution']
    links=list(each_link(c))
    nodes=set(ast.literal_eval(c['ComputeNodes']['names']))
    assert nodes==set(s.keys())
    for n in nodes:
        i=gpu_idx(n)
        kind=full[f'ComputeNode-{i}']['type']
        assert ast.literal_eval(c[n]['machine_type'])==kind
        layers=ast.literal_eval(s[n])
        assert layers==list(range(min(layers),max(layers)+1))
        assert int(c[n]['kv_cache_capacity'])==manager.get_kv_cache_capacity(machine_type=kind,num_on_node_layers=len(layers))
        assert sum(manager.get_model_params()[r]for r in layers)<=with_unit(c[n],'vram_size','MB')*10**6
    for key,x,y in links:
        i='source' if x=='source' else gpu_idx(x)
        j='sink' if y=='sink' else gpu_idx(y)
        raw=pair(full,i,j)
        for field,unit in [('latency','MilliSec'),('bandwidth','mbps')]:
            assert abs(with_unit(raw,field,unit)-with_unit(c[key],field,unit))<F(1,10**9)
    src={'source'}
    dst={'sink'}
    for _ in range(26):
        src.update(y for _,x,y in links if x in src)
        dst.update(x for _,x,y in links if y in dst)
    assert 'sink'in src
    reachable=nodes & src & dst
    return dict(connected=sorted(map(gpu_idx,reachable)),isolated=sorted(map(gpu_idx,nodes-reachable)),
                resident_layer_copies=sum(len(ast.literal_eval(s[n]))for n in nodes),links=len(links),
                files={f.name:sha(f)for f in [loc/'simulator_cluster.ini',loc/'ilp_sol.ini']})

def simulate(a,loc,work,batch):
    import numpy as np
    from simulator.initial_layout.layout_synthesizer import LayoutMethod,LayoutSynthesizer
    from simulator.event_simulator.cluster_simulator import ClusterSimulator,ModelName,SchedulingMethod
    from simulator.scheduler.global_maxflow.global_maxflow_scheduler import KVParameters,SchedulingMode
    random.seed(0)
    np.random.seed(0)
    synth=LayoutSynthesizer(complete_cluster_file_name=str(a.helix/CLUSTER/'config/3cluster24.ini'),
        machine_profile_name=str(a.helix/CLUSTER/'config/machine_profiles.ini'),
        model_name=ModelName.LLaMa70B,workspace_path=str(work),
        layout_method=LayoutMethod.LoadExisting,machine_num_dict=POOL)
    cfile=synth.synthesize({'solution_file_name':str(loc/'ilp_sol.ini'),
                           'simulator_cluster_file_name':str(loc/'simulator_cluster.ini')})
    sim=ClusterSimulator(model_name=ModelName.LLaMa70B,machine_num_dict=POOL)
    sim.from_ini_file(config_file_name=cfile)
    sim.init_scheduler(scheduling_method=SchedulingMethod.MaxFlow,
        args={'kv_param':KVParameters(expected_kv_hwm=0.9,expected_output_length_ratio=0.6),
              'scheduling_mode':SchedulingMode.Online})
    sim.init_query_manager()
    sim.mark_as_ready()
    start=synth.set_layout(simulator=sim)
    sim.update_scheduler()
    qm=sim.query_manager
    assert qm.param.token_size==2 and qm.param.token_activation_size==16384
    for event in batch['events']:
        qm.issue_query(creation_time=start+event['arrival_ns']/10**9,
                       input_seq_length=event['p'],output_seq_length=event['o']-1)
    sim.simulate()
    assert not qm.queries_on_the_fly and len(qm.finished_queries)==len(batch['events'])
    loaded={g.node_uid:(name,set(g.in_vram_model_layers))for name,g in sim.name_2_compute_node.items()}
    allowed={(x,y)for _,x,y in each_link(ini(cfile))}
    rows=[]
    for event,(_,pairing)in zip(batch['events'],sorted(qm.finished_queries.items()),strict=True):
        end,q=pairing
        records=q.inference_history
        assert q.creation_time==start+event['arrival_ns']/10**9
        assert records[0].token_seq_length==event['p'] and records[0].request_phase.name=='Initialization'
        assert len(records)==event['o'] and records[-1].end_time==end
        assert all(r.token_seq_length==1 and r.request_phase.name=='Increment' for r in records[1:])
        assert q.inferred_token_count==event['p']+event['o']-1
        chains=[]
        for record in records:
            stages=[x for x in record.path if x.node_uid in loaded]
            assert [i for stage in stages for i in stage.layers_to_infer]==list(range(80))
            assert all(set(stage.layers_to_infer)<=loaded[stage.node_uid][1] for stage in stages)
            nodes=[loaded[stage.node_uid][0]for stage in stages]
            assert all(pair_ in allowed for pair_ in zip(['source']+nodes,nodes+['sink']))
            chains.append([gpu_idx(n)for n in nodes])
        assert all(chain==chains[0]for chain in chains)
        times=[r.end_time-start for r in records]
        assert times==sorted(times) and times[0]>=event['arrival_ns']/10**9
        rows.append(dict(**event,physical_chain=chains[0],sink_times_s=times))
    return dict(status="COMPLETE",win=batch['win'],rpm=batch['rpm'],window_s=batch['window_s'],
                initialization_excluded_s=start,rows=rows)

def main():
    a=parse(True)
    os.chdir(a.out)
    sys.path.insert(0,str(a.helix))
    if a.pkgs:sys.path.insert(1,str(a.pkgs))
    os.environ.update(TEMP=str(a.out),TMP=str(a.out),MPLCONFIGDIR=str(a.out/'mplconfig'),MPLBACKEND='Agg')
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[k]='1'
    from simulator.model_manager.model_manager import ModelManager,ModelName
    manager=ModelManager(model_name=ModelName.LLaMa70B,machine_num_dict=POOL)
    full=ini(a.helix/CLUSTER/'config/3cluster24.ini')
    plan=read(a.out/'deployment.json')
    arms={'helix':a.helix/LAYOUT,'sojd':export_chain(a,full,manager,plan['winner'])}
    audits={k:audit_layout(loc,full,manager) for k,loc in arms.items()}
    assert audits['helix']['isolated']==[9,12,23] and not audits['sojd']['isolated']
    meta=dict(commit=COMMIT,layout_checks=audits,python=platform.python_version(),
        packages={k:importlib.metadata.version(k)for k in ['numpy','gurobipy','networkx','matplotlib']},
        replay_sha256=sha(Path(__file__)),slices_sha256=sha(a.out/'slices.json'))
    dump(a.out/'replay_metadata.json',meta)
    return loop(a,arms)

def loop(a,arms):
    for id_,batch in read(a.out/'slices.json').items():
        for name,path in arms.items():
            label=name+'_'+id_
            target=a.out/(label+'.json')
            print('starting',label,flush=True)
            try:
                result=simulate(a,path,a.out/'work',batch)
            except Exception:
                result={'status':'FAILED','traceback':traceback.format_exc()}
                print(result['traceback'],flush=True)
            dump(target,result)
            print('finished',label,result['status'],sum(v['sink_times_s'][-1]<=batch['window_s']for v in result.get('rows',[])),flush=True)
            gc.collect()
    check(a.helix)
if __name__=='__main__':main()
