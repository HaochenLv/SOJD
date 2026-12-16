"""Original and revised SOJD, identical frozen instances. Use -B and one worker."""
import os,sys,json,time,ctypes,platform,inspect,functools,hashlib,math,contextlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'archived'),str(R/'A4_oracle')]
import importlib.util
class Snapshot:
    @staticmethod
    def find_spec(name,path,target=None):
        local=R/'archived'/(name+'.py')
        if '.' not in name and local.is_file():
            return importlib.util.spec_from_file_location(name,local)
sys.meta_path.insert(0,Snapshot)
import prefix_sojd as orig,bounded_sojd as old
from run_two_pod import HierarchicalRouter as Router,audit
def timing_affinity(pin):
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(4)):
        raise ctypes.WinError(ctypes.get_last_error())
from unittest.mock import patch
from time import perf_counter as now
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def put(p,x):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,default=str,ensure_ascii=False,indent=1)
def mem():
    if sys.platform!='win32':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    arr=(ctypes.c_size_t*12)()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(arr),ctypes.sizeof(arr)):raise ctypes.WinError()
    return arr[1]/1048576
def instance(n,hot=0,cool=0):
    dat=read(R/f'data/s{n}.json')
    s=dat['spec']
    for e,p in [('R4a->E',hot),('R4b->E',cool)]:
        assert s['links'][e]['capacity_bps']==24000000
        s['links'][e]['background_bps']=240000*p
    paths={(row['source'],row['destination']):tuple(map(tuple,row['paths'])) for row in dat['paths']}
    return s,dat['cards'],paths,dat['reference']
def objectives(res,spec,rpm=6):
    return dict(sustainable_rpm=str(F(rpm)*old.rational(old.sustainable(res,spec))),**{k:str(old.rational(res[k])) for k in ('peak','bit_hops','max_gpu_busy')})
def verify(spec,k,paths,res):
    x=audit(spec,k,res,paths)
    assert x['witness_verified']
    return x
@contextlib.contextmanager
def clocked(stats,callback):
    """Timing hooks on the original complete-order branch. No comparison or objective changes."""
    with contextlib.ExitStack() as stack:
        def timer(fn,name):
            @functools.wraps(fn)
            def run(*a,**kw):
                start=now()
                try:return fn(*a,**kw)
                finally:stats[name]+=now()-start
            return run
        f=old.bounded_site_orders
        def stream(*a):
            t=now()
            for i,o in enumerate(f(*a),1):
                if i%8192==0:callback('generate',{'orders':i})
                yield o
            stats['prepare']=now()-t
        stack.enter_context(patch.object(old,'bounded_site_orders',stream))
        stack.enter_context(patch.object(old,'sorted',timer(sorted,'sort'),create=True))
        def planner(*a):
            obj=old.prepare_compute(*a)
            measure=timer(obj.lowest_busy_plan,'gpu')
            def wrapped(order):
                if (obj.statistics['minimax_queries']%64)==0:
                    frame=sys._getframe(1).f_locals
                    callback('evaluate',dict(frame['statistics'],incumbent=str(frame['best_inverse']),times=dict(stats)))
                return measure(order)
            obj.lowest_busy_plan=wrapped
            return obj
        stack.enter_context(patch.object(Router,'score',timer(Router.score,'routing')))
        stack.enter_context(patch.object(old,'_floor_optimum',timer(old._floor_optimum,'second')))
        yield timer(planner,'gpu')
def trial(job,out,log):
    import ortools
    if sys.platform=='win32':timing_affinity(True)
    n,h,c=job['n'],job['a'],job['b']
    spec,k,paths,ref=instance(n,h,c)
    stats=Counter()
    if job['method']=='prefix':
        from nonuniform import solve_new
    def event(obj):
        with Path(log).open('a',encoding='utf-8') as f:print(json.dumps(obj,default=str),file=f,flush=True)
    def update(phase,info):
        event(dict(phase=phase,elapsed=now()-start,memory=mem(),info=info))
    def uniform_cb(o):
        update(o['phase'],o['statistics'])
    event({'phase':'start','time':time.time(),'pid':os.getpid(),'memory':mem(),'ortools':ortools.__version__})
    start=now()
    if not h and not c:
        res=orig.solve_prefix(spec,k,paths,Router,progress=uniform_cb)
    elif job['method']=='original':
        with clocked(stats,update) as factory:
            res=old.solve_bounded(spec,k,paths,Router,planner_factory=factory)
    else:res=solve_new(spec,k,paths,Router,progress=update)
    elapsed=now()-start
    peak=mem()
    update('audit',res.get('statistics',{}))
    if 'timing_ns' in res:
        stats.update({i.removesuffix('_ns'):v/1.e9 for i,v in res['timing_ns'].items()})
    ans=dict(**job,seconds=elapsed,peak_MiB=peak,status=res['status'],stats=res.get('statistics',{}),times=dict(stats),raw=res)
    if res['status']=='OPTIMAL':
        ans['check']=verify(spec,k,paths,res)
        ans['obj']=objectives(res,spec)
        if not h and not c:
            assert all(F(ans['obj'][field])==F(ref[field]) for field in ans['obj'])
            ans['verified_against_reference']=True
    put(out,ans)
if __name__=='__main__':
    trial(json.loads(sys.argv[1]),sys.argv[2],sys.argv[3])
