"""Sequential isolated trials. Limit applies to planning, not imports or auditing."""
from pathlib import Path
import os,sys,json,time,subprocess,ctypes,hashlib
R=Path(__file__).resolve().parents[1]
def runjob(work,tag,job,limit,memlimit,worker='study.py'):
    work.mkdir(exist_ok=True,parents=True)
    out,log,err=[work/(tag+e) for e in ['.json','.jsonl','.txt']]
    if out.exists():return json.loads(out.read_text(encoding='utf-8'))
    if log.exists() or err.exists():raise RuntimeError('Please archive the unfinished trial first: '+tag)
    env={**os.environ,'PYTHONHASHSEED':'0','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONUTF8':'1'}
    with err.open('x',encoding='utf-8') as f:
        # Windows venv's redirector is a separate process. Launch the actual
        # interpreter with exactly this environment's import path, then verify PID.
        env['PYTHONPATH']=os.pathsep.join(q for q in sys.path if q)
        exe=sys._base_executable if sys.platform=='win32' else sys.executable
        p=subprocess.Popen([exe,'-B',str(R/'src'/worker),json.dumps(job),str(out),str(log)],env=env,stdout=f,stderr=subprocess.STDOUT)
        start=time.time()
        status=None
        last={}
        peak=0
        began=None
        while p.poll() is None:
            time.sleep(.05)
            if p.poll() is not None:break
            if log.exists():
                try:
                    ls=log.read_text(encoding='utf-8').splitlines()
                    if ls:
                        first=json.loads(ls[0])
                        if first.get('pid',p.pid)!=p.pid:
                            p.kill()
                            raise RuntimeError('Worker PID mismatch')
                        began=first['time']
                        last=json.loads(ls[-1])
                except (json.JSONDecodeError,PermissionError):pass
            if sys.platform=='win32':
                a=(ctypes.c_size_t*12)()
                if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(p._handle)),ctypes.byref(a),ctypes.sizeof(a)):
                    peak=max(peak,a[1]/1048576)
            if last.get('phase')=='audit':
                if time.time()-began<limit+45:continue
            if began and time.time()-began>=limit:status='TIME_LIMIT'
            if not began and time.time()-start>90:status='STARTUP_ERROR'
            if peak>=memlimit:status='MEMORY_LIMIT'
            if status:
                p.kill()
                p.wait()
                break
        if status and not out.exists():
            with out.open('x',encoding='utf-8') as h:json.dump(dict(**job,status=status,seconds=time.time()-(began or start),last=last,peak_MiB=peak),h)
        elif p.returncode:raise RuntimeError(err.read_text(encoding='utf-8')[-2600:])
    row=json.loads(out.read_text(encoding='utf-8'))
    print(tag,row['status'],round(row.get('seconds',0),3),round(row.get('peak_MiB',0),1),flush=True)
    return row
def series(name,method,grid,reps,limit,memory):
    work=R/name
    work.mkdir(exist_ok=True,parents=True)
    protocol=work/'protocol.json'
    jobs=[dict(n=n,a=a,b=b,repeat=i,method=method) for i in range(1,reps+1) for n in grid[0] for a,b in grid[1]]
    manifest=dict(jobs=jobs,limit_s=limit,memory_MiB=memory,affinity=2,threads=1,seed=0,inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'data').glob('s*.json')})
    if not protocol.exists():protocol.write_text(json.dumps(manifest,indent=1),encoding='utf-8')
    else:assert json.loads(protocol.read_text(encoding='utf-8'))==manifest
    for j in jobs:
        tag='s{n:02d}_a{a:02d}_b{b:02d}_r{repeat}'.format(**j)
        runjob(work/'trials',tag,j,limit,memory)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        series('A_pilot','original',(range(7,10),[(0,0),(40,0)]),1,60,1536)
    elif sys.argv[1] in ('original','prefix'):
        series('E1_'+sys.argv[1],sys.argv[1],(range(7,13),[(0,0),(20,0),(40,0),(60,0),(20,20)]),3,45,1536)
