"""Verify archived event times with the bundled simulator and locally held Azure 2024 Code trace."""
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,gzip,hashlib,json,sys
HERE=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def fingerprint(rows):return sha(json.dumps(rows,separators=(',',':')).encode())
def source(path,meta):
    start,end=map(int,meta['http_content_range'].split()[1].split('/')[0].split('-'))
    if path.is_dir():raw=(path/Path(meta['file']).name).read_bytes()
    else:
        with path.open('rb') as file:
            file.seek(start);raw=file.read(end-start+1)
    assert sha(raw)==meta['sole_locally_verified_range_sha256']
    arr=[]
    for line in raw.splitlines(keepends=True)[1:]:
        if not line.endswith(b'\n'):continue
        stamp,p,o=next(csv.reader([line.decode('utf-8')]))
        p,o=int(p),int(o)
        if p>0 and o>0 and p+o<=1536:
            t=datetime.fromisoformat(stamp)
            if not arr:origin=t
            diff=t-origin
            ns=(diff.days*86400+diff.seconds)*10**9+diff.microseconds*1000
            arr.append((ns,p,o))
            if len(arr)==128:break
    assert len(arr)==128
    return arr
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path,help='Unmodified AzureLLMInferenceTrace_code_1week.csv or directory of code_01.bin through code_04.bin')
    ap.add_argument('--figure',choices=['11','12','70B','all'],default='all')
    ap.add_argument('--inputs-only',action='store_true')
    args=ap.parse_args()
    data=json.loads(gzip.decompress((HERE/'records.json.gz').read_bytes()))
    arr={k:source(args.source,x) for k,x in data['clips'].items()}
    if not args.inputs_only:
        sys.path.insert(0,str(HERE.parent/'src'))
        import dynamic
    jobs=[]
    for name,r in data['replays'].items():
        fig,k,method=name.split('/')
        if args.figure not in ('all',fig):continue
        x=data['plans']['11']['abilene__bg60'] if fig=='12' else data['plans'][fig][k]
        delays=x.get('delay_ns') or {e:v['propagation_ns'] for e,v in x['spec']['links'].items()}
        cfg=dict(spec=x['spec'],plans=x['plans'],profile=data['profiles'][x['model']],delay_ns=delays,hot='pop-E->E' if fig!='70B' else next(iter(delays)))
        options=dict(early=int(k[5:]),switch=30,actual=120) if fig=='12' else {}
        for clip,trial in r['clips'].items():
            inputs=arr[clip]
            if fig=='70B':inputs=[(a*r['cutoff_ns']//data['clips'][clip]['source_window_ns'],p,o) for a,p,o in inputs]
            assert fingerprint(inputs)==trial['arrival_sha256'],(name,clip)
            jobs.append((name,clip,trial,cfg,method,inputs,r['cutoff_ns']/1e9,options))
    print('Verified inputs for',len(jobs),'clip runs',flush=True)
    if args.inputs_only:return
    def run(job):
        name,clip,trial,cfg,m,inp,duration,opts=job
        _,times=dynamic.replay(cfg,m,inp,duration,**opts)
        assert fingerprint(times)==trial['timing_sha256'],(name,clip,'timestamp mismatch')
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i,_ in enumerate(ex.map(run,jobs),1):
            if i%24==0 or i==len(jobs):print('Verified',i*128*3,'event times',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O')
    main()
