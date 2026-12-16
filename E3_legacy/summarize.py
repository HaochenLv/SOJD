"""Print and save the paired E3 archive results. The input zip and sufficient statistics travel with this file."""
import csv
import json
from collections import Counter
from statistics import median
import recheck as r
from recheck import O,REV,REF,NEW,TABLE,hash_,blob,rat,objective,mini,F,ZipFile

CAL=O/'calibration.json'

def check_parameters(row,cal):
    c=row['case']
    s=c['spec']
    t=cal[c['model']+'_'+c['trace']]
    rate=rat(c['rpm'])/60/4/t['count']
    assert Counter(v['kind'] for v in s['gpus'].values())=={'l4':12,'t4':6}
    assert len(s['groups'])==4
    for g in s['groups'].values():
        assert g['resident_sequences']==4 and g['context_tokens']==1536
        for phase in ('activation','feedback'):
            assert rat(g[phase+'_bps'])==rate*8*t[phase]*t[phase+'_bytes']
        for kind in ('l4','t4'):
            cost=t['prompt_ns'][kind]+F(t['feedback']*t['decode_batch4_ns'][kind],4)
            assert rat(g['busy_per_layer_by_kind'][kind])==rate*cost/10**9

def route_check(row,stored):
    c=row['case']
    s,k,rpm=c['spec'],c['cards'],rat(c['rpm'])
    paths={(i['src'],i['dst']):tuple(tuple(p) for p in i['paths']) for i in c['paths']}
    base=row['plans']['base']['witness']
    rate=F(stored['archived']['full']['sustainable_rpm'])/rpm
    router=r.nu.FloorRouter(s,paths,rate)
    route=router.score(s,tuple(base['sites']))
    assert route['status']=='OPTIMAL'
    res=r.nu.pack(dict(sites=base['sites'],compute=base['compute'],routing=route))
    obj=objective(s,k,paths,rpm,res)
    assert all(obj[key]==stored['archived']['route'][key] for key in ('sustainable_rpm','peak','max_gpu_busy','bit_hops'))
    return {'objective':obj,'plan':mini(res)}

def score(row,res):
    c=row['case']
    assert res['status']=='MATCH' and res['instance_sha256']==c['instance_sha256']
    outcome=dict(key=res['id'],collection=','.join(row['labels']),family=c.get('topology',c.get('family')),tier=c.get('tier','controlled'),
                model=c['model'],trace=c['trace'],r0_rpm=res['rpm'],num_sites=len({g['site'] for g in c['spec']['gpus'].values()}),
                fixed_source=row['method'],sha256_case=c['instance_sha256'])
    for a,orig in res['archived'].items():
        for key in ('sustainable_rpm','peak','bit_hops','max_gpu_busy','residual_peak'):
            outcome[a+'_'+key]=orig[key]
        outcome[a+'_sites']='>'.join(orig['sites'])
        outcome[a+'_layers']='/'.join(map(str,orig['widths']))
        if a in ('full','fixed'):
            assert all(res['computed'][a]['checks'].values())
            for key in ('sustainable_rpm','peak','bit_hops','max_gpu_busy'):
                assert orig[key]==res['computed'][a]['objective'][key]
    f,u=[res['archived'][k] for k in ('fixed','full')]
    assert f['sustainable_rpm']==u['sustainable_rpm']==res['archived']['base']['sustainable_rpm']
    assert F(f['peak'])==F(u['peak']) and F(f['bit_hops'])>=F(u['bit_hops'])
    feasible=F(f['peak'])<=1
    assert feasible==(F(f['sustainable_rpm'])>=rat(c['rpm']))
    gain=100*(1-F(u['bit_hops'])/F(f['bit_hops']))
    change=100*(F(u['max_gpu_busy'])-F(f['max_gpu_busy']))
    return {**outcome,'supports_reference':feasible,'rate_gain':0,'peak_gain_pp':0,
            'phi_gain_pct':float(gain),'busy_change_pp':float(change),
            'full_verified':True,'fixed_verified':True,'route_verified':('route' in res['archived'])}

def totals(entries):
    rows=[e for e in entries if e['phi_gain_pct']>0]
    pct=[e['phi_gain_pct'] for e in rows]
    change=[e['busy_change_pp'] for e in rows]
    return dict(n=len(entries),peak_improved=sum(e['peak_gain_pp']>0 for e in entries),
                phi_improved=len(rows),unchanged=len(entries)-len(rows),
                positive_subset_median_reduction_pct=median(pct) if pct else None,
                positive_subset_range_pct=[min(pct),max(pct)] if pct else None,
                positive_subset_median_busy_increase_pp=median(change) if change else None,
                positive_subset_shorter_order=sum(e['full_sites'].count('>')<e['fixed_sites'].count('>') for e in rows),
                base_peak_improved=sum(F(e['full_peak'])<F(e['base_peak']) for e in entries))
def main():
    if not __debug__:raise RuntimeError('Assertions must remain enabled')
    assert hash_(REF)==json.loads((O/'source_hashes.json').read_bytes())['reference_sha256']
    cal=json.loads(CAL.read_bytes())['profiles']
    r.prepare()
    entries=[]
    routes={}
    residual_ties=[]
    with ZipFile(REF) as ref,ZipFile(NEW) as new:
        assert ref.namelist()==new.namelist() and len(ref.namelist())==219
        for name in ref.namelist():
            row=json.loads(ref.read(name))
            res=json.loads(new.read(name))
            check_parameters(row,cal)
            for arm in ('fixed','full'):
                before=res['archived'][arm]
                after=res['computed'][arm]['objective']
                assert all(before[field]==after[field] for field in ('sites','widths'))
                a,b=before['residual_peak'],after['residual_peak']
                if a!=b:
                    assert max(F(a),F(b))<=F(before['max_gpu_busy'])
                    residual_ties.append(dict(id=res['id'],arm=arm,archive_R=a,recomputed_R=b,B=before['max_gpu_busy']))
            if 'route' in row['plans']:
                routes[res['id']]=route_check(row,res)
            entries.append(score(row,res))
    assert len(routes)==4
    (O/'fig9_routes.json').write_bytes(blob(routes))
    columns=list(dict.fromkeys(k for row in entries for k in row))
    with TABLE.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,columns)
        writer.writeheader()
        writer.writerows(entries)
    legacy=[e for e in entries if 'archive216' in e['collection']]
    figs=[e for e in entries if 'Fig9' in e['collection']]
    assert len(legacy)==216 and len(figs)==4
    summary={'unique':len(entries),'reference_witness_checks':sum(3+int(e['route_verified']) for e in entries),
             'new_full':len(entries),'new_fixed':len(entries),'new_route_only':len(routes),
             'residual_ties':residual_ties,
             'matched_all_four_objectives':True,'ortools':r.ortools.__version__,
             'all216':totals(legacy),'fig9_cases':totals(figs),
             'feasible':totals([e for e in legacy if e['supports_reference']]),
             'overloaded':totals([e for e in legacy if not e['supports_reference']]),
             'by_tier':{t:totals([e for e in legacy if e['tier']==t]) for t in ('native','restricted')},
             'by_model':{m:totals([e for e in legacy if e['model']==m]) for m in ('30b','70b')},
             'models_and_tiers':{m+'_'+t:totals([e for e in legacy if e['model']==m and e['tier']==t]) for m in ('30b','70b') for t in ('native','restricted')},
             'files':{p.relative_to(REV).as_posix():hash_(p) for p in [REF,NEW,TABLE,CAL,O/'source_hashes.json',O/'fig9_routes.json',O/'recheck.py',O/'summarize.py',REV/'src/study.py',REV/'src/nonuniform.py']}}
    (O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('unique','all216','feasible','overloaded','by_tier')},indent=1))

if __name__=='__main__':main()
