"""Independent subset-DP lower bounds and primal certificates for 30 E1 inputs.

No call to a deployment solver or any of its preprocessing. The frozen inputs
are read without using their reference fields. Only exact rational arithmetic
is used. The A4 standard-library witness checker independently verifies each
reconstruction. This script is specific to the fixed endpoints, equal rates
and width-independent, layer-uniform compute costs of the scale series.
"""

from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement as multisets, pairwise
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV/"A4_oracle"))
from a4_oracle import verify_solution

GRID = ((0,0),(20,0),(40,0),(60,0),(20,20))


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def rat(x):
    return F(**x) if isinstance(x,dict) else F(x)


def pin():
    if sys.platform=="win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32",use_last_error=True)
        if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.c_size_t(1<<6)):
            raise ctypes.WinError(ctypes.get_last_error())


def profile(spec):
    require(not spec.get("allow_overlap",False) and not spec.get("max_active_gpus_by_kind"),
            "fixed formulation only")
    groups = list(spec["groups"].values())
    require(len(groups)==4 and all(g["entry_sites"]==["A"] and g["exit_sites"]==["E"]
                                 for g in groups),"unexpected endpoints or group count")
    rates={}
    for key in ("activation","feedback"):
        values={rat(g[key+"_bps"]) for g in groups}
        require(len(values)==1 and min(values)>0, "nonexchangeable traffic")
        rates[key]=values.pop()
    unit={}
    for gpu in spec["gpus"].values():
        kind=gpu["kind"]
        unit[kind]=sum(rat(g["busy_per_layer_by_kind"][kind]) for g in groups)
        require(unit[kind]>0,"positive per-layer load required")
    return rates,unit


def gpu_bounds(spec, k, middle, unit):
    # Relax memory and global layer order. Each card can execute at most
    # min(profile width, floor(b / per-layer busy)) non-overlapping layers.
    gpu=spec["gpus"]
    l=spec["num_layers"]
    require(k==14 and k<=spec["max_active_gpus"] and l==80,"scale series only")
    inventory={s:Counter((g["kind"],g["max_loaded_layers"]) for g in gpu.values() if g["site"]==s)
               for s in (*middle,"A","E")}
    answers={}
    @lru_cache(None)
    def optimum(stock):
        if sum(n for _,n in stock)<k:
            return None
        thresholds={unit[kind]*w for (kind,W),_ in stock for w in range(1,W+1)
                    if unit[kind]*w<=1}
        for b in sorted(thresholds):
            widths=sorted((min(W,b//unit[kind]) for (kind,W),n in stock for _ in range(n)),reverse=True)
            if widths[k-1]>=1 and sum(widths[:k])>=l:
                return b
        return None
    for m in range(1<<len(middle)):
        total=inventory["A"]+inventory["E"]
        for i,s in enumerate(middle):
            if m>>i&1:
                total.update(inventory[s])
        answers[m]=optimum(tuple(sorted(total.items())))
    return answers


@lru_cache(None)
def isolated(menu, capacity_bg, rate):
    # Compress the four interchangeable labelled path choices to multisets.
    # Ignore traffic from all other handoffs, never from the same handoff.
    resources={e:(c,b) for e,c,b in capacity_bg}
    r={(e,n):n*rate/(c-b) for e,(c,b) in resources.items() for n in range(1,5)}
    u={(e,n):(b+n*rate)/c for e,(c,b) in resources.items() for n in range(1,5)}
    records=[]
    for ids in multisets(range(len(menu)),4):
        counts=Counter(e for idx in ids for e in menu[idx])
        residual=max(r[item] for item in counts.items())
        peak=max(u[item] for item in counts.items())
        records.append((residual,peak,rate*sum(counts.values()),ids))
    return tuple(records)


def leg_data(spec,menus,rates,middle):
    links=spec["links"]
    background=max(F(v.get("background_bps",0),v["capacity_bps"]) for v in links.values())
    pairs=[("E","A")]+[(s,t) for s in ("A",*middle) for t in (*middle,"E") if s!=t]
    result={}
    for pair in pairs:
        paths=menus.get(pair,())
        if not paths:
            continue
        rate=rates["feedback" if pair==("E","A") else "activation"]
        for path in paths:
            require(path and len(set(path))==len(path),"nonsimple path")
            v=pair[0]
            for e in path:
                require(links[e]["src"]==v,"bad path")
                v=links[e]["dst"]
            require(v==pair[1],"bad endpoint")
        caps=tuple((e,links[e]["capacity_bps"],links[e].get("background_bps",0))
                   for e in sorted({e for p in paths for e in p}))
        require(all(0<=b<c for _,c,b in caps),"bad capacity")
        result[pair]=isolated(paths,caps,rate)
    return background,result


def region_cuts(spec,menus,rates,middle):
    """Any route block re-entering its region creates at least two crossings.

    Count departures for all regions other than the last, arrivals for the
    last. This check depends on the topology, so verify it from every menu.
    """
    links=spec["links"]
    regions={}
    for node in ("A",*middle,"E"):
        access={v["dst"][:-1] for v in links.values() if v["src"]==node}
        require(len(access)==1 and next(iter(access)).startswith("R"),"invalid region")
        regions[node]=access.pop()
    require(regions["A"]!=regions["E"],"distinct endpoint regions required")
    cuts={}
    for region in sorted(set(regions.values())):
        routers=(region+"a",region+"b")
        incoming=region==regions["E"]
        edges={e for e,v in links.items() if
               ((v["dst"] in routers and v["src"].startswith("K")) if incoming
                else (v["src"] in routers and v["dst"].startswith("K")))}
        require(edges, "empty regional cut")
        for (a,b),menu in menus.items():
            if regions[a]!=regions[b] and regions[b if incoming else a]==region:
                require(all(edges.intersection(p) for p in menu),"invalid cut")
        # j-th unit on an edge has the j-th resource threshold. The eighth
        # smallest threshold across edges is the minimum bottleneck for eight
        # interchangeable activations ignoring all other traffic.
        units=2*len(spec["groups"])
        r,u=[],[]
        for e in edges:
            cap=links[e]["capacity_bps"]
            bg=links[e]["background_bps"]
            for j in range(1,units+1):
                r.append(j*rates["activation"]/(cap-bg))
                u.append((bg+j*rates["activation"])/cap)
        cuts[region]=(sorted(r)[units-1],sorted(u)[units-1])
    # If a region is split into blocks, it must launch at least two
    # handoffs (unless it is the final region, which receives at least two).
    masks={reg:sum(1<<j for j,s in enumerate(middle) if regions[s]==reg) for reg in cuts}
    def reentry(m,a,b):
        zone=regions[b]
        if regions[a]!=zone and (zone==regions["A"] or m&masks[zone]):
            return cuts[zone]
        return None
    return reentry,cuts


def dp(middle, gpu, values, *, stage, delta=None, floor=F(), repeat=None, peak=None):
    """Held-Karp state (mask,last), keeping only one scalar per phase."""
    if ("E","A") not in values:
        raise ValueError("no feedback")
    if stage==3:
        def join(x,y):
            return x+y
    else:
        join=max
    states=[{} for _ in range(1<<len(middle))]
    states[0]["A"]=(join(values["E","A"],floor), ("A",))
    best=None
    visited=0
    qualified=0
    def extend(val,m,last,nxt):
        value=join(val,values[last,nxt])
        cut=repeat(m,last,nxt) if repeat else None
        if cut:
            if stage==1:
                return max(value,cut[0])
            if cut[0]>delta or (stage==3 and cut[1]>peak):
                return None
            if stage==2:
                return max(value,cut[1])
        return value
    for m,levels in enumerate(states):
        for last,(cost,path) in levels.items():
            visited+=1
            if gpu[m] is not None and (delta is None or gpu[m]<=delta) and (last,"E") in values:
                candidate=extend(cost,m,last,"E")
                if candidate is not None:
                    if stage==1:
                        candidate=max(candidate,gpu[m])
                    key=(candidate,gpu[m],(*path,"E"),m)
                    if best is None or key<best:
                        best=key
                    qualified+=1
            for j,next_site in enumerate(middle):
                if (m>>j)&1 or (last,next_site) not in values:
                    continue
                amount=extend(cost,m,last,next_site)
                if amount is None:
                    continue
                key=(amount, (*path,next_site))
                post=states[m|(1<<j)]
                if next_site not in post or key<post[next_site]:
                    post[next_site]=key
    require(best is not None,f"relaxation empty at stage {stage}")
    return best,dict(states=visited, terminations=qualified)


def bound(middle,gpu,background,legs,repeat):
    rc={p:min(q[0] for q in options) for p,options in legs.items()}
    naive,_=dp(middle,gpu,rc,stage=1)
    first,z1=dp(middle,gpu,rc,stage=1,repeat=repeat)
    delta=first[0]
    uc={p:min(x[1] for x in vv if x[0]<=delta)
        for p,vv in legs.items() if rc[p]<=delta}
    second,z2=dp(middle,gpu,uc,stage=2,delta=delta,floor=background,repeat=repeat)
    peak=second[0]
    hc={p:min(x[2] for x in legs[p] if x[0]<=delta and x[1]<=peak)
        for p in uc if uc[p]<=peak}
    third,z3=dp(middle,gpu,hc,stage=3,delta=delta,peak=peak,repeat=repeat)
    phi,busy,path,_=third
    lower=(delta,peak,phi,busy)
    return lower,path,hc,dict(first=z1,second=z2,third=z3,uncoupled_delta=naive[0],
                              pairs=[len(rc),len(uc),len(hc)],
                              path_count_allocations=sum(map(len,legs.values())))


def make_compute(spec,k,order,busy,unit):
    """Choose cards and layer cuts to match the lower bound, then check memory."""
    gs=spec["gpus"]
    L=spec["num_layers"]
    widths={d:min(g["max_loaded_layers"],busy//unit[g["kind"]])
            for d,g in gs.items() if g["site"] in order}
    chosen=sorted(widths,key=lambda d:(-widths[d],d))[:k]
    chosen.sort(key=lambda d:(order.index(gs[d]["site"]),d))
    if {gs[g]["site"] for g in chosen}!=set(order):
        return None
    extra=sum(widths[g] for g in chosen)-L
    pos=0
    stages=[]
    for gpu in chosen:
        g=gs[gpu]
        give_up=min(extra,widths[gpu]-1)
        width=widths[gpu]-give_up
        extra-=give_up
        stop=pos+width
        w=sum(g["weights_bytes"][pos:stop])
        p=g["block_tokens"]
        pages=sum(j["resident_sequences"]*((j["context_tokens"]+p-1)//p) for j in spec["groups"].values())
        page_bytes=p*sum(g["kv_bytes_per_token"][pos:stop])
        page_limit=g["capacity_blocks_by_resident_layers"].get(str(width))
        if page_limit is None or pages>page_limit:
            return None
        memory=g["memory_bytes"]
        workspace=max(g["workspace_bytes"],memory-w-page_bytes*page_limit)
        if w+workspace+pages*page_bytes>memory:
            return None
        stages.append(dict(gpu=gpu,site=g["site"],kind=g["kind"],start=pos,stop=stop,
                           weight_bytes=w,workspace_bytes=workspace,kv_bytes=pages*page_bytes,
                           total_memory_bytes=w+workspace+pages*page_bytes,memory_capacity_bytes=memory,
                           busy_fraction=unit[g["kind"]]*width))
        pos=stop
    require(pos==L and not extra, "bad layer widths")
    return dict(status="OPTIMAL",card_count=k,stages=stages)


def construct(spec,k,menus,rates,unit,order,lower,hc,legs):
    delta,peak,phi,busy=lower
    compute=make_compute(spec,k,order,busy,unit)
    if not compute:
        return None,"memory_OR_site"
    links=spec["links"]
    messages={g:[] for g in spec["groups"]}
    loads=Counter()
    selected=[]
    for p in [*pairwise(order),("E","A")]:
        phase="feedback" if p==("E","A") else "activation"
        rate=rates[phase]
        legal=[x for x in legs[p] if x[0]<=delta and x[1]<=peak and x[2]==hc[p]]
        ids=None
        for _,_,_,indices in legal:
            proposed=Counter(e for j in indices for e in menus[p][j])
            if all(loads[e]+v*rate<=min(delta*(links[e]["capacity_bps"]-links[e]["background_bps"]),
                                       peak*links[e]["capacity_bps"]-links[e]["background_bps"])
                   for e,v in proposed.items()):
                ids=indices
                break
        if ids is None:
            return None,"shared_link"
        selected.append(ids)
        for g,j in zip(messages,ids,strict=True):
            path=menus[p][j]
            for edge in path:
                loads[edge]+=rate
            messages[g].append(dict(src=p[0],dst=p[1],phase=phase,bps=rate,route=path))
    edges={}
    for e,v in links.items():
        total=loads[e]+v["background_bps"]
        edges[e]=dict(**v,inference_bps=loads[e],total_bps=total,utilization=total/F(v["capacity_bps"]))
    routing=dict(status="OPTIMAL",peak=peak,bit_hops=phi,
                 hottest_edges=[k for k,v in edges.items() if v["utilization"]==peak],
                 per_edge=edges,group_transfers=messages)
    result=dict(status="OPTIMAL",peak=peak,bit_hops=phi,max_gpu_busy=busy,
                selected_sustainable_multiplier=1/delta,
                witness=dict(sites=order,compute=compute,routing=routing))
    actual=verify_solution(spec,k,menus,result)
    require(actual==(1/delta,peak,phi,busy),"independent witness mismatch")
    return dict(gpu_intervals=[[r["gpu"],r["start"],r["stop"]] for r in compute["stages"]],
                grouped_path_indices=selected,group_order=list(messages),verified=actual),None


def certify(path,n):
    raw=json.loads(path.read_bytes())
    spec=raw["spec"]
    k=raw["cards"]
    menu={(x["source"],x["destination"]):tuple(map(tuple,x["paths"])) for x in raw["paths"]}
    require(len(menu)==len(raw["paths"]),"duplicate endpoint pair")
    middle=sorted({g["site"] for g in spec["gpus"].values()}-{"A","E"})
    require(len(middle)==n-2,"wrong site count")
    rates,unit=profile(spec)
    gpu=gpu_bounds(spec,k,middle,unit)
    records=[]
    for a,b in GRID:
        s=deepcopy(spec)
        require(all(v.get("background_bps",0)==0 for v in s["links"].values()),"nonzero base")
        for name,pct in (("R4a->E",a),("R4b->E",b)):
            require(s["links"][name]["capacity_bps"]==24_000_000,"input mismatch")
            s["links"][name]["background_bps"]=240_000*pct
        background,legs=leg_data(s,menu,rates,middle)
        repeat,cuts=region_cuts(s,menu,rates,middle)
        lower,order,hc,diag=bound(middle,gpu,background,legs,repeat)
        diag["regional_cuts"]=cuts
        witness,failure=construct(s,k,menu,rates,unit,order,lower,hc,legs)
        records.append(dict(n=n,a=a,b=b,lower=lower,order=order,dp=diag,
                            certified=bool(witness),witness=witness,reason=failure))
    return records


def main():
    arg=ArgumentParser()
    group=arg.add_mutually_exclusive_group()
    group.add_argument("--output",help="unused JSON filename inside E1_audit")
    group.add_argument("--verify",help="repeat the bounds and compare all records to this JSON file")
    opt=arg.parse_args()
    if opt.output:
        file=HERE/opt.output
        require(file.resolve().parent==HERE and not file.exists(),"use new file in E1_audit")
    pin()
    manifest={}
    rows=[]
    for n in range(7,13):
        p=REV/f"data/s{n}.json"
        manifest[p.relative_to(REV).as_posix()]=sha256(p.read_bytes()).hexdigest()
        current=certify(p,n)
        for row in current:
            print(n,row["a"],row["b"],row["certified"],"".join(row["order"]),
                  tuple(round(float(x),6) for x in row["lower"]),row["reason"],flush=True)
        rows+=current
    for p in (Path(__file__),REV/"A4_oracle"/"a4_oracle.py"):
        manifest[p.relative_to(REV).as_posix()]=sha256(p.read_bytes()).hexdigest()
    closed=sum(r["certified"] for r in rows)
    print(closed,"of",len(rows),"closed")
    out=dict(scheme="independent subset DP, exact rational lower bound and direct witness",
             lower_fields=["delta","peak","bit_hops","busy"],
             verified_fields=["multiplier","peak","bit_hops","busy"],
             certified=closed,input_count=len(rows),sha256=manifest,records=rows)
    if opt.verify:
        prior=json.loads((HERE/opt.verify).read_bytes())
        require(json.loads(json.dumps(out,default=str))==prior,"certificate or source differs")
        print("Exact match with saved lower bounds, witnesses and manifests")
    if opt.output:
        with file.open("x",encoding="utf-8") as f:
            json.dump(out,f,indent=2,default=str)


if __name__=="__main__":
    main()
