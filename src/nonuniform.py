"""Exact two-stage best-first prefix search, including nonuniform link utilization.

The first stage certifies the best bottleneck. Unexpanded prefixes tying
that bottleneck remain in the heap. Stage two uses bounds on physical load
and bit-hops to search them under the certified rate constraint.
"""
from collections import Counter
from fractions import Fraction as F
from heapq import heappop,heappush
from math import perm
from time import perf_counter_ns as clock
from prefix_sojd import solve_prefix,layout,ENTRY,EXIT
from bounded_sojd import (NetworkBounds,pack,pair,rational,prepare_compute,residual_network,
                          rescore_offered_route,sustainable,FloorRouter,TwoPathRouter)
Z=F(0)

class Bounds(NetworkBounds):
    def __init__(self,spec,paths,factory,sites,H):
        super().__init__(spec,paths,factory)
        self.legs={(u,v): self.leg(u,v,'activation') for u in sites if u!=EXIT
                   for v in sites if v not in (ENTRY,u)}
        self.suffix=[{EXIT:(Z,self.background_peak,Z)}]
        for _ in range(H):
            prev=self.suffix[-1]
            level={}
            for u in sites:
                choices=[]
                for v,(r,t,p) in prev.items():
                    x=self.legs.get((u,v))
                    if x is not None:
                        choices.append((max(r,x[0]),max(t,x[1]),p+x[2]))
                if choices:level[u]=tuple(map(min,zip(*choices)))
            self.suffix.append(level)
    def leg(self,u,v,kind):
        if self.integer_classes[kind]:
            return self._handoff(u,v,kind)
        return Z,self.background_peak,Z,{}
    def extend(self,state,leg):
        r,u,h,loads=state
        r=max(r,leg[0])
        u=max(u,leg[1])
        if leg[3]:
            loads=loads.copy()
            for edge,q in leg[3].items():
                loads[edge]=loads.get(edge,Z)+q
                r=max(r,loads[edge]/self.residual[edge])
                u=max(u,(self.background[edge]+loads[edge])/self.capacity[edge])
        return r,u,h+leg[2],loads

def solve_new(spec,cards,paths,factory,*,progress=None,observe=None):
    start=clock()
    if type(cards) is not int or cards<1:raise ValueError('cards')
    ratios={rational(e.get('background_bps',0))/rational(e['capacity_bps']) for e in spec['links'].values()}
    if len(ratios)==1:
        return solve_prefix(spec,cards,paths,factory)
    counts,maxmid=layout(spec,cards)
    if maxmid<0:return pack(None)
    opts=tuple(sorted(set(counts)-{ENTRY,EXIT}))
    residual=residual_network(spec)
    bounds=Bounds(spec,paths,factory,(*opts,ENTRY,EXIT),maxmid+1)
    feedback=bounds.leg(EXIT,ENTRY,'feedback')
    if feedback is None:return pack(None)
    st=Counter(dict.fromkeys(('stage_one_route_calls','stage_two_route_calls','gpu_queries',
             'complete_orders_generated','complete_orders_checked','prefixes_expanded',
             'prefixes_generated','peak_queue_size','deferred_prefixes','stage_two_bound_pruned',
             'stage_two_rate_infeasible','stage_two_gpu_queries','stage_one_bound_pruned'),0))
    st['nominal_site_orders']=sum(perm(len(opts),j) for j in range(maxmid+1))
    times=Counter(gpu_ns=0,routing_ns=0)
    heap=[]
    planner=router=floor_router=None
    delta=bestkey=best=None
    phase=1
    tied=[]
    last=start
    def better(order,lb,inc):
        if observe is not None:observe(order,2,lb,inc)
        if inc is not None and lb>=inc:
            st['stage_two_bound_pruned']+=1
            return False
        return True
    def enqueue(order,state,remain,cards_available,parent_r=Z):
        r,u,h,_=state
        if order[-1]!=EXIT:
            st['prefixes_generated']+=1
            high=min(len(remain),maxmid+1-len(order))
            deficit=cards-cards_available
            low=0
            for count in sorted((counts[a] for a in remain),reverse=True)[:high]:
                if deficit<=0:break
                low+=1
                deficit-=count
            if deficit>0:return
            tails=[m[order[-1]] for m in bounds.suffix[low+1:high+2] if order[-1] in m]
            if not tails:return
            sr,su,sh=map(min,zip(*tails))
            r,u,h=max(r,sr),max(u,su),h+sh
        else: st['complete_orders_generated']+=1
        # A parent's bound applies to all descendants, even if a relaxed suffix weakens.
        r=max(r,parent_r)
        if observe is not None:observe(order,1,r,delta)
        if delta is not None and r>delta:
            st['stage_one_bound_pruned']+=1
            return
        if phase==2 and not better(order,(u,h,Z,order),bestkey):return
        heappush(heap,((r,u,h,order),state,remain,cards_available))
        st['peak_queue_size']=max(st['peak_queue_size'],len(heap))
    def improve(order,compute,busy,route):
        nonlocal best,bestkey
        key=rational(route['peak']),rational(route['bit_hops']),busy,order
        if bestkey is None or key<bestkey:
            bestkey=key
            best=dict(sites=order,compute=compute,routing=route)
    def constrained(order,compute,busy):
        nonlocal floor_router
        t=clock()
        if floor_router is None:
            floor_router=FloorRouter(spec,paths,1/delta)
            if factory is not TwoPathRouter:floor_router.enumeration_limit=4096
        st['stage_two_route_calls']+=1
        route=floor_router.score(spec,order)
        times['routing_ns']+=clock()-t
        if route['status'] in ('RATE_INFEASIBLE','NO_PATH'):
            st['stage_two_rate_infeasible']+=1
            return
        if route['status']!='OPTIMAL':raise RuntimeError(route['status'])
        improve(order,compute,busy,route)

    enqueue((ENTRY,),bounds.extend((Z,bounds.background_peak,Z,{}),feedback),opts,counts[ENTRY]+counts[EXIT])
    while True:
        # Do not drop equality: switch objectives only after the best rate is certified.
        if phase==1 and delta is not None and (not heap or heap[0][0][0]>=delta):
            phase=2
            times['certify_capacity_ns']=clock()-start
            st['deferred_prefixes']=len(heap)
            st['stage_one_ties_evaluated']=len(tied)
            for _,order,compute,busy,route in tied:
                improve(order,compute,busy,rescore_offered_route(spec,route))
            for lower,order,compute,busy,_ in sorted(tied,key=lambda z:z[0]):
                if better(order,lower,bestkey):constrained(order,compute,busy)
            tied.clear()
        if not heap:break
        if progress is not None and clock()-last>=2_000_000_000:
            last=clock()
            progress('prefix'+str(phase),dict(st,incumbent=str(delta),tuple=str(bestkey)))
        (r,u,h,order),state,remain,available=heappop(heap)
        if phase==2:
            if r>delta:
                st['above_capacity_frontier']=1+len(heap)
                break
            if not better(order,(u,h,Z,order),bestkey):
                # All remaining keys have r >= delta. Within r=delta the other
                # coordinates (u,h,0,prefix) are sorted in the desired order.
                st['queued_branches_cut']=1+len(heap)
                break
        if order[-1]!=EXIT:
            st['prefixes_expanded']+=1
            leg=bounds.legs.get((order[-1],EXIT))
            if leg is not None and available>=cards:
                enqueue(order+(EXIT,),bounds.extend(state,leg),(),available,r)
            if len(order)-1<maxmid:
                for v in remain:
                    leg=bounds.legs.get((order[-1],v))
                    if leg is not None:
                        enqueue(order+(v,),bounds.extend(state,leg),tuple(a for a in remain if a!=v),available+counts[v],r)
            continue
        st['complete_orders_checked']+=1
        st['gpu_queries']+=1
        if phase==2:st['stage_two_gpu_queries']+=1
        t=clock()
        if planner is None:planner=prepare_compute(spec,cards)
        compute=planner.lowest_busy_plan(order)
        planner.orders.pop(order,None)
        times['gpu_ns']+=clock()-t
        if compute['status']=='INFEASIBLE':
            st['compute_infeasible_orders']+=1
            continue
        if compute['status']!='OPTIMAL':raise RuntimeError(compute['status'])
        busy=max(rational(v['busy_fraction']) for v in compute['stages'])
        if delta is not None and max(busy,r)>delta:
            st['busy_pruned']+=1
            continue
        lower=(u,h,busy,order)
        if phase==2:
            if better(order,lower,bestkey):constrained(order,compute,busy)
            continue
        t=clock()
        if router is None:router=factory(residual,paths)
        route=router.score(residual,order)
        st['stage_one_route_calls']+=1
        times['routing_ns']+=clock()-t
        if route['status']=='NO_PATH':continue
        if route['status']!='OPTIMAL':raise RuntimeError(route['status'])
        z=max(busy,rational(route['peak']))
        assert z>=r
        if delta is None or z<delta:
            delta=z
            tied.clear()
        if z==delta:tied.append((lower,order,compute,busy,route))
    diagnostics=dict(statistics=dict(st),bounds_statistics=bounds.statistics,
                     placement_statistics=planner.statistics if planner else {},
                     stage_one_router_statistics=router.statistics if router else {},
                     stage_two_router_statistics=floor_router.statistics if floor_router else {},
                     timing_ns=times,uniform_background_ratio=None)
    if best is None:
        if delta is not None:raise AssertionError('lost capacity witness')
        return pack(None,**diagnostics)
    rate=1/delta
    out=pack(best,**diagnostics,loss_budget=pair(Z),reference_sustainable_multiplier=pair(rate),
             required_sustainable_multiplier=pair(rate))
    value=sustainable(out,spec)
    if rational(value)!=rate:raise AssertionError('rate mismatch')
    out['selected_sustainable_multiplier']=value
    times['total_ns']=clock()-start
    return out
