"""Observe one SOJD run in-process without changing solver parameters.

Install only in an isolated, single-threaded worker after importing study.
Meter counts actual calls at the CpSolver.solve boundary. Integer load scales
are computed from the reduced rationals at the counted optimizer boundary.
"""
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from math import lcm
from time import perf_counter
from unittest.mock import patch

from folded_routing import SAFE_CP_LIMIT, cp_model
from counted_router import CountedRouter
from throughput_floor import FloorRouter
from route_bounds import NetworkBounds


class Meter:
    """Use 'with Meter(callback=...) as m' and read m.summary() afterwards."""
    def __init__(self,callback=None):
        self.stack=ExitStack()
        self.callback=callback
        self.next_call=0.0
        self.isolated=0
        self.status=Counter()
        self.s=dict.fromkeys((
            "cp_calls","cp_seconds","cp_inflight","isolated_cp_calls","full_cp_calls",
            "enum_calls","enum_assignments","isolated_enum_calls","isolated_enum_assignments",
            "full_enum_calls","full_enum_assignments","max_classes","max_full_classes",
            "max_transfers","max_scaled_load_ub","max_scaled_load_coeff","max_coeff",
            "max_cp_coeff","max_cp_var_ub","max_cp_expr_ub","max_cp_expr_abs",
            "max_cp_load_ub","max_cp_load_coeff","max_enum_load_ub","max_enum_load_coeff",
            "overflows","scale_evaluations","cp_optimizations","enum_optimizations"),0)
        self.s.update(safe_limit=SAFE_CP_LIMIT,max_lcm=1,max_hop_lcm=1,max_cp_lcm=1,
                      max_enum_lcm=1,max_input_lcm=1)
        self.cp_started=None
        self.scales=[]

    def summary(self):
        d=dict(self.s,cp_status=dict(self.status))
        if self.cp_started is not None:
            d["cp_seconds"]+=perf_counter()-self.cp_started
        d["lcm_bits"]=d["max_lcm"].bit_length()
        d["cp_bound_ratio"]=d["max_cp_load_ub"]/SAFE_CP_LIMIT
        return d

    def emit(self,force=False):
        if self.callback is not None and (force or perf_counter()>=self.next_call):
            self.callback(self.summary())
            self.next_call=perf_counter()+0.5

    def maximum(self,key,value):
        if value>self.s[key]:self.s[key]=int(value)

    def _model(self,model):
        proto=model.proto
        lo=[]; hi=[]
        for var in proto.variables:
            lo.append(int(var.domain[0]))
            # The pybind repeated-domain accessor in 9.15 needs a nonnegative index.
            hi.append(int(var.domain[len(var.domain)-1]))
        self.maximum("max_cp_var_ub",max(hi,default=0))
        def observe(expression):
            lower=upper=0
            for i,a in zip(expression.vars,expression.coeffs):
                self.maximum("max_cp_coeff",abs(a))
                self.maximum("max_coeff",abs(a))
                lower+=a*(lo[i] if a>=0 else hi[i])
                upper+=a*(hi[i] if a>=0 else lo[i])
            self.maximum("max_cp_expr_ub",upper)
            self.maximum("max_cp_expr_abs",max(abs(lower),abs(upper)))
        for con in proto.constraints:
            if con.has_linear():observe(con.linear)
        observe(proto.objective)

    def __enter__(self):
        m=self
        s=m.s
        def install(cls,key,wrapper):
            f=getattr(cls,key)
            @wraps(f)
            def bound(*a,**kw):return wrapper(f,*a,**kw)
            m.stack.enter_context(patch.object(cls,key,bound))

        def cp(f,solver,model,*a,**kw):
            m._model(model)
            s["cp_calls"]+=1
            s["isolated_cp_calls" if m.isolated else "full_cp_calls"]+=1
            s["cp_inflight"]+=1
            m.emit(force=s["cp_calls"]==1)
            m.cp_started=perf_counter()
            try:
                result=f(solver,model,*a,**kw)
            except BaseException:
                m.status["EXCEPTION"]+=1
                raise
            else:
                m.status[solver.status_name(result)]+=1
                return result
            finally:
                s["cp_seconds"]+=perf_counter()-m.cp_started
                m.cp_started=None
                s["cp_inflight"]-=1
                m.emit()

        def handoff(f,obj,*args,**kw):
            m.maximum("max_input_lcm",max(obj.rate_scales.values(),default=1))
            m.isolated+=1
            try:return f(obj,*args,**kw)
            finally:m.isolated-=1

        def isolated_enum(f,obj,options,phase,space):
            s["enum_calls"]+=1
            s["isolated_enum_calls"]+=1
            m.emit()
            value=f(obj,options,phase,space)
            s["isolated_enum_assignments"]+=space
            s["enum_assignments"]+=space
            return value

        def optimize(f,obj,pending,variable_base,floor):
            records=Counter(pending)
            m.maximum("max_classes",len(records))
            m.maximum("max_transfers",len(pending))
            if not m.isolated:m.maximum("max_full_classes",len(records))
            scale=lcm(floor.denominator,
                      *((b/obj.capacity[e]).denominator for e,b in variable_base),
                      *((r/obj.capacity[e]).denominator for r,opts in records
                        for option in opts for e in option))
            hop_scale=lcm(*(r.denominator for r,opts in records))
            s["scale_evaluations"]+=1
            m.maximum("max_lcm",scale)
            m.maximum("max_hop_lcm",hop_scale)
            m.scales.append(scale)
            try:return f(obj,pending,variable_base,floor)
            except OverflowError:
                s["overflows"]+=1
                m.emit(True)
                raise
            finally:m.scales.pop()

        def allocation(tag):
            def wrapper(f,obj,rows,base,floor,*a,**kw):
                s[tag+"_optimizations"]+=1
                m.maximum("max_"+tag+"_lcm",m.scales[-1])
                upper=list(base)
                coeff=0
                for n,opts,hops in rows:
                    edge_weights={i:w for opt in opts for i,w in opt}
                    for i,w in edge_weights.items():
                        upper[i]+=n*w
                        coeff=max(coeff,w)
                limit=max(floor,*upper)
                m.maximum("max_scaled_load_coeff",coeff)
                m.maximum("max_scaled_load_ub",limit)
                m.maximum("max_coeff",coeff)
                m.maximum("max_"+tag+"_load_coeff",coeff)
                m.maximum("max_"+tag+"_load_ub",limit)
                if tag=="cp":
                    m.emit()
                    return f(obj,rows,base,floor,*a,**kw)
                s["enum_calls"]+=1
                scope="isolated" if m.isolated else "full"
                s[scope+"_enum_calls"]+=1
                before=obj.statistics["enumerated_count_assignments"]
                m.emit()
                try:return f(obj,rows,base,floor,*a,**kw)
                finally:
                    count=obj.statistics["enumerated_count_assignments"]-before
                    s["enum_assignments"]+=count
                    s[scope+"_enum_assignments"]+=count
            return wrapper
        install(cp_model.CpSolver,"solve",cp)
        install(NetworkBounds,"_handoff",handoff)
        install(NetworkBounds,"_enumerate_pair",isolated_enum)
        install(CountedRouter,"_optimize",optimize)
        for c in (CountedRouter,FloorRouter):
            install(c,"_solve_counts",allocation("cp"))
            install(c,"_enumerate",allocation("enum"))
        return self

    def __exit__(self,*exc):
        self.stack.close()
        self.emit(True)
        return False
