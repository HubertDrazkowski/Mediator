"""Stepwise native solvers reproducing the summation order of E1 controls."""
import ctypes as ct
from functools import lru_cache
import weakref
import numpy as np
from .native import _load, binary


def select(experiment, mode, epsilon, online, spec):
    """Select the native specializations only for their declared parameters."""
    if experiment not in ('e1','online') or epsilon != .3 or spec.get('c') != .7:
        return None
    ids = ('Tsallis-INF','CTsallis-Action','CTsallis-Context')
    name = spec['id']
    if name not in ids or not binary().is_file():
        return None
    if spec['cutoff'] != (16/.7**2 if name=='Tsallis-INF' else 16.):
        return None
    if online and name=='CTsallis-Context':
        return 3
    if mode=='random_baseline_piecewise' and not online:
        return ids.index(name)
    return None


@lru_cache(maxsize=1)
def _interface():
    lib=_load()
    i,p=ct.c_int,ct.c_void_p
    lib.paper_new.argtypes=[i,i,i,ct.c_char_p]
    lib.paper_new.restype=p
    lib.paper_step.argtypes=[p,p,i,p,i,i,ct.c_double,ct.c_char_p]
    lib.paper_step.restype=i
    lib.paper_free.argtypes=[p]
    lib.paper_free.restype=None
    return lib


class PaperStep:
    """Preserve the runner's count-update order, RNG and checkpoint stream."""
    def __init__(self, kind, supplied):
        self.kind=kind
        self.M=np.ascontiguousarray(supplied,dtype=np.float64)
        self.m,self.n=self.M.shape
        if not (0 <= kind <= 3 and 0 < self.n <= 32768 and 0 < self.m <= 32768):
            raise ValueError('Invalid native learner dimensions')
        if kind != 3:
            model=.7*(np.arange(self.n)[None,:]%self.m==np.arange(self.m)[:,None])+.3/self.m
            if not np.array_equal(self.M,model):
                raise ValueError('This scalar specialization requires the E1 channel')
        self.lib=_interface()
        self.err=ct.create_string_buffer(256)
        self.handle=self.lib.paper_new(self.n,self.m,kind,self.err)
        if not self.handle:
            raise RuntimeError(self.err.value.decode())
        self._release=weakref.finalize(self,self.lib.paper_free,self.handle)
        self.next_t=1
        self.pending=False
        self.refresh=False

    def _step(self,t,p,a=-1,z=-1,loss=0.):
        if self.lib.paper_step(self.handle,self.M.ctypes.data,t,p.ctypes.data,a,z,loss,self.err):
            raise RuntimeError(self.err.value.decode())

    def probabilities(self,t):
        if self.pending or self.refresh or t!=self.next_t:
            raise ValueError('Missing observation or pre-round estimate')
        p=np.empty(self.n)
        self._step(t,p)
        self.pending=True
        return p

    def update(self,t,action,context,loss,p):
        if (not self.pending or t!=self.next_t or not (0<=action<self.n and 0<=context<self.m)
                or p.shape!=(self.n,) or p.dtype!=np.float64 or not p.flags.c_contiguous):
            raise ValueError('Invalid native update')
        self._step(t,p,action,context,loss)
        self.pending=False
        self.refresh=self.kind==3
        self.next_t+=1

    def update_mechanism(self,model):
        if not self.refresh or model.shape!=self.M.shape:
            raise ValueError('Invalid model refresh')
        self.M=np.ascontiguousarray(model,dtype=np.float64)
        self.refresh=False

    def diagnostics(self):
        return dict(engine='native', solver=('serial_KKT','serial_action_KKT',
                    'grouped_mediator_KKT','fitted_mediator_Newton')[self.kind],
                    observations=self.next_t-1)
