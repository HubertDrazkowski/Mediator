"""Explicit native objectives with independently specified c and RV cutoff.

The paper ablations use A and the centered mediator objective J_M.
"""
from __future__ import annotations

import math


from .base.tsallis import TsallisINF, CTsallisAction, half_tsallis
from .solvers.fast_tsallis import FastContext


class CalibratedINF(TsallisINF):
    def __init__(self,*args,c=1.,**kwargs):
        self.c=float(c)
        super().__init__(*args,**kwargs)

    def probabilities(self,t):
        p,self._dual=half_tsallis(self.L/(self.c*math.sqrt(self._round(t))),self._dual)
        return p


class CalibratedAction(CTsallisAction):
    def __init__(self,*args,c=1.,**kwargs):
        self.c=float(c)
        super().__init__(*args,**kwargs)

    def probabilities(self,t):
        p,self._dual=half_tsallis((self.M.T@self.G)/(self.c*math.sqrt(self._round(t))),self._dual)
        self._last={'solver':'scalar KKT','half_tsallis_dual':self._dual,'main_coefficient_c':self.c}
        return p


class CalibratedContext(FastContext):
    """Reuse the raw entropy solver with the affine cost of Jensen centering."""
    def _normalized_costs(self, costs, t):
        normalized = super()._normalized_costs(costs, t)
        # For identical column entropies the shift vanishes. The online
        # adapter recomputes _fast_h whenever the current matrix changes.
        # E1 columns are permutations. Ignore numerical summation noise
        # in their common additive constant.
        if self._fast_h.max()-self._fast_h.min() < 1e-12:
            return normalized
        return normalized + self.context_bonus_scale * (self._fast_h - self._fast_h.min())

    def __init__(self,*args,c=1.,**kwargs):
        self.c=float(c)
        super().__init__(*args,**kwargs)

    def _coefficient(self,t):
        return self.c*math.sqrt(self._round(t))


def instantiate(spec,mechanism,horizon,rng):
    c,rho,k=spec['c'],spec['rho'],spec['cutoff']
    if c<=0 or rho<0 or k<=0: raise ValueError('Invalid declared coefficients')
    options={'estimator':'rv','eta_scale':math.sqrt(k)}
    method=spec['method']
    if method in ('Tsallis-INF','CTsallis-Action','CTsallis-Context'):
        if rho!=0: raise ValueError('Native standalone objectives exclude alpha')
        cls={'Tsallis-INF':CalibratedINF,'CTsallis-Action':CalibratedAction,'CTsallis-Context':CalibratedContext}[method]
        return cls(mechanism,horizon,rng,c=c,**options)
    raise ValueError("Unknown algorithm: "+method)
