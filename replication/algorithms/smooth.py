"""Smooth CTsallis-INF and contextual SPM as fixed or online learners."""
import math
import numpy as np
from .mechanism import Mechanism
from .solvers.native import Native, binary
from .solvers.smoothed import Smooth, SPM

VARIANTS = {'smooth_0.0001': (.0001, 'rv'), 'smooth_0.1': (.1, 'rv'),
            'frv_0.0001': (.0001, 'frv'), 'frv_0.1': (.1, 'frv')}
IDS = (*VARIANTS, 'Ito')


def validate(spec):
    """Resolve the actual numerical engine before freezing a plan."""
    name = spec['id']
    expected = 'spm' if name == 'Ito' else 'smooth'
    if spec['backend'] != expected:
        raise ValueError(f'{name} requires backend {expected}')
    if name != 'Ito':
        if (spec['tau'], spec['estimator']) != VARIANTS[name]:
            raise ValueError('The smoothing parameter and baseline must match the series label')
        c = spec['c']
        if isinstance(c, bool) or not isinstance(c, (float, int)) or not math.isfinite(c) or c <= 0:
            raise ValueError('c must be finite and positive')
    if spec['engine'] not in ('numpy', 'native', 'auto'):
        raise ValueError('engine must be numpy, native, or auto')
    if spec['engine'] == 'auto':
        spec['engine'] = 'native' if binary().is_file() else 'numpy'
    if spec['engine'] == 'native' and not binary().is_file():
        raise ValueError('Build the native solver with python -m replication.build_native')
    return spec


def baseline(q, t, tau, c, estimator):
    if estimator == 'rv':
        return .5 * (q >= (4./math.sqrt(t))**2)
    if estimator == 'frv':
        s = c/(1.+math.sqrt(tau))**2 * np.sqrt(t*q)
        return np.minimum(s/4, s/(1+s+np.sqrt(1+s*s)))
    raise ValueError('Unknown CTsallis-INF baseline')


def shared_identity(M):
    """Exact E1 specialization, never approximate a supplied channel by E1."""
    m, n = M.shape
    if not (1 < m <= n <= 80):
        return False
    return np.array_equal(M, .7*(np.arange(n)[None,:] % m == np.arange(m)[:,None]) + .3/m)


class Learner:
    """Pre-round action estimates with one solve and update per observation."""
    def __init__(self, spec, mechanism, horizon, online=False):
        self.spec = spec
        self.online = online
        self.horizon = horizon
        self.M = np.ascontiguousarray(mechanism.M, dtype=np.float64)
        self.n_contexts, self.n_actions = m, n = self.M.shape
        self.tau, self.c = spec.get('tau', .0001), spec.get('c', .7)
        self.spm = spec['id'] == 'Ito'
        self.estimator = 'iw' if self.spm else spec['estimator']
        self.grouped = not online and shared_identity(self.M)
        self.native = spec['engine']=='native'
        self.L = np.zeros(n)
        self._round = 1
        self._pending = False
        self._need_refresh = False
        self._refreshes = self._steps = self._backs = 0
        self._gap = 0.
        self._beta = None
        if n == 1:
            self.solver = None
        elif self.native:
            self.solver = Native(n, m, self.estimator, self.tau, self.c, self.grouped)
        elif self.spm:
            self.solver = SPM(n,m)
        else:
            self.solver = Smooth(self.M,self.tau,self.c,self.grouped)

    @property
    def cumulative_action_estimates(self):
        return self.L

    def probabilities(self, t):
        if self._round != t or self._pending or self._need_refresh:
            raise ValueError('Take one decision per round, after updating observations and any fitted matrix')
        if self.solver is None:
            p, stats = np.ones(1), (0.,0,0,0)
        elif self.native:
            p = np.empty(self.n_actions)
            stats = self.solver.call(self.M, self.L, t, p)
        else:
            p, stats = self.solver.solve(self.L, t)
        if not (np.all(p > 0) and abs(p.sum()-1) < 1e-10):
            raise FloatingPointError('Non-interior solution from FTRL')
        self._gap = max(self._gap, float(stats[0]))
        self._steps += int(stats[1])
        self._backs += int(stats[2])
        if self.spm:
            self._beta = float(stats[3])
        self._pending = True
        return p

    def update(self, t, action, context, loss, p):
        if not self._pending or t != self._round:
            raise ValueError('An observation must follow a decision in the same round')
        if (not 0 <= context < self.n_contexts or not 0 <= action < self.n_actions
                or not 0 <= loss <= 1):
            raise ValueError('Invalid bandit feedback')
        p = np.ascontiguousarray(p, dtype=np.float64)
        if p.shape != (self.n_actions,) or not np.isfinite(p).all() or p.min() <= 0:
            raise ValueError('Invalid policy')
        if self.solver is not None and self.native:
            self.solver.call(self.M, self.L, t, p, context, loss)
        elif self.grouped:
            # Drop the common uniform term, exactly as in the native update.
            m = self.n_contexts
            mass = .3/m + .7*p[context::m].sum()
            if self.spm:
                self.L[context::m] += .7 * loss/mass
            else:
                q = .3/m + .7*np.bincount(self.solver.labels, weights=p)
                v = baseline(q,t,self.tau,self.c,self.estimator)
                residual = (loss-v[context])/q[context]
                if self.estimator == 'frv' or .3/m < (4./math.sqrt(t))**2:
                    self.L += .7 * v[self.solver.labels]
                self.L[context::m] += .7 * residual
        elif self.spm:
            row = self.M[context]
            mass = row @ p
            if mass <= 0:
                raise ValueError('Unreachable observation')
            self.L += row*(loss/mass)
        else:
            # This also handles the degenerate one-action case.
            q = self.M @ p
            if q[context] <= 0:
                raise ValueError('Unreachable observation')
            v = baseline(q,t,self.tau,self.c,self.estimator)
            v[context] += (loss-v[context])/q[context]
            self.L += self.M.T @ v
        if not np.isfinite(self.L).all():
            raise FloatingPointError('Nonfinite cumulative loss estimate')
        self._round += 1
        self._pending = False
        self._need_refresh = self.online

    def update_mechanism(self, mechanism):
        if not self._need_refresh:
            raise ValueError('Refresh only once after an online observation')
        model = mechanism if isinstance(mechanism, Mechanism) else Mechanism(mechanism)
        if self.M.shape != model.M.shape:
            raise ValueError('The matrix shape must remain fixed')
        self.M = np.ascontiguousarray(model.M, dtype=np.float64)
        if self.solver is not None and not self.native and not self.spm:
            self.solver.refresh(self.M)
        self._need_refresh = False
        self._refreshes += 1

    def diagnostics(self):
        return dict(engine=self.spec['engine'], grouped_multiplicities=self.grouped,
                    completed_rounds=self._round-1, steps=self._steps, backtracks=self._backs,
                    maximum_gap=self._gap, next_beta=self._beta,
                    online_mechanism_updates=self._refreshes,
                    historical_estimates_reprojected=False)

    def parameters(self):
        params = dict(self.spec, horizon=self.horizon, reset_at_switch=False,
                      online=self.online, grouped_multiplicities=self.grouped,
                      supplied_matrix='pre-round estimate' if self.online else 'known',
                      loss_history_space='action', historical_estimates_reprojected=False)
        if self.spm and self.n_actions > 1:
            d = .25/math.log(self.n_actions)
            beta = 8*self.n_actions/d
            params.update(alpha=1-d, beta1=beta, beta_bar=32*self.n_contexts/(d*d*beta))
        elif not self.spm:
            params.update(shift='1/t', normalized_objective_gap_tolerance=1e-6,
                          baseline_probability_space='mediator', auxiliary_entropy=False)
            if self.estimator == 'rv':
                params.update(cutoff=16.)
            else:
                params.update(sigma0=self.c/(1+math.sqrt(self.tau))**2)
        return params
