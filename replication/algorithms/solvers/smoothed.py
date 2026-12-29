"""Portable, warm-started Newton solvers for CTsallis-INF and SPM."""
from math import hypot, log, sqrt
import numpy as np


def smooth_min(a, b, tau):
    """F, F_a, F_b and -a^2 F_aa at positive inputs."""
    x, y = sqrt(a), sqrt(b)
    z = hypot(x - y, 2 * sqrt(tau * x * y))
    f = 2 * x * y / (x + y + z)

    def partial(c, other):
        # Rationalize z-c when c is positive.
        if c > 0:
            return 2 * tau * other**2 / (z * (z + c))
        return (1 - c / z) / (2 * (1 - tau))

    fx = partial(x - y + 2 * tau * y, y)
    fy = partial(y - x + 2 * tau * x, x)
    eta = x * y * fx * fy / 2 + tau * f * (x * y)**2 / z**3
    return f * f, f * fx / x, f * fy / y, eta


def quadratic_bound(g, w, curvature, lo, hi):
    """Separate the scalar maximizations in the square-root coordinates."""
    h = g + curvature / (2*w)
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = np.where(h > 0, np.clip(-g*w/h, lo, hi), hi)
    return float(np.maximum(0., -delta*(2*g*w + h*delta)).sum())


def projected_newton(g, scale, rows):
    """Newton step for diag(1/scale**2) + rows.T @ rows on the simplex."""
    normal = scale / np.linalg.norm(scale)
    h = -scale * (g - g[scale.argmax()])
    h -= normal * (normal @ h)
    K = rows * scale
    K -= np.outer(K @ normal, normal)
    if K.shape[0] < K.shape[1]:
        C = K @ K.T
        C.flat[:: len(C) + 1] += 1
        z = h - K.T @ np.linalg.solve(C, K @ h)
    else:
        C = K.T @ K
        C.flat[:: len(C) + 1] += 1
        z = np.linalg.solve(C, h)
    return scale * (z - normal * (normal @ z))


class Smooth:
    """Normalized objective L'p/sqrt(t) - c F(A(p), J(p)+1/t).

    In the structured channel x holds the total masses of the dominant
    mediator classes. Multiplicity d enters A(x) through sqrt(d*x).
    """
    def __init__(self, M, tau, c, grouped):
        self.tau, self.c, self.grouped = tau, c, grouped
        m, n = M.shape
        self.labels = np.arange(n) % m
        if grouped:
            self.b = .3 / m
            self.count = np.bincount(self.labels)
            self.column = sqrt(.7+self.b) + (m-1)*sqrt(self.b)
            self.x = self.count / n
        else:
            self.refresh(M)
            self.x = np.full(n, 1/n)

    def refresh(self, M):
        # Called only by the general solver. Old scores remain in action space.
        self.M = M[np.any(M > 0, axis=1)]
        self.column = np.sqrt(self.M).sum(axis=0)

    def _value(self, x, q, loss, t):
        rq = np.sqrt(q)
        if self.grouped:
            a = np.sqrt(self.count*x).sum() - 1
            j = rq.sum() - self.column
        else:
            a = (np.sqrt(x)-x).sum()
            j = rq.sum() - self.column @ x
        b = max(0., j) + 1./t
        f, u, v, eta = smooth_min(a, b, self.tau)
        return loss @ x - self.c*f, (a, b, rq, self.c*u, self.c*v, self.c*eta)

    def _iterate(self, x, loss, t, budget):
        backtracks = 0
        for step in range(budget+1):
            q = self.b + .7*x if self.grouped else self.M @ x
            value, (a,b,rq,u,v,eta) = self._value(x, q, loss, t)
            if self.grouped:
                da, dj = np.sqrt(self.count/x)/2, .35/rq
            else:
                da, dj = .5/np.sqrt(x), self.M.T @ (.5/rq) - self.column
            g = loss - u*da - v*dj
            center = g @ x
            gap = float(max(0., center-g.min()))
            if gap > 1e-6:
                if self.grouped:
                    bound = quadratic_bound((g-center)/.7, rq, v/16,
                                            sqrt(self.b)-rq, sqrt(self.b+.7)-rq)
                else:
                    roots = np.sqrt(x)
                    bound = quadratic_bound(g-center, roots, u/16, -roots, 1-roots)
                gap = min(gap, bound)
            if np.isfinite(value) and np.isfinite(center) and gap <= 1e-6:
                return x, (gap, step, backtracks, 0.)
            if step == budget:
                raise RuntimeError(f'Smooth Newton iteration budget reached at gap {gap}')
            r = sqrt(eta)*(da/a-dj/b)
            if self.grouped:
                inv = 1/(v*dj*.7/(2*q)+u*da/(2*x))
                d = -inv * (g - (g @ inv)/inv.sum())
                r -= (r @ inv)/inv.sum()
                d -= inv*r * ((r @ d)/(1 + (inv*r) @ r))
                dq = .7*d
            else:
                rows = np.vstack((np.sqrt(v/(4*q*rq))[:, None]*self.M, r))
                d = projected_newton(g, np.sqrt(4*x*np.sqrt(x)/u), rows)
                dq = self.M @ d
            slope = (g-g[x.argmax()]) @ d
            if not slope < 0:
                raise RuntimeError('Smooth Newton direction failed descent check')
            alpha = .99/max(.99, -(d/x).min())
            for _ in range(60):
                trial = x + alpha*d
                next_q = q + alpha*dq
                if (next_q > 0).all():
                    candidate, _ = self._value(trial, next_q, loss, t)
                    if candidate <= value + 1e-4*alpha*slope + 1e-13*(1+abs(value)):
                        x = trial/trial.sum()
                        break
                alpha *= .5
                backtracks += 1
            else:
                raise RuntimeError('Smooth Newton line search failed')

    def solve(self, L, t):
        loss = (L[:len(self.x)] - L.min())/sqrt(t)
        try:
            self.x, stats = self._iterate(self.x, loss, t, 200)
        except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            # One cold restart, same objective and certificate.
            init = self.count/len(L) if self.grouped else np.full(len(L), 1/len(L))
            self.x, stats = self._iterate(init, loss, t, 500)
        p = self.x[self.labels]/self.count[self.labels] if self.grouped else self.x.copy()
        return p, stats


class SPM:
    """Ito et al. (2024), Eq. (150) and Algorithm 1 with Rule 2."""
    def __init__(self, n, m):
        self.m = m
        self.d = .25/log(n)
        self.alpha = 1-self.d
        self.beta = 8*n/self.d
        self.bar = 32*m/(self.d**2*self.beta)
        self.x = np.full(n, 1./n)

    def solve(self, L, t):
        x, d, alpha = self.x, self.d, self.alpha
        loss = L-L.min()
        for step in range(121):
            power = x**(-d)
            a, b = self.beta * power, self.bar/(x*power)
            g = loss - (a+b)
            gap = float(x @ (g-g.min()))
            if gap <= 2e-9 + 64*np.finfo(float).eps*(loss.max()+np.abs(g).max()):
                break
            inv = 1/(d*a+alpha*b)
            r = (((x*inv) @ g)/(x @ inv) - g)*inv
            if np.max(np.abs(r)) < .25:
                local = .5*(d*(1+d)*a+alpha*(1+alpha)*b)*inv*r*r
                r += local - inv*((x @ local)/(x @ inv))
            x = x*(1 + min(1., .9/max(.9, -r.min()))*r)
            x /= x.sum()
        else:
            raise RuntimeError('SPM KKT iteration budget reached')
        self.x = x
        j = x.argmax()
        tail = x[:j].sum() + x[j+1:].sum()
        # Stable entropy on almost deterministic policies.
        h = (x @ np.expm1(-d*np.log(x))) / alpha
        z = self.m * min(tail, x[j])**d/d
        if h <= 0 or not np.isfinite(h):
            raise RuntimeError('SPM entropy must remain positive')
        self.beta += z/(self.beta*h)
        return x.copy(), (gap, step, 0, self.beta)
