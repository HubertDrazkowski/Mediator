"""Re-run the known-mechanism experiment from its design and fresh seed IDs."""
import csv
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import math

import numpy as np
REGIMES = ('baseline_switching', 'stationary')
TAUS = ('0.0001', '0.1')

K, S, T = 80, 30, 30_000


def seed_for(regime, seed):
    sid = f'e1random30_e1_near_identity_a80_z30_eps0p3_{regime}_i000'
    payload = json.dumps(('e1_random30_v1', sid, seed)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], 'little')


@lru_cache(None)
def design(regime):
    mechanism = .3 / S + .7 * (np.arange(K)[None, :] % S == np.arange(S)[:, None])
    if regime == 'stationary':
        starts = [1]
        means = np.full((1, S), .55)
        means[0, 0] = .45
    elif regime == 'baseline_switching':
        starts, start, length = [], 1, 50.
        while start <= T:
            starts.append(start)
            start += math.ceil(length)
            length *= 1.6
        low = np.full(S, .1)
        low[0] = 0.
        means = np.array([low if i % 2 == 0 else low + 1 - .1 for i in range(len(starts))])
    else:
        raise ValueError(f'Unsupported regime {regime}')
    action_means = np.array([mechanism.T @ row for row in means])
    gaps = action_means - action_means.min(axis=1, keepdims=True)
    return np.array(starts, dtype=float), means, gaps


def replay(path, output, jobs, smoke):
    seeds = [94001] if smoke else range(94001, 94501)
    tasks = [(mode, seed) for seed in seeds for mode in REGIMES]
    f = ct.CDLL(str(path)).experiment
    f.argtypes = [ct.c_int, ct.c_double, ct.c_int] + [ct.c_void_p]*5 + [ct.c_char_p]
    f.restype = ct.c_int
    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for pair in pool.map(lambda x: simulate(f, *x), tasks) for r in pair]
    with output.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def simulate(f, regime, seed):
    stream = seed_for(regime, seed)
    starts, means, gaps = design(regime)
    uniforms = np.random.Generator(np.random.PCG64(stream)).random((T, 3))
    rows = []
    for tau in TAUS:
        metrics = np.empty((2, 3))
        for fractional, result in enumerate(metrics):
            error = ct.create_string_buffer(256)
            rc = f(fractional, float(tau), len(starts), starts.ctypes.data, means.ctypes.data,
                   gaps.ctypes.data, uniforms.ctypes.data, result.ctypes.data, error)
            if rc or not np.isfinite(result).all() or result[2] > 1.00001e-6:
                raise RuntimeError(f'{regime} {seed} {tau}: {error.value.decode()} {result}')
        hard, soft = metrics
        rows.append(dict(regime=regime, seed=seed, tau=tau, c=.7, hard=hard[0],
                         fractional=soft[0], difference=soft[0]-hard[0], hard_policy=hard[1],
                         fractional_policy=soft[1], max_gap=max(hard[2],soft[2]), rng=stream))
    return rows
