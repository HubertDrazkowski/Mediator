"""Regenerate the known and online 70-graph, incidence and STAR comparisons.

All environments are generated from seeds or the locally prepared STAR source.
The only command that reads the recorded results is the optional --compare step.
"""
import argparse
import csv
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

for name in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extended.native import build, library
from replication.algorithms import instantiate, Mechanism
from replication.calibration import (OnlineMechanismEstimate, count_pairs, estimate_from_counts,
                                     sample_calibration)
from replication.environments import generate_random_paper, generate_random_switching, generate_transpose
from replication.io import stable_seed
from replication.star import load_star_instance, star_rng_seeds

METHODS = ('Tsallis-INF', 'CTsallis-Action', 'CTsallis-Context',
           'smooth_0.0001', 'smooth_0.1', 'frv_0.0001', 'frv_0.1',
           'Ito', 'EXP4MF', 'EXP4MF-RV', 'PECUCB', 'CUCB', 'CTS', 'CUCB2')
CODES = {'Ito': 1, 'EXP4MF': 4, 'Tsallis-INF': 5, 'CTsallis-Action': 6, 'EXP4MF-RV': 7}
STOCHASTIC = ('CUCB', 'CTS', 'CUCB2')
BUDGETS = (0, 500, 2000)
FIELDS = 'panel scenario_id seed horizon algorithm n regret normalizer value'.split()


def design(study, smoke):
    """Yield study, instance, seed, play horizon and denominator."""
    if study in ('all', 'transpose', 'synthetic'):
        for seed in range(10401, 10402 if smoke else 10431):
            for v in ((8,) if smoke else (16, 12, 8)):
                for orientation in ('vertex', 'edge'):
                    yield 'transpose', generate_transpose(v, orientation), seed, 200 if smoke else 50000, 1.
    if study in ('all', 'star'):
        star = load_star_instance()
        for seed in range(27001, 27002 if smoke else 27006):
            yield 'star', star, seed, 200 if smoke else 20000, 1.
    if study in ('all', 'random', 'synthetic'):
        stationary = generate_random_paper(joint_diagnostics=False)
        switching = generate_random_switching(stationary, count=70)
        lookup = {d['scenario_id']: d for d in switching}
        if len(lookup) != len(stationary) or len(stationary) != 70:
            raise RuntimeError('Expected 70 paired graphs')
        for d in stationary[:1] if smoke else stationary:
            changed = lookup[d['scenario_id'] + '__switching']
            T = 200 if smoke else 30000
            # The common loss shifts preserve every action gap in both schedules.
            gap = d['vectors'][0] @ d['M']
            denom = T * (gap.mean() - gap.min())
            for sample in (d, changed):
                yield 'random', sample, 8201, T, denom


def contiguous(*arrays):
    return [np.ascontiguousarray(v, dtype=np.float64) for v in arrays]


def ptr(*arrays):
    return [None if v is None else v.ctypes.data for v in arrays]


def phase_regret(lib, d, counts, draws, rng, gaps):
    """Batch the PE draws within a phase and refresh the fit after elimination."""
    M, starts, means = d['M'], d['starts'], d['vectors']
    T, (m, n) = len(draws), M.shape
    online = counts is not None
    pairs = np.zeros((m, n), dtype=np.int64) if not online else counts.astype(np.int64)
    budget = pairs.sum()
    supplied = estimate_from_counts(pairs) if online else M
    learner = instantiate('PECUCB', Mechanism(supplied, d.get('baseline_groups')), T, rng, online=online)
    pe = learner.learner if online else learner
    if pe._rank_one or pe.play_order != 'random':
        raise ValueError('This batch sampler requires random-order, non-rank-one PE')
    cdf = np.ascontiguousarray(np.cumsum(M, axis=0).T)
    cdf[:, -1] = 1.
    regimes = np.searchsorted(starts, np.arange(1, T+1), side='right') - 1
    trace = np.empty(T, dtype=[('a','i8'),('z','i8'),('loss','i8'),('regret','f8'),('policy','f8')])
    pos = 0
    while pos < T:
        pe._start_phase(pos + 1)
        left = pe._remaining_total
        length = min(left, T - pos)
        # One draw against the shrinking integer range for every round.
        seq = rng.integers(np.arange(left, left-length, -1, dtype=np.int64))
        arrays = (pe._remaining_counts, pe._representatives, seq,
                  np.ascontiguousarray(pe._phase_coordinates), pe._phase_reward_vector,
                  cdf, draws[pos:], regimes[pos:], np.ascontiguousarray(means), gaps, pairs, trace[pos:])
        if (length <= 0 or not all(a.flags.c_contiguous for a in arrays)
                or not all(arrays[j].dtype == np.int64 for j in (0, 1, 2, 7, 10))
                or not all(arrays[j].dtype == np.float64 for j in (3, 4, 5, 6, 8, 9))):
            raise ValueError('Invalid native phase inputs')
        prev = trace['regret'][pos-1] if pos else 0.
        rc = lib.sample(n, m, len(pe._remaining_counts), len(pe._phase_reward_vector),
                        length, *ptr(*arrays), prev)
        if rc:
            raise RuntimeError(f'Native PE draw error {rc}')
        pos += length
        pe._position = length
        pe._remaining_total -= length
        if pe._remaining_total == 0:
            pe._finish_phase(pos)
            if online and pos < T:
                if pairs.sum() != budget + pos:
                    raise RuntimeError('Incorrect calibration count')
                learner._last_loss_round = pos
                learner._last_refresh_round = pos - 1
                learner.update_mechanism(estimate_from_counts(pairs))
    return trace['regret'][-1]


def star_regret(d, method, counts, draws, rng, gaps):
    """Empirical row replay for PE, CTS, CUCB, and CUCB2."""
    est = OnlineMechanismEstimate(counts.astype(np.int64)) if counts is not None else None
    learner = instantiate(method, Mechanism(est.matrix(1) if est else d['M'], d['baseline_groups']),
                          len(draws), rng, online=bool(est))
    pools = [np.flatnonzero(d['empirical_action'] == a) for a in range(d['M'].shape[1])]
    regret = 0.
    for t, (ua, uz) in enumerate(draws, 1):
        if est and t > 1:
            learner.update_mechanism(est.matrix(t))
        p = learner.probabilities(t)
        cdf = np.cumsum(p)
        cdf[-1] = 1.
        a = int(np.searchsorted(cdf, ua, side='right'))
        pool = pools[a]
        row = pool[min(int(uz*len(pool)), len(pool)-1)]
        z, loss = int(d['empirical_mediator'][row]), float(d['empirical_loss'][row])
        regret += float(gaps[0, a])
        learner.update(t, a, z, loss, p)
        if est:
            est.observe(t, a, z)
    return regret


class Trial:
    def __init__(self, path, job):
        self.lib = library(path)
        self.study, self.d, self.seed, self.T, self.denom = job
        d, seed, T = self.d, self.seed, self.T
        self.sid = d['scenario_id']
        base = self.sid.removesuffix('__switching')
        self.star = self.study == 'star'
        self.panel = self.sid
        M, starts, means = contiguous(d['M'], d['starts'], d['vectors'])
        self.m, self.n = M.shape
        self.args = (self.n, self.m, T, len(starts), int(self.star))
        if self.study == 'random':
            self.panel = 'random_stationary' if base == self.sid else 'random_deterministic_baseline_switching'
        if self.star:
            self.panel = 'star_stationary'
            env, self.learn = star_rng_seeds(seed)
            mu = d['empirical_mu'][None, :]
            actions = d['empirical_action']
            idx = np.argsort(actions, kind='stable')
            offsets = np.r_[0, np.bincount(actions).cumsum()]
            empirical = np.c_[d['empirical_mediator'][idx], d['empirical_loss'][idx]]
            self.pools, self.emp = contiguous(offsets, empirical)
            self.packed = np.r_[self.pools, self.emp.ravel()]
        else:
            env = stable_seed('e1_random30_v1', base, seed)
            self.learn = stable_seed(env, 'learner')
            self.pools = self.emp = None
            self.packed = means
            mu = np.array([M.T @ g for g in means])
        self.draws = np.random.default_rng(env).random((T, 2 if self.star else 3))
        self.gaps = mu - mu.min(axis=1, keepdims=True)
        if self.study == 'random':
            np.testing.assert_allclose(T*self.gaps.mean(axis=1), self.denom, rtol=0., atol=1e-7)
        self.data = (M, starts, means, self.gaps, self.draws)
        self.inputs = (M, starts, self.packed, self.gaps, self.draws)
        cseed = stable_seed('random_mhat_v1', base, seed) if self.study == 'random' else seed
        a, z = sample_calibration(M, cseed, n_max=2000)
        self.counts = {0: None}
        for size in BUDGETS[1:]:
            self.counts[size] = np.ascontiguousarray(count_pairs(a, z, self.n, self.m, size), dtype=np.float64)

    def simulate(self, method, budget):
        T, n, m = self.T, self.n, self.m
        lib = self.lib
        counts = self.counts[budget]
        if method in STOCHASTIC or method == 'PECUCB':
            rng = np.random.default_rng(self.learn)
            if self.star:
                return star_regret(self.d, method, counts, self.draws, rng, self.gaps)
            if method == 'PECUCB':
                return phase_regret(lib, self.d, counts, self.draws, rng, self.gaps)
            actions = np.zeros(T, dtype=np.int32)
            return lib.stoch(*self.args[:4], STOCHASTIC.index(method), int(bool(budget)), T,
                             rng.bit_generator.ctypes.bit_generator, *ptr(*self.data, counts, actions))
        err = ct.create_string_buffer(256)
        summary = np.zeros(9)
        curve = np.empty(((T+999)//1000, 2))
        if method == 'CTsallis-Context':
            if budget:
                rc = lib.runonline(*self.args, *ptr(*self.inputs, counts, summary), err, None)
            elif self.study == 'transpose':
                M, _, means, gaps, draws = self.data
                rc = lib.run_transpose(n, m, T, *ptr(M, means, gaps, draws, curve, summary))
            else:
                rc = lib.runref(*self.args, *ptr(*self.data, self.pools, self.emp, None, summary), err)
        elif method in CODES:
            # Early native fixed-M runs sum KKT terms serially. The original
            # stationary random and STAR runs use NumPy pairwise summation.
            serial = not budget and (self.study == 'transpose' or self.sid.endswith('__switching'))
            rc = lib.baseline(*self.args[:4], CODES[method], int(serial), int(bool(budget)),
                              int(self.star), *ptr(*self.data, counts, self.pools, self.emp, curve, summary), err)
        else:
            frac = int(method.startswith('frv_'))
            tau = float(method.split('_')[1])
            path = np.empty((T, 2), dtype=np.int32)
            rc = lib.tsallis(*self.args, frac, tau, .7, *ptr(*self.inputs, counts, summary, path, None), err)
            if not rc:
                if summary[2] > 1.00001e-6 or np.min(path) < 0 or path[:, 0].max() >= n or path[:, 1].max() >= m:
                    raise RuntimeError('Invalid solver certificate or sampled outcome')
                phases = np.searchsorted(self.data[1], np.arange(1, T+1), side='right') - 1
                np.testing.assert_allclose(self.gaps[phases, path[:, 0]].sum(), summary[0], atol=1e-6, rtol=0.)
        if rc:
            raise RuntimeError(f'{self.sid}, seed {self.seed}, {method}, n={budget}, round {rc}: {err.value!r}')
        return summary[0]

    def rows(self):
        for method in METHODS:
            for n in BUDGETS:
                if method == 'CUCB2' and n == 0 and not self.star:
                    regret = value = ''
                else:
                    # The action-only baseline never observes the mechanism.
                    if method != 'Tsallis-INF' or n == 0:
                        regret = float(self.simulate(method, n))
                    if not (0 <= regret <= self.T):
                        raise RuntimeError(f'Invalid regret for {self.sid}, {method}, {n}')
                    value = regret / self.denom
                yield dict(panel=self.panel, scenario_id=self.sid, seed=self.seed, horizon=self.T,
                           algorithm=method, n=n, regret=regret, normalizer=self.denom, value=value)



def save(target, rows):
    tmp = target.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def run_one(path, job, target):
    rows = list(Trial(path, job).rows())
    save(target, rows)


def rows_from(checkpoints):
    for target, job in checkpoints.items():
        study, d, seed, T, denom = job
        with target.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(METHODS)*len(BUDGETS):
            raise ValueError(f'Incomplete file {target.name}')
        for i, row in enumerate(rows):
            method = METHODS[i // len(BUDGETS)]
            budget = BUDGETS[i % len(BUDGETS)]
            missing = study != 'star' and method == 'CUCB2' and budget == 0
            if ((row['scenario_id'], int(row['seed']), int(row['horizon'])) != (d['scenario_id'], seed, T)
                    or (row['algorithm'], int(row['n'])) != (method, budget)
                    or abs(float(row['normalizer']) - denom) > 1e-7
                    or (missing and (row['regret'] or row['value']))
                    or (not missing and not (0 <= float(row['regret']) <= T and
                            abs(float(row['value']) - float(row['regret'])/denom) < 1e-7))):
                raise ValueError(f'Unexpected record in {target.name}, use --fresh')
            yield row


def compare(target, wanted_panels):
    """Report differences without replacing any simulation results."""
    def read(file):
        with file.open(newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['panel'] in wanted_panels]
        keyed = {(r['panel'], r['scenario_id'], r['seed'], r['horizon'], r['algorithm'], r['n']):r for r in rows}
        if len(rows) != len(keyed):
            raise ValueError('Duplicate row in ' + file.name)
        return keyed
    src = read(ROOT / 'data/extended.csv')
    got = read(target)
    if src.keys() != got.keys() or not src:
        raise ValueError('Recomputed and recorded design keys differ')
    diffs = []
    compared = 0
    for key, r in src.items():
        if bool(r['regret']) != bool(got[key]['regret']):
            raise ValueError(f'Applicability differs for {key}')
        if not r['regret']:
            continue
        compared += 1
        delta = float(got[key]['regret']) - float(r['regret'])
        if abs(delta) > 1e-7:
            diffs.append(dict(got[key], reference_regret=r['regret'], difference=delta))
    report = target.with_name(target.stem + '-differences.csv')
    with report.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS + ['reference_regret', 'difference'])
        writer.writeheader()
        writer.writerows(diffs)
    print(f'{compared-len(diffs)} of {compared} trajectories match the reference to 1e-7.')
    if diffs:
        print(f'See {report.relative_to(ROOT)} for differences. Inspect sensitivity to floating-point arithmetic.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=['all', 'random', 'transpose', 'star', 'synthetic'])
    parser.add_argument('--jobs', type=int, default=4, help='Parallel processes')
    parser.add_argument('--smoke', action='store_true', help='200 rounds per setting, one seed and graph size')
    parser.add_argument('--fresh', action='store_true', help='Recompute even completed trials')
    parser.add_argument('--compare', action='store_true', help='Compare full runs with data/extended.csv')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.smoke and args.compare:
        parser.error('--compare requires the paper horizon')
    study = args.study or ('synthetic' if args.smoke else 'all')
    cells = list(design(study, args.smoke))
    out = ROOT / 'results' / ('extended-smoke' if args.smoke else 'extended')
    cache = out / 'trials'
    cache.mkdir(parents=True, exist_ok=True)
    checkpoints = {cache / f"{d['scenario_id']}_{seed}.csv": (ex, d, seed, T, denom)
                   for ex, d, seed, T, denom in cells}
    if not cells or len(checkpoints) != len(cells):
        raise ValueError('Empty or repeated instance in study design')
    todo = [p for p in checkpoints if not p.exists() or args.fresh]
    print(f'{study} | {len(cells)} trials, {len(todo)} to run, {args.jobs} workers', flush=True)
    if todo:
        path = build()
        todo.sort(key=lambda p: -checkpoints[p][1]['M'].size)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_one, path, checkpoints[p], p): p for p in todo}
            for count, future in enumerate(as_completed(futures), 1):
                future.result()
                if count == 1 or count % 10 == 0 or count == len(todo):
                    print(f'{count}/{len(todo)} complete', flush=True)
    results = list(rows_from(checkpoints))
    name = 'all' if args.study is None else study
    target = out / f'{name}.csv'
    save(target, results)
    print(f'Saved {len(results)} rows to {target.relative_to(ROOT)}')
    if args.compare:
        compare(target, {r['panel'] for r in results})


if __name__ == '__main__':
    main()

