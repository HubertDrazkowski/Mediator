"""Compute paper tables from individual runs, with paired designs checked by key."""
import csv
import math
from decimal import Decimal
from itertools import product
from statistics import mean, median, stdev

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, name, columns):
    keyed = {}
    with (folder / f'{name}.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[c] for c in columns.split())
            require(key not in keyed, f'Duplicate {name} row {key}')
            keyed[key] = row
    return keyed


def seeds(first, n, smoke):
    return [str(i) for i in range(first, first + (1 if smoke else n))]


def validate_grid(data, *dimensions):
    expected = set(product(*dimensions))
    require(data.keys() == expected, f'Unexpected grid. Example mismatch {next(iter(data.keys() ^ expected), None)}')


def save(folder, name, rows):
    with (folder / f'{name}_summary.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def constants(out):
    c = 0.7
    v = math.sqrt(5) - 2
    chi = 2 * math.sqrt(v) * (1 - v) / (1 + v)
    rows = []
    yield 'Regularization constants (c = 0.7)'
    yield 'tau, indicator, sigma_0, c minimizing kappa, min kappa, kappa at c = 0.7'
    for tau in (1e-4, .1):
        for ind in (0, 1):
            sigma = c / (1 + math.sqrt(tau))**2
            factor = (1 + math.sqrt(tau))**2 * (1 + chi * math.sqrt(tau) * ind)
            rows.append(dict(tau=tau, indicator=ind, sigma=sigma, c_opt=2 * math.sqrt(factor),
                             min_kappa=4 * factor, kappa=(c/2 + 2 * factor/c)**2))
            yield ' '.join(f'{x:.6g}' for x in rows[-1].values())
    save(out, 'constants', rows)


def fractional(data, out, smoke):
    runs = seeds(183001, 1000, smoke)
    validate_grid(data, ('0', '1'), ('0.0001', '0.1'), runs, ('RV', 'FRV'), ('10000', '100000'))
    require(all(float(d['gap']) == .1 and 0 <= float(d['max_gradient']) <= 1e-8 for d in data.values()),
            'Unexpected FRV design or derivative tolerance')
    rows = []
    yield 'Fractional RV (two actions), sampled-action pseudo-regret'
    yield 'Optimal support, tau, RV, FRV, RV - FRV, 95% paired interval, late RV below cutoff'
    for covered, tau in product(('0', '1'), ('0.0001', '0.1')):
        def get(seed, estimator='RV', t='100000'):
            return data[covered, tau, seed, estimator, t]

        values = np.array([[float(get(i, m)['sampled']) for m in ('RV', 'FRV')] for i in runs])
        below = mean((int(get(i)['below16']) - int(get(i, t='10000')['below16'])) / 90000 for i in runs)
        rv, frv = values.mean(axis=0)
        low = high = ''
        if not smoke:
            rng = np.random.default_rng(7443)
            # Sample entire RV/FRV pairs in batches to bound peak memory.
            means = np.concatenate([values[rng.integers(len(runs), size=(250, len(runs)))].mean(axis=1)
                                    for _ in range(120)])
            low, high = np.percentile(means[:, 0] - means[:, 1], [2.5, 97.5])
        ci = 'n/a' if smoke else f'[{low:.2f},{high:.2f}]'
        coverage = 'both' if covered == '1' else 'only 1'
        rows.append(dict(optimal_support=coverage, tau=tau, n=len(runs), RV=rv, FRV=frv,
                         difference=rv-frv, low95=low, high95=high, below_cutoff=below))
        yield f'{coverage} {tau} {rv:.2f} {frv:.2f} {rv-frv:.2f} {ci} {below:.1%}'
    save(out, 'frv', rows)


def additional(data, out, smoke):
    runs = seeds(94001, 500, smoke)
    regimes = ('stationary', 'baseline_switching')
    validate_grid(data, regimes, ('0.0001', '0.1'), runs)
    rows = []
    yield 'Additional paired runs (80 actions, 30 mediators)'
    yield 'Regime, tau, RV, FRV, reduction in mean'
    for regime, tau in product(regimes, ('0.0001', '0.1')):
        subset = [data[regime, tau, i] for i in runs]
        for r in subset:
            require(float(r['c']) == .7 and 0 <= float(r['max_gap']) <= 1.00001e-6,
                    'Unexpected coefficient or optimization gap')
            require(r['rng'] == data[regime, '0.0001', r['seed']]['rng'], 'Unpaired streams')
        rv = mean(float(d['hard']) for d in subset)
        frv = mean(float(d['fractional']) for d in subset)
        rows.append(dict(regime=regime, tau=tau, n=len(runs), RV=rv, FRV=frv, reduction=1-frv/rv))
        yield f'{regime} {tau} {rv:.1f} {frv:.1f} {1-frv/rv:.1%}'
    save(out, 'confirmation', rows)


def capacity(data, out, smoke):
    runs = seeds(8201, 30, smoke)
    labels = ['EXP_upper', 'EXP', 'EXP-A_upper', 'EXP-A', 'SPM', 'RV0.0001', 'RV0.1', 'FRV0.0001', 'FRV0.1']
    grouped = {}
    suboptimal = {}
    for (s, i, name, tau, parameter), row in data.items():
        upper = parameter == 'upper'
        label = name + ('_upper' if upper else '') + tau
        require(math.isclose(float(row['capacity']), float(s)**2) and int(row['T']) == 100000,
                'Unexpected channel or horizon')
        require(0 <= float(row['max_gap']) <= 1.00001e-6, 'Uncertified capacity optimization')
        if name.startswith('EXP'):
            require(math.isclose(float(row['capacity_used']), 1 if upper else float(s)**2),
                    'Incorrect capacity input')
        # Regret is (number of suboptimal actions) * 0.1s. Recover that count
        # to prevent binary summation error at exact decimal rounding boundaries.
        regret = float(row['regret'])
        count = round(regret / (.1 * float(s)))
        require(0 <= count <= 100000 and math.isclose(count * .1 * float(s), regret, abs_tol=1e-8),
                'Unexpected sampled-action regret')
        suboptimal[s, label, i] = count
        grouped[s, label, i] = regret
    grid = ('1', '0.8', '0.5', '0.2', '0.02')
    validate_grid(grouped, grid, labels, runs)
    require(len(grouped) == len(data), 'Duplicate capacity labels')
    yield 'Small capacity, sampled-action pseudo-regret'
    yield 's, capacity, ' + ', '.join(labels)
    rows = []
    for s in grid:
        estimates = {label: Decimal(s) * sum(suboptimal[s, label, i] for i in runs) / (10*len(runs))
                     for label in labels}
        rows.append(dict(s=s, capacity=float(s)**2, **estimates))
        yield f'{s} {float(s)**2:g} ' + ' '.join(format(v, '.2f' if j < 5 else '.3f')
                                                for j, v in enumerate(estimates.values()))
    save(out, 'capacity', rows)
    if not smoke:
        pairs = [grouped['0.02', 'EXP-A', i] - grouped['0.02', 'FRV0.0001', i] for i in runs]
        diff = mean(pairs)
        h = 2.045229642132703 * stdev(pairs) / math.sqrt(len(pairs))  # t(29), 0.975 quantile
        yield f'EXP-A with exact capacity minus FRV at s=0.02, {diff:.2f} [{diff-h:.2f},{diff+h:.2f}]'


def coverage(data, out, smoke):
    runs = seeds(251001, 20, smoke)
    losses = ('deterministic', 'bernoulli')
    probabilities = ('0.4', '0.2', '0.1', '0.05', '0.02', '0')
    checkpoints = ('1', '10', '100', '1000', '3000', '10000', '30000', '100000')
    variants = [('CTsallis-INF', 'FRV', '0.0001'), ('Tsallis-INF', 'RV', ''),
                ('CTsallis-INF', 'RV', '0.0001'), ('CTsallis-INF', 'FRV', '0.1'), ('CTsallis-INF', 'RV', '0.1')]
    require(len(data) == len(runs)*len(losses)*len(probabilities)*len(variants)*len(checkpoints),
            'Coverage row count mismatch')
    rows = []
    yield 'Coverage, cumulative policy pseudo-regret'
    yield 'Loss, r, CT 10000 and 100000, Tsallis-INF 10000 and 100000 (mean +/- SE)'
    for loss, r in product(losses, probabilities):
        cells = []
        for j, (method, baseline, tau) in enumerate(variants):
            def values(t):
                return [data[loss, r, method, baseline, tau, i, t] for i in runs]

            for t in checkpoints:
                for d in values(t):
                    require(0 < float(d['p_suboptimal']) < 1 and 0 <= float(d['max_residual']) <= 1.0001e-10,
                            'Invalid coverage probability or derivative residual')
                    expected = .1 if loss == 'bernoulli' else 1 - float(r)
                    require(float(d['c']) == .7 and math.isclose(float(d['gap']), expected), 'Coverage design')
            start = [float(d['policy_regret']) for d in values('10000')]
            for t in ('10000', '100000'):
                v = [float(d['policy_regret']) for d in values(t)]
                increments = [new-old for old, new in zip(start, v)]
                require(min(increments) >= 0, 'Nonmonotone policy regret')
                se = '' if smoke else stdev(v) / math.sqrt(len(v))
                rows.append(dict(loss=loss, r=r, method=method, baseline=baseline, tau=tau, T=t, n=len(v),
                                 mean=mean(v), se=se, increment_from_10000=mean(increments)))
                if j <= 1:
                    cells.append(f'{mean(v):.2f}' + ('' if smoke else f' +/- {se:.2f}'))
        yield f'{loss} {r} ' + ' | '.join(cells)
    positive = [d for d in rows if d['r'] != '0' and d['method'] == 'CTsallis-INF']
    default = [d for d in positive if d['baseline'] == 'FRV' and d['tau'] == '0.0001']
    yield 'Maximum mean increase over rounds 10001-100000, r > 0'
    yield f"Default FRV {max(d['increment_from_10000'] for d in default):.8g}"
    yield f"All four variants {max(d['increment_from_10000'] for d in positive):.8g}"
    save(out, 'coverage', rows)


def timing(data, checks, out, smoke):
    runs = seeds(10301, 10, smoke)
    designs = ('stationary', 'dirichlet')
    methods = ('EXP', 'SPM', 'direct_FRV', 'general_FRV', 'general_RV')
    validate_grid(data, designs, methods, runs)
    validate_grid(checks, designs, runs)
    horizon = 1000 if smoke else 30000
    rows = []
    yield 'Median microseconds per round'
    yield 'Mechanism, EXP, SPM, direct FRV, reduced FRV, reduced RV'
    for design in designs:
        times = {}
        for method in methods:
            records = [data[design, method, i] for i in runs]
            for r in records:
                require(float(r['tau']) == .0001 and int(r['T']) == horizon and
                        0 <= float(r['max_certificate']) <= 1.00001e-6, 'Timing setup or tolerance')
            times[method] = median(float(r['us_per_round']) for r in records)
            steps = mean(float(r['steps_per_round']) for r in records)
            rows.append(dict(mechanism=design, method=method, n=len(runs), T=horizon,
                             median_us=times[method], mean_steps=steps))
        yield design + ' ' + ' '.join(f'{v:.3f}' for v in times.values())
        gain = 1 - times['general_FRV']/times['direct_FRV']
        yield f"Time reduction {gain:.1%}, mean Newton steps " + ', '.join(
            f"{r['method']} {r['mean_steps']:.3f}" for r in rows
            if r['mechanism'] == design and r['method'].endswith('FRV'))
    save(out, 'timing', rows)
    for r in checks.values():
        require(int(r['T']) == horizon and 0 <= float(r['mean_tv']) <= float(r['max_tv']) <= 1,
                'Invalid total variation log')
        require(all(0 <= float(r[k]) <= 1.00001e-6 for k in ('max_direct_certificate', 'max_general_certificate')),
                'Solver check tolerance')
    max_tv = max(float(r['max_tv']) for r in checks.values())
    yield f'{horizon * len(checks)} matched solver decisions, maximum TV distance {max_tv:.8g}'
    save(out, 'accuracy', [dict(decisions=horizon * len(checks), max_tv=max_tv)])


SCHEMAS = {
    'frv': ('covered tau seed method t', ('sampled', 'below16'), fractional),
    'confirmation': ('regime tau seed', ('hard', 'fractional'), additional),
    'capacity': ('s seed method tau setting', ('regret',), capacity),
    'coverage': ('loss r method baseline tau seed t', ('policy_regret',), coverage),
    'timing': ('mechanism learner seed', (), timing),
}


def summarize(source, out, studies, mode, reference):
    """Use only the selected source to compute the estimates, then compare by key."""
    smoke = mode == 'smoke'
    lines = [{'report': 'Archived observations',
              'smoke': 'One-seed installation check. Do not use these numbers as estimates.',
              'full': 'Fresh simulations'}[mode], '']
    lines.extend(constants(out))
    for study in studies:
        key, metrics, report = SCHEMAS[study]
        data = read(source, study, key)
        lines.append('')
        if study == 'timing':
            lines.extend(report(data, read(source, 'accuracy', 'mechanism seed'), out, smoke))
        else:
            lines.extend(report(data, out, smoke))
        if mode != 'report' and metrics and (reference / f'{study}.csv').is_file():
            original = read(reference, study, key)
            require(data.keys() <= original.keys(), f'Unexpected {study} seed or design')
            for field in metrics:
                errors = [abs(float(r[field]) - float(original[k][field])) for k, r in data.items()]
                n = sum(e > 1e-7 for e in errors)
                lines.append(f'{field} differences > 1e-7 against archive: {n} of {len(data)}, max {max(errors):.6g}')
    text = '\n'.join(lines)
    (out / 'appendix.txt').write_text(text + '\n', encoding='utf-8')
    print(text)

