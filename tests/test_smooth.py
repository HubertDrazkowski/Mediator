"""Regression tests independent of archived trajectories or experimental data."""
import math
import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from replication.algorithms import instantiate, resolved_parameters
from replication.algorithms.registry import resolve_spec
from replication.algorithms.smooth import baseline, IDS, shared_identity
from replication.algorithms.solvers.native import binary
from replication.algorithms.solvers.smoothed import Smooth, smooth_min, projected_newton
from replication.configuration import selected_specs


def learner(algorithm, M, engine='numpy', online=False):
    spec = resolve_spec(algorithm)
    spec['engine'] = engine
    return instantiate(spec, M, 1000, np.random.default_rng(42), online=online)


def e1(k, z):
    return .3/z + .7*(np.arange(k)[None,:] % z == np.arange(z)[:,None])


def objective(M, L, p, t, tau):
    # Independent evaluation, including all K action coordinates.
    a = np.sqrt(p).sum()-1
    b = np.sqrt(M @ p).sum() - np.sqrt(M).sum(axis=0) @ p + 1/t
    x, y = np.sqrt([max(0.,a),b])
    f = (2*x*y/(x+y+np.sqrt((x-y)**2+4*tau*x*y)))**2
    return L @ p/np.sqrt(t) - .7*f


class Geometry(unittest.TestCase):
    def test_derivatives_and_branch_crossing(self):
        for tau in [.0001,.1]:
            for a,b in [(1.,1.), (.1,2.), (3.,.5)]:
                f,fa,fb,eta = smooth_min(a,b,tau)
                self.assertAlmostEqual(a*fa + b*fb, f, places=12)
                self.assertGreater(eta,0.)
                self.assertLess(f,min(a,b))
                h = 1e-6
                l,r = smooth_min(a-h,b,tau),smooth_min(a+h,b,tau)
                self.assertAlmostEqual(fa, (r[0]-l[0])/(2*h), places=8)
                self.assertAlmostEqual(eta, -a*a*(r[1]-l[1])/(2*h), places=7)
            self.assertAlmostEqual(smooth_min(1,1,tau)[0], (1+math.sqrt(tau))**(-2))

    def test_direct_and_woodbury_match_constrained_kkt(self):
        rng=np.random.default_rng(5)
        for k,r in [(3,6),(15,4)]:
            v = np.exp(rng.normal(size=k))
            G = rng.normal(size=(r,k))
            g = rng.normal(size=k)
            H = np.diag(v**(-2)) + G.T@G
            KKT = np.block([[H,np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]])
            expected = np.linalg.solve(KKT,np.r_[-g,0])[:-1]
            np.testing.assert_allclose(projected_newton(g,v,G),expected,atol=1e-12)

    def test_multiplicity_retains_full_action_entropy(self):
        M=e1(5,2)
        self.assertTrue(shared_identity(M))
        unequal = M.copy()
        unequal[:,0] += [1e-12,-1e-12]
        self.assertFalse(shared_identity(unequal))
        L=np.array([.01,.10,.01,.10,.01])
        for tau in [.0001,.1]:
            def split(x):
                return np.array([x/3,(1-x)/2,x/3,(1-x)/2,x/3])
            f=lambda p: objective(M,L,p,2,tau)
            expected=minimize_scalar(lambda x:f(split(x)),bounds=(0.,1.),method='bounded').fun
            for grouped in [True,False]:
                p,stats = Smooth(M,tau,.7,grouped).solve(L,2)
                np.testing.assert_allclose(p,split(p[::2].sum()),atol=1e-9)
                self.assertLessEqual(stats[0],1e-6)
                self.assertLessEqual(f(p)-expected,stats[0]+1e-10)

    def test_centered_mediator_on_unequal_entropy_columns(self):
        # Raw mediator entropy has a maximum at p[0]=0. Jensen's gap is
        # zero at both vertices and strictly positive in the interior.
        M=np.array([[1.,.5],[0.,.5]])
        def negative_J(x):
            p=np.array([x,1-x])
            return np.sqrt(M).sum(axis=0)@p-np.sqrt(M@p).sum()
        optimum=minimize_scalar(negative_J,bounds=(0,1),method='bounded').fun
        for online in (False,True):
            obj=instantiate('CTsallis-Mediator',M,100,np.random.default_rng(0),online=online)
            p=obj.probabilities(1)
            self.assertLessEqual(negative_J(p[0])-optimum,1e-6)
            self.assertEqual(resolved_parameters('CTsallis-Mediator',obj)['regularizer'],'J_M')
            if online:
                obj.update(1,0,0,0.,p)
                obj.update_mechanism(M[:,::-1])
                p=obj.probabilities(2)
                self.assertLessEqual(negative_J(p[1])-optimum,1e-6)


class Updates(unittest.TestCase):
    def test_parameters_and_aliases(self):
        self.assertEqual(resolve_spec('CTsallis-INF')['id'],'frv_0.0001')
        self.assertEqual(resolve_spec('SPM')['id'],'Ito')
        self.assertEqual(resolve_spec('EXP-RV')['id'],'EXP4MF-RV')
        cfg={'algorithms':['frv_0.1'],'algorithm_overrides':{'frv_0.1':{'engine':'numpy'}}}
        spec=selected_specs(cfg)[0]
        self.assertEqual((spec['engine'],spec['c'],spec['tau']),('numpy',.7,.1))
        cfg['algorithm_overrides']['frv_0.1']={'rho':.015}
        with self.assertRaises(ValueError):
            selected_specs(cfg)

    def test_baselines_and_unbiased_lift(self):
        M=np.array([[.7,.4],[.29,.5],[.01,.1]])
        q=M@np.array([.6,.4])
        loss=np.array([.2,.7,.5])
        np.testing.assert_allclose(baseline(q,100,.1,.7,'rv'),[.5,.5,0.])
        for tau in [.1,.0001]:
            for estimator in ('rv','frv'):
                v=baseline(q,100,tau,.7,estimator)
                if estimator=='frv':
                    s=.7*np.sqrt(100*q)/(1+np.sqrt(tau))**2
                    np.testing.assert_allclose(v,np.minimum(s/4,s/(1+s+np.sqrt(1+s*s))))
                estimates=v+np.eye(3)*((loss-v)/q)
                np.testing.assert_allclose(q@estimates@M, loss@M,atol=1e-15)

    def test_online_updates_retain_pre_round_action_estimates(self):
        M=np.array([[.7,.4],[.29,.5],[.01,.1]])
        for algorithm in IDS:
            model=learner(algorithm,M,online=True)
            p=model.probabilities(1)
            with self.assertRaises(ValueError):
                model.update_mechanism(M)
            model.update(1,1,1,.6,p)
            q=M@p
            v=np.zeros(3) if model.spm else baseline(q,1,model.tau,.7,model.estimator)
            v[1]+=(.6-v[1])/q[1]
            model.update_mechanism(M[:,::-1])
            model.probabilities(2)
            np.testing.assert_allclose(model.L,M.T@v,atol=1e-14)
            self.assertEqual(model.diagnostics()['online_mechanism_updates'],1)

    def test_ito_rule_two(self):
        obj=learner('Ito',e1(5,3))
        p=obj.probabilities(1)
        np.testing.assert_allclose(p,np.full(5,.2))
        d=.25/np.log(5)
        beta=8*5/d
        bar=32*3/(d*d*beta)
        h=(np.sum(p**(1-d))-1)/(1-d)
        z=3*.2**d/d
        self.assertAlmostEqual(obj.parameters()['beta_bar'],bar)
        self.assertAlmostEqual(obj.diagnostics()['next_beta'],beta+z/(beta*h))

    @unittest.skipUnless(binary().is_file(),'Optional native library unavailable')
    def test_native_and_numpy_replay(self):
        rng=np.random.default_rng(100)
        for M in [e1(9,4),rng.dirichlet(np.ones(6),3).T,rng.dirichlet(np.ones(3),9).T]:
            for algorithm in IDS:
                solvers=[learner(algorithm,M,engine) for engine in ('numpy','native')]
                for t in range(1,101):
                    p,r=[obj.probabilities(t) for obj in solvers]
                    np.testing.assert_allclose(p,r,atol=2e-6)
                    a=rng.choice(len(p),p=p)
                    z=rng.choice(len(M),p=M[:,a])
                    for obj,policy in zip(solvers,[p,r]):
                        obj.update(t,a,z,float(t%2),policy)
                    np.testing.assert_allclose(solvers[0].L,solvers[1].L,atol=1e-4)
