// Per-learner state. The Python runner owns the observations, M and cumulative L.
#include "smooth.hpp"
#include "grouped.hpp"
#include "ito.hpp"
#include <memory>
#include <numeric>
#include <cstdio>

namespace {
enum Method { RV, FRV, SPM };
struct State {
    const int n, m;
    const Method method;
    const double tau, c, sigma;
    const bool grouped;
    std::unique_ptr<Smooth> dense;
    std::unique_ptr<e1::Grouped> structure;
    std::unique_ptr<Ito> spm;
    std::vector<double> q, v;

    State(int n, int m, int kind, double tau, double c, bool grouped):
        n(n), m(m), method(static_cast<Method>(kind)), tau(tau), c(c),
        sigma(c / ((1+std::sqrt(tau))*(1+std::sqrt(tau)))), grouped(grouped), q(m), v(m) {
        if (method==SPM) spm=std::make_unique<Ito>(n,m);
        else if (grouped) {
            e1::setup(n,m,tau,c);
            structure=std::make_unique<e1::Grouped>();
        } else dense=std::make_unique<Smooth>(n,m,tau,c);
    }

    void probabilities(const double* M, const double* L, int t, double* p, double* stats) {
        if (spm) {
            spm->solve(L,t,p);
            stats[0]=spm->last_gap(); stats[1]=spm->last_iterations();
            stats[2]=0; stats[3]=spm->beta();
        } else if (grouped) {
            // The thread can interleave instances of different shapes.
            e1::setup(n,m,tau,c);
            e1::Vec costs{};
            std::copy_n(L,m,costs.begin());
            auto info=structure->solve(costs,t);
            for (int i=0;i<n;++i) p[i]=structure->x[i%m]/e1::count(i%m);
            stats[0]=info.gap; stats[1]=info.steps; stats[2]=info.trials-info.steps;
        } else {
            dense->solve(M,L,t,p);
            stats[0]=dense->gap; stats[1]=dense->steps; stats[2]=dense->backtracks;
        }
    }

    double baseline(double mass, int t) const {
        if (method==RV) {
            const double eta=4/std::sqrt(double(t));
            return mass >= eta*eta ? .5 : 0.;
        }
        const double s=sigma*std::sqrt(t*mass);
        return std::min(.25*s, s/(1+s+std::sqrt(1+s*s)));
    }

    void update(const double* M, double* L, int t, const double* p, int z, double loss) {
        if (grouped) {
            // M = .3/m + .7 1[z=i mod m]. The uniform share of M^T v
            // contributes a common scalar. Keep all original scores and labels.
            const double b=.3/m;
            for (int j=0;j<m;++j) {
                if (method==SPM && j!=z) continue;
                double mass=b;
                for (int i=j;i<n;i+=m) mass+=.7*p[i];
                const double base=method==SPM ? 0. : baseline(mass,t);
                if (method==FRV || (method==RV && !baseline(b,t) && base)) {
                    for (int i=j;i<n;i+=m) L[i]+=.7*base;
                }
                if (j==z) for (int i=j;i<n;i+=m) L[i]+=.7*(loss-base)/mass;
            }
        } else if (method==SPM) {
            const double mass=std::inner_product(p,p+n,M+z*n,0.);
            if (!(mass>0)) throw std::runtime_error("Unreachable observation");
            const double a=loss/mass;
            for (int i=0;i<n;++i) L[i]+=M[z*n+i]*a;
        } else {
            cblas_dgemv(CblasRowMajor,CblasNoTrans,m,n,1.,M,n,p,1,0.,q.data(),1);
            if (!(q[z]>0)) throw std::runtime_error("Unreachable observation");
            for (int j=0;j<m;++j) v[j]=baseline(q[j],t);
            v[z]+=(loss-v[z])/q[z];
            cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M,n,v.data(),1,1.,L,1);
        }
    }
};
}
extern "C" void* ct_create(int n,int m,int kind,double tau,double c,int grouped,char* err) {
    try { return new State(n,m,kind,tau,c,grouped); }
    catch (const std::exception& e) { std::snprintf(err,256,"%s",e.what());return nullptr; }
}
extern "C" int ct_step(void* ctx,const double* M,double* L,int t,double* p,
                       int z,double loss,double* stats,char* err) {
    try {
        State& state=*static_cast<State*>(ctx);
        if (z<0) state.probabilities(M,L,t,p,stats);
        else state.update(M,L,t,p,z,loss);
        return 0;
    } catch (const std::exception& e) { std::snprintf(err,256,"%s",e.what());return 1; }
}
extern "C" void ct_free(void* ctx) { delete static_cast<State*>(ctx); }

#include "paper_steps.hpp"
