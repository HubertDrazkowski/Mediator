// Per-round versions of the E1 solvers used for the random piecewise
// schedules and the fitted mediator ablation. The Python runner supplies
// the pre-round matrix, draws observations and owns all counts.
#pragma once
#include "../../../../extended/online_mediator.cpp"
#include "../../../../extended/baselines.cpp"

namespace {
enum class Series { Bandit, Action, Mediator, Fitted };
struct PaperStep {
    int n,m;
    Series kind;
    double nu=0, b;
    std::vector<double> L,v;
    std::unique_ptr<OnlineMediator> fit;

    PaperStep(int n, int m, int kind):
        n(n),m(m),kind(static_cast<Series>(kind)),b(.3/m),L(n),v(m) {
        if(this->kind==Series::Fitted) {
            std::vector<double> initial(n*m);
            fit=std::make_unique<OnlineMediator>(n,m,initial.data());
        }
    }

    // M[z,i]=b+0.7*1[z=i mod m]. All columns have identical entropy.
    // In grouped coordinates x[z]=sum_{i mod m=z} p[i], the KKT system
    // reduces to a scalar root. Split x uniformly over the original labels.
    void grouped_mediator(int t,double* p) {
        const int Z=std::min(n,m);
        const double s=.7, d=.7*s/2;
        const double low=*std::min_element(L.begin(),L.begin()+Z);
        std::vector<double> cost(Z),x(Z);
        for(int i=0;i<Z;++i) cost[i]=(L[i]-low)/std::sqrt(double(t));
        double lo=d/std::sqrt(b+s),hi=d/std::sqrt(b+s/Z);
        nu=std::clamp(nu,lo,hi);
        for(int k=0;k<100;++k) {
            double sum=0,deriv=0;
            for(int i=0;i<Z;++i){
                const double r=d/(cost[i]+nu),q=r*r;
                x[i]=std::max(0.,(q-b)/s);
                sum+=x[i];
                if(q>b) deriv-=2*q/(s*(cost[i]+nu));
            }
            if(std::abs(sum-1)<1e-12){
                *std::max_element(x.begin(),x.end())+=1-sum;
                double center=0, smallest=std::numeric_limits<double>::infinity();
                for(int i=0;i<Z;++i){
                    const double g=cost[i]-d/std::sqrt(b+s*x[i]);
                    center+=g*x[i]; smallest=std::min(smallest,g);
                }
                if(center-smallest>1e-8) throw std::runtime_error("mediator gap");
                for(int i=0;i<n;++i)p[i]=x[i%m]/(1+(n-1-i%m)/m);
                return;
            }
            if(sum>1)lo=nu;else hi=nu;
            const double trial=nu-(sum-1)/deriv;
            nu=trial>lo && trial<hi ? trial : .5*(lo+hi);
        }
        throw std::runtime_error("mediator scalar iteration limit");
    }

    void probabilities(const double* M,int t,double* p) {
        if(fit) {
            std::copy_n(M,n*m,fit->M.begin());
            std::fill(fit->h.begin(),fit->h.end(),0.);
            for(int z=0;z<m;++z) for(int i=0;i<n;++i)
                fit->h[i]+=std::sqrt(M[z*n+i]);
            fit->solve(L,t);
            std::copy_n(fit->p.begin(),n,p);
        } else if (kind==Series::Mediator) grouped_mediator(t,p);
        else half_serial(L,t,p,nu);
    }

    void update(int t,const double* p,int a,int z,double loss) {
        const double eta=4/std::sqrt(double(t)),cut=eta*eta;
        if(fit){
            for(int j=0;j<m;++j)v[j]=fit->q[j]>=cut?.5:0.;
            v[z]+=(loss-v[z])/fit->q[z];
            cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,fit->M.data(),n,
                        v.data(),1,1.,L.data(),1);
            const double lo=*std::min_element(L.begin(),L.end());
            for(auto& x:L)x-=lo;
        }else if(kind==Series::Bandit){
            const double lim=(eta/.7)*(eta/.7);
            double bo=p[a]>=lim?.5:0;
            for(int i=0;i<n;i++)if(p[i]>=lim)L[i]+=.5;
            L[a]+=(loss-bo)/p[a];
        }else{
            // The common uniform component adds an action-independent offset.
            double qz=b;
            for(int i=z;i<n;i+=m)qz+=.7*p[i];
            if(b<cut) {
                for(int i=0;i<std::min(n,m);i++){
                    double qi=b;
                    for(int j=i;j<n;j+=m)qi+=.7*p[j];
                    if(qi>=cut)for(int j=i;j<n;j+=m)L[j]+=.35;
                }
            }
            double inc=.7*(loss-((qz>=cut)?.5:0.))/qz;
            for(int j=z;j<n;j+=m)L[j]+=inc;
        }
    }
};
}
extern "C" void* paper_new(int n,int m,int kind,char* err) {
    try {return new PaperStep(n,m,kind);}
    catch(const std::exception& e){std::snprintf(err,256,"%s",e.what());return nullptr;}
}
extern "C" int paper_step(void* ctx, const double* M,int t,double* p,
                          int a,int z,double loss,char* err) {
    try {
        auto& solver=*static_cast<PaperStep*>(ctx);
        if(z<0) solver.probabilities(M,t,p);
        else solver.update(t,p,a,z,loss);
        return 0;
    } catch(const std::exception& e) {std::snprintf(err,256,"%s",e.what());return 1;}
}
extern "C" void paper_free(void* ctx) {delete static_cast<PaperStep*>(ctx);}
