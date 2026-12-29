// CTsallis-Mediator on a known complete-graph incidence matrix.
#include "smooth.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstdio>

namespace {
constexpr int N=120;
using V=std::array<double,N>;
using Index=std::array<int,N>;
using Adj=std::array<Index,N>;

struct Ref {
    const int n,m; // actions, mediators
    const int degree;
    const double h;
    V p{},G{},cost{},q{},g{},weight{},direction{},column_grad{};
    Adj rows{},cols{};
    Index nr{},nc{};
    std::array<double,N*N> gram{};
    std::array<double,2*N> rhs{};
    double J=0,value=0,fw=0,gap=0,max_gap=0;
    int steps=0, fallbacks=0;
    Ref(int n,int m,const double* M):n(n),m(m),degree(n>m?2:n-1),h(1./degree){
        if(n>N || m>N || n<3 || m<3) throw std::invalid_argument("transpose dimensions");
        for(int z=0;z<m;++z) for(int i=0;i<n;++i) if(M[z*n+i]>0){
            if(std::abs(M[z*n+i]-h)>1e-14) throw std::invalid_argument("unexpected incidence weights");
            rows[z][nr[z]++]=i;
            cols[i][nc[i]++]=z;
        }
        for(int i=0;i<n;++i) if(nc[i]!=degree) throw std::invalid_argument("incidence degree");
        for(int i=0;i<n;++i) p[i]=1./n;
    }
    void costs(int t){
        const double factor=1/(.7*std::sqrt(double(t)));
        double low=1e300;
        for(int i=0;i<n;++i){
            double x=0;
            for(int j=0;j<degree;++j) x+=G[cols[i][j]]*h;
            cost[i]=x;
            low=std::min(low,x);
        }
        for(int i=0;i<n;++i) cost[i]=(cost[i]-low)*factor;
    }
    // Compute normalized value, tangent certificate and Hessian terms. All
    // columns have the same calibration sqrt(degree), constant on simplex.
    bool evaluate(const V& x) {
        J=-std::sqrt(double(degree));
        double linear=0, center=0, low=1e300, maxg=0;
        for(int z=0;z<m;++z){
            double y=0;
            for(int k=0;k<nr[z];++k) y+=x[rows[z][k]]*h;
            if(!(y>0)) return false;
            q[z]=y;
            const double r=std::sqrt(y);
            J+=r;
            column_grad[z]=.5*h/r;
            weight[z]=.5*h*column_grad[z]/y;
        }
        for(int i=0;i<n;++i){
            if(!(x[i]>=0)) return false;
            linear+=cost[i]*x[i];
            double d=cost[i];
            for(int k=0;k<degree;++k) d-=column_grad[cols[i][k]];
            g[i]=d; center+=x[i]*d; low=std::min(low,d);maxg=std::max(maxg,std::abs(d));
        }
        value=linear-J;
        fw=std::max(0.,center-low);
        gap=fw;
        gap+=64*std::numeric_limits<double>::epsilon()*
            (1+maxg+*std::max_element(cost.begin(),cost.begin()+n)+std::sqrt(double(degree)));
        return std::isfinite(gap) && std::isfinite(value);
    }
    bool cholesky(int dim,int count){
        char upper='U'; int info=0;
        dposv_(&upper,&dim,&count,gram.data(),&dim,rhs.data(),&dim,&info);
        return info==0;
    }
    // The tiny diagonal damping changes only the search direction.
    bool active_step(){
        Index active{},loc{};
        int k=0, best=0;
        double lo=1e300, hi=-1e300;
        loc.fill(-1);
        for(int i=0;i<n;++i){
            if(g[i]<g[best]) best=i;
            if(p[i]>0){lo=std::min(lo,g[i]);hi=std::max(hi,g[i]);loc[i]=k; active[k++]=i;}
        }
        if(p[best]==0 && hi-lo<std::max(1e-6,fw*.1)){loc[best]=k;active[k++]=best;}
        V scale{};
        std::fill_n(gram.begin(),k*k,0.);
        for(int z=0;z<m;++z){
            for(int a=0;a<nr[z];++a){
                const int i=loc[rows[z][a]];
                if(i<0)continue;
                for(int b=0;b<=a;++b){
                    const int j=loc[rows[z][b]];
                    if(j>=0) gram[std::max(i,j)*k+std::min(i,j)]+=weight[z];
                }
            }
        }
        for(int i=0;i<k;++i){
            scale[i]=1/std::sqrt(gram[i*k+i]);
            for(int j=0;j<=i;++j) gram[i*k+j]*=scale[i]*scale[j];
            gram[i*k+i]+=1e-10;
            rhs[i]=g[active[i]]*scale[i];rhs[i+k]=scale[i];
        }
        if(!cholesky(k,2))return false;
        double sum=0, den=0;
        for(int i=0;i<k;++i){sum+=scale[i]*rhs[i];den+=scale[i]*rhs[i+k];}
        std::fill_n(direction.begin(),n,0.);
        double slope=0;bool outside=false;
        for(int i=0;i<k;++i){
            int a=active[i];
            direction[a]=scale[i]*(rhs[i+k]*(sum/den)-rhs[i]);
            slope+=g[a]*direction[a];
            outside=outside || (p[a]==0 && direction[a]<0);
        }
        if((slope>=-1e-20 || outside)){
            int away=active[0];
            for(int j=1;j<k;++j)if(g[active[j]]>g[away])away=active[j];
            std::fill_n(direction.begin(),n,0.);
            direction[best]=1; direction[away]-=1;
        }
        return true;
    }
    // Reuse the accepted trial's state on the next iteration.
    bool minimize(){
        if(!evaluate(p)) return false;
        V trial{};
        for(int j=0;j<140;++j){
            if(fw<=5e-7)return true;
            if(!active_step())return false;
            ++steps;
            double alpha=1, slope=0, center=g[std::max_element(p.begin(),p.begin()+n)-p.begin()];
            for(int i=0;i<n;++i){
                if(direction[i]<0)alpha=std::min(alpha,-p[i]/direction[i]);
                slope+=(g[i]-center)*direction[i];
            }
            if(!(alpha>0 && slope<0))return false;
            const double old=value;
            for(int back=0;;++back){
                if(back==50)return false;
                double total=0;
                for(int i=0;i<n;++i){
                    trial[i]=p[i]+alpha*direction[i];
                    if(std::abs(trial[i])<1e-15)trial[i]=0;
                    total+=trial[i];
                }
                for(int i=0;i<n;++i)trial[i]/=total;
                if(evaluate(trial) && value<=old+1e-4*alpha*slope+1e-13){
                    std::copy_n(trial.begin(),n,p.begin());
                    break;
                }
                alpha*=.5;
            }
        }
        return false;
    }
    // Only used if the working-set iteration cannot certify an edge-action
    // Mediator policy. Its attainable q are exactly the simplex with q_i<=1/2.
    bool capped(int t){
        const double scale=1./(.7*std::sqrt(double(t)));
        double a=-scale*(*std::max_element(G.begin(),G.begin()+m)), b=std::sqrt(double(m));
        V mass{};
        for(int j=0;j<100;++j){
            double nu=(a+b)*.5,total=0;
            for(int z=0;z<m;++z){
                const double w=.5/std::max(std::sqrt(.5),G[z]*scale+nu);
                mass[z]=w*w; total+=mass[z];
            }
            if(total>1)a=nu;else b=nu;
        }
        // Opposite points on a unit circle are in different bins of width q_i.
        std::fill_n(p.begin(),n,0.);
        double left=0;
        for(int i=0;i<m;++i){
            double later=left+mass[i];
            for(int j=i+1;j<m;++j){
                double length=std::max(0.,std::min(left+mass[i],later+mass[j]-.5)-std::max(left,later-.5));
                int index=i*(2*m-i-1)/2+(j-i-1);
                p[index]=2*length;
                later+=mass[j];
            }
            left+=mass[i];
        }
        return evaluate(p) && gap<=1e-6;
    }
    bool solve(int t){
        costs(t);
        V retained=p;
        double total=0;
        for(int i=0;i<n;++i){if(p[i]<1e-9)p[i]=0; total+=p[i];}
        for(int i=0;i<n;++i)p[i]/=total;
        if(!evaluate(p))p=retained;
        if(minimize() && gap<=1e-6)return true;
        ++fallbacks;
        if(n>m)return capped(t);
        std::fill_n(p.begin(),n,1./n);
        return minimize() && gap<=1e-6;
    }
};
}

extern "C" int run_transpose(int n,int m,int T,const double* M,
      const double* means,const double* gaps,const double* random,double* out,double* summary){
    try {
    Ref learner(n,m,M);
    double regret=0, policy=0;
    for(int t=1;t<=T;++t,random+=3){
        if(!learner.solve(t)){
            std::fprintf(stderr,"solver error at t=%d fw=%.3g gap=%.3g\n", t,learner.fw,learner.gap);
            return t;
        }
        learner.max_gap=std::max(learner.max_gap,learner.gap);
        double total=0; int a=n-1;
        for(int i=0;i<n;++i){
            if(random[0]>=total)a=i;
            total+=learner.p[i];policy+=learner.p[i]*gaps[i];
        }
        if(!(std::abs(total-1)<1e-9) || !(learner.gap<=1e-6))return t;
        int z=learner.cols[a][learner.degree-1];double cum=0;
        for(int j=0;j<learner.degree;++j){
            cum+=learner.h;
            if(random[1]<cum){z=learner.cols[a][j];break;}
        }
        const double y=double(random[2]<means[z]);
        regret+=gaps[a];
        if(t%1000==0 || t==T)out[(t-1)/1000]=regret;
        const double eta=4/std::sqrt(double(t));
        double low=1e300;
        for(int j=0;j<m;++j){
            double base=learner.q[j]>=eta*eta?.5:0;
            learner.G[j]+=base+(j==z?(y-base)/learner.q[j]:0.);
            low=std::min(low,learner.G[j]);
        }
        for(int j=0;j<m;++j)learner.G[j]-=low;
    }
    summary[0]=regret; summary[1]=policy; summary[2]=learner.max_gap;
    summary[3]=double(learner.steps)/T; summary[4]=learner.fallbacks;
    return 0;
    } catch(const std::exception&) { return -1; }
}
