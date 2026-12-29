// Fixed-M centered mediator ablation.
#include "smooth.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <numeric>
#include <vector>

using V=std::vector<double>;
struct KnownMediator {
    int n,m;
    const double *M;
    double gap=0,common=0,worst=0;
    int pivot=0,steps=0,falls=0;
    V p,cost,h,q,g,zfactor,d,trial,dq,gram,rhs,scale,K;
    std::vector<int> active;
    KnownMediator(int n,int m,const double*M):
        n(n),m(m),M(M),p(n,1./n),cost(n),h(n),q(m),
        g(n),zfactor(m),d(n),trial(n),dq(m),gram(n*n),rhs(2*n),scale(n),K(m*n) {
        for(int z=0;z<m;++z) for(int i=0;i<n;++i) h[i]+=std::sqrt(M[z*n+i]);
        active.reserve(n);
    }
    void forward(const V &x,V &y){
        cblas_dgemv(CblasRowMajor,CblasNoTrans,m,n,1.,M,n,x.data(),1,0.,y.data(),1);
    }
    bool evaluate(){
        forward(p,q);
        for(int z=0;z<m;++z){
            if(!(q[z]>0)) return false;
            zfactor[z]=.5/std::sqrt(q[z]);
        }
        cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M,n,zfactor.data(),1,0.,g.data(),1);
        double lo=1e300,hi=0;
        common=0;
        for(int i=0;i<n;++i) {
            if(p[i]<0)return false;
            g[i]=cost[i]-g[i];
            if(g[i]<lo){lo=g[i];pivot=i;}
            hi=std::max(hi,std::abs(g[i])+cost[i]);
            common+=p[i]*g[i];
        }
        gap=common-lo+2e-14*(1+hi);
        return std::isfinite(gap);
    }
    bool direction(){
        active.clear(); double high=-1e300,low=1e300;int away=-1;
        for(int i=0;i<n;++i) if(p[i]>0){
            active.push_back(i); if(g[i]>high){high=g[i];away=i;} low=std::min(low,g[i]);
        }
        if(!p[pivot] && (high-low<std::max(1e-6,gap*.2) || low-common>-1e-10))active.push_back(pivot);
        int k=int(active.size()), nr=2, info=0;
        for(int z=0;z<m;++z) {
            const double w=std::sqrt(.5*zfactor[z]/q[z]); const double* row=M+z*n;
            for(int j=0;j<k;++j) K[z*k+j]=row[active[j]]*w;
        }
        cblas_dsyrk(CblasColMajor,CblasUpper,CblasNoTrans,k,m,1.,K.data(),k,0.,gram.data(),k);
        for(int j=0;j<k;++j) {
            scale[j]=1/std::sqrt(std::max(1.e-300,gram[j*k+j]));
            for(int i=0;i<=j;++i) gram[j*k+i]*=scale[j]*scale[i];
            // Damping applies only to the direction, never the objective or its certificate.
            gram[j*k+j]+=1e-10;
            rhs[j]=scale[j]*(common-g[active[j]]);
            rhs[k+j]=scale[j];
        }
        char upper='U';
        dposv_(&upper,&k,&nr,gram.data(),&k,rhs.data(),&k,&info);
        if(info!=0)return false;
        double a=0,b=0;
        for(int i=0;i<k;++i){
            a+=scale[i]*rhs[i]; b+=scale[i]*rhs[k+i];
        }
        std::fill(d.begin(),d.end(),0.);
        bool bad=false;
        for(int i=0;i<k;++i){
            int j=active[i];
            d[j]=scale[i]*(rhs[i]-a/b*rhs[k+i]);
            if(!p[j] && d[j]<0)bad=true;
        }
        if(bad || std::inner_product(g.begin(),g.end(),d.begin(),0.)>=-1e-22){
            std::fill(d.begin(),d.end(),0.); d[pivot]=1.;d[away]-=1.;
        }
        return true;
    }
    bool advance(){
        double slope=0, limit=1e300;
        for(int i=0;i<n;++i){
            if(d[i]<0)limit=std::min(limit,-p[i]/d[i]);
            slope+=d[i]*(g[i]-common);
        }
        double step=std::min(1.,limit);
        if(!(step>0))return false;
        forward(d,dq);
        for(int back=0;back<50;++back){
            double rem=0, mass=0;
            bool valid=true;
            for(int i=0;i<n;++i) {
                double y=p[i]+step*d[i];
                if(d[i]<0 && step>=(-p[i]/d[i])*(1-2e-14))y=0;
                if(y<0){valid=false;break;}
                trial[i]=y;mass+=y;
            }
            bool edge=step>=limit*(1.-2e-14);
            if(edge && valid)forward(trial,zfactor);
            for(int z=0;z<m && valid;++z){
                double y=edge?zfactor[z]:q[z]+step*dq[z];
                if(!(y>0)) {valid=false;break;}
                double a=std::sqrt(q[z]),u=std::sqrt(y)-a;
                rem+=.5*u*u/a;
            }
            if(valid && std::isfinite(mass) && mass>0 && rem+.9999*step*slope<=1e-13){
                for(int i=0;i<n;++i)p[i]=trial[i]/mass;
                return true;
            }
            step*=.5;
        }
        return false;
    }
    bool iterate(int count){
        for(int k=0;k<count;++k){
            if(!evaluate())return false;
            if(gap<=5e-7)return true;
            ++steps;
            if(!direction() || !advance())return false;
        }
        return false;
    }
    void solve(const V &L,int t) {
        const double lo=*std::min_element(L.begin(),L.end()), norm=1/(.7*std::sqrt(double(t)));
        // Solve min <L / (.7 sqrt(t)) + h, p> - sum_z sqrt((Mp)_z).
        for(int i=0;i<n;++i)cost[i]=(L[i]-lo)*norm+h[i];
        if(!iterate(100)){
            ++falls;
            std::fill(p.begin(),p.end(),1./n);
            if(!iterate(1500))throw std::runtime_error("uncertified solve");
        }
        worst=std::max(worst,gap);
    }
};
extern "C" int runref(int n,int m,int T,int phases,int star,const double* M,const double* changes,
                       const double* means,const double* gaps,const double* rng,const double* offsets,
                       const double* rows,double* trace,double* out,char* err){
    int t=0;
    KnownMediator solver(n,m,M);
    V L(n),G(m),cdf(n*m);
    for(int i=0;i<n;++i){
        double cum=0;
        for(int z=0;z<m;++z){cum+=M[z*n+i];cdf[i*m+z]=cum;}
        cdf[i*m+m-1]=1;
    }
    int phase=0;
    try{
        for(t=1;t<=T;++t){
            if(phase+1<phases && t>=changes[phase+1])++phase;
            cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M,n,G.data(),1,0.,L.data(),1);
            solver.solve(L,t);
            auto &p=solver.p;
            if(trace)std::copy(p.begin(),p.end(),trace+(t-1)*n);
            double cum=0; int a=n-1;
            for(int i=0;i<n;++i){
                cum+=p[i];
                if(rng[0]<cum){a=i;break;}
            }
            int z;
            double loss;
            if(star){
                int len=int(offsets[a+1]-offsets[a]);
                int i=int(offsets[a])+std::min(len-1,int(len*rng[1]));
                z=int(rows[2*i]);loss=rows[2*i+1];rng+=2;
            }else{
                auto ptr=cdf.data()+a*m;
                z=int(std::upper_bound(ptr,ptr+m,rng[1])-ptr);
                loss=double(rng[2]<means[phase*m+z]);rng+=3;
            }
            out[0]+=gaps[phase*n+a];
            out[1]+=std::inner_product(p.begin(),p.end(),gaps+phase*n,0.);
            const double eta=4/std::sqrt(double(t)), cut=eta*eta;
            for(int j=0;j<m;++j) if(solver.q[j]>=cut)G[j]+=.5;
            G[z]+=(loss-(solver.q[z]>=cut?.5:0.))/solver.q[z];
            out[2]=solver.worst;out[3]=solver.steps;out[4]=solver.falls;
        }
        return 0;
    } catch(const std::exception& e){
        std::snprintf(err,255,"%s: gap=%.9g",e.what(),solver.gap);
        return t;
    }
}
