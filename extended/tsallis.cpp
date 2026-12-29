// Pre-round fit and realized history for each policy, true M for sampling and regret.
#include "smooth.hpp"
#include <cstdio>
using Vec = std::vector<double>;
extern "C" int tsallis(int n,int m,int T,int phases,int star,int fractional,double tau,double c,
                   const double* truth,const double* changes,const double* means,const double* gaps,
                   const double* rng,const double* counts,double* summary,int* path,double* trace,char* err){
    int t=0;
    try {
        Smooth smooth(n,m,tau,c,false,true);
        Vec p(n),L(n),q(m),v(m),M(truth,truth+n*m),C(n*m),total(n,0),cdf(n*m);
        if(counts)std::copy_n(counts,n*m,C.begin());
        auto refresh=[&](int i){
            const double denom=1+total[i];
            for(int z=0;z<m;z++)M[z*n+i]=(C[z*n+i]+1./m)/denom;
        };
        for(int i=0;i<n;i++){
            double u=0;
            for(int z=0;z<m;z++){
                total[i]+=C[z*n+i];
                u+=truth[z*n+i];cdf[i*m+z]=u;
            }
            cdf[i*m+m-1]=1;
            if(counts)refresh(i);
        }
        const double den=1.+std::sqrt(tau);
        const double sigma0=c/(den*den);
        double reg=0, policy=0, maxgap=0, steps=0;
        int phase=0;
        for(t=1;t<=T;t++){
            if(phase+1<phases && t>=changes[phase+1])phase++;
            smooth.solve(M.data(),L.data(),t,p.data());
            if(trace)std::copy_n(p.begin(),n,trace+(t-1)*n);
            maxgap=std::max(maxgap,smooth.gap);
            steps+=smooth.steps;
            double mass=0,delta=0;
            for(int i=0;i<n;i++){
                if(!(p[i]>0))throw std::runtime_error("nonpositive policy");
                mass+=p[i]; delta+=p[i]*gaps[phase*n+i];
            }
            if(!(std::abs(mass-1)<1e-9))throw std::runtime_error("unnormalized policy");
            int a=0;
            for(double cum=p[0];a<n-1 && rng[0]>=cum;){++a;cum+=p[a];}
            int z;double Y;
            if(star){
                int first=int(means[a]), size=int(means[a+1])-first;
                int idx=first+std::min(int(rng[1]*size),size-1);
                z=int(means[n+1+2*idx]);Y=means[n+1+2*idx+1];rng+=2;
            }else{
                auto ptr=cdf.data()+a*m;
                z=int(std::upper_bound(ptr,ptr+m,rng[1])-ptr);
                Y=double(rng[2]<means[phase*m+z]);rng+=3;
            }
            path[2*(t-1)]=a; path[2*(t-1)+1]=z;
            reg+=gaps[phase*n+a];policy+=delta;
            cblas_dgemv(CblasRowMajor,CblasNoTrans,m,n,1.,M.data(),n,p.data(),1,0.,q.data(),1);
            if(fractional){
                for(int j=0;j<m;j++){
                    const double s=sigma0*std::sqrt(t*q[j]);
                    v[j]=std::min(s/(1.+s+std::sqrt(1.+s*s)),.25*s);
                }
            }else{
                const double eta=4/std::sqrt(double(t)),cut=eta*eta;
                for(int j=0;j<m;j++)v[j]=q[j]>=cut?.5:0.;
            }
            if(!(q[z]>0))throw std::runtime_error("impossible sample");
            v[z]+=(Y-v[z])/q[z];
            cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M.data(),n,v.data(),1,1.,L.data(),1);
            if(counts){ C[z*n+a]++; total[a]++; refresh(a); }
        }
        summary[0]=reg;summary[1]=policy;summary[2]=maxgap;summary[3]=steps/T;
        return 0;
    } catch (const std::exception& e){std::snprintf(err,240,"%s",e.what());return std::max(t,1);}
}
