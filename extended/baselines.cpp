// Driver for the paper's frozen instances. Row-major arrays are owned by NumPy.
#include "smooth.hpp"

#include "ito.hpp"
#include <vector>
#include <numeric>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <cmath>

using Doubles=std::vector<double>;
static int draw(const double* p,int n,double u){
    double cum=0;
    for(int i=0;i<n-1;i++){cum+=p[i]; if(u<cum)return i;}
    return n-1;
}

static void half_serial(const Doubles &L, int t,double* p,double& nu){
    const int n=L.size();
    double low=0, high=.5*std::sqrt(double(n)), m=*std::min_element(L.begin(),L.end());
    if(nu<=low || nu>=high)nu=high/2;
    double factor=1/(.7*std::sqrt(double(t)));
    for(int j=0;j<160;j++){
        double r=0, d=0;
        for(int i=0;i<n;i++){
            double a=1/((L[i]-m)*factor+nu);
            p[i]=.25*a*a; r+=p[i]; d-=2*p[i]*a;
        }
        if(std::abs(r-1)<=2e-13){ *std::max_element(p,p+n)+=1-r;return;}
        if(r>1)low=nu;else high=nu;
        double b=nu-(r-1)/d;
        nu=(b>low && b<high) ? b : .5*(low+high);
    }
    throw std::runtime_error("half Tsallis root");
}
static double add_numpy(const double* x, int n){
    if(n<8) return std::accumulate(x,x+n,-0.);
    double v[8]; std::copy(x,x+8,v);
    int i=8;
    for(;i+7<n;i+=8)for(int j=0;j<8;j++)v[j]+=x[i+j];
    double r=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
    for(;i<n;i++)r+=x[i];
    return r;
}
static void half_policy(const Doubles &L, int t,double* p,double& nu){
    const int n=L.size();
    if(n>128)throw std::runtime_error("Need recursive sum");
    double c[128],s[128];
    double low=0, high=.5*std::sqrt(double(n)), m=*std::min_element(L.begin(),L.end());
    if(nu<=low || nu>=high)nu=high/2;
    double factor=.7*std::sqrt(double(t));
    for(int i=0;i<n;++i)c[i]=L[i]/factor-m/factor;
    for(int j=0;j<160;j++){
        for(int i=0;i<n;i++){
            double a=.5/(c[i]+nu);
            p[i]=a*a; s[i]=p[i]/(c[i]+nu);
        }
        double r=add_numpy(p,n)-1.,d=-2*add_numpy(s,n);
        if(std::abs(r)<=2e-13){ *std::max_element(p,p+n)-=r;return;}
        if(r>0)low=nu;else high=nu;
        double b=nu-r/d;
        nu=(b>low && b<high) ? b : .5*(low+high);
    }
    throw std::runtime_error("half Tsallis root");
}
// 1 = SPM, 4 = EXP, 5 = Tsallis-INF, 6 = CTsallis-Action, 7 = EXP-RV.
// Reference implementations used two different orders for sums in
// half-Tsallis. Both solve the same KKT system to residual 2e-13.
extern "C" int baseline(int n,int m,int T,int phases,int kind,int serial,int fit,
                   int star, const double* truth,const double* changes,
                   const double* zmeans,const double* gaps,const double* rand,const double* counts,
                   const double* pools,const double* emp,double* out,double* summary,char* err){
    int t=0;
    try {
        const bool it=(kind==1), exp=(kind==4||kind==7);
        Ito ito(n,m);
        Doubles G(m),inc(n),p(n),L(n),q(m),v(m),M(truth,truth+n*m),C(n*m),total(n,0),cdf(n*m);
        for(int i=0;i<n;i++){
            double u=0;
            for(int z=0;z<m;z++){u+=truth[z*n+i];cdf[i*m+z]=u;}
            cdf[i*m+m-1]=1;
        }
        auto refresh=[&](int i){
            double denom=1+total[i];
            for(int z=0;z<m;z++)M[z*n+i]=(C[z*n+i]+1./m)/denom;
        };
        if(fit){
            std::copy(counts,counts+n*m,C.begin());
            for(int i=0;i<n;i++){
                for(int z=0;z<m;z++)total[i]+=C[z*n+i];
                refresh(i);
            }
        }
        auto gamma_rate=[&](){
            double sum=0;
            for(int z=0;z<m;z++)sum+=*std::max_element(M.data()+n*z,M.data()+n*(z+1));
            const double cap=
                std::max(0.,std::min(double(std::min(n,m)-1),sum-1));
            return std::sqrt(std::exp(1.)*cap*(1+std::log(double(T)))/(2*std::log(double(n))));
        };
        double gamma=exp?gamma_rate():0, bet=gamma, ent=0, nu=0;
        double r=0, pr=0;
        int phase=0;
        const double* rng=rand;
        for(t=1;t<=T;t++){
            if(phase+1<phases && t>=changes[phase+1])phase++;
            if(it) {ito.solve(L.data(),t,p.data());}
            else if(exp){
                double eta=1/std::max(bet,1.),lo=*std::min_element(L.begin(),L.end());
                double sum=0,h=0;
                for(int i=0;i<n;i++){double w=eta*(L[i]-lo);p[i]=std::exp(-w);sum+=p[i];h+=p[i]*w;}
                for(auto& pi:p)pi/=sum;
                ent+=std::log(sum)+h/sum;
                bet+=gamma/std::sqrt(1+ent/std::log(double(n)));
            } else if(kind==5||kind==6) {
                if(serial)half_serial(L,t,p.data(),nu);
                else half_policy(L,t,p.data(),nu);
            }
            else throw std::runtime_error("unknown method");
            double mass=0, delta=0;
            for(int i=0;i<n;i++){
                if(p[i]<0)throw std::runtime_error("negative policy");
                mass+=p[i]; delta+=p[i]*gaps[phase*n+i];
            }
            if(!(std::abs(mass-1)<1e-9))throw std::runtime_error("unnormalized policy");
            int a=draw(p.data(),n,rng[0]),z;
            double loss;
            if(star){
                int len=int(pools[a+1]-pools[a]),idx=int(pools[a])+std::min(int(rng[1]*len),len-1);
                z=int(emp[2*idx]);loss=emp[2*idx+1];rng+=2;
            } else{
                auto ptr=cdf.data()+a*m;
                z=int(std::upper_bound(ptr,ptr+m,rng[1])-ptr);
                loss=double(rng[2]<zmeans[phase*m+z]);rng+=3;
            }
            r+=gaps[phase*n+a];pr+=delta;
            if(t%1000==0||t==T){int pos=2*((t-1)/1000);out[pos]=r;out[pos+1]=pr;}
            const double eta=4/std::sqrt(double(t)), cut=(kind==7?16./t:eta*eta);
            if(kind==5 && serial){
                const double lim=(eta/.7)*(eta/.7);
                double bo=p[a]>=lim?.5:0;
                for(int i=0;i<n;i++)if(p[i]>=lim)L[i]+=.5;
                L[a]+=(loss-bo)/p[a];
            }else if(kind==5){
                double e=std::sqrt(32.653061224489804)/std::sqrt(double(t)); const double lim=e*e;
                double bo=p[a]>=lim?.5:0;
                for(int i=0;i<n;i++)if(p[i]>=lim && i!=a)L[i]+=.5;
                L[a]+=bo+(loss-bo)/p[a];
            } else if(it||kind==4){
                double pz=std::inner_product(p.begin(),p.end(),M.data()+z*n,0.);
                if(!(pz>0))throw std::runtime_error("zero sampled mediator");
                const double w=loss/pz;
                for(int i=0;i<n;i++)L[i]+=M[z*n+i]*w;
            } else{
                cblas_dgemv(CblasRowMajor,CblasNoTrans,m,n,1.,M.data(),n,p.data(),1,0.,q.data(),1);
                for(int j=0;j<m;j++)v[j]=q[j]>=cut?.5:0.;
                if(!(q[z]>0))throw std::runtime_error("zero sampled mediator");
                v[z]+=(loss-v[z])/q[z];
                if(kind==6 && !serial && !fit){
                    // Fixed-M stationary and STAR learners accumulate mediator scores.
                    for(int j=0;j<m;j++) G[j]+=v[j];
                    const double low=*std::min_element(G.begin(),G.end());
                    for(double &x:G)x-=low;
                    cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M.data(),n,G.data(),1,0.,L.data(),1);
                }else if(kind==6 && !serial){
                    cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M.data(),n,v.data(),1,0.,inc.data(),1);
                    for(int i=0;i<n;i++)L[i]+=inc[i];
                }else cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M.data(),n,v.data(),1,1.,L.data(),1);
            }
            if(!serial && (kind==5||(kind==6 && fit))){double mn=*std::min_element(L.begin(),L.end());for(double &v:L)v-=mn;}
            if(fit){C[z*n+a]++;total[a]++;refresh(a);if(exp)gamma=gamma_rate();}
        }
        summary[0]=r;summary[1]=pr;
        return 0;
    } catch (const std::exception& e){std::snprintf(err,240,"%s",e.what());return std::max(t,1);}
}

