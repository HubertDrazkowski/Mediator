#include <utility>
#include <algorithm>
// Portable C++17 two-policy stochastic channel. No auxiliary entropy.
#include "grouped.hpp"
#include "ito.hpp"
#include <random>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <string>
#include <stdexcept>
#include <array>
struct Result { double regret=0, policy=0, maxgap=0; };
struct Stream {
    std::mt19937_64 g;
    explicit Stream(uint64_t seed):g(seed){}
    double uniform(){ return (g()>>11)*0x1.0p-53; }
};
Result run(int seed, int T, double s, int method, double tau, double tol, bool coarse) {
    // Method 0 = EXP, 1 = EXP-A (adversarial rate), 2 = SPM, 3 = RV, 4 = FRV.
    const double b=(1-s)/2, c=.7, C=coarse?1.:s*s, logK=std::log(2.);
    const double alpha=std::sqrt(std::exp(1.)*C*(1+std::log(double(T)))/(2*logK));
    const double sigma=c/((1+std::sqrt(tau))*(1+std::sqrt(tau)));
    double beta=alpha,entropy=0.;
    e1::setup(2,2,tau,c,s);
    e1::Grouped ct;
    Ito spm(2,2);
    Stream u(seed);
    e1::Vec L{};
    double p[2];
    Result r;
    for(int t=1;t<=T;++t){
        if(method<=1){
            const double eta=method==0 ? std::min(1.,1/beta) :
                std::min(1.,std::sqrt(logK/(std::exp(1.)*C*t)));
            double lo=std::min(L[0],L[1]);
            for(int i=0;i<2;++i)p[i]=std::exp(-eta*(L[i]-lo));
            double total=p[0]+p[1];
            for(double &x:p){
                x/=total;
                if(x>0)entropy-=x*std::log(x);
            }
            beta+=alpha/std::sqrt(1.+entropy/logK);
        } else if(method==2)spm.solve(L.data(),t,p);
        else {
            auto info=ct.solve(L,t,true,tol);
            p[0]=ct.x[0]; p[1]=ct.x[1];
            r.maxgap=std::max(r.maxgap,info.gap);
        }
        if(!(p[0]>=0 && p[1]>=0 && std::abs(p[0]+p[1]-1)<1e-10))throw std::runtime_error("invalid probabilities");
        int a=u.uniform()>=p[0], z=u.uniform()>=(b+s*(a==0));
        double loss=u.uniform() < (z==0?.45:.55);
        r.regret+=.1*s*a; r.policy+=.1*s*p[1];
        double base[2]={}, q[2]={b+s*p[0],b+s*p[1]};
        if(!(q[z]>0))throw std::runtime_error("zero on sampled mediator");
        if(method>=3){
            for(int i=0;i<2;++i){
                double x=sigma*std::sqrt(t*q[i]);
                base[i]=method==3 ? (t*q[i]>=16 ? .5:0.) :
                    std::min(.25*x,x/(1.+x+std::sqrt(1.+x*x)));
            }
        }
        base[z]+=(loss-base[z])/q[z];
        // M^T base differs from s*base only by a shared scalar.
        for(int i=0;i<2;++i)L[i]+=s*base[i];
    }
    return r;
}
int main(int argc,char**argv){
    const int first=argc>1 ? std::stoi(argv[1]):8201, count=argc>2 ? std::stoi(argv[2]):30, T=argc>3 ? std::stoi(argv[3]):100000;
    const double tol=argc>4 ? std::stod(argv[4]):1e-6;
    if(count<=0 || T<=0 || !(tol>0))return 1;
    constexpr const char* names[]={"EXP","EXP-A","SPM","RV","FRV"};
    std::cout<<"s,capacity,seed,T,method,tau,regret,policy_regret,max_gap,capacity_used,setting\n";
    for(double s: {1.,.8,.5,.2,.02})for(int seed=first;seed<first+count;++seed)
        for(int coarse=0;coarse<=1;++coarse)for(int k=0;k<(coarse?2:7);++k){
            const int method=k<=2?k:3+(k-3)/2;
            const double tau=k==4||k==6?.1:.0001;
            auto r=run(seed,T,s,method,tau,tol,coarse);
            std::cout<<std::setprecision(8)<<s<<","<<s*s<<","<<seed<<","<<T<<","<<names[method]<<",";
            if(k>=3)std::cout<<tau;
            std::cout<<std::setprecision(17)<<","<<r.regret<<","<<r.policy<<","<<r.maxgap<<",";
            if(method<=1)std::cout<<std::setprecision(8)<<(coarse?1.:s*s);
            std::cout<<","<<(coarse?"upper":"original")<<"\n";
        }
}
