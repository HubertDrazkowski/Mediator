#include <utility>
// Two-action unweighted Causal Tsallis-INF. M=[(1,0),(.5,.5)].
// C++17: c++ -O3 -std=c++17 -pthread frv.cpp -o frv
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <random>
#include <stdexcept>
using namespace std;
constexpr double c=.7, k=.70710678118654752440, entropy=2*k-1;
struct State {
    double p=.5, a=.5, score=0, maxerr=0;
    double sampled=0,policy=0,below=0,at=0, lowmass=0, logbelow=0, logweight=0;
    int maxit=0;
    // p = mass on the randomized second action; a=1-p, stored separately
    // to retain precision near the endpoints. target = (L_2-L_1)/(c sqrt(t)).
    void solve(double shift,double target,double tau,double tol) {
        double pl=0,pr=1,al=1,ar=0;
        for(int i=1;i<=180;++i) {
            double u=sqrt(p),v=sqrt(a),z=sqrt(.5*p),w=sqrt(1-.5*p);
            double A=2*u*v/(u+v+1);
            double J=z*a/(1+u)+p*a*(1-k)*(1-k)/(w+a+k*p);
            double B=J+shift;
            double da=.5/u-.5/v, db=.25/z-.25/w-entropy;
            double r=sqrt(A/B), d=sqrt((r-1)*(r-1)+4*tau*r);
            double f=2*r/(1+r+d), h=B*f*f;
            double H=.5*(1-(r-1)/d), la=da/A, lb=db/B;
            double g=h*(H*la+(1-H)*lb)-target;
            if (abs(g)<=tol) {
                maxerr=max(maxerr,c*abs(g)); maxit=max(maxit,i);
                return;
            }
            double d2a=-.25*(1/(u*p)+1/(v*a)), d2b=-.0625*(1/(z*z*z)+1/(w*w*w));
            double d2=h*(H*d2a/A+(1-H)*d2b/B-
                        (H*(1-H)+tau*r*(1+r)/(2*d*d*d))*(la-lb)*(la-lb));
            if(!(d2<0 && isfinite(g))) throw runtime_error("invalid derivative");
            double step=-g/d2;
            step=max(-.9*p,min(step,.9*a));
            if(g>0){pl=p;al=a;}else{pr=p;ar=a;}
            double np=p+step,na=a-step;
            if((np<=.5 && (np<=pl || np>=pr))||(na<.5 && (na>=al || na<=ar))){
                np=(pl+pr)*.5;na=(al+ar)*.5;
            }
            if(np<=.5){p=np;a=1-p;}else{a=na;p=1-a;}
            if(i==180) cerr<<"at p="<<p<<" a="<<a<<" target="<<target<<" t="<<1/shift<<" g="<<g<<"\n";
        }
        throw runtime_error("Newton iteration cap");
    }
};
double base(double tq,int alg,double sigma){
    if(alg==0) return tq>=16?.5:0.;
    const double s=sigma*sqrt(tq);
    return min(.25*s,s/(1+s+sqrt(1+s*s)));
}
struct U {double a,z,y;};
const char* methods[]={"RV","FRV"};
string trial(uint64_t seed,int T,double gap,double tol) {
    mt19937_64 gen(seed);
    auto U01=[&](){return (gen()>>11)*0x1.0p-53;};
    vector<U> stream(T);
    for(auto &u:stream)u={U01(),U01(),U01()};
    ostringstream res;
    res<<setprecision(15);
    for(int covered:{0,1}) for(double tau:{.0001,.1}) {
        const double mu=.5+(covered?-gap:gap),sigma=c/pow(1+sqrt(tau),2);
        array<State,2> path;
        for(int t=1;t<=T;t++){
            auto u=stream[t-1];
            double shift=1./t,scale=1./(c*sqrt(t));
            for(int alg=0;alg<2;alg++) {
                State& b=path[alg];
                b.solve(shift,b.score*scale,tau,tol);
                double q=.5*b.p;
                bool act=(u.a<b.p), z=act && (u.z<.5);
                double y=(u.y<(z?mu:.5));
                double b1=base(t*(1-q),alg,sigma), b2=base(t*q,alg,sigma);
                b.score+=.5*((b2-b1)+(z?(y-b2)/q:-(y-b1)/(1-q)));
                b.sampled+= (act!=covered);
                b.policy+= covered?b.a:b.p;
                b.below+=(t*q<16);
                b.at+=(t*q>=4 && t*q<32);
                if(t>T/10){
                    b.lowmass+=q*(t*q<16);
                    b.logbelow+=shift*(t*q<16);
                    b.logweight+=shift;
                }
                if(t==T || t==T/10){
                    res<<seed<<','<<covered<<','<<gap<<','<<tau<<','<<methods[alg]<<','<<t<<','
                       <<b.sampled*.5*gap<<','<<b.policy*.5*gap<<','<<b.below<<','<<b.at<<','
                       <<b.lowmass<<','<<b.logbelow<<','<<b.logweight<<','<<b.maxerr<<','<<b.maxit<<'\n';
                }
            }
        }
    }
    return res.str();
}
int main(int argc,char **argv){
    int n=argc>1?stoi(argv[1]):1000,T=argc>2?stoi(argv[2]):100000,nw=argc>3?stoi(argv[3]):4;
    double gap=argc>4?stod(argv[4]):.1,tol=argc>6?stod(argv[6]):1e-8;
    uint64_t seed=argc>5?stoull(argv[5]):183001;
    vector<string> rows(n); atomic<int> count{0};vector<thread> threads;
    if(n<=0||T<=0||nw<=0||gap<=0||gap>.5) return 1;
    for(int i=0;i<nw;++i)threads.emplace_back([&]{
        while(true){ int j=count++; if(j>=n)break; rows[j]=trial(seed+j,T,gap,tol);}
    });
    for(auto &th:threads)th.join();
    cout<<"seed,covered,gap,tau,method,t,sampled,policy,below16,near,lowmass,logbelow,logweight,max_gradient,max_iterations\n";
    for(auto &s:rows)cout<<s;
    return 0;
}
