#include <utility>
// Two actions, two mediators. Scores are stored as loss(action 2) - loss(action 1).
// C++17. Usage: ./experiment [seed count] [first seed] [threads] [normalized tolerance]
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace std;
constexpr double c=.7;
struct Prob { double x=.5,y=.5; }; // x is p(2), y is p(1). Keep both for precision near 0 and 1.
struct Setting {
    bool classical,frv;
    double tau,sigma;
    Setting(bool plain,bool f,double temperature):classical(plain),frv(f),tau(temperature),
        sigma(c/pow(1+sqrt(tau),2)) {}
};
struct Channel {
    double r,h,a,b;
    explicit Channel(double r_):r(r_),h(1-r_),a(sqrt(h)),b(sqrt(r)){}
};
struct Grad { double first,second; };
// Derivatives in x of the bonus subtracted from the normalized linear objective.
Grad derivatives(Prob p,const Channel& m,const Setting& opt,double invt){
    double x=p.x,y=p.y, u=sqrt(x),v=sqrt(y);
    double da=.5/u-.5/v, dda=-.25*(1/(x*u)+1/(y*v));
    if(opt.classical) return {da,dda};
    double q1=m.h*y,q2=m.r+m.h*x, z1=sqrt(q1),z2=sqrt(q2);
    // Rationalized action bonus and mediator Jensen gap avoid subtraction near the endpoints.
    double A=2*u*v/(1+u+v);
    double J=m.a*v*x/(1+v) + x*y*(1-m.b)*(1-m.b)/(z2+x+m.b*y);
    double B=J+invt;
    double db=.5*m.h*(1/z2-1/z1)+m.a+m.b-1;
    double ddb=-.25*m.h*m.h*(1/(q1*z1)+1/(q2*z2));
    double s=sqrt(A/B), tau=opt.tau;
    double d=sqrt((s-1)*(s-1)+4*tau*s);
    double g=2*s/(1+s+d), F=B*g*g;
    double w=s>=1 ? 2*tau*s/(d*(d+s-1)) : .5*(1+(1-s)/d);
    double w2=s>=1 ? .5*(1+(s-1)/d): 2*tau*s/(d*(d+1-s));
    double la=da/A, lb=db/B;
    double k=w*w2+tau*s*(1+s)/(2*d*d*d);
    return {F*(w*la+w2*lb), F*(w*dda/A+w2*ddb/B-k*(la-lb)*(la-lb))};
}
struct Learner {
    Setting opt;
    Prob p;
    double score=0, policy=0,sampled=0,maxerr=0;
    int maxit=0;
    explicit Learner(Setting s):opt(s){}
    void solve(const Channel& m,double invt,double tol){
        double target=score*sqrt(invt);
        Prob lo{0,1}, hi{1,0};
        for(int i=1;i<=180;i++){
            Grad df=derivatives(p,m,opt,invt);
            double grad=c*df.first-target;
            if(!(df.second<0 && isfinite(grad))) throw runtime_error("invalid derivative");
            if(abs(grad)<=tol){
                maxerr=max(maxerr,abs(grad));maxit=max(maxit,i);
                return;
            }
            if(grad>0)lo=p;else hi=p;
            double step=clamp(-grad/(c*df.second),-.9*p.x,.9*p.y);
            Prob next{p.x+step,p.y-step};
            if(next.x<=.5 ? (next.x<=lo.x||next.x>=hi.x) : (next.y<=hi.y||next.y>=lo.y))
                next={.5*(lo.x+hi.x),.5*(lo.y+hi.y)};
            if(next.x<=.5)next.y=1-next.x;else next.x=1-next.y;
            p=next;
        }
        throw runtime_error("KKT tolerance not reached");
    }
    double baseline(double q,int t)const{
        if(opt.classical)return c*c*t*q>=16?.5:0.;
        if(!opt.frv)return t*q>=16?.5:0.;
        double s=opt.sigma*sqrt(t*q);
        return min(s/4,s/(1+s+sqrt(1+s*s)));
    }
    void play(const Channel& m,int t,double gap,double mu1,double mu2,
              double ua,double uz,double uy,double tol) {
        solve(m,1./t,tol);
        bool second=ua<p.x;
        bool z2=second || uz<m.r;
        double loss=uy<(z2?mu2:mu1);
        policy+=p.x*gap;
        sampled+=second?gap:0.;
        double q1=opt.classical?p.y:m.h*p.y, q2=opt.classical?p.x:m.r+m.h*p.x;
        double l1=baseline(q1,t),l2=baseline(q2,t);
        if(opt.classical?second:z2)l2+=(loss-l2)/q2;
        else l1+=(loss-l1)/q1;
        score+=(opt.classical?1.:m.h)*(l2-l1);
    }
};
string trajectory(uint64_t seed,double tol){
    ostringstream out;out<<setprecision(17);
    for(const char* type:{"deterministic","bernoulli"})for(double r:{.4,.2,.1,.05,.02,0.}){
        Channel m(r);bool bern=type[0]=='b';
        double mu1=bern?.4:0.,mu2=bern?.4+.1/m.h:1.,gap=bern?.1:m.h;
        mt19937_64 gen(seed);auto draw=[&](){return (gen()>>11)*0x1.0p-53;};
        array<Learner,5> learners{Learner({false,true,.0001}),Learner({true,false,0}),
              Learner({false,false,.0001}),Learner({false,true,.1}),Learner({false,false,.1})};
        for(int t=1;t<=100000;++t){
            double ua=draw(),uz=draw(),uy=draw();
            for(auto& L:learners){
                L.play(m,t,gap,mu1,mu2,ua,uz,uy,tol);
                if(t==1||t==10||t==100||t==1000||t==3000||t==10000||t==30000||t==100000){
                    out<<seed<<','<<type<<','<<setprecision(8)<<r<<','<<gap<<','
                       <<(L.opt.classical?"Tsallis-INF":"CTsallis-INF")<<','<<(L.opt.frv?"FRV":"RV")<<',';
                    if(!L.opt.classical)out<<L.opt.tau;
                    out<<','<<c<<','<<t<<','<<setprecision(17)<<L.policy<<','<<L.sampled<<','<<L.p.x<<','<<L.maxerr<<','<<L.maxit<<'\n';
                }
            }
        }
    }
    return out.str();
}
#ifndef VALIDATE
int main(int argc,char** argv){
    int n=argc>1?stoi(argv[1]):20, threads=argc>3?stoi(argv[3]):4;
    uint64_t first=argc>2?stoull(argv[2]):251001;
    double tol=argc>4?stod(argv[4]):1e-10;
    if(n<=0||threads<=0||!(tol>0))return 1;
    vector<string> rows(n);atomic<int> next{0};vector<thread> workers;
    for(int j=0;j<threads;++j) workers.emplace_back([&]{
        while(true){int i=next.fetch_add(1);if(i>=n)return;rows[i]=trajectory(first+i,tol);}
    });
    for(auto& w:workers)w.join();
    cout<<"seed,loss,r,gap,method,baseline,tau,c,t,policy_regret,sampled_regret,p_suboptimal,max_residual,max_iterations\n";
    for(auto& z:rows)cout<<z;
}
#endif
