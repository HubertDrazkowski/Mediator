#include <utility>
#include <algorithm>
// General dense benchmark. The only difference between the two FRV updates
// is the order of the linear system factored by Smooth::direction.
#include "native.cpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

constexpr int actions=80, mediators=30;
constexpr double tau=.0001, c=.7;
using Tape=std::vector<std::array<double,3>>;
using Vec=std::vector<double>;
enum MethodID {EXP4,ITO,DIRECT,SMALL,REDUCED};
const char* names[]={"EXP","SPM","direct_FRV","general_FRV","general_RV"};
double unit(std::mt19937_64& rng){return (rng()>>11)*0x1.0p-53;}

Vec mechanism(bool random_matrix,int seed){
    Vec M(mediators*actions);
    std::mt19937_64 gen(1000000+seed);
    for(int a=0;a<actions;++a){
        double sum=0;
        for(int z=0;z<mediators;++z){
            auto& prob=M[z*actions+a];
            prob=random_matrix ? -std::log1p(-unit(gen)) : .3/mediators+.7*(z==a%mediators);
            sum+=prob;
        }
        if(random_matrix)for(int z=0;z<mediators;++z)M[z*actions+a]/=sum;
    }
    return M;
}

Vec gaps(const Vec& M){
    // Mediator 0 has mean loss 0.45, all other mediators 0.55.
    double best=*std::max_element(M.begin(),M.begin()+actions);
    Vec result(actions);
    for(int a=0;a<actions;++a)result[a]=.1*(best-M[a]);
    return result;
}

double capacity_input(const Vec& M,bool random_matrix){
    if(!random_matrix)return .49*(mediators-1);
    double bound=-1;
    for(int z=0;z<mediators;++z){
        auto row=M.begin()+z*actions;
        bound+=*std::max_element(row,row+actions);
    }
    return std::min(double(std::min(actions,mediators)-1),bound);
}

int sample(const Vec& M,const Vec& p,const std::array<double,3>& u,int& z,double& y){
    int a=0;
    double sum=p[0];while(a<actions-1 && u[0]>=sum)sum+=p[++a];
    z=0;sum=M[a];while(z<mediators-1 && u[1]>=sum)sum+=M[(++z)*actions+a];
    y=u[2]<(z?.55:.45);
    return a;
}

void test(int method,bool random_matrix,int seed,const Tape& tape,const Vec& M,bool log_result){
    const int T=int(tape.size());
    const Vec regret=gaps(M);
    Vec L(actions,0),p(actions);
    const double logK=std::log(double(actions));
    const double gamma=std::sqrt(std::exp(1.)*capacity_input(M,random_matrix)*(1.+std::log(double(T)))/(2*logK));
    double beta=gamma,H=0;
    State model(actions,mediators,method==ITO?SPM:(method==REDUCED?RV:FRV),tau,c,false);
    if(method==DIRECT)model.dense=std::make_unique<Smooth>(actions,mediators,tau,c,true,true);
    double steps=0,back=0,maxgap=0,accumulated=0,stats[4]={};
    const auto tic=std::chrono::steady_clock::now();
    for(int t=1;t<=T;++t){
        if(method==EXP4){
            double eta=std::min(1.,1./beta),lo=*std::min_element(L.begin(),L.end()),mass=0;
            for(int i=0;i<actions;++i){p[i]=std::exp(-eta*(L[i]-lo));mass+=p[i];}
            for(auto& x:p){x/=mass;if(x>0)H-=x*std::log(x);}
            beta+=gamma/std::sqrt(1.+H/logK);
        } else {
            model.probabilities(M.data(),L.data(),t,p.data(),stats);
            maxgap=std::max(maxgap,stats[0]);steps+=stats[1];back+=stats[2];
        }
        int z;double y;
        const int a=sample(M,p,tape[t-1],z,y);
        accumulated+=regret[a];
        if(method==EXP4){
            const auto row=M.data()+z*actions;
            const double scale=y/std::inner_product(p.begin(),p.end(),row,0.);
            for(int i=0;i<actions;++i)L[i]+=row[i]*scale;
        } else model.update(M.data(),L.data(),t,p.data(),z,y);
    }
    const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-tic).count()/T;
    if(log_result)std::cout<<(random_matrix?"dirichlet":"stationary")<<","<<names[method]<<","<<seed<<","<<T<<","<<tau<<","<<std::setprecision(12)<<us<<","<<steps/T<<","<<back/T<<","<<accumulated<<","<<maxgap<<"\n";
}

void verify(bool random_matrix,int seed,const Tape& tape,const Vec& M){
    // Hold each history fixed, using the general solver to generate observations.
    State general(actions,mediators,FRV,tau,c,false);
    Smooth direct(actions,mediators,tau,c,true,true);
    Vec L(actions,0),p(actions),q(actions);
    double info[4]={},mx=0,md=0,mg=0,sum=0;
    int t=0;
    for(const auto& draws:tape){
        ++t;
        general.probabilities(M.data(),L.data(),t,p.data(),info);
        direct.solve(M.data(),L.data(),t,q.data());
        md=std::max(md,direct.gap);mg=std::max(mg,info[0]);
        double tv=0;
        for(int a=0;a<actions;++a)tv+=.5*std::abs(p[a]-q[a]);
        mx=std::max(mx,tv);sum+=tv;
        int z;double y;
        sample(M,p,draws,z,y);
        general.update(M.data(),L.data(),t,p.data(),z,y);
    }
    std::cout<<(random_matrix?"dirichlet":"stationary")<<","<<seed<<","<<t<<","<<std::setprecision(12)<<sum/t<<","<<mx<<","<<md<<","<<mg<<"\n";
}

int main(int argc,char** argv){
    const bool smoke=argc>2&&std::string(argv[2])=="smoke";
    bool check=(argc>1&&std::string(argv[1])=="check");
    std::cout<<(check?"mechanism,seed,T,mean_tv,max_tv,max_direct_certificate,max_general_certificate\n":
     "mechanism,learner,seed,T,tau,us_per_round,steps_per_round,backtracks_per_round,regret,max_certificate\n");
    for(int rep=check?0:-1;rep<(smoke?1:10);++rep){
        const int seed=10301+rep;
        std::mt19937_64 gen(seed);
        Tape tape(rep<0?1000:(smoke?1000:30000));
        for(auto& v:tape)for(auto& u:v)u=unit(gen);
        for(int j=0;j<2;++j){
            const bool random_matrix=(rep+j+1)%2;
            Vec M=mechanism(random_matrix,seed);
            if(check)verify(random_matrix,seed,tape,M);
            else for(int i=0;i<5;++i)test((rep+1+i)%5,random_matrix,seed,tape,M,rep>=0);
            std::cout.flush();
        }
    }
}
