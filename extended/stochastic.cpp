// Accelerated equivalents of the paper's three reward-based learners for binary rewards.
#include <numpy/random/distributions.h>
#include <vector>
#include <algorithm>
#include <cmath>
using V=std::vector<double>;
extern "C" double stoch(int n,int m,int T,int phases,int kind,int fit,int limit,bitgen_t* rng,
 const double* M0,const double* starts,const double* lossmeans,const double* gaps,
 const double* U,const double* counts,int* actions){
 V C(n*m),M(M0,M0+n*m),S(n),N(m),R(m),scores(n),bonus(n),comp(n),cdf(n*m);
 std::vector<int> tie(n);
 auto refresh=[&](int a){
   for(int z=0;z<m;z++)M[z*n+a]=(C[z*n+a]+1./m)/(1.+S[a]);
 };
 for(int i=0;i<n;i++){
   double sum=0.;
   for(int z=0;z<m;z++){
     int k=z*n+i;
     sum+=M0[k];cdf[i*m+z]=sum;
     if(fit)S[i]+=(C[k]=counts[k]);
   }
   cdf[i*m+m-1]=1;
   if(fit)refresh(i);
 }
 int phase=0;double regret=0;
 double conf=2*std::log(1./(1./(double(T)*T)));
 for(int t=1;t<=limit;t++,U+=3){
   if(phase+1<phases && t>=starts[phase+1])phase++;
   int a=t-1;
   if(kind!=2||t>n){
     std::fill(scores.begin(),scores.end(),0.);
     // CUCB2 on these synthetic graphs uses the smoothed fit only.
     if(kind==2 && fit){
       std::fill(bonus.begin(),bonus.end(),0.);
       std::fill(comp.begin(),comp.end(),0.);
     }
     for(int z=0;z<m;z++){
       double den=std::max(1.,N[z]);
       double estimate=kind==1?random_beta(rng,1+R[z],1+N[z]-R[z]):R[z]/den+(kind==0?std::sqrt(conf/den):0.);
       auto row=M.data()+z*n;
       for(int i=0;i<n;i++)scores[i]+=row[i]*estimate;
       if(kind==2 && fit){
          double lo=*std::min_element(row,row+n);
          for(int i=0;i<n;i++){
             double y=row[i]/lo-comp[i],s=bonus[i]+y;
             comp[i]=(s-bonus[i])-y; bonus[i]=s;
          }
       }
     }
     if(kind==2 && fit){
       double s=t-1, mul=std::sqrt(std::log(m*s*s/2)/s), low=*std::min_element(bonus.begin(),bonus.end());
       for(int i=0;i<n;i++)scores[i]+=mul*(bonus[i]-low);
     }
     double best=*std::max_element(scores.begin(),scores.end());
     int ntie=0;
     for(int i=0;i<n;i++)if(std::abs(scores[i]-best)<=1e-13+1e-13*std::abs(best))tie[ntie++]=i;
     if(ntie==0)return NAN;
     int bcnt=0;uint32_t buf=0;
     a=tie[ntie==1?0:random_buffered_bounded_uint32(rng,0,ntie-1,0,false,&bcnt,&buf)];
   }
   auto col=cdf.data()+a*m;
   int z=std::upper_bound(col,col+m,U[1])-col;
   N[z]++;R[z]+=(U[2]>=lossmeans[phase*m+z]);
   regret+=gaps[phase*n+a];actions[t-1]=a;
   if(fit){S[a]++;C[z*n+a]++;refresh(a);}
 }
 return regret;
}

