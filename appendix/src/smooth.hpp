// C++17, macOS Accelerate or LP64 BLAS and LAPACK.
// One instance per trajectory. M is a row-major m-by-n stochastic channel.
#pragma once
#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
extern "C" void dposv_(char*,int*,int*,double*,int*,double*,int*,int*);
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

struct Smooth {
    int steps=0, backtracks=0, restarts=0;
    double gap=0, fw=0, tolerance=0;

    Smooth(int n, int m, double tau, double c, bool force_direct=false, bool use_quadratic=true)
        : n(n), m(m), dim(force_direct?n:std::min(n,m+1)), quadratic(use_quadratic), tau(tau), c(c),
          p(n,1./n), previous(n*m,-1), col(n), loss(n), q(m), root(n),
          invq(m), g(n), rank(n), scale(n), normal(n), h(n), delta(n),
          K((m+1)*n), gram(dim*dim), rhs(dim), trial(n), change(m) {
        if(n<1 || m<1 || !(tau>0 && tau<1 && c>0))
            throw std::invalid_argument("invalid Smooth configuration");
    }

    // L is the unnormalized cumulative action loss through round t-1.
    // f(p)=L'p/sqrt(t)-c F(A(p),J(p)+1/t). Gap is a certificate for f.
    void solve(const double* M, const double* L, int t, double* output) {
        steps=backtracks=restarts=0;
        if(n==1){output[0]=1; gap=fw=0; return;}
        update_columns(M);
        const double lo=*std::min_element(L,L+n), inv=1/std::sqrt(double(t));
        for(int i=0;i<n;++i) loss[i]=(L[i]-lo)*inv;
        if(!iterate(M,1./t,200)){
            // A changed channel can make the old solution a poor starting point.
            std::fill(p.begin(),p.end(),1./n);
            ++restarts;
            if(!iterate(M,1./t,500))
                throw std::runtime_error("Smooth Newton failed to certify the requested gap");
        }
        std::copy(p.begin(),p.end(),output);
    }

private:
    using Vec=std::vector<double>;
    const int n, m, dim;
    const bool quadratic;
    const double tau, c;
    Vec p, previous, col, loss, q, root, invq, g, rank, scale, normal, h,
        delta, K, gram, rhs, trial, change;

    void update_columns(const double* M) {
        if(std::memcmp(previous.data(),M,n*m*sizeof(double))==0) return;
        // Online estimates can change in place. Usually just one column moves.
        std::fill(col.begin(),col.end(),0.);
        for(int z=0;z<m;++z)
            for(int i=0;i<n;++i) col[i]+=std::sqrt(M[z*n+i]);
        std::memcpy(previous.data(),M,n*m*sizeof(double));
    }

    void forward(const double* M,const Vec& x,Vec& y) const {
        cblas_dgemv(CblasRowMajor,CblasNoTrans,m,n,1.,M,n,x.data(),1,0.,y.data(),1);
    }

    // F=f^2. The Hessian of -F is rank one by positive homogeneity.
    struct Parts {
        double A, B, value, u, v, r;
    };

    Parts evaluate(double shift, double alpha) {
        double A=0, B=0, linear=0;
        for(int i=0;i<n;++i){
            double x=p[i];
            if(alpha!=0){ x+=alpha*delta[i]; trial[i]=x; }
            const double a=std::sqrt(x);
            if(alpha==0) root[i]=a;
            A+=a-x;
            B-=x*col[i];
            linear+=loss[i]*x;
        }
        for(int z=0;z<m;++z){
            const double w=std::sqrt(alpha==0?q[z]:q[z]+alpha*change[z]);
            if(alpha==0) invq[z]=w>0 ? .5/w : 0.;
            B+=w;
        }
        B=std::max(B,0.)+shift;
        const double a=std::sqrt(A), b=std::sqrt(B),
                     z=std::sqrt((a-b)*(a-b)+4*tau*a*b), f=2*a*b/(a+b+z);
        const double value=linear-c*f*f;
        if(alpha!=0) return {A,B,value,0,0,0};
        const double x=a-b+2*tau*b, y=b-a+2*tau*a;
        const double fa=x>0 ? 2*tau*B/(z*(z+x)) : (1-x/z)/(2*(1-tau));
        const double fb=y>0 ? 2*tau*A/(z*(z+y)) : (1-y/z)/(2*(1-tau));
        const double eta=a*b*fa*fb/2+tau*f*A*B/(z*z*z);
        return {A,B,value,c*f*fa/a,c*f*fb/b,std::sqrt(c*eta)};
    }

    bool certified(const double* M, const Parts& e, double shift) {
        cblas_dgemv(CblasRowMajor,CblasTrans,m,n,1.,M,n,invq.data(),1,0.,g.data(),1);
        double low=std::numeric_limits<double>::infinity(), center=0;
        for(int i=0;i<n;++i){
            const double da=.5/root[i], dj=g[i]-col[i];
            g[i]=loss[i]-e.u*da-e.v*dj;
            rank[i]=e.r*(da/e.A-dj/e.B);
            center+=g[i]*p[i];
            low=std::min(low,g[i]);
        }
        tolerance=1e-6;
        if(!std::isfinite(center)) return false;
        gap=fw=std::max(0.,center-low);
        if(gap<=tolerance) return true;
        if(!quadratic) return false;
        // Reserve 1/16 of normalized action curvature. Maximize the resulting
        // quadratic in sqrt(y_i)-sqrt(p_i) on 0<=y_i<=1 after centering.
        const double k=e.u/16;
        double bound=0;
        for(int i=0;i<n;++i){
            const double a=g[i]-center, w=root[i], b=a+k/(2*w);
            const double d=b>0 ? std::clamp(-a*w/b,-w,1-w) : 1-w;
            bound+=std::max(0.,-d*(2*a*w+b*d));
            if(bound>=fw) break;
        }
        gap=std::min(fw,bound);
        return gap<=tolerance;
    }

    // Project the simplex constraint in coordinates scaled by D^{-1/2},
    // where D is the action entropy Hessian. K includes m mediator rows and
    // one soft-min row. The projected Newton system is I + K'K.
    bool direction(const double* M, const Parts& e) {
        double sum=0;
        for(int i=0;i<n;++i){
            normal[i]=p[i]*root[i];
            scale[i]=std::sqrt(4*normal[i]/e.u);
            sum+=normal[i];
        }
        const int pivot=int(std::max_element(p.begin(),p.end())-p.begin());
        double mg=0;
        for(int i=0;i<n;++i){
            normal[i]/=sum;
            mg+=normal[i]*(g[i]-g[pivot]);
        }
        for(int i=0;i<n;++i) h[i]=scale[i]*(mg-(g[i]-g[pivot]));
        for(int z=0;z<=m;++z){
            const double* row=z==m?rank.data():M+z*n;
            double* out=K.data()+z*n;
            const double weight=z==m?1.:(q[z]>0?std::sqrt(.5*e.v*invq[z]/q[z]):0.);
            double avg=0;
            for(int i=0;i<n;++i) avg+=normal[i]*(row[i]-row[pivot]);
            for(int i=0;i<n;++i) out[i]=scale[i]*weight*((row[i]-row[pivot])-avg);
        }
        const bool wood=dim<n;
        // Treat row-major K as column-major K' throughout the BLAS calls.
        cblas_dsyrk(CblasColMajor,CblasUpper,wood?CblasTrans:CblasNoTrans,
                    dim,wood?n:m+1,1.,K.data(),n,0.,gram.data(),dim);
        for(int i=0;i<dim;++i) gram[i*(dim+1)]+=1;
        if(wood) forward_kt(h,rhs,true);
        else std::copy(h.begin(),h.end(),rhs.begin());
        int size=dim, one=1, info=0;
        char upper='U';
        dposv_(&upper,&size,&one,gram.data(),&size,rhs.data(),&size,&info);
        if(info!=0) return false;
        if(wood) forward_kt(rhs,h,false);
        else std::copy(rhs.begin(),rhs.end(),h.begin());
        double total=0;
        for(int i=0;i<n;++i){ delta[i]=scale[i]*h[i]; total+=delta[i]; }
        for(int i=0;i<n;++i) delta[i]-=normal[i]*total;
        return true;
    }

    void forward_kt(const Vec& x, Vec& y, bool trans) const {
        cblas_dgemv(CblasColMajor,trans?CblasTrans:CblasNoTrans,n,m+1,
                    trans?1.:-1.,K.data(),n,x.data(),1,trans?0.:1.,y.data(),1);
    }

    bool iterate(const double* M,double shift,int budget) {
        for(int k=0;k<=budget;++k){
            forward(M,p,q);
            const Parts e=evaluate(shift,0);
            if(!std::isfinite(e.value) || !(e.u>0)) return false;
            if(certified(M,e,shift)) return true;
            if(k==budget || !direction(M,e)) return false;
            ++steps;
            double alpha=1, slope=0;
            for(int i=0;i<n;++i){
                if(delta[i]<0) alpha=std::min(alpha,-.99*p[i]/delta[i]);
                slope+=g[i]*delta[i];
            }
            // Very concentrated policies can lose the sign of a tangent
            // derivative by cancellation. Subtract the pivot gradient.
            if(slope>=0 && dim==n && m+1<n){
                const auto pivot=std::max_element(p.begin(),p.end())-p.begin();
                slope=0;
                for(int i=0;i<n;++i)slope+=delta[i]*(g[i]-g[pivot]);
            }
            if(!(slope<0 && alpha>0)) return false;
            forward(M,delta,change);
            for(int back=0;;++back){
                if(back==60) return false;
                const double candidate=evaluate(shift,alpha).value;
                if(candidate<=e.value+1e-4*alpha*slope+1e-13*(1+std::abs(e.value))) break;
                ++backtracks;
                alpha*=.5;
            }
            double total=0;
            for(double x:trial) total+=x;
            for(int i=0;i<n;++i) p[i]=trial[i]/total;
        }
        return false;
    }
};
