// Linear-time grouped solvers for the paper's shared-identity channels, up to 80 actions and 80 mediators.
// C++17, no external libraries. x[i] is total probability in group i.
// All losses L[i] are per-action within group i, up to a common offset.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace e1 {
// One environment per process at a time.
static thread_local int N=80, M=30, Z=30;
static thread_local double s=.7;
static thread_local double b=.01, tau=.01, scale_c=.7;
using Vec=std::array<double,80>;
inline void setup(int n,int m,double tau0,double c,double signal=.7){
    if(n<2 || m<1 || n<m || n>80 || m>80) throw std::invalid_argument("grouped only for E1");
    if(!(signal>0 && signal<=1)) throw std::invalid_argument("signal must lie in (0,1]");
    N=n; M=m; Z=std::min(n,m); s=signal;
    b=(signal==.7 ? .3 : 1.-signal)/m; tau=tau0; scale_c=c;
}
inline int count(int i) {return 1+(N-1-i)/M;}
inline Vec uniform(){
    Vec x{};
    for(int i=0;i<Z;++i) x[i]=double(count(i))/N;
    return x;
}
inline double column_entropy(){return std::sqrt(b+s)+(Z-1)*std::sqrt(b);}
struct Info {
    int steps=0, trials=0;
    double gap=0, fw=0;
};
struct SmoothParts {
    double F,u,v,eta;
    SmoothParts(double A,double B){
        const double a=std::sqrt(A), y=std::sqrt(B);
        const double d=std::sqrt((a-y)*(a-y)+4*tau*a*y);
        const double f=2*a*y/(a+y+d);
        const double ca=a-y+2*tau*y, cy=y-a+2*tau*a;
        const double fa=ca>0 ? 2*tau*y*y/(d*(d+ca)) : (1-ca/d)/(2*(1-tau));
        const double fy=cy>0 ? 2*tau*a*a/(d*(d+cy)) : (1-cy/d)/(2*(1-tau));
        F=f*f; u=f*fa/a; v=f*fy/y;
        eta=a*y*fa*fy/2+tau*f*A*B/(d*d*d);
    }
};

// Certify sup_y <g,x-y> - k D_J(y,x) on the simplex. Relax the sum constraint
// after centering, keep b <= q'_i <= b+s. Use the exact scalar quadratic
// in sqrt(q'_i)-sqrt(q_i), including its endpoints for negative coefficients.
inline double mediator_bound(const Vec& x, const Vec& g, double center, double k){
    double total=0;
    for(int i=0;i<Z;++i){
        const double w=std::sqrt(b+s*x[i]), a=(g[i]-center)/s;
        const double h=a+k/(2*w);
        const double lo=std::sqrt(b)-w, hi=std::sqrt(b+s)-w;
        const double z=h>0 ? std::clamp(-a*w/h,lo,hi) : hi;
        // h <= 0 implies a < 0, and the gain increases for all feasible roots.
        total+=std::max(0.,-z*(2*a*w+h*z));
    }
    return total;
}

struct Grouped {
    Vec x=uniform();
    struct Eval {
        Vec g,diag,r;
        double value=0, center=0, fw=0, cert_scale=0;
    };

    Eval evaluate(const Vec& p, const Vec& c, int t) const {
        Eval e{};
        Vec da,dj;
        double A=-1, J=-column_entropy(), linear=0;
        for(int i=0;i<Z;++i){
            const double q=b+s*p[i], w=std::sqrt(q);
            J+=w;
            linear+=p[i]*c[i];
            dj[i]=s/(2*w);
            const double root=std::sqrt(count(i)*p[i]);
            A+=root;
            da[i]=root/(2*p[i]);
        }
        const double B=J+1./t;
        SmoothParts f(A,B);
        const double u=scale_c*f.u, v=scale_c*f.v, scale=std::sqrt(scale_c*f.eta);
        e.value=linear-scale_c*f.F;
        e.cert_scale=scale_c*f.v/16;
        double low=std::numeric_limits<double>::infinity();
        for(int i=0;i<Z;++i){
            const double q=b+s*p[i];
            e.g[i]=c[i]-v*dj[i];
            e.diag[i]=v*dj[i]*s/(2*q);
            e.g[i]-=u*da[i];
            e.diag[i]+=u*da[i]/(2*p[i]);
            e.r[i]=scale*(da[i]/A-dj[i]/B);
            e.center+=p[i]*e.g[i];
            low=std::min(low,e.g[i]);
        }
        e.fw=std::max(0.,e.center-low);
        return e;
    }

    // KKT inverse on the tangent space, then a rank-one correction.
    static Vec direction(const Eval& e){
        Vec inv{}, d{};
        double w=0, mg=0, mr=0;
        for(int i=0;i<Z;++i){
            inv[i]=1/e.diag[i]; w+=inv[i];
            mg+=inv[i]*e.g[i];
            mr+=inv[i]*e.r[i];
        }
        mg/=w; mr/=w;
        double cross=0, den=1;
        for(int i=0;i<Z;++i){
            d[i]=-inv[i]*(e.g[i]-mg);
            {
                const double r=e.r[i]-mr;
                cross+=r*d[i]; den+=inv[i]*r*r;
            }
        }
        for(int i=0;i<Z;++i) d[i]-=inv[i]*(e.r[i]-mr)*(cross/den);
        return d;
    }

    Info solve(const Vec& L, int t, bool quadratic=true, double tol=1e-6){
        const double factor=1/std::sqrt(double(t));
        const double m=*std::min_element(L.begin(),L.begin()+Z);
        Vec c{};
        for(int i=0;i<Z;++i) c[i]=(L[i]-m)*factor;
        Eval e=evaluate(x,c,t);
        Info out;
        for(;;){
            double cert=e.fw;
            if(quadratic && cert>tol)
                cert=std::min(cert,mediator_bound(x,e.g,e.center,e.cert_scale));
            double target=tol;
            if(std::isfinite(e.value) && std::isfinite(e.center) && cert<=target){
                out.gap=cert; out.fw=e.fw;
                return out;
            }
            if(++out.steps>150) throw std::runtime_error("Newton iteration limit");
            const Vec d=direction(e);
            double a=1, slope=0;
            for(int i=0;i<Z;++i){
                if(d[i]<0) a=std::min(a,-.99*x[i]/d[i]);
                slope+=d[i]*e.g[i];
            }
            for(int back=0;;++back){
                if(back>=60) throw std::runtime_error("line search limit");
                ++out.trials;
                Vec y{};
                double sum=0;
                for(int i=0;i<Z;++i){y[i]=x[i]+a*d[i]; sum+=y[i];}
                for(int j=0;j<Z;++j) y[j]/=sum;
                Eval next=evaluate(y,c,t);
                if(next.value<=e.value+1e-4*a*slope+1e-13*(1+std::abs(e.value))){
                    x=y; e=next; break;
                }
                a*=.5;
            }
        }
    }
};

} // namespace e1
