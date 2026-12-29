#include <algorithm>
#include <cstdint>

// The public PE learner samples each round from the remaining multiset.
// Preserve the sequential subtraction and addition order for reproducible paths.
struct Step {
    int64_t action, context, loss;
    double regret, policy;
};
static_assert(sizeof(Step)==40);
extern "C" int sample(int n,int m,int span,int rank,int length,
    int64_t* rem,const int64_t* reps,const int64_t* draws,
    const double* coords,double* reward,const double* cdf,
    const double* u,const int64_t* regime,const double* means,
    const double* gap,int64_t* pairs,Step* rows,double total) {
    for (int i=0;i<length;++i) {
        auto draw=draws[i];
        int j=0;
        while (j<span && draw>=rem[j]) draw-=rem[j++];
        if (j==span || draw<0) return 1;
        --rem[j];
        const int a=reps[j];
        const auto col=cdf+a*m;
        const int z=std::upper_bound(col,col+m,u[i*3+1])-col;
        if (z==m) return 2;
        const auto k=regime[i];
        const int loss=u[i*3+2] < means[k*m+z];
        total+=gap[k*n+a];
        rows[i]={a,z,loss,total,total};
        ++pairs[z*n+a];
        if (!loss)
            for(int d=0;d<rank;++d) reward[d]+=coords[a*rank+d];
    }
    return 0;
}
