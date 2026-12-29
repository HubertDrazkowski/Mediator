#include <utility>
#include <cstdint>
#include <algorithm>
// Unweighted smooth Causal Tsallis-INF on the known 80 x 30 E1 mechanism.
#include "grouped.hpp"
#include <cstdio>

namespace {
constexpr int K = 80, S = 30, T = 30000;
constexpr double c = 0.7;
constexpr double dominant_mass = 0.7;

double fractional(double q, int t, double sigma) {
    const double s = sigma * std::sqrt(double(t) * q);
    return std::min(.25 * s, s / (1 + s + std::sqrt(1 + s*s)));
}
}

// All array lengths are fixed by the experiment except the number of segments.
// Each row of uniforms contains the action, mediator and Bernoulli loss draws.
extern "C" int experiment(int use_fractional, double tau, int phases,
                          const double* starts, const double* means,
                          const double* gaps, const double* uniforms,
                          double* result, char* error) {
    try {
        e1::setup(K, S, tau, c);
        e1::Grouped solver;
        e1::Vec p{}, scores{};
        double cdf[K][S];
        for (int a=0; a<K; ++a) {
            double u = 0;
            for (int z=0; z<S; ++z) {
                u += e1::b + (a % S == z ? dominant_mass : 0.);
                cdf[a][z] = u;
            }
            cdf[a][S-1] = 1;
        }
        const double sigma = c / ((1+std::sqrt(tau)) * (1+std::sqrt(tau)));
        double regret=0, policy_regret=0, max_gap=0;
        int phase = 0;
        for (int t=1; t<=T; ++t) {
            if (phase+1 < phases && t >= starts[phase+1]) ++phase;
            auto info = solver.solve(scores, t, true, 1.e-6);
            max_gap = std::max(max_gap, info.gap);
            // Equal columns give equal scores. Restore the original 80 action
            // labels before sampling and retain their multiplicities in A(p).
            double mass = 0, expected_gap = 0;
            for (int a=0; a<K; ++a) {
                p[a] = solver.x[a%S] / e1::count(a%S);
                if (!(p[a]>0)) throw std::runtime_error("invalid action probability");
                mass += p[a];
                expected_gap += p[a] * gaps[phase*K+a];
            }
            if (!(std::abs(mass-1) < 1e-9)) throw std::runtime_error("invalid policy mass");
            int action = 0;
            double cum = p[0];
            while (action < K-1 && uniforms[0] >= cum) cum += p[++action];
            auto ptr = cdf[action];
            const int z = int(std::upper_bound(ptr, ptr+S, uniforms[1])-ptr);
            double loss = double(uniforms[2] < means[phase*S+z]);
            uniforms += 3;
            regret += gaps[phase*K+action];
            policy_regret += expected_gap;

            // Store one action score for each dominant mediator. Omit the
            // background term of M^T, which shifts every score equally.
            const double eta = 4/std::sqrt(double(t)), cut = eta*eta;
            for (int j=0; j<S; ++j) {
                double q = e1::b;
                for (int a=j; a<K; a+=S) q += dominant_mass*p[a];
                const double b = use_fractional ? fractional(q,t,sigma) : (q>=cut ? .5 : 0.);
                // As in the original replay, drop a common shift when all
                // threshold baselines must equal one half.
                if (use_fractional || e1::b<cut) scores[j] += dominant_mass*b;
                if (j==z) scores[j] += dominant_mass*(loss-b)/q;
            }
        }
        result[0]=regret;
        result[1]=policy_regret;
        result[2]=max_gap;
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, 256, "%s", e.what());
        return 1;
    }
}
