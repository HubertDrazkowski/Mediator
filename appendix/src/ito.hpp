#pragma once

// Ito, Tsuchiya & Honda (COLT 2024), contextual SPM.
// https://proceedings.mlr.press/v247/ito24a/ito24a.pdf
// Equations (10), (21)-(23), (150) and Algorithm 1.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

struct Ito {
    // n = number of actions (experts), m = number of mediators (arms).
    Ito(int n, int m) : n_(n), m_(m) {
        if (n < 2 || m < 1)
            throw std::invalid_argument("Ito requires at least two actions and a positive mediator count");
        d_ = 0.25 / std::log(double(n));
        alpha_ = 1 - d_;
        beta_ = 8.0 * n / d_;
        bar_ = 32.0 * m / (d_ * d_ * beta_);
        x_.assign(n, 1.0 / n);
        power_.assign(n, std::pow(x_[0], -d_));
        grad_.resize(n);
        inv_.resize(n);
        bend_.resize(n);
        step_.resize(n);
    }

    // L holds cumulative IW action losses before round t. Any common shift is fine.
    // Call once per round, starting at t=1. The next beta uses p only (Algorithm 1).
    // The driver draws using p and increments L[i] by Y*M[Z,i]/(M*p)[Z].
    void solve(const double* L, int t, double* p) {
        if (!L || !p || t != next_round_)
            throw std::invalid_argument("Ito requires valid buffers and consecutive rounds from 1");
        const auto bounds = std::minmax_element(L, L + n_);
        const double minL = *bounds.first, span = *bounds.second - minL;
        // Solve L_i - beta*p_i^(-d) - bar*p_i^(-alpha) = lambda for all i.
        // The inverse diagonal and sum constraint eliminate the common multiplier.
        // Cache one power per coordinate: p^(-alpha) = 1/(p*p^(-d)).
        for (iters_ = 0; ; ++iters_) {
            double w = 0, wg = 0, lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (int i = 0; i < n_; ++i) {
                const double a = beta_ * power_[i], b = bar_ / (x_[i] * power_[i]);
                const double g = (L[i] - minL) - (a + b);
                const double k = d_ * a + alpha_ * b;
                if (!std::isfinite(g) || !(k > 0))
                    throw std::runtime_error("Ito invalid KKT residual");
                grad_[i] = g;
                inv_[i] = 1.0 / k;
                bend_[i] = 0.5 * (d_ * (1 + d_) * a + alpha_ * (1 + alpha_) * b) * inv_[i];
                w += x_[i] * inv_[i];
                wg += x_[i] * inv_[i] * g;
                lo = std::min(lo, g);
                hi = std::max(hi, g);
            }
            // The gradient range bounds the Frank-Wolfe gap. Its weighted
            // version also handles large cumulative losses on very rare actions.
            const double tolerance = 2e-9 + 64 * std::numeric_limits<double>::epsilon() *
                                     (span + std::max(std::abs(lo), std::abs(hi)));
            if (hi - lo <= tolerance || iters_ >= 4) {
                gap_ = 0;
                for (int i = 0; i < n_; ++i) gap_ += x_[i] * (grad_[i] - lo);
                if (gap_ <= tolerance) break;
            }
            if (iters_ >= 120) throw std::runtime_error("Ito KKT iteration limit");
            const double lambda = wg / w;
            double smallest = 0, largest = 0, quadratic = 0;
            for (int i = 0; i < n_; ++i) {
                // r is the relative Newton step, so sum_i x_i*r_i=0.
                const double r = (lambda - grad_[i]) * inv_[i];
                step_[i] = r;
                smallest = std::min(smallest, r);
                largest = std::max(largest, r);
                quadratic += x_[i] * bend_[i] * r * r;
            }
            if (std::max(largest, -smallest) < .25) {
                // Correct the second-order Taylor term of the diagonal
                // equations and project again onto the simplex tangent.
                const double shift = quadratic / w;
                for (int i = 0; i < n_; ++i) {
                    const double r = step_[i];
                    step_[i] += bend_[i] * r * r - shift * inv_[i];
                }
                smallest = *std::min_element(step_.begin(), step_.end());
            }
            const double damping = smallest < -.9 ? -.9 / smallest : 1.0;
            double mass = 0;
            for (int i = 0; i < n_; ++i) {
                x_[i] *= 1 + damping * step_[i];
                mass += x_[i];
            }
            for (int i = 0; i < n_; ++i) {
                x_[i] /= mass;
                if (!(x_[i] > 0)) throw std::runtime_error("Ito lost action support");
                power_[i] = std::pow(x_[i], -d_);
            }
        }
        // q_* = min(max_i p_i, 1-max_i p_i). The entropy in Eq. (22)
        // divides by alpha only. Avoid cancellation on concentrated policies.
        const int j = int(std::max_element(x_.begin(), x_.end()) - x_.begin());
        double tail = 0, sum = 0;
        for (int i = 0; i < n_; ++i) {
            p[i] = x_[i];
            if (i != j) {
                tail += x_[i];
                sum += x_[i] * (power_[i] - 1);
            }
        }
        sum += x_[j] > .99 ? (1 - tail) * std::expm1(-d_ * std::log1p(-tail))
                            : x_[j] * (power_[j] - 1);
        const double h = sum / alpha_;
        const double z = (double(m_) / d_) *
                         (x_[j] <= .5 ? 1.0 / power_[j] : std::pow(tail, d_));
        beta_ += z / (beta_ * h);
        if (!(h > 0) || !std::isfinite(beta_))
            throw std::runtime_error("Ito invalid SPM update");
        ++next_round_;
    }

    double alpha() const { return alpha_; }
    double beta() const { return beta_; }  // for the next call
    double beta_bar() const { return bar_; }
    double last_gap() const { return gap_; }
    int last_iterations() const { return iters_; }

private:
    int n_, m_, next_round_ = 1, iters_ = 0;
    double d_, alpha_, beta_, bar_, gap_ = 0;
    std::vector<double> x_, power_, grad_, inv_, bend_, step_;
};
