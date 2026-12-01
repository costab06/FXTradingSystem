#include "model/BaumWelch.h"
#include "model/ForwardBackward.h"
#include "model/GaussianEmission.h"
#include "utils.h"
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iostream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace regime {

// ---------------------------------------------------------------------------
// K-means++ initialization
// ---------------------------------------------------------------------------
HMMParams init_params(const Eigen::MatrixXd& observations,
                      int n_states,
                      unsigned seed) {
    const int T = static_cast<int>(observations.rows());
    const int D = static_cast<int>(observations.cols());

    if (T < n_states)
        throw std::invalid_argument("init_params: fewer observations than states");

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> uni_idx(0, T-1);

    HMMParams p(n_states, D);

    // --- K-means++ centroid seeding ---
    std::vector<int> chosen;
    chosen.reserve(n_states);

    // First center: uniformly random
    chosen.push_back(uni_idx(rng));

    for (int k = 1; k < n_states; ++k) {
        // For each point, compute distance^2 to nearest chosen center
        Eigen::VectorXd d2(T);
        for (int t = 0; t < T; ++t) {
            double min_d2 = std::numeric_limits<double>::max();
            for (int c : chosen) {
                double dist2 = (observations.row(t) - observations.row(c)).squaredNorm();
                min_d2 = std::min(min_d2, dist2);
            }
            d2[t] = min_d2;
        }
        // Sample next center proportional to d^2
        std::discrete_distribution<int> dist(d2.data(), d2.data() + T);
        chosen.push_back(dist(rng));
    }

    for (int k = 0; k < n_states; ++k)
        p.mu.row(k) = observations.row(chosen[k]);

    // --- Small random perturbation to break symmetry between identical picks ---
    std::normal_distribution<double> jitter(0.0, 0.02);
    for (int k = 0; k < n_states; ++k)
        for (int d = 0; d < D; ++d)
            p.mu(k, d) += jitter(rng);

    // --- Per-feature sample variance as initial sigma ---
    for (int d = 0; d < D; ++d) {
        double mean = observations.col(d).mean();
        double var  = (observations.col(d).array() - mean).square().mean();
        for (int k = 0; k < n_states; ++k)
            p.sigma(k, d) = std::max(var, MIN_VARIANCE);
    }

    // --- Sticky transition matrix + uniform initial distribution ---
    p.pi.setConstant(1.0 / n_states);
    p.A.setConstant(0.1 / std::max(n_states - 1, 1));
    for (int i = 0; i < n_states; ++i)
        p.A(i, i) = 0.9;
    p.normalize();

    return p;
}

// ---------------------------------------------------------------------------
// Sort states by mu[:,0] ascending (lowest = most negative return = most bearish)
// Both axes of A must be permuted to stay consistent.
// ---------------------------------------------------------------------------
HMMParams sort_states_by_mu(const HMMParams& p) {
    const int N = p.n_states;
    const int D = p.n_features;

    std::vector<std::pair<double,int>> order(N);
    for (int k = 0; k < N; ++k)
        order[k] = {p.mu(k, 0), k};
    std::sort(order.begin(), order.end());

    std::vector<int> perm(N);
    for (int k = 0; k < N; ++k) perm[k] = order[k].second;

    HMMParams q(N, D);
    for (int k = 0; k < N; ++k) {
        q.pi[k]       = p.pi[perm[k]];
        q.mu.row(k)   = p.mu.row(perm[k]);
        q.sigma.row(k)= p.sigma.row(perm[k]);
        for (int j = 0; j < N; ++j)
            q.A(k, j) = p.A(perm[k], perm[j]);
    }
    q.normalize();
    return q;
}

// ---------------------------------------------------------------------------
// Single-seed Baum-Welch
// ---------------------------------------------------------------------------
TrainingResult baum_welch(const Eigen::MatrixXd& observations,
                          int      n_states,
                          int      max_iter,
                          double   tol,
                          unsigned seed) {
    const int T = static_cast<int>(observations.rows());
    const int N = n_states;

    TrainingResult result;
    result.params = init_params(observations, n_states, seed);

    double prev_ll = NEG_INF;

    for (int iter = 0; iter < max_iter; ++iter) {
        // ----------------------------------------------------------------
        // E-step: forward-backward (log_B is cached inside result)
        // ----------------------------------------------------------------
        auto fb = forward_backward(result.params, observations);
        double ll = fb.log_likelihood;
        result.log_likelihoods.push_back(ll);

        Eigen::MatrixXd& log_B = fb.log_B;
        Eigen::MatrixXd  log_A = result.params.A.array().max(MIN_PROB).log().matrix();

        // ----------------------------------------------------------------
        // M-step
        // ----------------------------------------------------------------
        HMMParams& p = result.params;

        // Update pi
        p.pi = fb.gamma.row(0).transpose();

        // --- Transition matrix A via vectorized xi accumulation ---
        // A_num[i,j] = sum_{t=0}^{T-2} xi_t[i,j]
        // xi_t[i,j] = exp(log_alpha[t,i] + log_A[i,j] + log_B[t+1,j] + log_beta[t+1,j] - ll)
        Eigen::MatrixXd A_num = Eigen::MatrixXd::Zero(N, N);

        for (int t = 0; t < T-1; ++t) {
            Eigen::RowVectorXd rhs = log_B.row(t+1) + fb.log_beta.row(t+1);
            // mat[i,j] = log_alpha[t,i] + log_A[i,j] + rhs[j]
            Eigen::MatrixXd mat =
                (log_A.colwise() + fb.log_alpha.row(t).transpose())
                .rowwise() + rhs;
            A_num += (mat.array() - ll).exp().matrix();
        }

        // A_den[i] = sum_{t=0}^{T-2} gamma[t,i]
        Eigen::VectorXd A_den = fb.gamma.topRows(T-1).colwise().sum().transpose();

        for (int i = 0; i < N; ++i) {
            double denom = std::max(A_den[i], 1e-10);
            p.A.row(i) = A_num.row(i) / denom;
        }

        // --- Emission parameters via matrix products ---
        Eigen::VectorXd gamma_sum = fb.gamma.colwise().sum();  // [N]

        // mu: [N x D] = (gamma^T [N x T]) * observations [T x D]  / gamma_sum
        Eigen::MatrixXd new_mu = fb.gamma.transpose() * observations;  // [N x D]
        for (int k = 0; k < N; ++k)
            p.mu.row(k) = new_mu.row(k) / std::max(gamma_sum[k], 1e-10);

        // sigma: weighted variance per state
        for (int k = 0; k < N; ++k) {
            Eigen::MatrixXd diff  = observations.rowwise() - p.mu.row(k);   // [T x D]
            Eigen::VectorXd wsig  = (diff.array().square().matrix().transpose()
                                    * fb.gamma.col(k))                       // [D x 1]
                                    / std::max(gamma_sum[k], 1e-10);
            p.sigma.row(k) = wsig.cwiseMax(MIN_VARIANCE).transpose();
        }

        p.normalize();

        // ----------------------------------------------------------------
        // Convergence check
        // ----------------------------------------------------------------
        ++result.n_iterations;
        if (iter > 0 && std::abs(ll - prev_ll) < tol) {
            result.converged = true;
            break;
        }
        prev_ll = ll;
    }

    // Canonical state ordering: sort by mu[:,0] ascending
    result.params = sort_states_by_mu(result.params);
    return result;
}

// ---------------------------------------------------------------------------
// Multi-restart: run K independent seeds, return the best LL result
// ---------------------------------------------------------------------------
TrainingResult baum_welch_multi_restart(const Eigen::MatrixXd& observations,
                                        int      n_states,
                                        int      n_restarts,
                                        int      max_iter,
                                        double   tol,
                                        unsigned base_seed) {
    std::vector<TrainingResult> results(n_restarts);

    // Restarts are independent — parallelize
    #pragma omp parallel for schedule(dynamic, 1)
    for (int r = 0; r < n_restarts; ++r)
        results[r] = baum_welch(observations, n_states, max_iter, tol, base_seed + r);

    // Pick the run with the highest final log-likelihood
    int    best_r  = 0;
    double best_ll = NEG_INF;
    for (int r = 0; r < n_restarts; ++r) {
        double ll = results[r].log_likelihoods.empty()
                    ? NEG_INF : results[r].log_likelihoods.back();
        if (ll > best_ll) { best_ll = ll; best_r = r; }
    }
    return std::move(results[best_r]);
}

} // namespace regime
