#include "model/ModelSelector.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>

namespace regime {

int count_parameters(int n_states, int n_features) {
    return (n_states - 1)
         + n_states * (n_states - 1)
         + 2 * n_states * n_features;
}

std::vector<ModelScore> select_model(
    const Eigen::MatrixXd& observations,
    const std::vector<int>& state_candidates,
    int      max_iter,
    double   tol,
    unsigned base_seed,
    int      n_restarts,
    bool     verbose)
{
    const int T = static_cast<int>(observations.rows());
    const int D = static_cast<int>(observations.cols());
    const int M = static_cast<int>(state_candidates.size());

    if (verbose) {
        std::cout << "\n--- Model Selection"
                  << (n_restarts > 1 ? " (" + std::to_string(n_restarts) + " restarts)" : "")
                  << " ---\n";
        std::cout << std::setw(8)  << "States"
                  << std::setw(10) << "Params"
                  << std::setw(16) << "Log-Likelihood"
                  << std::setw(14) << "AIC"
                  << std::setw(14) << "BIC"
                  << std::setw(12) << "Iters"
                  << std::setw(10) << "Conv"
                  << "\n";
    }

    std::vector<ModelScore> scores(M);

    for (int idx = 0; idx < M; ++idx) {
        int n = state_candidates[idx];

        TrainingResult training =
            (n_restarts > 1)
            ? baum_welch_multi_restart(observations, n, n_restarts, max_iter, tol, base_seed)
            : baum_welch            (observations, n,              max_iter, tol, base_seed + n);

        double ll = training.log_likelihoods.empty() ? 0.0
                                                      : training.log_likelihoods.back();
        int    k  = count_parameters(n, D);
        double aic = 2.0 * k - 2.0 * ll;
        double bic = k * std::log(static_cast<double>(T)) - 2.0 * ll;

        if (verbose) {
            std::cout << std::fixed << std::setprecision(2)
                      << std::setw(8)  << n
                      << std::setw(10) << k
                      << std::setw(16) << ll
                      << std::setw(14) << aic
                      << std::setw(14) << bic
                      << std::setw(12) << training.n_iterations
                      << std::setw(10) << (training.converged ? "yes" : "no")
                      << "\n";
        }

        scores[idx] = {n, k, ll, aic, bic, std::move(training)};
    }

    std::sort(scores.begin(), scores.end(),
              [](const ModelScore& a, const ModelScore& b){ return a.bic < b.bic; });

    if (verbose)
        std::cout << "\nBest model by BIC: " << scores.front().n_states << " states\n";

    return scores;
}

} // namespace regime
