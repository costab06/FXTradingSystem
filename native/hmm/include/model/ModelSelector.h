#pragma once
#include "BaumWelch.h"
#include <Eigen/Dense>
#include <vector>

namespace regime {

struct ModelScore {
    int    n_states;
    int    n_params;
    double log_likelihood;
    double aic;
    double bic;
    TrainingResult training;
};

/// Number of free parameters for a diagonal-covariance HMM:
///   (N-1) initial probs  +  N*(N-1) transition  +  N*D means  +  N*D variances
int count_parameters(int n_states, int n_features);

/// Train models across a range of state counts and score each by AIC/BIC.
/// Returns a vector sorted by ascending BIC (best model first).
/// n_restarts=1 → single seed per candidate; >1 → multi-restart best-LL per candidate.
std::vector<ModelScore> select_model(
    const Eigen::MatrixXd& observations,
    const std::vector<int>& state_candidates,
    int      max_iter    = 300,
    double   tol         = 1e-6,
    unsigned base_seed   = 42,
    int      n_restarts  = 1,
    bool     verbose     = true);

} // namespace regime
