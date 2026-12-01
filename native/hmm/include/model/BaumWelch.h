#pragma once
#include "HMMParams.h"
#include <Eigen/Dense>
#include <vector>

namespace regime {

struct TrainingResult {
    HMMParams params;
    std::vector<double> log_likelihoods;   // per-iteration LL
    int  n_iterations = 0;
    bool converged    = false;
};

/// Train an HMM via the Baum-Welch (EM) algorithm.
/// observations : [T x n_features]
/// n_states     : number of latent states
/// max_iter     : EM iteration cap
/// tol          : convergence threshold on LL improvement
/// seed         : random seed for parameter initialization
TrainingResult baum_welch(const Eigen::MatrixXd& observations,
                          int         n_states,
                          int         max_iter = 300,
                          double      tol      = 1e-6,
                          unsigned    seed     = 42);

/// Initialize HMM parameters using k-means++ centroid seeding.
HMMParams init_params(const Eigen::MatrixXd& observations,
                      int n_states,
                      unsigned seed);

/// Sort HMM states by mu[:,0] ascending (most negative return first).
/// Permutes both axes of A to stay consistent.
HMMParams sort_states_by_mu(const HMMParams& p);

/// Run n_restarts independent Baum-Welch runs (parallel via OpenMP if available)
/// and return the result with the highest final log-likelihood.
TrainingResult baum_welch_multi_restart(const Eigen::MatrixXd& observations,
                                        int      n_states,
                                        int      n_restarts  = 10,
                                        int      max_iter    = 300,
                                        double   tol         = 1e-6,
                                        unsigned base_seed   = 42);

} // namespace regime
