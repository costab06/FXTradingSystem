#pragma once
#include "HMMParams.h"
#include <Eigen/Dense>

namespace regime {

struct ForwardBackwardResult {
    Eigen::MatrixXd log_alpha;   // [T x n_states]  log forward variables
    Eigen::MatrixXd log_beta;    // [T x n_states]  log backward variables
    Eigen::MatrixXd gamma;       // [T x n_states]  posterior P(q_t=k | O, lambda)
    Eigen::MatrixXd log_B;       // [T x n_states]  cached log emission matrix
    double log_likelihood;
};

/// Run forward-backward algorithm fully in log space.
/// observations : [T x n_features]
ForwardBackwardResult forward_backward(const HMMParams& hmm,
                                       const Eigen::MatrixXd& observations);

} // namespace regime
