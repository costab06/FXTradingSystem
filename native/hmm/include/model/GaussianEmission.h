#pragma once
#include "HMMParams.h"
#include <Eigen/Dense>

namespace regime {

/// Log probability of a single observation under each state's Gaussian.
/// obs     : [n_features]
/// returns : [n_states]
Eigen::VectorXd log_emission(const HMMParams& hmm, const Eigen::VectorXd& obs);

/// Log emission probabilities for all time steps.
/// observations : [T x n_features]
/// returns      : [T x n_states]
Eigen::MatrixXd log_emission_matrix(const HMMParams& hmm,
                                    const Eigen::MatrixXd& observations);

} // namespace regime
