#pragma once
#include <Eigen/Dense>
#include <string>

namespace regime {

/// Parameters of a multivariate Gaussian HMM with diagonal covariance.
struct HMMParams {
    int n_states   = 0;
    int n_features = 0;

    /// Initial state distribution [n_states]  (probabilities, sum = 1)
    Eigen::VectorXd pi;

    /// Transition matrix [n_states x n_states]  (rows sum to 1)
    Eigen::MatrixXd A;

    /// Emission means [n_states x n_features]
    Eigen::MatrixXd mu;

    /// Diagonal emission variances [n_states x n_features]  (must be > 0)
    Eigen::MatrixXd sigma;

    HMMParams() = default;
    HMMParams(int states, int features);

    /// Returns true when all shapes are consistent and values are valid.
    bool is_valid() const;

    /// Re-normalize pi (sum to 1) and rows of A (each row sums to 1).
    void normalize();

    void print(const std::string& label = "") const;
};

} // namespace regime
