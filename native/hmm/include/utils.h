#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <limits>

namespace regime {

constexpr double NEG_INF = -std::numeric_limits<double>::infinity();
constexpr double LOG_2PI = 1.8378770664093454836;  // log(2*pi)
constexpr double MIN_VARIANCE = 1e-6;
constexpr double MIN_PROB     = 1e-300;

/// Numerically stable log-sum-exp over a vector.
inline double log_sum_exp(const Eigen::VectorXd& v) {
    double max_val = v.maxCoeff();
    if (std::isinf(max_val) && max_val < 0.0) return max_val;
    return max_val + std::log((v.array() - max_val).exp().sum());
}

/// log-sum-exp over a row vector.
inline double log_sum_exp(const Eigen::RowVectorXd& v) {
    return log_sum_exp(v.transpose().eval());
}

/// log-sum-exp applied to each COLUMN of M.
/// Returns RowVectorXd [1 x cols]: result[j] = logsumexp(M.col(j))
inline Eigen::RowVectorXd log_sum_exp_cols(const Eigen::MatrixXd& M) {
    Eigen::RowVectorXd maxes = M.colwise().maxCoeff();
    Eigen::RowVectorXd result =
        maxes.array()
        + (M.rowwise() - maxes).array().exp().colwise().sum().log();
    // Guard: all-(-inf) column → result should be -inf, not NaN
    for (int j = 0; j < result.size(); ++j)
        if (std::isnan(result[j])) result[j] = static_cast<double>(NEG_INF);
    return result;
}

/// log-sum-exp applied to each ROW of M.
/// Returns VectorXd [rows x 1]: result[i] = logsumexp(M.row(i))
inline Eigen::VectorXd log_sum_exp_rows(const Eigen::MatrixXd& M) {
    Eigen::VectorXd maxes = M.rowwise().maxCoeff();
    Eigen::VectorXd result =
        maxes.array()
        + (M.colwise() - maxes).array().exp().rowwise().sum().log();
    for (int i = 0; i < result.size(); ++i)
        if (std::isnan(result[i])) result[i] = static_cast<double>(NEG_INF);
    return result;
}

} // namespace regime
