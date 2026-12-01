#include "model/ForwardBackward.h"
#include "model/GaussianEmission.h"
#include "utils.h"
#include <stdexcept>

namespace regime {

ForwardBackwardResult forward_backward(const HMMParams& hmm,
                                       const Eigen::MatrixXd& observations) {
    if (!hmm.is_valid() || observations.rows()==0 || observations.cols()!=hmm.n_features || !observations.allFinite())
        throw std::invalid_argument("Invalid HMM or observations");
    const int T = static_cast<int>(observations.rows());
    const int N = hmm.n_states;

    Eigen::MatrixXd log_A  = hmm.A.array().log().matrix();
    Eigen::VectorXd log_pi = hmm.pi.array().log().matrix();

    // Cached emission matrix [T x N]  (shared between fwd/bwd and returned in result)
    Eigen::MatrixXd log_B = log_emission_matrix(hmm, observations);

    // -----------------------------------------------------------------------
    // Forward pass  (vectorized)
    // log_alpha[t, j] = log B[t,j] + logsumexp_i( log_alpha[t-1,i] + log_A[i,j] )
    // -----------------------------------------------------------------------
    Eigen::MatrixXd log_alpha(T, N);
    log_alpha.row(0) = (log_pi + log_B.row(0).transpose()).transpose();

    for (int t = 1; t < T; ++t) {
        // mat[i,j] = log_alpha[t-1,i] + log_A[i,j]
        Eigen::MatrixXd mat = log_A.colwise() + log_alpha.row(t-1).transpose(); // [N x N]
        log_alpha.row(t) = log_sum_exp_cols(mat) + log_B.row(t);
    }

    double log_likelihood = log_sum_exp(log_alpha.row(T-1).transpose().eval());
    if (!std::isfinite(log_likelihood)) throw std::runtime_error("Nonfinite likelihood");

    // -----------------------------------------------------------------------
    // Backward pass  (vectorized)
    // log_beta[t, i] = logsumexp_j( log_A[i,j] + log_B[t+1,j] + log_beta[t+1,j] )
    // -----------------------------------------------------------------------
    Eigen::MatrixXd log_beta(T, N);
    log_beta.row(T-1).setZero();

    for (int t = T-2; t >= 0; --t) {
        // rhs[i,j] = log_A[i,j] + log_B[t+1,j] + log_beta[t+1,j]
        Eigen::MatrixXd rhs = log_A.rowwise()
                            + (log_B.row(t+1) + log_beta.row(t+1)); // [N x N]
        log_beta.row(t) = log_sum_exp_rows(rhs).transpose();
    }

    // -----------------------------------------------------------------------
    // Posterior gamma[t,k] = P(q_t=k | O, lambda)   (vectorized)
    // -----------------------------------------------------------------------
    Eigen::MatrixXd log_g  = log_alpha + log_beta;         // [T x N]
    Eigen::VectorXd row_max = log_g.rowwise().maxCoeff();  // [T]
    Eigen::MatrixXd shifted = log_g.colwise() - row_max;   // [T x N]
    Eigen::VectorXd log_Z   = row_max.array()
        + shifted.array().exp().rowwise().sum().log().matrix().array();
    Eigen::MatrixXd gamma   = (log_g.colwise() - log_Z).array().exp().matrix();

    return {log_alpha, log_beta, gamma, log_B, log_likelihood};
}

} // namespace regime
