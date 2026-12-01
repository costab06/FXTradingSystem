#include "model/Viterbi.h"
#include "model/GaussianEmission.h"
#include "utils.h"
#include <stdexcept>
#include <algorithm>

namespace regime {

ViterbiResult viterbi(const HMMParams& hmm, const Eigen::MatrixXd& observations) {
    if (!hmm.is_valid() || observations.rows()==0 || observations.cols()!=hmm.n_features || !observations.allFinite())
        throw std::invalid_argument("Invalid HMM or observations");
    const int T = static_cast<int>(observations.rows());
    const int N = hmm.n_states;

    Eigen::MatrixXd log_A  = hmm.A.array().log().matrix();
    Eigen::VectorXd log_pi = hmm.pi.array().log().matrix();
    Eigen::MatrixXd log_B  = log_emission_matrix(hmm, observations);

    // delta[t][i] = max-probability path ending in state i at time t (log)
    Eigen::MatrixXd delta(T, N);
    // psi[t][i]   = argmax predecessor state at time t for state i
    Eigen::MatrixXi psi(T, N);

    // Initialization
    delta.row(0) = (log_pi + log_B.row(0).transpose()).transpose();
    psi.row(0).setZero();

    // Recursion
    for (int t = 1; t < T; ++t) {
        for (int j = 0; j < N; ++j) {
            double best_val = NEG_INF;
            int    best_k   = 0;
            for (int k = 0; k < N; ++k) {
                double val = delta(t-1, k) + log_A(k, j);
                if (val > best_val) { best_val = val; best_k = k; }
            }
            delta(t, j) = best_val + log_B(t, j);
            psi(t, j)   = best_k;
        }
    }

    // Termination
    ViterbiResult result;
    result.states.resize(T);

    int best_final = 0;
    result.log_prob = delta.row(T-1).maxCoeff(&best_final);
    result.states[T-1] = best_final;

    if (!std::isfinite(result.log_prob)) throw std::runtime_error("Nonfinite path likelihood");
    // Backtrack
    for (int t = T-2; t >= 0; --t)
        result.states[t] = psi(t+1, result.states[t+1]);

    return result;
}

} // namespace regime
