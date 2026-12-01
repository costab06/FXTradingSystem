#include "model/GaussianEmission.h"
#include "utils.h"
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace regime {

Eigen::VectorXd log_emission(const HMMParams& hmm, const Eigen::VectorXd& obs) {
    const int N = hmm.n_states;
    const int D = hmm.n_features;
    Eigen::VectorXd log_p(N);

    for (int k = 0; k < N; ++k) {
        double log_norm = -0.5 * D * LOG_2PI;
        double log_det  = 0.0;
        double maha     = 0.0;

        for (int d = 0; d < D; ++d) {
            double var = hmm.sigma(k, d);
            log_det += std::log(var);
            double diff = obs[d] - hmm.mu(k, d);
            maha += diff * diff / var;
        }

        log_p[k] = log_norm - 0.5 * log_det - 0.5 * maha;
    }

    return log_p;
}

Eigen::MatrixXd log_emission_matrix(const HMMParams& hmm,
                                    const Eigen::MatrixXd& observations) {
    const int T = static_cast<int>(observations.rows());
    const int N = hmm.n_states;
    Eigen::MatrixXd log_B(T, N);

    // Each time step is independent — parallelize over T
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t)
        log_B.row(t) = log_emission(hmm, observations.row(t).transpose()).transpose();

    return log_B;
}

} // namespace regime
