#include "model/HMMParams.h"
#include "utils.h"
#include <iostream>
#include <iomanip>
#include <cassert>

namespace regime {

HMMParams::HMMParams(int states, int features)
    : n_states(states), n_features(features)
{
    pi    = Eigen::VectorXd::Zero(states);
    A     = Eigen::MatrixXd::Zero(states, states);
    mu    = Eigen::MatrixXd::Zero(states, features);
    sigma = Eigen::MatrixXd::Ones(states, features);
}

bool HMMParams::is_valid() const {
    if (n_states <= 0 || n_features <= 0) return false;
    if (pi.size()    != n_states)              return false;
    if (A.rows()     != n_states)              return false;
    if (A.cols()     != n_states)              return false;
    if (mu.rows()    != n_states)              return false;
    if (mu.cols()    != n_features)            return false;
    if (sigma.rows() != n_states)              return false;
    if (sigma.cols() != n_features)            return false;
    if ((sigma.array() <= 0.0).any())          return false;
    return pi.allFinite() && A.allFinite() && mu.allFinite() && sigma.allFinite()
        && (pi.array() >= 0).all() && (A.array() >= 0).all()
        && std::abs(pi.sum()-1.) <= 1e-9
        && (A.rowwise().sum().array()-1.).abs().maxCoeff() <= 1e-9;
}

void HMMParams::normalize() {
    double pi_sum = pi.sum();
    if (pi_sum > 0.0) pi /= pi_sum;

    for (int i = 0; i < n_states; ++i) {
        double row_sum = A.row(i).sum();
        if (row_sum > 0.0) A.row(i) /= row_sum;
    }

    // Enforce minimum variance floor
    sigma = sigma.cwiseMax(MIN_VARIANCE);
}

void HMMParams::print(const std::string& label) const {
    if (!label.empty())
        std::cout << "=== " << label << " ===\n";

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "States: " << n_states << "  Features: " << n_features << "\n";

    std::cout << "pi: ";
    for (int i = 0; i < n_states; ++i)
        std::cout << pi[i] << (i+1 < n_states ? "  " : "\n");

    std::cout << "A:\n" << A << "\n";
    std::cout << "mu:\n" << mu << "\n";
    std::cout << "sigma:\n" << sigma << "\n";
}

} // namespace regime
