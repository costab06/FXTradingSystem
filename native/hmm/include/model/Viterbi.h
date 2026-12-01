#pragma once
#include "HMMParams.h"
#include <Eigen/Dense>
#include <vector>

namespace regime {

struct ViterbiResult {
    std::vector<int> states;   // most likely state sequence [T]
    double log_prob;           // log probability of the decoded path
};

/// Viterbi decoding — returns the most likely hidden state sequence.
/// observations : [T x n_features]
ViterbiResult viterbi(const HMMParams& hmm, const Eigen::MatrixXd& observations);

} // namespace regime
