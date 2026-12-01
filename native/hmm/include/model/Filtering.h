#pragma once
#include "HMMParams.h"
namespace regime {
// Rows are P(state_t | observations through t), with fixed model parameters.
Eigen::MatrixXd filter_states(const HMMParams& hmm, const Eigen::MatrixXd& observations);
// Forecast without further observations; horizon zero returns the input.
Eigen::RowVectorXd forecast_states(const HMMParams& hmm, const Eigen::RowVectorXd& posterior, int horizon);
}
