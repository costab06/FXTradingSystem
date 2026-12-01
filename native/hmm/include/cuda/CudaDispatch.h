#pragma once
#include "model/BaumWelch.h"
#include <Eigen/Dense>
#include <string>

namespace regime {

/// Returns true if a usable CUDA device is available.
bool cuda_is_available();

/// Returns a brief description of the GPU, or "none" if not available.
std::string cuda_device_name();

/// Dispatch Baum-Welch to GPU (when available) or CPU (fallback).
/// Signature mirrors baum_welch_multi_restart().
TrainingResult baum_welch_gpu(
    const Eigen::MatrixXd& observations,
    int         n_states,
    int         n_restarts  = 10,
    int         max_iter    = 300,
    double      tol         = 1e-6,
    unsigned    base_seed   = 42);

} // namespace regime
