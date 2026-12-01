#pragma once
#ifdef REGIME_CUDA_ENABLED

#include "model/HMMParams.h"
#include "model/BaumWelch.h"
#include <Eigen/Dense>
#include <cuda_runtime.h>
#include <vector>
#include <string>

namespace regime {

// ---------------------------------------------------------------------------
// RAII device buffer set for one HMM restart
// ---------------------------------------------------------------------------
struct DeviceBuffers {
    // Permanent (uploaded once at construction)
    double* d_obs        = nullptr;  // [T x D] row-major
    bool    owns_obs     = true;     // false when sharing shared buffer

    // Updated each EM iteration
    double* d_log_pi     = nullptr;  // [N]
    double* d_logA       = nullptr;  // [N x N]
    double* d_mu         = nullptr;  // [N x D]
    double* d_sigma      = nullptr;  // [N x D]

    // Computed each EM iteration
    double* d_logB       = nullptr;  // [T x N]
    double* d_alpha      = nullptr;  // [T x N]
    double* d_beta       = nullptr;  // [T x N]
    double* d_gamma      = nullptr;  // [T x N]

    // M-step accumulators
    double* d_A_num      = nullptr;  // [N x N]   accumulated xi
    double* d_mu_out     = nullptr;  // [N x D]   numerator before /gamma_sum
    double* d_sigma_out  = nullptr;  // [N x D]
    double* d_gamma_sum  = nullptr;  // [N]
    double* d_loglik     = nullptr;  // [1]

    int T = 0, N = 0, D = 0;

    DeviceBuffers() = default;
    ~DeviceBuffers() { release(); }

    // Non-copyable
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
    // Moveable
    DeviceBuffers(DeviceBuffers&&) noexcept;
    DeviceBuffers& operator=(DeviceBuffers&&) noexcept;

    // Allocate all buffers (including d_obs) and upload observations.
    void allocate(const Eigen::MatrixXd& observations, int n_states);

    // Allocate everything except d_obs (for shared-observation restarts).
    void allocate_except_obs(int T, int N, int D);

    // Upload HMMParams to device (called each EM iteration).
    void upload_params(const HMMParams& p, cudaStream_t s) const;

    // Download M-step accumulators, normalize, update p, return log-likelihood.
    double download_mstep(HMMParams& p, cudaStream_t s) const;

    void release();

private:
    void alloc_working_buffers();
};

// ---------------------------------------------------------------------------
// GPU-accelerated Baum-Welch
// ---------------------------------------------------------------------------
class CUDABaumWelch {
public:
    /// Upload observations to device memory (done once).
    /// n_states: maximum N that will be requested (allocates shared obs buffer only).
    explicit CUDABaumWelch(const Eigen::MatrixXd& observations, int max_states = 8);
    ~CUDABaumWelch();

    // Non-copyable
    CUDABaumWelch(const CUDABaumWelch&) = delete;
    CUDABaumWelch& operator=(const CUDABaumWelch&) = delete;

    /// Single-seed EM on GPU. Mirrors CPU baum_welch() behaviour.
    TrainingResult train(int n_states, int max_iter, double tol,
                         unsigned seed) const;

    /// K independent seeds via K CUDA streams (parallel).
    /// Mirrors CPU baum_welch_multi_restart() behaviour.
    TrainingResult train_multi_restart(int n_states, int n_restarts,
                                       int max_iter, double tol,
                                       unsigned base_seed) const;

    bool is_valid() const { return valid_; }

    static bool is_available();  // Returns true if CUDA device is usable

private:
    int     T_, D_;
    bool    valid_ = false;
    double* d_obs_shared_ = nullptr;  // shared, read-only observations on device
    Eigen::MatrixXd obs_host_;        // host copy for k-means++ init

    // Run one full EM sequence; buf.d_obs must already point to valid device memory.
    TrainingResult run_em(DeviceBuffers& buf, cudaStream_t stream,
                          int n_states, int max_iter, double tol,
                          unsigned seed) const;
};

} // namespace regime
#endif // REGIME_CUDA_ENABLED
