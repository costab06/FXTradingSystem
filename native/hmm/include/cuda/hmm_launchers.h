#pragma once
// Declarations of kernel launcher functions defined in hmm_kernels.cu.
// This header may be included from regular .cpp files (no <<< >>> syntax here).
#ifdef REGIME_CUDA_ENABLED

#include <cuda_runtime_api.h>

namespace regime {

void launch_emission(double* d_logB, const double* d_obs,
                     const double* d_mu, const double* d_sigma,
                     int T, int N, int D, cudaStream_t s);

void launch_forward(double* d_alpha, const double* d_log_pi,
                    const double* d_logA, const double* d_logB,
                    int T, int N, cudaStream_t s);

void launch_backward(double* d_beta, const double* d_logA,
                     const double* d_logB, int T, int N, cudaStream_t s);

void launch_gamma(double* d_gamma, double* d_loglik,
                  const double* d_alpha, const double* d_beta,
                  int T, int N, cudaStream_t s);

void launch_xi(double* d_A_num, const double* d_alpha,
               const double* d_logA, const double* d_logB,
               const double* d_beta, const double* d_loglik,
               int T, int N, cudaStream_t s);

void launch_mu_accumulate(double* d_mu_out, double* d_gamma_sum,
                          const double* d_gamma, const double* d_obs,
                          int T, int N, int D, cudaStream_t s);

void launch_normalize_mu(double* d_mu, const double* d_mu_out,
                         const double* d_gamma_sum,
                         int N, int D, cudaStream_t s);

void launch_sigma_accumulate(double* d_sigma_out, const double* d_gamma,
                              const double* d_obs, const double* d_mu,
                              int T, int N, int D, cudaStream_t s);

} // namespace regime
#endif // REGIME_CUDA_ENABLED
