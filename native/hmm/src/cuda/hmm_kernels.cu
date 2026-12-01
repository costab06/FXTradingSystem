// hmm_kernels.cu
// INTENTIONALLY minimal includes — no Eigen, no C++ stdlib headers —
// to avoid nvcc 11.5 + GCC 11 std_function.h template-parse failures.
#ifdef REGIME_CUDA_ENABLED

#include <cuda_runtime.h>
#include "cuda/hmm_device_utils.cuh"
#include "cuda/hmm_launchers.h"

namespace regime {

static constexpr int MAX_N = 8;   // N capped at 8 (fixed device arrays)

// ===========================================================================
// Kernels
// ===========================================================================

// 1. Log-emission  log_B[T x N]
__global__ static void k_log_emission(
    const double* __restrict__ d_obs,
    const double* __restrict__ d_mu,
    const double* __restrict__ d_sigma,   // variances
    double* __restrict__ d_logB,
    int T, int N, int D)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= T || k >= N) return;

    double ll = -0.5 * D * d_LOG_2PI;
    for (int d = 0; d < D; ++d) {
        double var  = d_sigma[k * D + d];
        if (var < d_MIN_VAR) var = d_MIN_VAR;
        double diff = d_obs[t * D + d] - d_mu[k * D + d];
        ll += -0.5 * (log(var) + diff * diff / var);
    }
    d_logB[t * N + k] = ll;
}

// 2. Log-forward  log_alpha[T x N] — single block, N threads
__global__ static void k_log_forward(
    const double* __restrict__ d_log_pi,
    const double* __restrict__ d_logA,
    const double* __restrict__ d_logB,
    double* __restrict__ d_alpha,
    int T, int N)
{
    int k = (int)threadIdx.x;
    if (k >= N) return;

    d_alpha[k] = d_log_pi[k] + d_logB[k];
    __syncthreads();

    for (int t = 1; t < T; ++t) {
        const double* prev = d_alpha + (t-1) * N;
        double buf[MAX_N];
        for (int i = 0; i < N; ++i)
            buf[i] = prev[i] + d_logA[i * N + k];
        d_alpha[t * N + k] = lse_array(buf, N) + d_logB[t * N + k];
        __syncthreads();
    }
}

// 3. Log-backward  log_beta[T x N] — single block, N threads
__global__ static void k_log_backward(
    const double* __restrict__ d_logA,
    const double* __restrict__ d_logB,
    double* __restrict__ d_beta,
    int T, int N)
{
    int k = (int)threadIdx.x;
    if (k >= N) return;

    d_beta[(T-1) * N + k] = 0.0;
    __syncthreads();

    for (int t = T-2; t >= 0; --t) {
        const double* nb = d_logB + (t+1) * N;
        const double* bb = d_beta + (t+1) * N;
        double buf[MAX_N];
        for (int j = 0; j < N; ++j)
            buf[j] = d_logA[k * N + j] + nb[j] + bb[j];
        d_beta[t * N + k] = lse_array(buf, N);
        __syncthreads();
    }
}

// 4. Gamma + loglik — one thread per t
__global__ static void k_gamma(
    const double* __restrict__ d_alpha,
    const double* __restrict__ d_beta,
    double* __restrict__ d_gamma,
    double* __restrict__ d_loglik,
    int T, int N)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    double buf[MAX_N];
    for (int k = 0; k < N; ++k)
        buf[k] = d_alpha[t * N + k] + d_beta[t * N + k];
    double log_Z = lse_array(buf, N);

    double* g = d_gamma + t * N;
    for (int k = 0; k < N; ++k)
        g[k] = exp(buf[k] - log_Z);

    if (t == 0) *d_loglik = log_Z;
}

// 5. Xi accumulate → d_A_num[N x N] — one thread per t in [0, T-2]
__global__ static void k_xi_accumulate(
    const double* __restrict__ d_alpha,
    const double* __restrict__ d_logA,
    const double* __restrict__ d_logB,
    const double* __restrict__ d_beta,
    const double* __restrict__ d_loglik,
    double* d_A_num,
    int T, int N)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T-1) return;

    double ll = *d_loglik;
    const double* al = d_alpha + t * N;
    const double* nb = d_logB  + (t+1) * N;
    const double* bb = d_beta  + (t+1) * N;

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double xi_ij = exp(al[i] + d_logA[i * N + j] + nb[j] + bb[j] - ll);
            atomicAdd(&d_A_num[i * N + j], xi_ij);
        }
}

// 6. Mu + gamma_sum accumulate — one thread per (k, d)
__global__ static void k_mu_accumulate(
    const double* __restrict__ d_gamma,
    const double* __restrict__ d_obs,
    double* d_mu_out,
    double* d_gamma_sum,
    int T, int N, int D)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= N || d >= D) return;

    double sg = 0.0, sgx = 0.0;
    for (int t = 0; t < T; ++t) {
        double g = d_gamma[t * N + k];
        sg  += g;
        sgx += g * d_obs[t * D + d];
    }
    d_mu_out[k * D + d] = sgx;
    if (d == 0) d_gamma_sum[k] = sg;
}

// 7. Normalize mu in-place: d_mu[k,d] = d_mu_out[k,d] / d_gamma_sum[k]
__global__ static void k_normalize_mu(
    const double* __restrict__ d_mu_out,
    const double* __restrict__ d_gamma_sum,
    double* d_mu,
    int N, int D)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= N || d >= D) return;

    double gs = d_gamma_sum[k];
    if (gs < 1e-10) gs = 1e-10;
    d_mu[k * D + d] = d_mu_out[k * D + d] / gs;
}

// 8. Sigma (variance) accumulate — one thread per (k, d)
__global__ static void k_sigma_accumulate(
    const double* __restrict__ d_gamma,
    const double* __restrict__ d_obs,
    const double* __restrict__ d_mu,
    double* d_sigma_out,
    int T, int N, int D)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= N || d >= D) return;

    double mu_kd = d_mu[k * D + d];
    double acc = 0.0;
    for (int t = 0; t < T; ++t) {
        double diff = d_obs[t * D + d] - mu_kd;
        acc += d_gamma[t * N + k] * diff * diff;
    }
    d_sigma_out[k * D + d] = acc;
}

// ===========================================================================
// Launcher wrappers (plain C++ — no Eigen, called from CUDABaumWelch.cpp)
// ===========================================================================

void launch_emission(double* d_logB, const double* d_obs,
                     const double* d_mu, const double* d_sigma,
                     int T, int N, int D, cudaStream_t s)
{
    dim3 blk(32, 4);
    dim3 grd((T + 31) / 32, (N + 3) / 4);
    k_log_emission<<<grd, blk, 0, s>>>(d_obs, d_mu, d_sigma, d_logB, T, N, D);
}

void launch_forward(double* d_alpha, const double* d_log_pi,
                    const double* d_logA, const double* d_logB,
                    int T, int N, cudaStream_t s)
{
    k_log_forward<<<1, N, 0, s>>>(d_log_pi, d_logA, d_logB, d_alpha, T, N);
}

void launch_backward(double* d_beta, const double* d_logA,
                     const double* d_logB, int T, int N, cudaStream_t s)
{
    k_log_backward<<<1, N, 0, s>>>(d_logA, d_logB, d_beta, T, N);
}

void launch_gamma(double* d_gamma, double* d_loglik,
                  const double* d_alpha, const double* d_beta,
                  int T, int N, cudaStream_t s)
{
    dim3 blk(128);
    dim3 grd((T + 127) / 128);
    k_gamma<<<grd, blk, 0, s>>>(d_alpha, d_beta, d_gamma, d_loglik, T, N);
}

void launch_xi(double* d_A_num, const double* d_alpha,
               const double* d_logA, const double* d_logB,
               const double* d_beta, const double* d_loglik,
               int T, int N, cudaStream_t s)
{
    dim3 blk(128);
    dim3 grd((T - 1 + 127) / 128);
    k_xi_accumulate<<<grd, blk, 0, s>>>(
        d_alpha, d_logA, d_logB, d_beta, d_loglik, d_A_num, T, N);
}

void launch_mu_accumulate(double* d_mu_out, double* d_gamma_sum,
                           const double* d_gamma, const double* d_obs,
                           int T, int N, int D, cudaStream_t s)
{
    dim3 blk(4, 8);
    dim3 grd((N + 3) / 4, (D + 7) / 8);
    k_mu_accumulate<<<grd, blk, 0, s>>>(d_gamma, d_obs, d_mu_out, d_gamma_sum, T, N, D);
}

void launch_normalize_mu(double* d_mu, const double* d_mu_out,
                          const double* d_gamma_sum, int N, int D, cudaStream_t s)
{
    dim3 blk(4, 8);
    dim3 grd((N + 3) / 4, (D + 7) / 8);
    k_normalize_mu<<<grd, blk, 0, s>>>(d_mu_out, d_gamma_sum, d_mu, N, D);
}

void launch_sigma_accumulate(double* d_sigma_out, const double* d_gamma,
                              const double* d_obs, const double* d_mu,
                              int T, int N, int D, cudaStream_t s)
{
    dim3 blk(4, 8);
    dim3 grd((N + 3) / 4, (D + 7) / 8);
    k_sigma_accumulate<<<grd, blk, 0, s>>>(d_gamma, d_obs, d_mu, d_sigma_out, T, N, D);
}

} // namespace regime
#endif // REGIME_CUDA_ENABLED
