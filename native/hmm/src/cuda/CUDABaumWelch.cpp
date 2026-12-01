// CUDABaumWelch.cpp — compiled by g++, NOT nvcc.
// Uses cuda_runtime_api.h (plain C API) and Eigen.
// Kernel launches are delegated to hmm_kernels.cu via hmm_launchers.h.
#ifdef REGIME_CUDA_ENABLED

#include "cuda/CUDABaumWelch.h"
#include "cuda/hmm_launchers.h"
#include "model/BaumWelch.h"
#include "utils.h"
#include <cuda_runtime.h>
#include <Eigen/Dense>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <string>

namespace regime {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) \
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(_e)); \
} while(0)

static void safe_free(double*& p) { if (p) { cudaFree(p); p = nullptr; } }

// ---------------------------------------------------------------------------
// DeviceBuffers
// ---------------------------------------------------------------------------

DeviceBuffers::DeviceBuffers(DeviceBuffers&& o) noexcept
    : d_obs(o.d_obs), owns_obs(o.owns_obs),
      d_log_pi(o.d_log_pi), d_logA(o.d_logA),
      d_mu(o.d_mu), d_sigma(o.d_sigma),
      d_logB(o.d_logB), d_alpha(o.d_alpha),
      d_beta(o.d_beta), d_gamma(o.d_gamma),
      d_A_num(o.d_A_num), d_mu_out(o.d_mu_out),
      d_sigma_out(o.d_sigma_out), d_gamma_sum(o.d_gamma_sum),
      d_loglik(o.d_loglik),
      T(o.T), N(o.N), D(o.D)
{
    o.d_obs = o.d_log_pi = o.d_logA = o.d_mu = o.d_sigma = nullptr;
    o.d_logB = o.d_alpha = o.d_beta = o.d_gamma = nullptr;
    o.d_A_num = o.d_mu_out = o.d_sigma_out = o.d_gamma_sum = o.d_loglik = nullptr;
}

DeviceBuffers& DeviceBuffers::operator=(DeviceBuffers&& o) noexcept {
    if (this != &o) {
        release();
        T = o.T; N = o.N; D = o.D; owns_obs = o.owns_obs;
        d_obs = o.d_obs; d_log_pi = o.d_log_pi; d_logA = o.d_logA;
        d_mu = o.d_mu; d_sigma = o.d_sigma;
        d_logB = o.d_logB; d_alpha = o.d_alpha;
        d_beta = o.d_beta; d_gamma = o.d_gamma;
        d_A_num = o.d_A_num; d_mu_out = o.d_mu_out;
        d_sigma_out = o.d_sigma_out; d_gamma_sum = o.d_gamma_sum;
        d_loglik = o.d_loglik;
        o.d_obs = o.d_log_pi = o.d_logA = o.d_mu = o.d_sigma = nullptr;
        o.d_logB = o.d_alpha = o.d_beta = o.d_gamma = nullptr;
        o.d_A_num = o.d_mu_out = o.d_sigma_out = o.d_gamma_sum = o.d_loglik = nullptr;
    }
    return *this;
}

void DeviceBuffers::alloc_working_buffers() {
    CUDA_CHECK(cudaMalloc(&d_log_pi,    (size_t)N   * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_logA,      (size_t)N*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_mu,        (size_t)N*D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sigma,     (size_t)N*D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_logB,      (size_t)T*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_alpha,     (size_t)T*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_beta,      (size_t)T*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_gamma,     (size_t)T*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_A_num,     (size_t)N*N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_mu_out,    (size_t)N*D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sigma_out, (size_t)N*D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_gamma_sum, (size_t)N   * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_loglik,    sizeof(double)));
}

void DeviceBuffers::allocate(const Eigen::MatrixXd& observations, int n_states) {
    T = (int)observations.rows();
    D = (int)observations.cols();
    N = n_states;
    owns_obs = true;

    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> obs_rm = observations;
    CUDA_CHECK(cudaMalloc(&d_obs, (size_t)T * D * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_obs, obs_rm.data(), (size_t)T * D * sizeof(double),
                          cudaMemcpyHostToDevice));
    alloc_working_buffers();
}

void DeviceBuffers::allocate_except_obs(int _T, int _N, int _D) {
    T = _T; N = _N; D = _D;
    owns_obs = false;
    d_obs = nullptr;
    alloc_working_buffers();
}

void DeviceBuffers::upload_params(const HMMParams& p, cudaStream_t s) const {
    // log_pi
    Eigen::VectorXd lpi = p.pi.array().max(MIN_PROB).log();
    CUDA_CHECK(cudaMemcpyAsync(d_log_pi, lpi.data(), (size_t)N * sizeof(double),
                               cudaMemcpyHostToDevice, s));
    // logA (row-major)
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> lA_rm =
        p.A.array().max(MIN_PROB).log().matrix();
    CUDA_CHECK(cudaMemcpyAsync(d_logA, lA_rm.data(), (size_t)N*N * sizeof(double),
                               cudaMemcpyHostToDevice, s));
    // mu (row-major)
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> mu_rm = p.mu;
    CUDA_CHECK(cudaMemcpyAsync(d_mu, mu_rm.data(), (size_t)N*D * sizeof(double),
                               cudaMemcpyHostToDevice, s));
    // sigma/variance (row-major)
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> sig_rm = p.sigma;
    CUDA_CHECK(cudaMemcpyAsync(d_sigma, sig_rm.data(), (size_t)N*D * sizeof(double),
                               cudaMemcpyHostToDevice, s));
}

double DeviceBuffers::download_mstep(HMMParams& p, cudaStream_t s) const {
    std::vector<double> h_A_num(N*N), h_mu_out(N*D), h_sigma_out(N*D),
                        h_gamma_sum(N), h_gamma0(N);
    double h_loglik = 0.0;

    CUDA_CHECK(cudaMemcpyAsync(h_A_num.data(),     d_A_num,     (size_t)N*N * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_mu_out.data(),    d_mu_out,    (size_t)N*D * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_sigma_out.data(), d_sigma_out, (size_t)N*D * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_gamma_sum.data(), d_gamma_sum, (size_t)N   * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h_gamma0.data(),    d_gamma,     (size_t)N   * sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&h_loglik,          d_loglik,    sizeof(double),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    // pi = gamma[0]
    for (int k = 0; k < N; ++k)
        p.pi[k] = std::max(h_gamma0[k], 1e-10);

    // A: normalize by gamma_sum
    for (int i = 0; i < N; ++i) {
        double denom = std::max(h_gamma_sum[i], 1e-10);
        for (int j = 0; j < N; ++j)
            p.A(i, j) = h_A_num[i * N + j] / denom;
    }

    // mu
    for (int k = 0; k < N; ++k) {
        double gs = std::max(h_gamma_sum[k], 1e-10);
        for (int d = 0; d < D; ++d)
            p.mu(k, d) = h_mu_out[k * D + d] / gs;
    }

    // sigma (variance) with floor
    for (int k = 0; k < N; ++k) {
        double gs = std::max(h_gamma_sum[k], 1e-10);
        for (int d = 0; d < D; ++d)
            p.sigma(k, d) = std::max(h_sigma_out[k * D + d] / gs, MIN_VARIANCE);
    }

    p.normalize();
    return h_loglik;
}

void DeviceBuffers::release() {
    if (owns_obs) safe_free(d_obs); else d_obs = nullptr;
    safe_free(d_log_pi);    safe_free(d_logA);
    safe_free(d_mu);        safe_free(d_sigma);
    safe_free(d_logB);      safe_free(d_alpha);
    safe_free(d_beta);      safe_free(d_gamma);
    safe_free(d_A_num);     safe_free(d_mu_out);
    safe_free(d_sigma_out); safe_free(d_gamma_sum);
    safe_free(d_loglik);
}

// ---------------------------------------------------------------------------
// CUDABaumWelch
// ---------------------------------------------------------------------------

bool CUDABaumWelch::is_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

CUDABaumWelch::CUDABaumWelch(const Eigen::MatrixXd& observations, int /*max_states*/)
    : T_((int)observations.rows()), D_((int)observations.cols()),
      obs_host_(observations)
{
    if (!is_available()) return;
    try {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> obs_rm = observations;
        size_t bytes = (size_t)T_ * D_ * sizeof(double);
        CUDA_CHECK(cudaMalloc(&d_obs_shared_, bytes));
        CUDA_CHECK(cudaMemcpy(d_obs_shared_, obs_rm.data(), bytes, cudaMemcpyHostToDevice));
        valid_ = true;
    } catch (...) {
        valid_ = false;
    }
}

CUDABaumWelch::~CUDABaumWelch() {
    if (d_obs_shared_) { cudaFree(d_obs_shared_); d_obs_shared_ = nullptr; }
}

// ---------------------------------------------------------------------------
// run_em
// ---------------------------------------------------------------------------
TrainingResult CUDABaumWelch::run_em(DeviceBuffers& buf, cudaStream_t stream,
                                     int n_states, int max_iter, double tol,
                                     unsigned seed) const
{
    const int T = buf.T, N = n_states, D = buf.D;

    TrainingResult result;
    result.params = init_params(obs_host_, N, seed);
    HMMParams& p  = result.params;

    buf.upload_params(p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double prev_ll = -1e300;
    double h_loglik = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        // ---- E-step ----
        launch_emission(buf.d_logB, buf.d_obs, buf.d_mu, buf.d_sigma,
                        T, N, D, stream);
        launch_forward(buf.d_alpha, buf.d_log_pi, buf.d_logA, buf.d_logB,
                       T, N, stream);
        launch_backward(buf.d_beta, buf.d_logA, buf.d_logB, T, N, stream);
        launch_gamma(buf.d_gamma, buf.d_loglik, buf.d_alpha, buf.d_beta,
                     T, N, stream);

        // Sync to get log-likelihood for convergence check
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(&h_loglik, buf.d_loglik, sizeof(double),
                              cudaMemcpyDeviceToHost));

        result.log_likelihoods.push_back(h_loglik);
        ++result.n_iterations;

        if (iter > 0 && std::fabs(h_loglik - prev_ll) < tol) {
            result.converged = true;
            break;
        }
        prev_ll = h_loglik;

        // ---- M-step ----
        CUDA_CHECK(cudaMemsetAsync(buf.d_A_num,     0, (size_t)N*N * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(buf.d_mu_out,    0, (size_t)N*D * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(buf.d_sigma_out, 0, (size_t)N*D * sizeof(double), stream));
        CUDA_CHECK(cudaMemsetAsync(buf.d_gamma_sum, 0, (size_t)N   * sizeof(double), stream));

        launch_xi(buf.d_A_num, buf.d_alpha, buf.d_logA, buf.d_logB,
                  buf.d_beta, buf.d_loglik, T, N, stream);
        launch_mu_accumulate(buf.d_mu_out, buf.d_gamma_sum, buf.d_gamma,
                             buf.d_obs, T, N, D, stream);
        launch_normalize_mu(buf.d_mu, buf.d_mu_out, buf.d_gamma_sum, N, D, stream);
        launch_sigma_accumulate(buf.d_sigma_out, buf.d_gamma, buf.d_obs,
                                buf.d_mu, T, N, D, stream);

        buf.download_mstep(p, stream);  // syncs stream internally
        buf.upload_params(p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    result.params = sort_states_by_mu(result.params);
    return result;
}

TrainingResult CUDABaumWelch::train(int n_states, int max_iter, double tol,
                                    unsigned seed) const
{
    if (!valid_)
        throw std::runtime_error("CUDABaumWelch: no valid CUDA device");

    DeviceBuffers buf;
    buf.allocate_except_obs(T_, n_states, D_);
    buf.d_obs = d_obs_shared_;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    TrainingResult result;
    try {
        result = run_em(buf, stream, n_states, max_iter, tol, seed);
    } catch (...) {
        buf.d_obs = nullptr;
        cudaStreamDestroy(stream);
        throw;
    }
    buf.d_obs = nullptr;
    CUDA_CHECK(cudaStreamDestroy(stream));
    return result;
}

TrainingResult CUDABaumWelch::train_multi_restart(int n_states, int n_restarts,
                                                   int max_iter, double tol,
                                                   unsigned base_seed) const
{
    if (!valid_)
        throw std::runtime_error("CUDABaumWelch: no valid CUDA device");

    std::vector<DeviceBuffers> bufs(n_restarts);
    std::vector<cudaStream_t>  streams(n_restarts);
    std::vector<TrainingResult> results(n_restarts);

    for (int r = 0; r < n_restarts; ++r) {
        bufs[r].allocate_except_obs(T_, n_states, D_);
        bufs[r].d_obs = d_obs_shared_;
        CUDA_CHECK(cudaStreamCreate(&streams[r]));
    }

    bool had_error = false;
    for (int r = 0; r < n_restarts; ++r) {
        try {
            results[r] = run_em(bufs[r], streams[r], n_states, max_iter, tol,
                                base_seed + (unsigned)r);
        } catch (...) {
            had_error = true;
        }
    }

    for (int r = 0; r < n_restarts; ++r) {
        bufs[r].d_obs = nullptr;
        cudaStreamDestroy(streams[r]);
    }

    if (had_error)
        throw std::runtime_error("CUDABaumWelch: one or more restarts failed");

    int    best_r  = 0;
    double best_ll = -1e300;
    for (int r = 0; r < n_restarts; ++r) {
        double ll = results[r].log_likelihoods.empty()
                    ? -1e300 : results[r].log_likelihoods.back();
        if (ll > best_ll) { best_ll = ll; best_r = r; }
    }
    return std::move(results[best_r]);
}

} // namespace regime
#endif // REGIME_CUDA_ENABLED
