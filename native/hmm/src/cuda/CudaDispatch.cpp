#include "cuda/CudaDispatch.h"
#include "model/BaumWelch.h"
#include <string>

#ifdef REGIME_CUDA_ENABLED
#include "cuda/CUDABaumWelch.h"
#include <cuda_runtime.h>
#endif

namespace regime {

bool cuda_is_available() {
#ifdef REGIME_CUDA_ENABLED
    return CUDABaumWelch::is_available();
#else
    return false;
#endif
}

std::string cuda_device_name() {
#ifdef REGIME_CUDA_ENABLED
    if (!CUDABaumWelch::is_available()) return "none";
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    return std::string(prop.name)
           + "  sm_" + std::to_string(prop.major) + std::to_string(prop.minor)
           + "  " + std::to_string(prop.totalGlobalMem / (1024*1024)) + " MB";
#else
    return "none (CUDA not compiled)";
#endif
}

TrainingResult baum_welch_gpu(const Eigen::MatrixXd& observations,
                               int      n_states,
                               int      n_restarts,
                               int      max_iter,
                               double   tol,
                               unsigned base_seed)
{
#ifdef REGIME_CUDA_ENABLED
    if (CUDABaumWelch::is_available()) {
        CUDABaumWelch gpu(observations, n_states);
        if (gpu.is_valid()) {
            if (n_restarts > 1)
                return gpu.train_multi_restart(n_states, n_restarts, max_iter, tol, base_seed);
            else
                return gpu.train(n_states, max_iter, tol, base_seed);
        }
    }
#endif
    // CPU fallback
    if (n_restarts > 1)
        return baum_welch_multi_restart(observations, n_states, n_restarts, max_iter, tol, base_seed);
    return baum_welch(observations, n_states, max_iter, tol, base_seed);
}

} // namespace regime
