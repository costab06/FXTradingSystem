#pragma once
// Device-side constants and helpers shared across all .cu files.
// Include this at the top of every .cu file.

#include <cuda_runtime.h>
#include <math.h>   // CUDA device math: exp, log, fmax, fabs

// Mirror of the host-side constants
__device__ __constant__ double d_LOG_2PI  = 1.8378770664093454836;
__device__ __constant__ double d_MIN_VAR  = 1e-6;
__device__ __constant__ double d_MIN_PROB = 1e-300;
__device__ __constant__ double d_NEG_INF  = -1e300;

// ---------------------------------------------------------------------------
// Log-sum-exp for a fixed-size array in registers (N <= 8)
// ---------------------------------------------------------------------------
__device__ __forceinline__
double lse_array(const double* arr, int n) {
    double hi = arr[0];
    for (int i = 1; i < n; ++i)
        if (arr[i] > hi) hi = arr[i];
    if (hi <= -1e299) return hi;   // all -inf

    double acc = 0.0;
    for (int i = 0; i < n; ++i)
        acc += exp(arr[i] - hi);
    return hi + log(acc);
}

// ---------------------------------------------------------------------------
// Log-sum-exp over N elements accessed via stride (for column access)
// ---------------------------------------------------------------------------
__device__ __forceinline__
double lse_stride(const double* base, int n, int stride) {
    double hi = base[0];
    for (int i = 1; i < n; ++i) {
        double v = base[i * stride];
        if (v > hi) hi = v;
    }
    if (hi <= -1e299) return hi;

    double acc = 0.0;
    for (int i = 0; i < n; ++i)
        acc += exp(base[i * stride] - hi);
    return hi + log(acc);
}
