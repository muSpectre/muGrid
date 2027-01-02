/**
 * @file   linalg_gpu.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   29 Dec 2025
 *
 * @brief  Unified CUDA/HIP implementations of linear algebra operations
 *
 * This file provides GPU implementations that work with both CUDA and HIP
 * backends. The kernel code is identical; only the launch mechanism and
 * runtime API differ, which are abstracted via macros.
 *
 * The Real and Complex paths share a single source. Each kernel is written
 * once as a template over a device scalar type — `Real`/`float` for real
 * fields and the lightweight `DeviceComplex`/`DeviceComplex32` below for
 * complex fields — and the
 * sesquilinear-vs-bilinear difference is isolated in the `conj_product` trait
 * (mirroring internal::conj_product in linalg_host.cc). The public
 * <Real, DeviceSpace> / <Complex, DeviceSpace> entry points are thin
 * delegators to one generic body per operation, so there is no per-type kernel
 * copy to keep in sync. `DeviceComplex` is a tiny `__host__ __device__`
 * aggregate (no thrust, no cuComplex) and is bit-compatible with
 * std::complex<Real>, so complex field buffers are reinterpret_cast to it.
 *
 * Reductions are two-pass: a grid-stride kernel in which every thread sums
 * its elements in the accumulator type (double for single-precision
 * fields), followed by a shared-memory tree reduction per block, writes one
 * partial sum per block; a single-block kernel then reduces the partial
 * sums, and one device->host copy returns the result. Work is O(N); the
 * tree has depth log2(REDUCE_BLOCK_SIZE). Pairwise (tree) summation of the
 * per-thread sums also keeps the rounding error lower than one long serial
 * sum would.
 *
 * Copyright © 2024 Lars Pastewka
 *
 * µGrid is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3, or (at
 * your option) any later version.
 *
 * µGrid is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with µGrid; see the file COPYING. If not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */

#include "linalg/linalg.hh"
#include "kokkos/kokkos_linalg.hh"
#include "collection/field_collection.hh"
#include "collection/field_collection_global.hh"
#include "core/exception.hh"

#include "memory/gpu_runtime.hh"

#include <map>
#include "memory/device_alloc.hh"

#include <algorithm>
#include <cstdint>
#include <type_traits>

#if defined(MUGRID_ENABLE_CUDA)
    using DeviceSpace = muGrid::CUDASpace;
#elif defined(MUGRID_ENABLE_HIP)
    using DeviceSpace = muGrid::ROCmSpace;
#endif

namespace muGrid {
namespace linalg {

namespace gpu_kernels {

// Block size for 1D kernels
constexpr int BLOCK_SIZE = 256;
constexpr int REDUCE_BLOCK_SIZE = 256;

// Blocks to launch for a reduction over `n` elements.
//
// One block per REDUCE_BLOCK_SIZE elements gives every thread a single
// element, so each thread pays a full shared-memory tree reduction
// (log2(blockDim) __syncthreads rounds) to contribute its few loads. The
// reduction kernels all carry a grid-stride loop, so launching fewer,
// longer-lived blocks amortises that tree over many elements instead.
//
// The cap is a plain constant rather than a device query: it only has to be
// large enough to fill any GPU (several blocks per SM even on a
// many-hundred-SM device) and small enough to amortise the tree, and the
// measured optimum is broad.
//
// Below the cap every thread is given REDUCE_ELEMENTS_PER_THREAD elements, not
// one. The tree is double-precision work that every warp of a block executes
// at every level, and on a device whose double-precision throughput is a
// fraction of its single-precision one (1/64 on consumer GPUs) it is what a
// reduction over a field that fits the cache is bound by: with one block per
// REDUCE_BLOCK_SIZE elements the tree was 45-75% of a kernel's double-precision
// instructions at 64^3 (Nsight Compute, 14-SM laptop GPU), and fewer blocks
// took a third off its time. Fields large enough to be bound by memory
// bandwidth instead reach the cap, where more threads keep more loads in
// flight.
//
// A thread's elements are a serial chain of loads, though, so the smallest
// fields want the opposite: with too few blocks the kernel takes as long as
// one thread's chain while most of the device idles (five blocks for 18^3 x 3
// took three times as long as 69). Up to REDUCE_MIN_BLOCKS blocks there is
// therefore still one block per REDUCE_BLOCK_SIZE elements.
constexpr int REDUCE_MAX_BLOCKS = 1024;
constexpr int REDUCE_MIN_BLOCKS = 64;
constexpr int REDUCE_ELEMENTS_PER_THREAD = 16;

inline int reduction_blocks(Index_t n) {
    constexpr Index_t per_block =
        static_cast<Index_t>(REDUCE_BLOCK_SIZE) * REDUCE_ELEMENTS_PER_THREAD;
    // One element per thread, at most REDUCE_MIN_BLOCKS blocks of them...
    const Index_t full = (n + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    const Index_t floor = full < REDUCE_MIN_BLOCKS ? full : REDUCE_MIN_BLOCKS;
    // ...then REDUCE_ELEMENTS_PER_THREAD per thread, up to the cap.
    const Index_t wanted = (n + per_block - 1) / per_block;
    const Index_t blocks = wanted > floor ? wanted : floor;
    return static_cast<int>(blocks < REDUCE_MAX_BLOCKS ? blocks
                                                       : REDUCE_MAX_BLOCKS);
}

/* ---------------------------------------------------------------------- */
/* Device scalar abstraction                                              */
/*                                                                        */
/* Device code has no std::complex (its operators are not __device__) and */
/* we deliberately avoid thrust/cuComplex so the same source compiles     */
/* under both nvcc and hipcc. DeviceComplex is a minimal aggregate, layout-*/
/* compatible with std::complex<Real> (two contiguous Reals), so complex   */
/* field data is reinterpret_cast to it. conj_product carries the          */
/* sesquilinear (complex) vs bilinear (real) choice — the single point of  */
/* difference between the two scalar types — and sq_norm returns the real  */
/* squared magnitude used by the fused norm reductions.                    */
/* ---------------------------------------------------------------------- */

// Templated on the underlying real type RT so it serves both double (Complex)
// and single (Complex32) precision; the field buffer is reinterpret_cast to it.
template <typename RT>
struct DeviceComplexT {
    RT re, im;
    // Defining member operators keeps DeviceComplexT an aggregate in C++17
    // (no user-provided constructors), so `DeviceComplexT{}` zero-initialises
    // and `DeviceComplexT{re, im}` brace-initialises as usual.
    __host__ __device__ DeviceComplexT& operator+=(DeviceComplexT o) {
        re += o.re;
        im += o.im;
        return *this;
    }
};
using DeviceComplex = DeviceComplexT<Real>;
using DeviceComplex32 = DeviceComplexT<float>;

template <typename RT>
__host__ __device__ inline DeviceComplexT<RT> operator+(DeviceComplexT<RT> a,
                                                        DeviceComplexT<RT> b) {
    return {a.re + b.re, a.im + b.im};
}
template <typename RT>
__host__ __device__ inline DeviceComplexT<RT> operator-(DeviceComplexT<RT> a,
                                                        DeviceComplexT<RT> b) {
    return {a.re - b.re, a.im - b.im};
}
template <typename RT>
__host__ __device__ inline DeviceComplexT<RT> operator*(DeviceComplexT<RT> a,
                                                        DeviceComplexT<RT> b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// Sesquilinear product: conj(a)*b for complex, a*b for real. Mirrors
// internal::conj_product in linalg_host.cc.
template <typename T>
__host__ __device__ inline T conj_product(T a, T b) {
    return a * b;  // real: bilinear
}
template <typename RT>
__host__ __device__ inline DeviceComplexT<RT>
conj_product(DeviceComplexT<RT> a, DeviceComplexT<RT> b) {
    // complex: sesquilinear conj(a)*b (Array API vecdot convention)
    return {a.re * b.re + a.im * b.im, a.re * b.im - a.im * b.re};
}

// Real squared magnitude |x|^2. There is deliberately no fp32 overload:
// callers widen() first, so the square itself is always formed in double.
// Squaring in fp32 and widening afterwards loses half the mantissa and
// overflows at |x| ~ 1.8e19, far below what the accumulator can hold.
__host__ __device__ inline Real sq_norm(Real x) { return x * x; }
template <typename RT>
__host__ __device__ inline RT sq_norm(DeviceComplexT<RT> x) {
    return x.re * x.re + x.im * x.im;
}

/**
 * Accumulator type for the dot reductions: single-precision partial sums are
 * promoted to double precision (float -> Real, DeviceComplex32 ->
 * DeviceComplex), mirroring internal::promoted_t in linalg_host.cc and the
 * double accumulation used by axpy_norm_sq_kernel and
 * interior_three_dots_kernel. The launchers also *return* this type rather
 * than narrowing back to the device scalar: see linalg::reduction_result in
 * linalg.hh — narrowing would overflow to infinity on large single-precision
 * solves and stall CG silently. This is the device-side mirror of that
 * trait (it maps the DeviceComplex* types, which the public one does not
 * know about).
 */
template <typename T>
struct reduce_acc {
    using type = T;
};
template <>
struct reduce_acc<float> {
    using type = Real;
};
template <>
struct reduce_acc<DeviceComplex32> {
    using type = DeviceComplex;
};
template <typename T>
using ReduceAcc = typename reduce_acc<T>::type;

// Widen a device scalar to its accumulator type (identity in double).
__host__ __device__ inline Real widen(Real x) { return x; }
__host__ __device__ inline Real widen(float x) { return x; }
__host__ __device__ inline DeviceComplex widen(DeviceComplex x) { return x; }
__host__ __device__ inline DeviceComplex widen(DeviceComplex32 x) {
    return {x.re, x.im};
}

/* ---------------------------------------------------------------------- */
/* Element-wise kernels (full buffer operations)                          */
/*                                                                         */
/* One template per operation serves both Real and DeviceComplex.          */
/* ---------------------------------------------------------------------- */

// AXPY kernel: y = alpha * x + y
template <typename T>
__global__ void axpy_kernel(T alpha, const T* x, T* y, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        y[idx] += alpha * x[idx];
    }
}

// Scale kernel: x = alpha * x
template <typename T>
__global__ void scal_kernel(T alpha, T* x, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        x[idx] = alpha * x[idx];
    }
}

// Copy kernel: dst = src
template <typename T>
__global__ void copy_kernel(const T* src, T* dst, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

// AXPBY kernel: y = alpha * x + beta * y
template <typename T>
__global__ void axpby_kernel(T alpha, const T* x, T beta, T* y, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        y[idx] = alpha * x[idx] + beta * y[idx];
    }
}

/**
 * Fused AXPY + norm_sq kernel: y = alpha * x + y, returns partial ||y||²
 * Each block computes AXPY for its elements AND accumulates partial norm.
 * The squared norm is real-valued for both scalar types (sq_norm), so the
 * partial sums are Real regardless of T.
 */
template <typename T>
__global__ void axpy_norm_sq_kernel(T alpha, const T* x, T* y,
                                    Real* partial_sums, Index_t n) {
    __shared__ Real shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t idx = global_thread_x();

    // Fused: update y AND accumulate squared norm
    Real sum = 0.0;
    while (idx < n) {
        T new_y = y[idx] + alpha * x[idx];
        y[idx] = new_y;
        // Widen before squaring — an fp32 square both loses precision and
        // overflows well before the double accumulator would.
        sum += sq_norm(widen(new_y));
        idx += grid_stride_x();
    }
    shared_data[tid] = sum;
    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }

    // Write block result
    if (tid == 0) {
        partial_sums[blockIdx.x] = shared_data[0];
    }
}

/**
 * Fused AXPY over the full buffer with the squared norm of the *interior*
 * only, in one pass: y = alpha * x + y everywhere (ghosts included, as for
 * plain axpy), and the per-block partial sums of |y|^2 over the non-ghost
 * entries. The unfused alternative -- axpy, then an interior reduction --
 * reads y a second time, four passes over memory where this makes three.
 *
 * The buffer is walked as `nb_rows` contiguous rows of `row_len` elements,
 * one row per x-line: for structure-of-arrays fields a row is one component
 * of one (y, z) line (row_len = NX), for array-of-structures fields all
 * components of it, interleaved (row_len = NX * nb_dofs). Row `r` covers
 * (y, z) line `r % nb_lines` -- iy = line % NY, iz = line / NY -- and is
 * interior in y and z if those are; its interior elements are
 * [x_begin, x_end) within the row. Each group of ROW_THREADS threads takes a
 * whole row and strides along it, so accesses stay coalesced and the
 * interior test costs one division per row, not per element. A group rather
 * than the whole block per row: an x-line is often shorter than a block (130
 * elements at 128^3), and a block on one row would leave half its threads
 * idle.
 */
constexpr int AXPY_NORM_ROW_THREADS = 32;

template <typename T>
__global__ void axpy_interior_norm_sq_kernel(
    T alpha, const T* x, T* y, Real* partial_sums, Index_t nb_rows,
    Index_t row_len, Index_t nb_lines, Index_t ny, Index_t y0, Index_t y1,
    Index_t z0, Index_t z1, Index_t x_begin, Index_t x_end) {
    __shared__ Real shared_data[REDUCE_BLOCK_SIZE];
    const Index_t tid = threadIdx.x;
    const Index_t lane = tid % AXPY_NORM_ROW_THREADS;
    const Index_t rows_per_block = blockDim.x / AXPY_NORM_ROW_THREADS;

    Real sum = 0.0;
    for (Index_t row = blockIdx.x * rows_per_block +
                       tid / AXPY_NORM_ROW_THREADS;
         row < nb_rows; row += gridDim.x * rows_per_block) {
        const Index_t line = row % nb_lines;
        const Index_t iy = line % ny;
        const Index_t iz = line / ny;
        const bool interior_line = iy >= y0 && iy < y1 && iz >= z0 && iz < z1;
        const Index_t base = row * row_len;
        for (Index_t i = lane; i < row_len; i += AXPY_NORM_ROW_THREADS) {
            const Index_t e = base + i;
            T new_y = y[e] + alpha * x[e];
            y[e] = new_y;
            if (interior_line && i >= x_begin && i < x_end) {
                // Widen before squaring -- see axpy_norm_sq_kernel.
                sum += sq_norm(widen(new_y));
            }
        }
    }
    shared_data[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial_sums[blockIdx.x] = shared_data[0];
    }
}

/* ---------------------------------------------------------------------- */
/* Reduction kernels                                                       */
/* ---------------------------------------------------------------------- */

/**
 * Dot product reduction kernel (first pass) over the full buffer.
 * Computes per-block partial sums of conj_product(a, b). For real T this is
 * the bilinear a*b; for DeviceComplex it is the sesquilinear conj(a)*b. The
 * partial sums are of accumulator type ReduceAcc<T> (double precision for
 * single-precision T).
 */
template <typename T>
__global__ void dot_reduce_kernel(const T* a, const T* b,
                                  ReduceAcc<T>* partial_sums, Index_t n) {
    using Acc = ReduceAcc<T>;
    __shared__ Acc shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t idx = global_thread_x();

    // Load and multiply
    Acc sum{};
    while (idx < n) {
        // Widen *before* multiplying: conj_product returns the device
        // scalar, so multiplying first would round each product to fp32 —
        // the error the promoted accumulator exists to avoid, and an
        // overflow risk for large entries. Mirrors interior_vecdot.
        sum += conj_product(widen(a[idx]), widen(b[idx]));
        idx += grid_stride_x();
    }
    shared_data[tid] = sum;
    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }

    // Write block result
    if (tid == 0) {
        partial_sums[blockIdx.x] = shared_data[0];
    }
}

/**
 * Dot product over the interior (non-ghost) region only (1D/2D/3D).
 *
 * Sums the interior directly. Interior reductions must not be computed as
 * full-buffer result minus ghost contribution: the ghost buffers can hold
 * large stale data (stencil operators write results into ghost pixels), so
 * the subtraction cancels catastrophically once the interior values are
 * small, leaving an absolute error of order eps * ||ghosts||^2 that swamps
 * a converged CG residual and can make a squared norm negative.
 * Mirrors internal::interior_vecdot in linalg_host.cc.
 *
 * The interior box has extents (nx, ny, nz) and starts at (x0, y0, z0);
 * unused trailing dimensions degenerate to extent 1, start 0, stride 0.
 * Uses field data strides directly for correct SoA layout handling:
 * field[c, x, y, z] = base + c * stride_c + x * stride_x + y * stride_y
 *                     + z * stride_z
 *
 * As with dot_reduce_kernel, the contraction uses conj_product so the single
 * template serves both real (bilinear) and complex (sesquilinear) fields.
 */
template <typename T>
__global__ void interior_dot_kernel(
    const T* a, const T* b, ReduceAcc<T>* partial_sums,
    Index_t nx, Index_t ny, Index_t nz,
    Index_t x0, Index_t y0, Index_t z0,
    Index_t stride_c, Index_t stride_x, Index_t stride_y, Index_t stride_z,
    Index_t nb_components) {
    using Acc = ReduceAcc<T>;

    __shared__ Acc shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t global_tid = global_thread_x();
    Index_t nb_pixels = nx * ny * nz;

    Acc sum{};
    for (Index_t pixel_idx = global_tid; pixel_idx < nb_pixels;
         pixel_idx += grid_stride_x()) {
        // x runs fastest (smallest stride) so consecutive threads make
        // coalesced accesses
        Index_t ix = x0 + pixel_idx % nx;
        Index_t rem = pixel_idx / nx;
        Index_t iy = y0 + rem % ny;
        Index_t iz = z0 + rem / ny;

        Index_t offset = ix * stride_x + iy * stride_y + iz * stride_z;
        for (Index_t c = 0; c < nb_components; ++c) {
            const Index_t e = offset + c * stride_c;
            // Widen before multiplying — see dot_reduce_kernel.
            sum += conj_product(widen(a[e]), widen(b[e]));
        }
    }

    shared_data[tid] = sum;
    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial_sums[blockIdx.x] = shared_data[0];
    }
}

/**
 * Final reduction kernel - sums partial results into data[0].
 */
template <typename T>
__global__ void final_reduce_kernel(T* data, Index_t n) {
    __shared__ T shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;

    // Load partial sums
    T sum{};
    for (Index_t i = tid; i < n; i += blockDim.x) {
        sum += data[i];
    }
    shared_data[tid] = sum;
    __syncthreads();

    // Reduce within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }

    // Write final result
    if (tid == 0) {
        data[0] = shared_data[0];
    }
}

/**
 * Fused interior reduction for pipelined CG (first pass). Reads r, u, w once
 * over the interior and writes three per-block partial sums into a single
 * buffer laid out as [ru(0..nb) | wu(nb..2nb) | rr(2nb..3nb)].
 *
 * Real fields only (there is no complex pipelined-CG instantiation), so the
 * products are plain bilinear ones. Templated on the field scalar type RT
 * (Real or Real32); the reduction itself accumulates in Real (double)
 * regardless, so a single-precision CG keeps a double-accurate inner
 * product (only the field reads are fp32).
 */
template <typename RT>
__global__ void interior_three_dots_kernel(
    const RT* r, const RT* u, const RT* w, Real* partial,
    Index_t nx, Index_t ny, Index_t nz,
    Index_t x0, Index_t y0, Index_t z0,
    Index_t stride_c, Index_t stride_x, Index_t stride_y, Index_t stride_z,
    Index_t nb_components, Index_t num_blocks) {
    __shared__ Real s_ru[REDUCE_BLOCK_SIZE];
    __shared__ Real s_wu[REDUCE_BLOCK_SIZE];
    __shared__ Real s_rr[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t global_tid = global_thread_x();
    Index_t nb_pixels = nx * ny * nz;

    Real ru = 0.0, wu = 0.0, rr = 0.0;
    for (Index_t pixel_idx = global_tid; pixel_idx < nb_pixels;
         pixel_idx += grid_stride_x()) {
        Index_t ix = x0 + pixel_idx % nx;
        Index_t rem = pixel_idx / nx;
        Index_t iy = y0 + rem % ny;
        Index_t iz = z0 + rem / ny;
        Index_t offset = ix * stride_x + iy * stride_y + iz * stride_z;
        for (Index_t c = 0; c < nb_components; ++c) {
            const Index_t e = offset + c * stride_c;
            // Promote the fp32 reads to double for the accumulation.
            const Real rv = r[e], uv = u[e], wv = w[e];
            ru += rv * uv;
            wu += wv * uv;
            rr += rv * rv;
        }
    }
    s_ru[tid] = ru;
    s_wu[tid] = wu;
    s_rr[tid] = rr;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_ru[tid] += s_ru[tid + stride];
            s_wu[tid] += s_wu[tid + stride];
            s_rr[tid] += s_rr[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partial[blockIdx.x] = s_ru[0];
        partial[num_blocks + blockIdx.x] = s_wu[0];
        partial[2 * num_blocks + blockIdx.x] = s_rr[0];
    }
}

/**
 * Final pass for the fused three-dot reduction: reduces the three length-`nb`
 * segments of `partial` into out[0..2], so the result is one contiguous
 * three-element copy back to the host.
 */
__global__ void final_reduce3_kernel(const Real* partial, Real* out,
                                     Index_t nb) {
    __shared__ Real s[3][REDUCE_BLOCK_SIZE];
    Index_t tid = threadIdx.x;
    for (int seg = 0; seg < 3; ++seg) {
        Real sum = 0.0;
        for (Index_t i = tid; i < nb; i += blockDim.x) {
            sum += partial[seg * nb + i];
        }
        s[seg][tid] = sum;
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int seg = 0; seg < 3; ++seg) {
                s[seg][tid] += s[seg][tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = s[0][0];
        out[1] = s[1][0];
        out[2] = s[2][0];
    }
}

// Scale complex x by a real per-pixel field alpha; alpha is either
// broadcast over the components of x (alpha_per_comp == false) or
// applied elementwise (alpha has x's components). Operates on the
// reals of the complex buffer to avoid complex arithmetic in device
// code. Templated on the field real type RT (Real or Real32); the scale
// is a plain elementwise multiply, so no double accumulation is needed.
template <typename RT>
__global__ void field_scal_complex_kernel(RT* x2, const RT* a,
                                          Index_t npix, Index_t ncomp,
                                          bool soa, bool alpha_per_comp,
                                          Index_t n2) {
    Index_t j = global_thread_x();
    if (j < n2) {
        Index_t elem = j >> 1;  // complex element index
        Index_t i = alpha_per_comp
                        ? elem
                        : (soa ? (elem % npix) : (elem / ncomp));
        x2[j] *= a[i];
    }
}

// Real variant of the kernel above
template <typename RT>
__global__ void field_scal_real_kernel(RT* x, const RT* a,
                                       Index_t npix, Index_t ncomp,
                                       bool soa, bool alpha_per_comp,
                                       Index_t n) {
    Index_t j = global_thread_x();
    if (j < n) {
        Index_t i =
            alpha_per_comp ? j : (soa ? (j % npix) : (j / ncomp));
        x[j] *= a[i];
    }
}

// Per-pixel three-vector cross product out = a x b. One thread per pixel;
// `soa` selects the component stride (npix for SoA, 1 with a pixel-stride of 3
// for AoS). A single template serves both real and complex fields: the complex
// multiplies are handled by DeviceComplex's operator*/operator-, so one body
// serves both and the complex case needs no hand-unrolled re/im kernel.
template <typename T>
__global__ void cross_kernel(const T* a, const T* b, T* out, Index_t npix,
                             bool soa) {
    Index_t i = global_thread_x();
    if (i < npix) {
        const Index_t cs = soa ? npix : 1;        // stride between components
        const Index_t base = soa ? i : 3 * i;     // first component of pixel i
        const T a0 = a[base], a1 = a[base + cs], a2 = a[base + 2 * cs];
        const T b0 = b[base], b1 = b[base + cs], b2 = b[base + 2 * cs];
        out[base]          = a1 * b2 - a2 * b1;
        out[base + cs]     = a2 * b0 - a0 * b2;
        out[base + 2 * cs] = a0 * b1 - a1 * b0;
    }
}

// Fused Leray projection out[c] -= k[c] * sum_d(invk[d] * N[d]) on the complex
// fields N/out (stored as interleaved re/im RT values) with real coefficient
// fields k/invk. Because the coefficients are real they scale the real and
// imaginary parts identically, so the kernel does no complex arithmetic.
// Templated on the field real type RT (Real or Real32). The contraction sums
// are accumulated in Real (double) regardless of RT, so an fp32 projection
// keeps a double-accurate inner product (only the field reads/writes are fp32).
template <typename RT>
__global__ void leray_kernel(const RT* k, const RT* invk, const RT* N2,
                             RT* out2, Index_t npix, bool soa) {
    Index_t i = global_thread_x();
    if (i < npix) {
        const Index_t cs = soa ? npix : 1;     // real component stride
        const Index_t base = soa ? i : 3 * i;  // first real component
        Real s_re = 0.0, s_im = 0.0;
        for (Index_t c = 0; c < 3; ++c) {
            const Index_t r = base + c * cs;     // real coefficient index
            s_re += static_cast<Real>(invk[r]) * N2[2 * r];
            s_im += static_cast<Real>(invk[r]) * N2[2 * r + 1];
        }
        for (Index_t c = 0; c < 3; ++c) {
            const Index_t r = base + c * cs;
            out2[2 * r]     -= static_cast<RT>(k[r] * s_re);
            out2[2 * r + 1] -= static_cast<RT>(k[r] * s_im);
        }
    }
}

}  // namespace gpu_kernels

namespace {

using gpu_kernels::DeviceComplex;
using gpu_kernels::DeviceComplex32;

/* ---------------------------------------------------------------------- */
/* Public-type <-> device-scalar mapping                                   */
/*                                                                         */
/* The public API is templated on the field scalar (Real, Complex, Real32  */
/* or Complex32). On the device, Real maps to itself, Real32 to float, and  */
/* Complex/Complex32 to the layout-compatible DeviceComplex/DeviceComplex32; */
/* field buffers are reinterpret_cast to the                                */
/* device scalar. These helpers centralise the cast so the generic bodies   */
/* below carry no per-type branch.                                          */
/* ---------------------------------------------------------------------- */

template <typename T>
struct device_scalar;
template <>
struct device_scalar<Real> {
    using type = Real;
};
template <>
struct device_scalar<Complex> {
    using type = DeviceComplex;
};
template <>
struct device_scalar<Real32> {
    using type = float;
};
template <>
struct device_scalar<Complex32> {
    using type = DeviceComplex32;
};
template <typename T>
using DeviceScalar = typename device_scalar<T>::type;

//! Reinterpret a field's data pointer as the device scalar type.
template <typename T>
const DeviceScalar<T>* device_ptr(const TypedField<T, DeviceSpace>& f) {
    return reinterpret_cast<const DeviceScalar<T>*>(f.view().data());
}
template <typename T>
DeviceScalar<T>* device_ptr(TypedField<T, DeviceSpace>& f) {
    return reinterpret_cast<DeviceScalar<T>*>(f.view().data());
}

//! Convert a host-side scalar coefficient to the device scalar.
inline Real to_device(Real a) { return a; }
inline DeviceComplex to_device(Complex a) {
    return DeviceComplex{a.real(), a.imag()};
}
inline float to_device(float a) { return a; }  // Real32
inline DeviceComplex32 to_device(Complex32 a) {
    return DeviceComplex32{a.real(), a.imag()};
}

//! Convert a reduced device scalar back to the public scalar type.
inline Real to_public(Real x) { return x; }
inline Complex to_public(DeviceComplex x) { return Complex{x.re, x.im}; }
inline float to_public(float x) { return x; }  // Real32
inline Complex32 to_public(DeviceComplex32 x) {
    return Complex32{x.re, x.im};
}

//! Lift a real squared-norm to the reduction result type for a field of
//! scalar type T (norms are real-valued; the complex API returns it as a
//! zero-imaginary Complex, matching the host). Single-precision fields get
//! the double-precision result — see linalg::reduction_result.
template <typename T>
linalg::reduction_result_t<T> norm_to_public(Real r);
template <>
Real norm_to_public<Real>(Real r) {
    return r;
}
template <>
Complex norm_to_public<Complex>(Real r) {
    return Complex{r, 0.0};
}
template <>
Real norm_to_public<Real32>(Real r) {
    return r;
}
template <>
Complex norm_to_public<Complex32>(Real r) {
    return Complex{r, 0.0};
}

/**
 * True if the collection carries ghost buffers in any direction.
 */
bool has_ghosts(const GlobalFieldCollection& coll) {
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    for (Dim_t d = 0; d < coll.get_spatial_dim(); ++d) {
        if (nb_ghosts_left[d] != 0 || nb_ghosts_right[d] != 0) {
            return true;
        }
    }
    return false;
}

/**
 * Grow-only device scratch buffer for reduction partial sums.
 *
 * A device allocation/free pair per call would have a large fixed cost
 * (~100 us measured for cudaMalloc/cudaFree) that dominates the reduction
 * itself for small/medium fields, and a CG solve issues several reductions
 * per iteration. The reductions are called serially from the
 * host and each ends in a blocking device->host copy, so by the time one
 * reduction returns its scratch is free for the next to reuse: a single cached,
 * grow-only buffer per slot backs every reduction with no per-call allocation.
 *
 * Slot 0 backs the dot/norm reductions; slot 1 backs the packed pipelined-CG
 * result. Buffers are sized in Reals; a complex reduction whose partial sums
 * are DeviceComplex requests twice as many Reals (see scratch_as). Buffers are
 * intentionally never freed (process-lifetime cache; the driver reclaims them
 * at teardown). Not thread-safe, which matches muGrid's single-threaded host
 * call sites (MPI ranks are separate processes).
 */
Real* reduction_scratch(int slot, Index_t n_reals) {
    // One cache per device, for the current one (the callers hold a
    // DeviceGuard on their field's device): a single process-wide buffer
    // would live on whichever GPU first allocated it, and a reduction on
    // another GPU would write its partial sums into foreign memory.
    struct Scratch {
        Real* ptr[2]{nullptr, nullptr};
        Index_t cap[2]{0, 0};
    };
    static std::map<int, Scratch> per_device;
    Scratch& scratch{per_device[gpu_get_device()]};
    if (n_reals > scratch.cap[slot]) {
        if (scratch.ptr[slot]) {
            device_deallocate(scratch.ptr[slot]);
            // Before allocating: the memory plan may refuse the larger one
            scratch.ptr[slot] = nullptr;
            scratch.cap[slot] = 0;
        }
        // Route through the device allocator chokepoint so this scratch shares
        // the single owner/pool and is visible to the allocation profiler.
        scratch.ptr[slot] = static_cast<Real*>(
            device_allocate(n_reals * sizeof(Real), "linalg-reduction-scratch"));
        scratch.cap[slot] = n_reals;
    }
    return scratch.ptr[slot];
}

//! Reduction scratch typed as a device scalar (sized for `count` of them).
template <typename DS>
DS* scratch_as(int slot, Index_t count) {
    // Ceiling division: a single-precision DS (float / DeviceComplex32) is
    // smaller than a Real, so the integer ratio would round down to 0 and
    // under-allocate. Round up so the Real-backed buffer always holds `count`
    // DS values.
    constexpr Index_t reals_per =
        (sizeof(DS) + sizeof(Real) - 1) / sizeof(Real);
    return reinterpret_cast<DS*>(reduction_scratch(slot, count * reals_per));
}

/**
 * Interior box (extents, starts) and pixel strides of a field on `coll`,
 * shared by all interior reductions. Strides are in field-element units (here:
 * device-scalar elements), so they are identical for Real and complex fields.
 */
struct InteriorBox {
    Index_t extent[3]{1, 1, 1};
    Index_t start[3]{0, 0, 0};
    Index_t stride[3]{0, 0, 0};
    Index_t stride_c{0};
    Index_t nb_components_per_pixel{0};
    Index_t nb_interior_pixels{0};
};

template <typename T>
InteriorBox interior_box(const TypedField<T, DeviceSpace>& f,
                         const GlobalFieldCollection& coll) {
    const auto spatial_dim = coll.get_spatial_dim();
    if (spatial_dim < 1 || spatial_dim > 3) {
        throw FieldError("interior reduction only supports 1D, 2D and 3D fields");
    }
    const auto& nb_pts = coll.get_nb_subdomain_grid_pts_with_ghosts();
    const auto& nb_ghosts_left = coll.get_nb_ghosts_left();
    const auto& nb_ghosts_right = coll.get_nb_ghosts_right();
    const auto field_strides = f.get_strides(IterUnit::Pixel);

    InteriorBox box;
    // The reduction kernels enumerate a pixel's dofs as d * stride_c with a
    // UNIFORM stride: 1 for AoS (contiguous per-pixel block) and
    // nb_buffer_pixels for SoA (dof planes). That uniform stride equals the
    // smallest component-axis stride; field_strides[0] would be the
    // SLOWEST component axis for multi-axis component shapes.
    const Index_t nb_comp_axes{static_cast<Index_t>(field_strides.size()) -
                               spatial_dim};
    box.stride_c = 1;
    for (Index_t i{0}; i < nb_comp_axes; ++i) {
        if (i == 0 or field_strides[i] < box.stride_c) {
            box.stride_c = field_strides[i];
        }
    }
    box.nb_components_per_pixel = f.get_nb_components() * f.get_nb_sub_pts();
    // The box is in the axes of the kernels, which put their first axis
    // on threadIdx.x: the grid axes in reverse order, so that it is the
    // contiguous last grid axis.
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        const Dim_t kernel_axis{spatial_dim - 1 - d};
        box.start[kernel_axis] = nb_ghosts_left[d];
        box.extent[kernel_axis] =
            nb_pts[d] - nb_ghosts_left[d] - nb_ghosts_right[d];
        box.stride[kernel_axis] =
            field_strides[field_strides.size() - spatial_dim + d];
    }
    box.nb_interior_pixels = box.extent[0] * box.extent[1] * box.extent[2];
    return box;
}

/* ---------------------------------------------------------------------- */
/* Generic reduction launchers                                             */
/*                                                                         */
/* DS is the device scalar (Real, float, DeviceComplex or DeviceComplex32). */
/* The conj_product trait                                                   */
/* inside the kernels picks bilinear vs sesquilinear, so a single launcher  */
/* serves both reductions.                                                  */
/* ---------------------------------------------------------------------- */

//! Full-buffer reduction of conj_product(a, b) over `n` device-scalar
//! elements. Partial sums, the final reduction and the *returned* value all
//! use the promoted accumulator type (double precision for single-precision
//! DS); see gpu_kernels::reduce_acc for why it is not narrowed back.
template <typename DS>
gpu_kernels::ReduceAcc<DS> reduce_full_dot(const DS* a, const DS* b,
                                           Index_t n) {
    using Acc = gpu_kernels::ReduceAcc<DS>;
    if (n <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return Acc{};
    }
    // The kernel is a grid-stride loop: a capped block count amortises the
    // per-block tree and keeps the single-block final pass short.
    const int num_blocks = gpu_kernels::reduction_blocks(n);
    Acc* d_partial = scratch_as<Acc>(0, num_blocks);

    GPU_LAUNCH_KERNEL(gpu_kernels::dot_reduce_kernel<DS>,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      a, b, d_partial, n);
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce_kernel<Acc>,
                      1, gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, num_blocks);

    Acc result;
    GPU_MEMCPY_D2H(&result, d_partial, sizeof(Acc));
    return result;
}

//! Interior reduction of conj_product(a, b) (ghosts excluded). Strides come
//! from `box`; the caller guarantees a and b share that layout. Accumulates
//! in — and returns — the promoted type like reduce_full_dot.
template <typename DS>
gpu_kernels::ReduceAcc<DS> reduce_interior_dot(const DS* a, const DS* b,
                                               const InteriorBox& box) {
    using Acc = gpu_kernels::ReduceAcc<DS>;
    if (box.nb_interior_pixels <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return Acc{};
    }
    const int num_blocks =
        gpu_kernels::reduction_blocks(box.nb_interior_pixels);
    Acc* d_partial = scratch_as<Acc>(0, num_blocks);

    GPU_LAUNCH_KERNEL(gpu_kernels::interior_dot_kernel<DS>,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      a, b, d_partial, box.extent[0], box.extent[1],
                      box.extent[2], box.start[0], box.start[1], box.start[2],
                      box.stride_c, box.stride[0], box.stride[1],
                      box.stride[2], box.nb_components_per_pixel);
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce_kernel<Acc>,
                      1, gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, num_blocks);

    Acc result;
    GPU_MEMCPY_D2H(&result, d_partial, sizeof(Acc));
    return result;
}

/* ---------------------------------------------------------------------- */
/* Generic operation bodies                                                */
/*                                                                         */
/* Each operation is written once as a function template over the field    */
/* scalar type T (Real, Complex, Real32 or Complex32). The public          */
/* <T, DeviceSpace> entry                                                   */
/* points further down are thin delegators. This mirrors the *_host<T>      */
/* pattern in linalg_host.cc.                                               */
/* ---------------------------------------------------------------------- */

template <typename T>
reduction_result_t<T> vecdot_device(const TypedField<T, DeviceSpace>& a,
                                    const TypedField<T, DeviceSpace>& b) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::vecdot(a, b);
    }
    DeviceGuard device_guard{a.get_device_id()};
    if (&a.get_collection() != &b.get_collection()) {
        throw FieldError("vecdot: fields must belong to the same collection");
    }
    if (a.get_nb_components() != b.get_nb_components()) {
        throw FieldError("vecdot: fields must have the same number of components");
    }
    if (a.get_nb_sub_pts() != b.get_nb_sub_pts()) {
        throw FieldError("vecdot: fields must have the same number of sub-points");
    }
    internal::check_contiguous("vecdot", a);
    internal::check_contiguous("vecdot", b);
    using DS = DeviceScalar<T>;

    // For GlobalFieldCollection with ghosts, sum the interior directly;
    // full-buffer-minus-ghosts cancels catastrophically when the interior
    // values are small
    const auto& coll = a.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (has_ghosts(global_coll)) {
            return to_public(reduce_interior_dot<DS>(
                device_ptr(a), device_ptr(b),
                interior_box(a, global_coll)));
        }
    }

    // No ghosts: reduce the full buffer (get_nb_entries already counts
    // sub-points, so multiply only by the number of components)
    const Index_t n = a.get_nb_entries() * a.get_nb_components();
    return to_public(reduce_full_dot<DS>(device_ptr(a), device_ptr(b), n));
}

template <typename T>
reduction_result_t<T> norm_sq_device(const TypedField<T, DeviceSpace>& x) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::norm_sq(x);
    }
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("norm_sq", x);
    // norm_sq(x) == vecdot(x, x): conj_product(x, x) = |x|^2 for complex
    // (its imaginary part is exactly zero, x_r*x_i - x_i*x_r) and x^2 for real.
    using DS = DeviceScalar<T>;
    const auto& coll = x.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (has_ghosts(global_coll)) {
            return norm_to_public<T>(std::real(to_public(reduce_interior_dot<DS>(
                device_ptr(x), device_ptr(x), interior_box(x, global_coll)))));
        }
    }
    // x^H x is real; the summed conj products can carry a rounding imaginary
    // part (FMA contraction), which norm_to_public drops.
    const Index_t n = x.get_nb_entries() * x.get_nb_components();
    return norm_to_public<T>(std::real(
        to_public(reduce_full_dot<DS>(device_ptr(x), device_ptr(x), n))));
}

template <typename T>
void axpy_device(T alpha, const TypedField<T, DeviceSpace>& x,
                 TypedField<T, DeviceSpace>& y) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::axpy(alpha, x, y);
        return;
    }
    DeviceGuard device_guard{x.get_device_id()};
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpy: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpy: fields must have the same number of entries");
    }
    internal::check_contiguous("axpy", x);
    internal::check_contiguous("axpy", y);
    using DS = DeviceScalar<T>;
    // Total scalar elements in the full buffer (get_nb_entries already counts
    // sub-points, so multiply only by the number of components)
    const Index_t n = x.get_nb_entries() * x.get_nb_components();
    if (n <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return;
    }
    const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    GPU_LAUNCH_KERNEL(gpu_kernels::axpy_kernel<DS>,
                      num_blocks, gpu_kernels::BLOCK_SIZE,
                      to_device(alpha), device_ptr(x), device_ptr(y), n);
}

template <typename T>
void scal_device(T alpha, TypedField<T, DeviceSpace>& x) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::scal(alpha, x);
        return;
    }
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("scal", x);
    using DS = DeviceScalar<T>;
    const Index_t n = x.get_nb_entries() * x.get_nb_components();
    if (n <= 0) {
        return;
    }
    const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    GPU_LAUNCH_KERNEL(gpu_kernels::scal_kernel<DS>,
                      num_blocks, gpu_kernels::BLOCK_SIZE,
                      to_device(alpha), device_ptr(x), n);
}

template <typename T>
void axpby_device(T alpha, const TypedField<T, DeviceSpace>& x, T beta,
                  TypedField<T, DeviceSpace>& y) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::axpby(alpha, x, beta, y);
        return;
    }
    DeviceGuard device_guard{x.get_device_id()};
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpby: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpby: fields must have the same number of entries");
    }
    internal::check_contiguous("axpby", x);
    internal::check_contiguous("axpby", y);
    using DS = DeviceScalar<T>;
    const Index_t n = x.get_nb_entries() * x.get_nb_components();
    if (n <= 0) {
        return;
    }
    const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    GPU_LAUNCH_KERNEL(gpu_kernels::axpby_kernel<DS>,
                      num_blocks, gpu_kernels::BLOCK_SIZE,
                      to_device(alpha), device_ptr(x), to_device(beta),
                      device_ptr(y), n);
}

template <typename T>
void copy_device(const TypedField<T, DeviceSpace>& src,
                 TypedField<T, DeviceSpace>& dst) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::copy(src, dst);
        return;
    }
    DeviceGuard device_guard{src.get_device_id()};
    if (&src.get_collection() != &dst.get_collection()) {
        throw FieldError("copy: fields must belong to the same collection");
    }
    if (src.get_nb_entries() != dst.get_nb_entries() ||
        src.get_nb_components() != dst.get_nb_components()) {
        throw FieldError("copy: fields must have the same number of entries");
    }
    internal::check_contiguous("copy", src);
    internal::check_contiguous("copy", dst);
    using DS = DeviceScalar<T>;
    const Index_t n = src.get_nb_entries() * src.get_nb_components();
    if (n <= 0) {
        return;
    }
    const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    GPU_LAUNCH_KERNEL(gpu_kernels::copy_kernel<DS>,
                      num_blocks, gpu_kernels::BLOCK_SIZE,
                      device_ptr(src), device_ptr(dst), n);
}

//! Result of the last fused interior AXPY-norm (see
//! axpy_interior_norm_sq), read back from the reduction scratch.
Real reduction_result_scalar() {
    Real result;
    GPU_MEMCPY_D2H(&result, reduction_scratch(0, 1), sizeof(Real));
    return result;
}

/**
 * Launch axpy_interior_norm_sq_kernel if `field`'s layout is the canonical
 * one it walks -- column-major pixels without padding, components either
 * fastest (AoS) or slowest (SoA) with a uniform stride -- and return true;
 * leave everything untouched and return false otherwise, for the caller to
 * fall back to the two-kernel path. The squared norm is left in
 * reduction_scratch(0)[0].
 */
template <typename DS, typename T>
bool axpy_interior_norm_sq(DS alpha, const DS* x, DS* y,
                           const TypedField<T, DeviceSpace>& field,
                           const GlobalFieldCollection& coll, Index_t n) {
    const InteriorBox box = interior_box(field, coll);
    const auto spatial_dim = coll.get_spatial_dim();
    const auto& full = coll.get_nb_subdomain_grid_pts_with_ghosts();
    Index_t extent[3]{1, 1, 1};
    Index_t nb_pixels{1};
    // In the axes of the kernels, as the box (see interior_box)
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        extent[spatial_dim - 1 - d] = full[d];
        nb_pixels *= full[d];
    }
    const Index_t nb_dofs = box.nb_components_per_pixel;
    if (nb_dofs <= 0 || n != nb_pixels * nb_dofs) {
        return false;
    }
    // With one value per pixel the two layouts coincide; take it as AoS
    // (its component axis, if any, has stride nb_pixels, not 1).
    const bool soa = nb_dofs > 1 && box.stride_c == nb_pixels;
    const bool aos = box.stride_c == 1 || nb_dofs == 1;
    if (!soa && !aos) {
        return false;
    }
    // Pixel strides must be the unpadded ones, the kernels' first axis
    // fastest.
    Index_t expected = aos ? nb_dofs : 1;
    for (Dim_t d = 0; d < spatial_dim; ++d) {
        if (box.stride[d] != expected) {
            return false;
        }
        expected *= extent[d];
    }
    const Index_t per_x = aos ? nb_dofs : 1;  // elements per x in a row
    const Index_t row_len = extent[0] * per_x;
    const Index_t nb_lines = extent[1] * extent[2];
    const Index_t nb_rows = soa ? nb_lines * nb_dofs : nb_lines;

    const int num_blocks = gpu_kernels::reduction_blocks(n);
    Real* d_partial = reduction_scratch(0, num_blocks);
    GPU_LAUNCH_KERNEL(gpu_kernels::axpy_interior_norm_sq_kernel<DS>,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE, alpha, x, y,
                      d_partial, nb_rows, row_len, nb_lines, extent[1],
                      box.start[1], box.start[1] + box.extent[1],
                      box.start[2], box.start[2] + box.extent[2],
                      box.start[0] * per_x,
                      (box.start[0] + box.extent[0]) * per_x);
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce_kernel<Real>,
                      1, gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, num_blocks);
    return true;
}

template <typename T>
reduction_result_t<T> axpy_norm_sq_device(T alpha,
                                          const TypedField<T, DeviceSpace>& x,
                                          TypedField<T, DeviceSpace>& y) {
    // one source for host and device, if asked for (kokkos_linalg.hh)
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::axpy_norm_sq(alpha, x, y);
    }
    DeviceGuard device_guard{x.get_device_id()};
    if (&x.get_collection() != &y.get_collection()) {
        throw FieldError("axpy_norm_sq: fields must belong to the same collection");
    }
    if (x.get_nb_entries() != y.get_nb_entries() ||
        x.get_nb_components() != y.get_nb_components()) {
        throw FieldError("axpy_norm_sq: fields must have the same number of entries");
    }
    internal::check_contiguous("axpy_norm_sq", x);
    internal::check_contiguous("axpy_norm_sq", y);
    using DS = DeviceScalar<T>;
    const auto& coll = x.get_collection();
    // Total scalar elements in the full buffer (get_nb_entries already counts
    // sub-points, so multiply only by the number of components)
    const Index_t n = x.get_nb_entries() * x.get_nb_components();
    if (n <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return T{};
    }

    // For GlobalFieldCollection with ghosts: update y over the full buffer
    // (ghost pixels included, keeping the buffer consistent), then sum the
    // interior directly. Full-buffer-minus-ghosts cancels catastrophically
    // when the interior values are small.
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
        if (has_ghosts(global_coll)) {
            // One pass where the canonical layout allows it (see
            // axpy_interior_norm_sq_kernel); otherwise update, then reduce.
            if (axpy_interior_norm_sq(to_device(alpha), device_ptr(x),
                                      device_ptr(y), y, global_coll, n)) {
                return norm_to_public<T>(reduction_result_scalar());
            }
            const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                                   gpu_kernels::BLOCK_SIZE;
            GPU_LAUNCH_KERNEL(gpu_kernels::axpy_kernel<DS>,
                              num_blocks, gpu_kernels::BLOCK_SIZE,
                              to_device(alpha), device_ptr(x), device_ptr(y), n);
            // Kernels on the default stream serialize, so the interior
            // reduction sees the updated y. norm_sq(y) == vecdot(y, y).
            return to_public(reduce_interior_dot<DS>(
                device_ptr(y), device_ptr(y), interior_box(y, global_coll)));
        }
    }

    // No ghosts: fused single-pass AXPY + norm_sq (real-valued partial sums).
    const int num_blocks = gpu_kernels::reduction_blocks(n);
    Real* d_partial = reduction_scratch(0, num_blocks);

    GPU_LAUNCH_KERNEL(gpu_kernels::axpy_norm_sq_kernel<DS>,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      to_device(alpha), device_ptr(x), device_ptr(y),
                      d_partial, n);
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce_kernel<Real>,
                      1, gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, num_blocks);

    Real result;
    GPU_MEMCPY_D2H(&result, d_partial, sizeof(Real));
    return norm_to_public<T>(result);
}

template <typename T>
void cross_device(const TypedField<T, DeviceSpace>& a,
                  const TypedField<T, DeviceSpace>& b,
                  TypedField<T, DeviceSpace>& out) {
    DeviceGuard device_guard{a.get_device_id()};
    internal::check_three_vector("cross", a, a);
    internal::check_three_vector("cross", b, a);
    internal::check_three_vector("cross", out, a);
    const Index_t npix = a.get_nb_entries();
    // An empty subdomain (e.g. an MPI rank with no local pixels) has nothing to
    // compute. Skip it, including the aliasing check below: empty fields share a
    // null data pointer, so that check would otherwise fire spuriously.
    if (npix == 0) {
        return;
    }
    if (out.view().data() == a.view().data() ||
        out.view().data() == b.view().data()) {
        throw FieldError(
            "cross: output must be a field distinct from both inputs");
    }
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::cross(a, b, out);
        return;
    }
    using DS = DeviceScalar<T>;
    // Every space stores fields as a structure of arrays
    const bool soa = true;
    const int num_blocks =
        (npix + gpu_kernels::BLOCK_SIZE - 1) / gpu_kernels::BLOCK_SIZE;
    GPU_LAUNCH_KERNEL(gpu_kernels::cross_kernel<DS>, num_blocks,
                      gpu_kernels::BLOCK_SIZE, device_ptr(a), device_ptr(b),
                      device_ptr(out), npix, soa);
}

}  // namespace

/* ---------------------------------------------------------------------- */
/* Public API: thin <T, DeviceSpace> delegators to the generic bodies.     */
/* These specializations are the device ABI surface that linalg.hh         */
/* declares; the Real and Complex paths share one body each.               */
/* ---------------------------------------------------------------------- */

template <>
Real vecdot<Real, DeviceSpace>(const TypedField<Real, DeviceSpace>& a,
                               const TypedField<Real, DeviceSpace>& b) {
    return vecdot_device(a, b);
}
template <>
Complex vecdot<Complex, DeviceSpace>(const TypedField<Complex, DeviceSpace>& a,
                                     const TypedField<Complex, DeviceSpace>& b) {
    return vecdot_device(a, b);
}

template <>
Real norm_sq<Real, DeviceSpace>(const TypedField<Real, DeviceSpace>& x) {
    return norm_sq_device(x);
}
template <>
Complex norm_sq<Complex, DeviceSpace>(const TypedField<Complex, DeviceSpace>& x) {
    return norm_sq_device(x);
}

template <>
void axpy<Real, DeviceSpace>(Real alpha, const TypedField<Real, DeviceSpace>& x,
                             TypedField<Real, DeviceSpace>& y) {
    axpy_device(alpha, x, y);
}
template <>
void axpy<Complex, DeviceSpace>(Complex alpha,
                                const TypedField<Complex, DeviceSpace>& x,
                                TypedField<Complex, DeviceSpace>& y) {
    axpy_device(alpha, x, y);
}

template <>
void scal<Real, DeviceSpace>(Real alpha, TypedField<Real, DeviceSpace>& x) {
    scal_device(alpha, x);
}
template <>
void scal<Complex, DeviceSpace>(Complex alpha,
                                TypedField<Complex, DeviceSpace>& x) {
    scal_device(alpha, x);
}

template <>
void axpby<Real, DeviceSpace>(Real alpha, const TypedField<Real, DeviceSpace>& x,
                              Real beta, TypedField<Real, DeviceSpace>& y) {
    axpby_device(alpha, x, beta, y);
}
template <>
void axpby<Complex, DeviceSpace>(Complex alpha,
                                 const TypedField<Complex, DeviceSpace>& x,
                                 Complex beta,
                                 TypedField<Complex, DeviceSpace>& y) {
    axpby_device(alpha, x, beta, y);
}

template <>
void copy<Real, DeviceSpace>(const TypedField<Real, DeviceSpace>& src,
                             TypedField<Real, DeviceSpace>& dst) {
    copy_device(src, dst);
}
template <>
void copy<Complex, DeviceSpace>(const TypedField<Complex, DeviceSpace>& src,
                                TypedField<Complex, DeviceSpace>& dst) {
    copy_device(src, dst);
}

template <>
Real axpy_norm_sq<Real, DeviceSpace>(Real alpha,
                                     const TypedField<Real, DeviceSpace>& x,
                                     TypedField<Real, DeviceSpace>& y) {
    return axpy_norm_sq_device(alpha, x, y);
}
template <>
Complex axpy_norm_sq<Complex, DeviceSpace>(
    Complex alpha, const TypedField<Complex, DeviceSpace>& x,
    TypedField<Complex, DeviceSpace>& y) {
    return axpy_norm_sq_device(alpha, x, y);
}

template <>
void cross<Real, DeviceSpace>(const TypedField<Real, DeviceSpace>& a,
                              const TypedField<Real, DeviceSpace>& b,
                              TypedField<Real, DeviceSpace>& out) {
    cross_device(a, b, out);
}
template <>
void cross<Complex, DeviceSpace>(const TypedField<Complex, DeviceSpace>& a,
                                 const TypedField<Complex, DeviceSpace>& b,
                                 TypedField<Complex, DeviceSpace>& out) {
    cross_device(a, b, out);
}

/* -- Single-precision (Real32 / Complex32) device CG building blocks ------ */
/* These go through the generic *_device<T> bodies + DeviceComplex32 layer.  */
/* The field-valued scal / leray_project / pipelined_cg_dots fp32 variants    */
/* are defined below (custom kernels templated on the field real type, with   */
/* double-accumulated reductions).                                            */
#define MUGRID_LINALG_DEVICE_SPECIALIZATIONS(T)                                \
    template <>                                                                \
    reduction_result_t<T> vecdot<T, DeviceSpace>(                              \
        const TypedField<T, DeviceSpace>& a,                                   \
        const TypedField<T, DeviceSpace>& b) {                                 \
        return vecdot_device(a, b);                                            \
    }                                                                          \
    template <>                                                                \
    reduction_result_t<T> norm_sq<T, DeviceSpace>(                             \
        const TypedField<T, DeviceSpace>& x) {                                 \
        return norm_sq_device(x);                                             \
    }                                                                          \
    template <>                                                                \
    void axpy<T, DeviceSpace>(T alpha, const TypedField<T, DeviceSpace>& x,    \
                              TypedField<T, DeviceSpace>& y) {                 \
        axpy_device(alpha, x, y);                                             \
    }                                                                          \
    template <>                                                                \
    void scal<T, DeviceSpace>(T alpha, TypedField<T, DeviceSpace>& x) {        \
        scal_device(alpha, x);                                               \
    }                                                                          \
    template <>                                                                \
    void axpby<T, DeviceSpace>(T alpha, const TypedField<T, DeviceSpace>& x,   \
                               T beta, TypedField<T, DeviceSpace>& y) {        \
        axpby_device(alpha, x, beta, y);                                      \
    }                                                                          \
    template <>                                                                \
    void copy<T, DeviceSpace>(const TypedField<T, DeviceSpace>& src,           \
                              TypedField<T, DeviceSpace>& dst) {               \
        copy_device(src, dst);                                               \
    }                                                                          \
    template <>                                                                \
    reduction_result_t<T> axpy_norm_sq<T, DeviceSpace>(                        \
        T alpha, const TypedField<T, DeviceSpace>& x,                          \
        TypedField<T, DeviceSpace>& y) {                                       \
        return axpy_norm_sq_device(alpha, x, y);                              \
    }                                                                          \
    template <>                                                                \
    void cross<T, DeviceSpace>(const TypedField<T, DeviceSpace>& a,            \
                               const TypedField<T, DeviceSpace>& b,            \
                               TypedField<T, DeviceSpace>& out) {              \
        cross_device(a, b, out);                                             \
    }
MUGRID_LINALG_DEVICE_SPECIALIZATIONS(Real32)
MUGRID_LINALG_DEVICE_SPECIALIZATIONS(Complex32)
#undef MUGRID_LINALG_DEVICE_SPECIALIZATIONS

/* ---------------------------------------------------------------------- */
/* pipelined_cg_dots: fused {(r,u), (w,u), (r,r)} reduction.               */
/*                                                                         */
/* Templated on the field real type RT (Real or Real32). The reduction     */
/* accumulates in Real (double) regardless of RT, so the single-precision  */
/* variant keeps a double-accurate inner product (only the field reads are */
/* fp32). The three results are returned in reduction_result_t<RT>, i.e.   */
/* double precision even for an fp32 field -- see linalg::reduction_result.*/
/* ---------------------------------------------------------------------- */

template <typename RT>
std::array<reduction_result_t<RT>, 3> pipelined_cg_dots_device(
    const TypedField<RT, DeviceSpace>& r,
    const TypedField<RT, DeviceSpace>& u,
    const TypedField<RT, DeviceSpace>& w) {
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::pipelined_cg_dots(r, u, w);
    }
    DeviceGuard device_guard{r.get_device_id()};
    using Acc = reduction_result_t<RT>;
    internal::check_pipelined_cg_operands(r, u, w);
    const auto& coll = r.get_collection();

    // The pipelined CG fields live on a decomposition (Global collection). For
    // anything else, fall back to three separate reductions (correctness over
    // the single-sync fast path).
    if (coll.get_domain() != FieldCollection::ValidityDomain::Global) {
        return {vecdot<RT, DeviceSpace>(r, u), vecdot<RT, DeviceSpace>(w, u),
                norm_sq<RT, DeviceSpace>(r)};
    }
    const auto& global_coll = static_cast<const GlobalFieldCollection&>(coll);
    const InteriorBox box = interior_box(r, global_coll);
    if (box.nb_interior_pixels <= 0) {
        return {Acc{0}, Acc{0}, Acc{0}};
    }

    const int num_blocks =
        gpu_kernels::reduction_blocks(box.nb_interior_pixels);
    // Slot 0: 3*num_blocks partial sums; slot 1: the 3 packed results. Both
    // accumulate in double (Real) regardless of the field precision.
    Real* d_partial = reduction_scratch(0, 3 * num_blocks);
    Real* d_out = reduction_scratch(1, 3);

    // Alias the templated kernel to a local first: GPU_LAUNCH_KERNEL would
    // otherwise split the `<RT>` across the macro's comma-separated arguments.
    auto interior_kern = gpu_kernels::interior_three_dots_kernel<RT>;
    GPU_LAUNCH_KERNEL(interior_kern,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      r.view().data(), u.view().data(), w.view().data(),
                      d_partial, box.extent[0], box.extent[1], box.extent[2],
                      box.start[0], box.start[1], box.start[2], box.stride_c,
                      box.stride[0], box.stride[1], box.stride[2],
                      box.nb_components_per_pixel,
                      static_cast<Index_t>(num_blocks));
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce3_kernel, 1,
                      gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, d_out,
                      static_cast<Index_t>(num_blocks));

    Real h[3];
    GPU_MEMCPY_D2H(h, d_out, 3 * sizeof(Real));
    return {h[0], h[1], h[2]};
}

template <>
std::array<Real, 3> pipelined_cg_dots<Real, DeviceSpace>(
    const TypedField<Real, DeviceSpace>& r,
    const TypedField<Real, DeviceSpace>& u,
    const TypedField<Real, DeviceSpace>& w) {
    return pipelined_cg_dots_device<Real>(r, u, w);
}

template <>
std::array<Real, 3> pipelined_cg_dots<Real32, DeviceSpace>(
    const TypedField<Real32, DeviceSpace>& r,
    const TypedField<Real32, DeviceSpace>& u,
    const TypedField<Real32, DeviceSpace>& w) {
    return pipelined_cg_dots_device<Real32>(r, u, w);
}

/* ---------------------------------------------------------------------- */
/* Field-valued scal: x[c, i] *= alpha[c, i] with a real coefficient field.*/
/* alpha is real, so it scales the real and imaginary parts of a complex x  */
/* identically; the kernels work on the underlying reals.                   */
/* ---------------------------------------------------------------------- */

// Templated on the field real type RT (Real or Real32). The complex field x
// (CT = Complex or Complex32) is reinterpreted as a buffer of 2*entries RT
// reals, since the real coefficient alpha scales re and im identically.
template <typename RT, typename CT>
void scal_complex_field_device(const TypedField<RT, DeviceSpace>& alpha,
                               TypedField<CT, DeviceSpace>& x) {
    DeviceGuard device_guard{alpha.get_device_id()};
    internal::check_field_alpha(alpha, x);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::scal_field(alpha, x);
        return;
    }

    const Index_t npix = x.get_nb_entries();
    const Index_t ncomp = x.get_nb_components();
    const Index_t n2 = npix * ncomp * 2;
    if (n2 <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return;
    }
    // Every space stores fields as a structure of arrays
    const bool soa = true;
    const bool alpha_per_comp = (alpha.get_nb_components() == ncomp &&
                                 ncomp != 1);
    const int num_blocks = (n2 + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    auto kern = gpu_kernels::field_scal_complex_kernel<RT>;
    GPU_LAUNCH_KERNEL(kern, num_blocks, gpu_kernels::BLOCK_SIZE,
                      reinterpret_cast<RT*>(x.view().data()),
                      alpha.view().data(), npix, ncomp, soa,
                      alpha_per_comp, n2);
}

template <typename RT>
void scal_real_field_device(const TypedField<RT, DeviceSpace>& alpha,
                            TypedField<RT, DeviceSpace>& x) {
    DeviceGuard device_guard{alpha.get_device_id()};
    internal::check_field_alpha(alpha, x);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::scal_field(alpha, x);
        return;
    }

    const Index_t npix = x.get_nb_entries();
    const Index_t ncomp = x.get_nb_components();
    const Index_t n = npix * ncomp;
    if (n <= 0) {
        return;
    }
    // Every space stores fields as a structure of arrays
    const bool soa = true;
    const bool alpha_per_comp = (alpha.get_nb_components() == ncomp &&
                                 ncomp != 1);
    const int num_blocks = (n + gpu_kernels::BLOCK_SIZE - 1) /
                           gpu_kernels::BLOCK_SIZE;

    auto kern = gpu_kernels::field_scal_real_kernel<RT>;
    GPU_LAUNCH_KERNEL(kern, num_blocks, gpu_kernels::BLOCK_SIZE,
                      x.view().data(), alpha.view().data(), npix, ncomp,
                      soa, alpha_per_comp, n);
}

template <>
void scal<DeviceSpace>(const TypedField<Real, DeviceSpace>& alpha,
                       TypedField<Complex, DeviceSpace>& x) {
    scal_complex_field_device(alpha, x);
}

template <>
void scal<DeviceSpace>(const TypedField<Real32, DeviceSpace>& alpha,
                       TypedField<Complex32, DeviceSpace>& x) {
    scal_complex_field_device(alpha, x);
}

template <>
void scal<DeviceSpace>(const TypedField<Real, DeviceSpace>& alpha,
                       TypedField<Real, DeviceSpace>& x) {
    scal_real_field_device(alpha, x);
}

template <>
void scal<DeviceSpace>(const TypedField<Real32, DeviceSpace>& alpha,
                       TypedField<Real32, DeviceSpace>& x) {
    scal_real_field_device(alpha, x);
}

/* ---------------------------------------------------------------------- */
/* Fused Leray (Helmholtz) projection (complex field, real coefficients).  */
/* ---------------------------------------------------------------------- */

// Templated on the field real type RT (Real or Real32); the complex fields
// N/out (CT) are reinterpreted as interleaved re/im RT reals. The contraction
// sums are accumulated in double inside the kernel regardless of RT.
template <typename RT, typename CT>
void leray_project_device(const TypedField<RT, DeviceSpace>& k,
                          const TypedField<RT, DeviceSpace>& invk,
                          const TypedField<CT, DeviceSpace>& N,
                          TypedField<CT, DeviceSpace>& out) {
    DeviceGuard device_guard{k.get_device_id()};
    internal::check_three_vector("leray_project", k, out);
    internal::check_three_vector("leray_project", invk, out);
    internal::check_three_vector("leray_project", N, out);
    internal::check_three_vector("leray_project", out, out);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::leray_project(k, invk, N, out);
        return;
    }
    const Index_t npix = out.get_nb_entries();
    if (npix <= 0) {
        // e.g. an MPI rank with no local pixels; a zero-block kernel launch
        // would be an invalid configuration
        return;
    }
    // Every space stores fields as a structure of arrays
    const bool soa = true;
    const int num_blocks =
        (npix + gpu_kernels::BLOCK_SIZE - 1) / gpu_kernels::BLOCK_SIZE;
    auto kern = gpu_kernels::leray_kernel<RT>;
    GPU_LAUNCH_KERNEL(
        kern, num_blocks, gpu_kernels::BLOCK_SIZE,
        k.view().data(), invk.view().data(),
        reinterpret_cast<const RT*>(N.view().data()),
        reinterpret_cast<RT*>(out.view().data()), npix, soa);
}

template <>
void leray_project<DeviceSpace>(const TypedField<Real, DeviceSpace>& k,
                                const TypedField<Real, DeviceSpace>& invk,
                                const TypedField<Complex, DeviceSpace>& N,
                                TypedField<Complex, DeviceSpace>& out) {
    leray_project_device(k, invk, N, out);
}

template <>
void leray_project<DeviceSpace>(const TypedField<Real32, DeviceSpace>& k,
                                const TypedField<Real32, DeviceSpace>& invk,
                                const TypedField<Complex32, DeviceSpace>& N,
                                TypedField<Complex32, DeviceSpace>& out) {
    leray_project_device(k, invk, N, out);
}

/* ---------------------------------------------------------------------- */
/* Kernels for bound-constrained optimisation                              */
/* ---------------------------------------------------------------------- */

namespace gpu_kernels {

//! min(max(v, lower), upper)
template <typename T>
__device__ inline T clip(T v, T lower, T upper) {
    v = v < lower ? lower : v;
    return v > upper ? upper : v;
}

//! True if a variable sits on a bound with the gradient pushing it out of
//! the box (see linalg::mask_bound_active).
template <typename T>
__device__ inline bool bound_active(T x, T g, T lower, T upper,
                                    T tolerance) {
    return (x <= lower + tolerance && g >= T(0)) ||
           (x >= upper - tolerance && g <= T(0));
}

// out = clip(x + alpha * d), scalar bounds
template <typename T>
__global__ void axpy_clip_kernel(T alpha, const T* d, const T* x, T lower,
                                 T upper, T* out, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        out[idx] = clip(x[idx] + alpha * d[idx], lower, upper);
    }
}

// out = clip(x + alpha * d), one bound pair per entry
template <typename T>
__global__ void axpy_clip_field_kernel(T alpha, const T* d, const T* x,
                                       const T* lower, const T* upper, T* out,
                                       Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        out[idx] = clip(x[idx] + alpha * d[idx], lower[idx], upper[idx]);
    }
}

// out = 0 where bound-active, v elsewhere; scalar bounds
template <typename T>
__global__ void mask_bound_active_kernel(const T* g, const T* x, T lower,
                                         T upper, T tolerance, const T* v,
                                         T* out, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        out[idx] = bound_active(x[idx], g[idx], lower, upper, tolerance)
                       ? T(0)
                       : v[idx];
    }
}

// out = 0 where bound-active, v elsewhere; one bound pair per entry
template <typename T>
__global__ void mask_bound_active_field_kernel(const T* g, const T* x,
                                               const T* lower, const T* upper,
                                               T tolerance, const T* v, T* out,
                                               Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        out[idx] =
            bound_active(x[idx], g[idx], lower[idx], upper[idx], tolerance)
                ? T(0)
                : v[idx];
    }
}

//! The larger of `largest` and `value`, and NaN if either is NaN: a plain
//! comparison would drop a NaN `value`.
__device__ inline Real max_or_nan(Real largest, Real value) {
    return (value > largest || value != value) ? value : largest;
}

/**
 * max |a| over the interior box, one partial maximum per block; NaN if an
 * entry is NaN. The traversal is that of interior_dot_kernel.
 */
template <typename T>
__global__ void interior_max_abs_kernel(
    const T* a, Real* partial_max,
    Index_t nx, Index_t ny, Index_t nz,
    Index_t x0, Index_t y0, Index_t z0,
    Index_t stride_c, Index_t stride_x, Index_t stride_y, Index_t stride_z,
    Index_t nb_components) {
    __shared__ Real shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t nb_pixels = nx * ny * nz;

    Real largest{0};
    for (Index_t pixel_idx = global_thread_x(); pixel_idx < nb_pixels;
         pixel_idx += grid_stride_x()) {
        Index_t ix = x0 + pixel_idx % nx;
        Index_t rem = pixel_idx / nx;
        Index_t iy = y0 + rem % ny;
        Index_t iz = z0 + rem / ny;
        Index_t offset = ix * stride_x + iy * stride_y + iz * stride_z;
        for (Index_t c = 0; c < nb_components; ++c) {
            const Real value = a[offset + c * stride_c];
            const Real magnitude = value < 0 ? -value : value;
            largest = max_or_nan(largest, magnitude);
        }
    }

    shared_data[tid] = largest;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] =
                max_or_nan(shared_data[tid], shared_data[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        partial_max[blockIdx.x] = shared_data[0];
    }
}

//! Maximum of the `n` partial maxima (NaN if one is NaN), written to data[0].
__global__ void final_max_kernel(Real* data, Index_t n) {
    __shared__ Real shared_data[REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Real largest{0};
    for (Index_t i = tid; i < n; i += blockDim.x) {
        largest = max_or_nan(largest, data[i]);
    }
    shared_data[tid] = largest;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_data[tid] =
                max_or_nan(shared_data[tid], shared_data[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        data[0] = shared_data[0];
    }
}

}  // namespace gpu_kernels

namespace {

//! Throw unless `other` has the collection and the size of `reference`, and
//! contiguous storage.
template <typename T>
void check_same_layout(const char* op,
                       const TypedField<T, DeviceSpace>& reference,
                       const TypedField<T, DeviceSpace>& other) {
    if (&reference.get_collection() != &other.get_collection()) {
        throw FieldError(std::string(op) +
                         ": fields must belong to the same collection");
    }
    if (reference.get_nb_entries() != other.get_nb_entries() ||
        reference.get_nb_components() != other.get_nb_components()) {
        throw FieldError(std::string(op) +
                         ": fields must have the same number of entries");
    }
    internal::check_contiguous(op, other);
}

//! Number of values in the full buffer of a field.
template <typename T>
Index_t nb_buffer_values(const TypedField<T, DeviceSpace>& f) {
    return f.get_nb_entries() * f.get_nb_components();
}

inline int elementwise_blocks(Index_t n) {
    return static_cast<int>((n + gpu_kernels::BLOCK_SIZE - 1) /
                            gpu_kernels::BLOCK_SIZE);
}

template <typename T>
Real norm_inf_device(const TypedField<T, DeviceSpace>& x) {
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::norm_inf(x);
    }
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("norm_inf", x);

    // The interior of a global collection is a box inside the buffer. A
    // local collection has no ghosts: treat its buffer as one row of scalars.
    InteriorBox box;
    const auto& coll = x.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        box = interior_box(x,
                           static_cast<const GlobalFieldCollection&>(coll));
    } else {
        box.extent[0] = nb_buffer_values(x);
        box.stride[0] = 1;
        box.nb_components_per_pixel = 1;
        box.nb_interior_pixels = box.extent[0];
    }
    if (box.nb_interior_pixels <= 0) {
        return 0.0;  // e.g. an MPI rank without local pixels
    }

    const int num_blocks =
        gpu_kernels::reduction_blocks(box.nb_interior_pixels);
    Real* d_partial = scratch_as<Real>(0, num_blocks);
    GPU_LAUNCH_KERNEL(gpu_kernels::interior_max_abs_kernel<T>,
                      num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      device_ptr(x), d_partial, box.extent[0], box.extent[1],
                      box.extent[2], box.start[0], box.start[1], box.start[2],
                      box.stride_c, box.stride[0], box.stride[1],
                      box.stride[2], box.nb_components_per_pixel);
    GPU_LAUNCH_KERNEL(gpu_kernels::final_max_kernel,
                      1, gpu_kernels::REDUCE_BLOCK_SIZE, d_partial,
                      static_cast<Index_t>(num_blocks));
    Real result;
    GPU_MEMCPY_D2H(&result, d_partial, sizeof(Real));
    return result;
}

template <typename T>
void axpy_clip_device(T alpha, const TypedField<T, DeviceSpace>& d,
                      const TypedField<T, DeviceSpace>& x, T lower, T upper,
                      TypedField<T, DeviceSpace>& out) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("axpy_clip", x);
    check_same_layout("axpy_clip", x, d);
    check_same_layout("axpy_clip", x, out);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::axpy_clip(alpha, d, x, lower, upper, out);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    GPU_LAUNCH_KERNEL(gpu_kernels::axpy_clip_kernel<T>,
                      elementwise_blocks(n), gpu_kernels::BLOCK_SIZE, alpha,
                      device_ptr(d), device_ptr(x), lower, upper,
                      device_ptr(out), n);
}

template <typename T>
void axpy_clip_field_device(T alpha, const TypedField<T, DeviceSpace>& d,
                            const TypedField<T, DeviceSpace>& x,
                            const TypedField<T, DeviceSpace>& lower,
                            const TypedField<T, DeviceSpace>& upper,
                            TypedField<T, DeviceSpace>& out) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("axpy_clip", x);
    for (const auto* f : {&d, &lower, &upper}) {
        check_same_layout("axpy_clip", x, *f);
    }
    check_same_layout("axpy_clip", x, out);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::axpy_clip(alpha, d, x, lower, upper, out);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    GPU_LAUNCH_KERNEL(gpu_kernels::axpy_clip_field_kernel<T>,
                      elementwise_blocks(n), gpu_kernels::BLOCK_SIZE, alpha,
                      device_ptr(d), device_ptr(x), device_ptr(lower),
                      device_ptr(upper), device_ptr(out), n);
}

template <typename T>
void mask_bound_active_device(const TypedField<T, DeviceSpace>& gradient,
                              const TypedField<T, DeviceSpace>& x, T lower,
                              T upper, const TypedField<T, DeviceSpace>& v,
                              TypedField<T, DeviceSpace>& out) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("mask_bound_active", x);
    for (const auto* f : {&gradient, &v}) {
        check_same_layout("mask_bound_active", x, *f);
    }
    check_same_layout("mask_bound_active", x, out);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::mask_bound_active(gradient, x, lower, upper, v, out);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    GPU_LAUNCH_KERNEL(gpu_kernels::mask_bound_active_kernel<T>,
                      elementwise_blocks(n), gpu_kernels::BLOCK_SIZE,
                      device_ptr(gradient), device_ptr(x), lower, upper,
                      static_cast<T>(BOUND_TOLERANCE), device_ptr(v),
                      device_ptr(out), n);
}

template <typename T>
void mask_bound_active_field_device(
    const TypedField<T, DeviceSpace>& gradient,
    const TypedField<T, DeviceSpace>& x,
    const TypedField<T, DeviceSpace>& lower,
    const TypedField<T, DeviceSpace>& upper,
    const TypedField<T, DeviceSpace>& v, TypedField<T, DeviceSpace>& out) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("mask_bound_active", x);
    for (const auto* f : {&gradient, &lower, &upper, &v}) {
        check_same_layout("mask_bound_active", x, *f);
    }
    check_same_layout("mask_bound_active", x, out);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::mask_bound_active(gradient, x, lower, upper, v, out);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    GPU_LAUNCH_KERNEL(gpu_kernels::mask_bound_active_field_kernel<T>,
                      elementwise_blocks(n), gpu_kernels::BLOCK_SIZE,
                      device_ptr(gradient), device_ptr(x), device_ptr(lower),
                      device_ptr(upper), static_cast<T>(BOUND_TOLERANCE),
                      device_ptr(v), device_ptr(out), n);
}

}  // namespace

#define MUGRID_LINALG_DEVICE_BOUND_KERNELS(T)                                  \
    template <>                                                                \
    Real norm_inf<T, DeviceSpace>(const TypedField<T, DeviceSpace>& x) {       \
        return norm_inf_device(x);                                             \
    }                                                                          \
    template <>                                                                \
    void axpy_clip<T, DeviceSpace>(                                            \
        T alpha, const TypedField<T, DeviceSpace>& d,                          \
        const TypedField<T, DeviceSpace>& x, T lower, T upper,                 \
        TypedField<T, DeviceSpace>& out) {                                     \
        axpy_clip_device(alpha, d, x, lower, upper, out);                      \
    }                                                                          \
    template <>                                                                \
    void axpy_clip<T, DeviceSpace>(                                            \
        T alpha, const TypedField<T, DeviceSpace>& d,                          \
        const TypedField<T, DeviceSpace>& x,                                   \
        const TypedField<T, DeviceSpace>& lower,                               \
        const TypedField<T, DeviceSpace>& upper,                               \
        TypedField<T, DeviceSpace>& out) {                                     \
        axpy_clip_field_device(alpha, d, x, lower, upper, out);                \
    }                                                                          \
    template <>                                                                \
    void mask_bound_active<T, DeviceSpace>(                                    \
        const TypedField<T, DeviceSpace>& gradient,                            \
        const TypedField<T, DeviceSpace>& x, T lower, T upper,                 \
        const TypedField<T, DeviceSpace>& v,                                   \
        TypedField<T, DeviceSpace>& out) {                                     \
        mask_bound_active_device(gradient, x, lower, upper, v, out);           \
    }                                                                          \
    template <>                                                                \
    void mask_bound_active<T, DeviceSpace>(                                    \
        const TypedField<T, DeviceSpace>& gradient,                            \
        const TypedField<T, DeviceSpace>& x,                                   \
        const TypedField<T, DeviceSpace>& lower,                               \
        const TypedField<T, DeviceSpace>& upper,                               \
        const TypedField<T, DeviceSpace>& v,                                   \
        TypedField<T, DeviceSpace>& out) {                                     \
        mask_bound_active_field_device(gradient, x, lower, upper, v, out);     \
    }
MUGRID_LINALG_DEVICE_BOUND_KERNELS(Real)
MUGRID_LINALG_DEVICE_BOUND_KERNELS(Real32)
#undef MUGRID_LINALG_DEVICE_BOUND_KERNELS

/* ---------------------------------------------------------------------- */
/* Kernels for L-BFGS in the free subspace                                 */
/* ---------------------------------------------------------------------- */

namespace gpu_kernels {

// y += alpha * mask * x
template <typename T>
__global__ void masked_axpy_kernel(T alpha, const T* mask, const T* x, T* y,
                                   Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        y[idx] += alpha * mask[idx] * x[idx];
    }
}

//! True for a free variable on a bound whose direction points out of the
//! box (see linalg::block_outward).
template <typename T>
__device__ inline bool blocked_outward(T mask, T x, T d, T lower, T upper,
                                       T tolerance) {
    return mask != T(0) && ((x <= lower + tolerance && d < T(0)) ||
                            (x >= upper - tolerance && d > T(0)));
}

// mask = d = 0 where blocked; scalar bounds
template <typename T>
__global__ void block_outward_kernel(const T* x, T lower, T upper,
                                     T tolerance, T* d, T* mask, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        if (blocked_outward(mask[idx], x[idx], d[idx], lower, upper,
                            tolerance)) {
            d[idx] = T(0);
            mask[idx] = T(0);
        }
    }
}

// mask = d = 0 where blocked; one bound pair per entry
template <typename T>
__global__ void block_outward_field_kernel(const T* x, const T* lower,
                                           const T* upper, T tolerance, T* d,
                                           T* mask, Index_t n) {
    Index_t idx = global_thread_x();
    if (idx < n) {
        if (blocked_outward(mask[idx], x[idx], d[idx], lower[idx], upper[idx],
                            tolerance)) {
            d[idx] = T(0);
            mask[idx] = T(0);
        }
    }
}

/**
 * Fused interior reduction of linalg::masked_pair_dots (first pass): four
 * per-block partial sums, laid out as
 * [msy(0..nb) | mss(nb..2nb) | myy(2nb..3nb) | sq(3nb..4nb)]. The traversal
 * is that of interior_three_dots_kernel; the sums accumulate in double.
 */
template <typename T>
__global__ void interior_masked_pair_dots_kernel(
    const T* mask, const T* s, const T* y, const T* q, Real* partial,
    Index_t nx, Index_t ny, Index_t nz,
    Index_t x0, Index_t y0, Index_t z0,
    Index_t stride_c, Index_t stride_x, Index_t stride_y, Index_t stride_z,
    Index_t nb_components, Index_t num_blocks) {
    __shared__ Real shared_data[4][REDUCE_BLOCK_SIZE];

    Index_t tid = threadIdx.x;
    Index_t nb_pixels = nx * ny * nz;

    Real msy = 0.0, mss = 0.0, myy = 0.0, sq = 0.0;
    for (Index_t pixel_idx = global_thread_x(); pixel_idx < nb_pixels;
         pixel_idx += grid_stride_x()) {
        Index_t ix = x0 + pixel_idx % nx;
        Index_t rem = pixel_idx / nx;
        Index_t iy = y0 + rem % ny;
        Index_t iz = z0 + rem / ny;
        Index_t offset = ix * stride_x + iy * stride_y + iz * stride_z;
        for (Index_t c = 0; c < nb_components; ++c) {
            const Index_t e = offset + c * stride_c;
            // Promote the fp32 reads to double for the accumulation.
            const Real mv = mask[e], sv = s[e], yv = y[e], qv = q[e];
            const Real masked_s = mv * sv;
            msy += masked_s * yv;
            mss += masked_s * sv;
            myy += mv * yv * yv;
            sq += sv * qv;
        }
    }
    shared_data[0][tid] = msy;
    shared_data[1][tid] = mss;
    shared_data[2][tid] = myy;
    shared_data[3][tid] = sq;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int seg = 0; seg < 4; ++seg) {
                shared_data[seg][tid] += shared_data[seg][tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int seg = 0; seg < 4; ++seg) {
            partial[seg * num_blocks + blockIdx.x] = shared_data[seg][0];
        }
    }
}

//! Final pass of the four-sum reduction: the four length-`nb` segments of
//! `partial` into out[0..3].
__global__ void final_reduce4_kernel(const Real* partial, Real* out,
                                     Index_t nb) {
    __shared__ Real shared_data[4][REDUCE_BLOCK_SIZE];
    Index_t tid = threadIdx.x;
    for (int seg = 0; seg < 4; ++seg) {
        Real sum = 0.0;
        for (Index_t i = tid; i < nb; i += blockDim.x) {
            sum += partial[seg * nb + i];
        }
        shared_data[seg][tid] = sum;
    }
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int seg = 0; seg < 4; ++seg) {
                shared_data[seg][tid] += shared_data[seg][tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int seg = 0; seg < 4; ++seg) {
            out[seg] = shared_data[seg][0];
        }
    }
}

}  // namespace gpu_kernels

namespace {

template <typename T>
void masked_axpy_device(T alpha, const TypedField<T, DeviceSpace>& mask,
                        const TypedField<T, DeviceSpace>& x,
                        TypedField<T, DeviceSpace>& y) {
    DeviceGuard device_guard{y.get_device_id()};
    internal::check_contiguous("masked_axpy", y);
    check_same_layout("masked_axpy", y, mask);
    check_same_layout("masked_axpy", y, x);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::masked_axpy(alpha, mask, x, y);
        return;
    }
    const Index_t n = nb_buffer_values(y);
    if (n <= 0) {
        return;
    }
    auto kernel = gpu_kernels::masked_axpy_kernel<T>;
    GPU_LAUNCH_KERNEL(kernel, elementwise_blocks(n), gpu_kernels::BLOCK_SIZE,
                      alpha, device_ptr(mask), device_ptr(x), device_ptr(y),
                      n);
}

template <typename T>
std::array<Real, 4> masked_pair_dots_device(
    const TypedField<T, DeviceSpace>& mask,
    const TypedField<T, DeviceSpace>& s, const TypedField<T, DeviceSpace>& y,
    const TypedField<T, DeviceSpace>& q) {
    DeviceGuard device_guard{mask.get_device_id()};
    internal::check_contiguous("masked_pair_dots", mask);
    for (const auto* f : {&s, &y, &q}) {
        check_same_layout("masked_pair_dots", mask, *f);
    }
    if (kokkos::linalg::enabled()) {
        return kokkos::linalg::masked_pair_dots(mask, s, y, q);
    }

    // As in norm_inf_device: the interior box of a global collection, or the
    // whole buffer of a local one as a single row of scalars.
    InteriorBox box;
    const auto& coll = mask.get_collection();
    if (coll.get_domain() == FieldCollection::ValidityDomain::Global) {
        box = interior_box(mask,
                           static_cast<const GlobalFieldCollection&>(coll));
    } else {
        box.extent[0] = nb_buffer_values(mask);
        box.stride[0] = 1;
        box.nb_components_per_pixel = 1;
        box.nb_interior_pixels = box.extent[0];
    }
    if (box.nb_interior_pixels <= 0) {
        return {0.0, 0.0, 0.0, 0.0};
    }

    const int num_blocks =
        gpu_kernels::reduction_blocks(box.nb_interior_pixels);
    Real* d_partial = reduction_scratch(0, 4 * num_blocks);
    Real* d_out = reduction_scratch(1, 4);
    auto kernel = gpu_kernels::interior_masked_pair_dots_kernel<T>;
    GPU_LAUNCH_KERNEL(kernel, num_blocks, gpu_kernels::REDUCE_BLOCK_SIZE,
                      device_ptr(mask), device_ptr(s), device_ptr(y),
                      device_ptr(q), d_partial, box.extent[0], box.extent[1],
                      box.extent[2], box.start[0], box.start[1], box.start[2],
                      box.stride_c, box.stride[0], box.stride[1],
                      box.stride[2], box.nb_components_per_pixel,
                      static_cast<Index_t>(num_blocks));
    GPU_LAUNCH_KERNEL(gpu_kernels::final_reduce4_kernel, 1,
                      gpu_kernels::REDUCE_BLOCK_SIZE, d_partial, d_out,
                      static_cast<Index_t>(num_blocks));
    Real h[4];
    GPU_MEMCPY_D2H(h, d_out, 4 * sizeof(Real));
    return {h[0], h[1], h[2], h[3]};
}

template <typename T>
void block_outward_device(const TypedField<T, DeviceSpace>& x, T lower,
                          T upper, TypedField<T, DeviceSpace>& d,
                          TypedField<T, DeviceSpace>& mask) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("block_outward", x);
    check_same_layout("block_outward", x, d);
    check_same_layout("block_outward", x, mask);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::block_outward(x, lower, upper, d, mask);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    auto kernel = gpu_kernels::block_outward_kernel<T>;
    GPU_LAUNCH_KERNEL(kernel, elementwise_blocks(n), gpu_kernels::BLOCK_SIZE,
                      device_ptr(x), lower, upper,
                      static_cast<T>(BOUND_TOLERANCE), device_ptr(d),
                      device_ptr(mask), n);
}

template <typename T>
void block_outward_field_device(const TypedField<T, DeviceSpace>& x,
                                const TypedField<T, DeviceSpace>& lower,
                                const TypedField<T, DeviceSpace>& upper,
                                TypedField<T, DeviceSpace>& d,
                                TypedField<T, DeviceSpace>& mask) {
    DeviceGuard device_guard{x.get_device_id()};
    internal::check_contiguous("block_outward", x);
    for (const auto* f : {&lower, &upper}) {
        check_same_layout("block_outward", x, *f);
    }
    check_same_layout("block_outward", x, d);
    check_same_layout("block_outward", x, mask);
    if (kokkos::linalg::enabled()) {
        kokkos::linalg::block_outward(x, lower, upper, d, mask);
        return;
    }
    const Index_t n = nb_buffer_values(x);
    if (n <= 0) {
        return;
    }
    auto kernel = gpu_kernels::block_outward_field_kernel<T>;
    GPU_LAUNCH_KERNEL(kernel, elementwise_blocks(n), gpu_kernels::BLOCK_SIZE,
                      device_ptr(x), device_ptr(lower), device_ptr(upper),
                      static_cast<T>(BOUND_TOLERANCE), device_ptr(d),
                      device_ptr(mask), n);
}

}  // namespace

#define MUGRID_LINALG_DEVICE_SUBSPACE_KERNELS(T)                               \
    template <>                                                                \
    void masked_axpy<T, DeviceSpace>(                                          \
        T alpha, const TypedField<T, DeviceSpace>& mask,                       \
        const TypedField<T, DeviceSpace>& x,                                   \
        TypedField<T, DeviceSpace>& y) {                                       \
        masked_axpy_device(alpha, mask, x, y);                                 \
    }                                                                          \
    template <>                                                                \
    std::array<Real, 4> masked_pair_dots<T, DeviceSpace>(                      \
        const TypedField<T, DeviceSpace>& mask,                                \
        const TypedField<T, DeviceSpace>& s,                                   \
        const TypedField<T, DeviceSpace>& y,                                   \
        const TypedField<T, DeviceSpace>& q) {                                 \
        return masked_pair_dots_device(mask, s, y, q);                         \
    }                                                                          \
    template <>                                                                \
    void block_outward<T, DeviceSpace>(                                        \
        const TypedField<T, DeviceSpace>& x, T lower, T upper,                 \
        TypedField<T, DeviceSpace>& d, TypedField<T, DeviceSpace>& mask) {     \
        block_outward_device(x, lower, upper, d, mask);                        \
    }                                                                          \
    template <>                                                                \
    void block_outward<T, DeviceSpace>(                                        \
        const TypedField<T, DeviceSpace>& x,                                   \
        const TypedField<T, DeviceSpace>& lower,                               \
        const TypedField<T, DeviceSpace>& upper,                               \
        TypedField<T, DeviceSpace>& d, TypedField<T, DeviceSpace>& mask) {     \
        block_outward_field_device(x, lower, upper, d, mask);                  \
    }
MUGRID_LINALG_DEVICE_SUBSPACE_KERNELS(Real)
MUGRID_LINALG_DEVICE_SUBSPACE_KERNELS(Real32)
#undef MUGRID_LINALG_DEVICE_SUBSPACE_KERNELS

}  // namespace linalg

namespace {

    //! 16-byte body of device_copy_bytes; grid-stride so the launch shape is
    //! independent of the copy size.
    __global__ void copy_bytes_vec_kernel(const uint4 * __restrict__ src,
                                          uint4 * __restrict__ dst,
                                          std::size_t n) {
        std::size_t i{blockIdx.x * std::size_t(blockDim.x) + threadIdx.x};
        const std::size_t stride{std::size_t(gridDim.x) * blockDim.x};
        for (; i < n; i += stride) {
            dst[i] = src[i];
        }
    }

    //! Byte-wise fallback, for unaligned pointers and for the ragged tail.
    __global__ void copy_bytes_kernel(const char * __restrict__ src,
                                      char * __restrict__ dst,
                                      std::size_t n) {
        std::size_t i{blockIdx.x * std::size_t(blockDim.x) + threadIdx.x};
        const std::size_t stride{std::size_t(gridDim.x) * blockDim.x};
        for (; i < n; i += stride) {
            dst[i] = src[i];
        }
    }

    //! Body of device_copy_strided_bytes. Flattened over (row, column) so
    //! the launch shape does not depend on how wide the rows happen to be --
    //! halo slabs range from one element per row to a whole plane.
    __global__ void copy_strided_kernel(const char * __restrict__ src,
                                        std::size_t src_pitch,
                                        char * __restrict__ dst,
                                        std::size_t dst_pitch,
                                        std::size_t width, std::size_t total) {
        std::size_t i{blockIdx.x * std::size_t(blockDim.x) + threadIdx.x};
        const std::size_t stride{std::size_t(gridDim.x) * blockDim.x};
        for (; i < total; i += stride) {
            const std::size_t row{i / width};
            const std::size_t col{i % width};
            dst[row * dst_pitch + col] = src[row * src_pitch + col];
        }
    }

}  // namespace

void device_copy_bytes(void * dst, const void * src, std::size_t bytes) {
    if (bytes == 0) {
        return;
    }
    constexpr std::size_t BLOCK{256};
    constexpr std::size_t MAX_BLOCKS{4096};
    // Allocations from device_allocate() are hundreds of bytes aligned, so the
    // vector path is the normal one; a caller copying from an interior offset
    // falls back to the byte kernel.
    const bool aligned{
        reinterpret_cast<std::uintptr_t>(dst) % sizeof(uint4) == 0 &&
        reinterpret_cast<std::uintptr_t>(src) % sizeof(uint4) == 0};
    const std::size_t nb_vec{aligned ? bytes / sizeof(uint4) : 0};
    if (nb_vec > 0) {
        const std::size_t blocks{
            std::min(MAX_BLOCKS, (nb_vec + BLOCK - 1) / BLOCK)};
        GPU_LAUNCH_KERNEL(copy_bytes_vec_kernel, blocks, BLOCK,
                          static_cast<const uint4 *>(src),
                          static_cast<uint4 *>(dst), nb_vec);
    }
    const std::size_t done{nb_vec * sizeof(uint4)};
    if (const std::size_t rest{bytes - done}; rest > 0) {
        const std::size_t blocks{
            std::min(MAX_BLOCKS, (rest + BLOCK - 1) / BLOCK)};
        GPU_LAUNCH_KERNEL(copy_bytes_kernel, blocks, BLOCK,
                          static_cast<const char *>(src) + done,
                          static_cast<char *>(dst) + done, rest);
    }
}

void device_copy_strided_bytes(void * dst, std::size_t dst_pitch,
                               const void * src, std::size_t src_pitch,
                               std::size_t width, std::size_t height) {
    if (width == 0 || height == 0) {
        return;
    }
    constexpr std::size_t BLOCK{256};
    constexpr std::size_t MAX_BLOCKS{4096};
    const std::size_t total{width * height};
    const std::size_t blocks{std::min(MAX_BLOCKS, (total + BLOCK - 1) / BLOCK)};
    GPU_LAUNCH_KERNEL(copy_strided_kernel, blocks, BLOCK,
                      static_cast<const char *>(src), src_pitch,
                      static_cast<char *>(dst), dst_pitch, width, total);
}

}  // namespace muGrid
