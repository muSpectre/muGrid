/**
 * @file   isotropic_stiffness_gpu.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   31 Dec 2025
 *
 * @brief  GPU (CUDA/HIP) implementation of fused isotropic stiffness operator
 *
 * Device counterparts of the host kernels in isotropic_stiffness_{2,3}d.cc:
 * K u (per-pixel and uniform Lamé), macro RHS, stress integral, diag(K) and
 * sensitivity contractions. Device fields are SoA ([d][x][y][z], component
 * stride = number of nodes), so consecutive threads along x read consecutive
 * addresses for every DOF component (coalesced loads). Assembly is a per-node
 * gather (one thread per node), so no kernel needs atomics; block-level
 * synchronisation is used only for the shared-memory staging of the 3D apply
 * and the tree reduction of the stress integral. The element matrices live in __constant__
 * memory: all threads of a warp read the same entry in the same instruction,
 * which the constant cache serves as a broadcast.
 *
 * Copyright © 2025 Lars Pastewka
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

#include <type_traits>

#include "isotropic_stiffness.hh"
#include "collection/field_collection_global.hh"
#include "core/exception.hh"

#include "memory/device_alloc.hh"
#include "memory/gpu_runtime.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)

namespace muGrid {

// ============================================================================
// GPU Constants and Kernels
// ============================================================================

// 2D: 8x8 matrices (4 nodes × 2 DOFs each)
__constant__ Real d_G_2D[64];
__constant__ Real d_V_2D[64];

// Thread-block tile of the 3D stiffness kernel. Compile-time so the kernel can
// size its shared-memory staging buffer; the two launchers use the same values.
// 8·8·4 = 256 threads matches __launch_bounds__(256, 2) on the kernel; the
// staged tile with its halo is 10·10·6 nodes × 3 DOFs (14.4 kB in double).
// TODO: rationale for the 8×8×4 aspect ratio (vs. e.g. 8×8×8 / 16×4×4)?
constexpr int STIFFNESS_TILE_X = 8;
constexpr int STIFFNESS_TILE_Y = 8;
constexpr int STIFFNESS_TILE_Z = 4;

// 3D: 24x24 matrices (8 nodes × 3 DOFs each)
__constant__ Real d_G_3D[576];
__constant__ Real d_V_3D[576];

// Single-precision mirrors of the same matrices, read by the float32 apply
// kernels. Converting the double entries at every inner-loop term would issue
// a double->float conversion on the fp64 pipe, whose throughput is a fraction
// of the fp32 rate on most GPUs; profiling the 3D apply kernel with per-term
// conversion counted ~1300 fp64 instructions per thread against ~2250 fp32
// FMAs, with the conversions dominating run time. Only the precision the
// kernel actually uses is uploaded, so this costs no extra transfer.
__constant__ float d_G_2D_f[64];
__constant__ float d_V_2D_f[64];
__constant__ float d_G_3D_f[576];
__constant__ float d_V_3D_f[576];

// Pick the table matching the kernel's working precision. The discarded branch
// of `if constexpr` is never instantiated, so each specialisation sees only its
// own (correctly typed) symbol.
template <typename T>
__device__ inline const T * geom_G_2D() {
    if constexpr (std::is_same_v<T, float>) { return d_G_2D_f; }
    else { return d_G_2D; }
}
template <typename T>
__device__ inline const T * geom_V_2D() {
    if constexpr (std::is_same_v<T, float>) { return d_V_2D_f; }
    else { return d_V_2D; }
}
template <typename T>
__device__ inline const T * geom_G_3D() {
    if constexpr (std::is_same_v<T, float>) { return d_G_3D_f; }
    else { return d_G_3D; }
}
template <typename T>
__device__ inline const T * geom_V_3D() {
    if constexpr (std::is_same_v<T, float>) { return d_V_3D_f; }
    else { return d_V_3D; }
}

// Node offsets for element local numbering
__constant__ int d_NODE_OFFSET_2D[4][2] = {
    {0, 0}, {1, 0}, {0, 1}, {1, 1}
};

__constant__ int d_NODE_OFFSET_3D[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}
};

// Macro-RHS constant per-element vectors Gu = G u*, Vu = V u* (uploaded per
// call, since they depend on E_macro). 8 entries in 2D, 24 in 3D.
__constant__ Real d_Gu_2D[8];
__constant__ Real d_Vu_2D[8];
__constant__ Real d_Gu_3D[24];
__constant__ Real d_Vu_3D[24];

// Stress-average constants: element-averaged gradient operator Dbar and the
// (symmetric) macro strain E_macro (uploaded per call).
__constant__ Real d_Dbar_2D[8];   // [dim][nb_nodes] = 2*4
__constant__ Real d_Dbar_3D[24];  // [dim][nb_nodes] = 3*8
__constant__ Real d_Emacro_2D[4];
__constant__ Real d_Emacro_3D[9];

// Sensitivity constants: the affine element DOF vectors u*(Ē) of the forward
// and costate macro strains (uploaded per call). 8 entries in 2D, 24 in 3D.
__constant__ Real d_ustar_f_2D[8];
__constant__ Real d_ustar_c_2D[8];
__constant__ Real d_ustar_f_3D[24];
__constant__ Real d_ustar_c_3D[24];

// Portable double-precision atomic add. CUDA provides a native atomicAdd for
// double only on sm_60+; the TITAN X (Maxwell, sm_52) and any HIP target use
// the standard compare-and-swap fallback. Not called by the kernels in this
// file: assembly is a gather and the stress integral is a two-pass reduction,
// so none of them needs atomics.
__device__ inline double mugrid_atomic_add_double(double * address,
                                                  double val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    return atomicAdd(address, val);
#else
    unsigned long long * addr_ull =
        reinterpret_cast<unsigned long long *>(address);
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed,
                        __double_as_longlong(
                            val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

// ============================================================================
// 2D GPU Kernel (Gather Pattern - No Atomics)
// ============================================================================

/**
 * @brief 2D isotropic stiffness kernel using gather pattern
 *
 * Each thread computes the force at one NODE by gathering contributions from
 * the 4 pixels (elements) that share it. Every output is written by exactly
 * one thread, so no atomics are needed:
 *   f_n = α Σ_{e ∋ n} Σ_c (2μ_e G + λ_e V)[r(n,e)·2 + i][c] u_e[c],
 * with r(n,e) the local index of node n in element e. Ghost layers (one per
 * side) supply the neighbours at the subdomain boundary.
 *
 * Launch: 2D grid of 16×16 blocks, one thread per computable node.
 * TODO: rationale for the 16×16 block shape?
 *
 * For a node at (ix, iy), the neighboring elements are:
 *   - Element (ix-1, iy-1): this node is local node 3 (corner 1,1)
 *   - Element (ix,   iy-1): this node is local node 2 (corner 0,1)
 *   - Element (ix-1, iy  ): this node is local node 1 (corner 1,0)
 *   - Element (ix,   iy  ): this node is local node 0 (corner 0,0)
 */
template <typename T, bool Uniform>
__global__ void isotropic_stiffness_2d_kernel(
    const T* __restrict__ displacement,
    const T* __restrict__ lambda,
    const T* __restrict__ mu,
    T* __restrict__ force,
    Index_t nnx, Index_t nny,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_d,
    T alpha, bool increment, T lam_u, T mu_u) {

    constexpr int NB_NODES = 4;
    constexpr int NB_DOFS = 2;
    constexpr int NB_ELEM_DOFS = NB_NODES * NB_DOFS;

    // Thread indexing for NODES - iterate over all interior nodes
    // Ghost cells handle periodicity and MPI boundaries
    Index_t ix = global_thread_x();
    Index_t iy = global_thread_y();

    // Check bounds
    if (ix >= nnx || iy >= nny) return;

    // Neighboring element offsets and corresponding local node index
    const int ELEM_OFFSETS[4][3] = {
        {-1, -1, 3},  // Element (ix-1, iy-1): this node is local node 3
        { 0, -1, 2},  // Element (ix,   iy-1): this node is local node 2
        {-1,  0, 1},  // Element (ix-1, iy  ): this node is local node 1
        { 0,  0, 0}   // Element (ix,   iy  ): this node is local node 0
    };

    // Accumulate force for this node
    T f[NB_DOFS] = {T(0), T(0)};

    // Loop over neighboring elements (all guaranteed to exist for this node)
    #pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        int ex = static_cast<int>(ix) + ELEM_OFFSETS[elem][0];
        int ey = static_cast<int>(iy) + ELEM_OFFSETS[elem][1];
        int local_node = ELEM_OFFSETS[elem][2];

        // Get material parameters for this element
        T lam, mu_val;
        if constexpr (Uniform) {
            lam = lam_u;
            mu_val = mu_u;
        } else {
            lam = lambda[ex * mat_stride_x + ey * mat_stride_y];
            mu_val = mu[ex * mat_stride_x + ey * mat_stride_y];
        }

        // Gather displacements from all 4 nodes of this element
        T u[NB_ELEM_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            int nix = ex + d_NODE_OFFSET_2D[node][0];
            int niy = ey + d_NODE_OFFSET_2D[node][1];
            Index_t base = nix * disp_stride_x + niy * disp_stride_y;
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d) {
                u[node * NB_DOFS + d] = displacement[base + d * disp_stride_d];
            }
        }

        // Compute only the rows of K @ u that correspond to this node. The
        // geometry is read in working precision T (see geom_G_2D).
        const T * __restrict__ Gt = geom_G_2D<T>();
        const T * __restrict__ Vt = geom_V_2D<T>();
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            int row = local_node * NB_DOFS + d;
            T contrib = T(0);
            #pragma unroll
            for (int j = 0; j < NB_ELEM_DOFS; ++j) {
                contrib += (static_cast<T>(2) * mu_val *
                                Gt[row * NB_ELEM_DOFS + j] +
                            lam * Vt[row * NB_ELEM_DOFS + j]) *
                           u[j];
            }
            f[d] += contrib;
        }
    }

    // Write force to output (no atomics needed!)
    Index_t base = ix * force_stride_x + iy * force_stride_y;
    if (increment) {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            force[base + d * force_stride_d] += alpha * f[d];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            force[base + d * force_stride_d] = alpha * f[d];
        }
    }
}

// ============================================================================
// 3D GPU Kernel (Gather Pattern - No Atomics)
// ============================================================================

/**
 * @brief 3D isotropic stiffness kernel using gather pattern
 *
 * Each thread computes the force at one NODE by gathering contributions from
 * the 8 voxels (elements) that share it; every output is written by exactly
 * one thread, so no atomics are needed. Per node this is 8 elements × 3 rows
 * × 24 columns of K_e = 2μ_e G + λ_e V, i.e. 576 multiply-adds per matrix.
 *
 * For a node at (ix, iy, iz), the neighboring elements are the 8 voxels
 * at positions (ix+ox, iy+oy, iz+oz) where ox, oy, oz ∈ {-1, 0}.
 * The local node index within each element depends on which corner this
 * node occupies.
 */
template <typename T, bool Uniform>
// Cap registers so two blocks fit per SM. Without a bound the compiler spends
// the whole register file on one block (255 registers/thread, one resident
// block, 16.7% occupancy) and the kernel -- which is neither compute- nor
// bandwidth-bound (measured 27% SM, 1% DRAM) -- stalls with nothing to switch
// to. Two blocks is a deliberately mild cap: 3 or 4 spill and are much slower
// (32% / 60% on an RTX PRO 500), while 2 is faster everywhere measured.
__global__ __launch_bounds__(256, 2) void isotropic_stiffness_3d_kernel(
    const T* __restrict__ displacement,
    const T* __restrict__ lambda,
    const T* __restrict__ mu,
    T* __restrict__ force,
    Index_t nnx, Index_t nny, Index_t nnz,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_z,
    Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y, Index_t mat_stride_z,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_z,
    Index_t force_stride_d,
    T alpha, bool increment, T lam_u, T mu_u) {

    constexpr int NB_NODES = 8;
    constexpr int NB_DOFS = 3;
    constexpr int NB_ELEM_DOFS = NB_NODES * NB_DOFS;

    // Thread indexing for NODES - iterate over all interior nodes
    // Ghost cells handle periodicity and MPI boundaries
    Index_t ix = blockIdx.x * STIFFNESS_TILE_X + threadIdx.x;
    Index_t iy = blockIdx.y * STIFFNESS_TILE_Y + threadIdx.y;
    Index_t iz = blockIdx.z * STIFFNESS_TILE_Z + threadIdx.z;

    // Stage this block's displacements, with their one-node halo, in shared
    // memory. Each node's value is needed by the 27 threads whose stencils
    // touch it; read it from global once per block and serve the reuse from
    // shared memory rather than from L2.
    //
    // Threads outside the grid must not return yet: every thread takes part in
    // the cooperative load and must reach __syncthreads(). The bounds check
    // moves down to the store.
    constexpr int SX = STIFFNESS_TILE_X + 2;
    constexpr int SY = STIFFNESS_TILE_Y + 2;
    constexpr int SZ = STIFFNESS_TILE_Z + 2;
    __shared__ T s_u[NB_DOFS][SZ * SY * SX];

    const int bx = blockIdx.x * STIFFNESS_TILE_X;
    const int by = blockIdx.y * STIFFNESS_TILE_Y;
    const int bz = blockIdx.z * STIFFNESS_TILE_Z;
    const int tid = threadIdx.x + STIFFNESS_TILE_X *
        (threadIdx.y + STIFFNESS_TILE_Y * threadIdx.z);
    constexpr int NB_THREADS =
        STIFFNESS_TILE_X * STIFFNESS_TILE_Y * STIFFNESS_TILE_Z;
    for (int idx = tid; idx < SZ * SY * SX; idx += NB_THREADS) {
        const int lx = idx % SX;
        const int ly = (idx / SX) % SY;
        const int lz = idx / (SX * SY);
        // A field with one ghost layer is addressable over [-1, nn]. Clamp so
        // a partially out-of-range block still reads real memory; its
        // out-of-range threads discard their results anyway.
        const int gx = min(max(bx - 1 + lx, -1), static_cast<int>(nnx));
        const int gy = min(max(by - 1 + ly, -1), static_cast<int>(nny));
        const int gz = min(max(bz - 1 + lz, -1), static_cast<int>(nnz));
        const Index_t base =
            gx * disp_stride_x + gy * disp_stride_y + gz * disp_stride_z;
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            s_u[d][idx] = displacement[base + d * disp_stride_d];
        }
    }
    __syncthreads();

    const bool in_grid = (ix < nnx && iy < nny && iz < nnz);
    // This thread's own node, in tile coordinates.
    const int lx0 = threadIdx.x + 1;
    const int ly0 = threadIdx.y + 1;
    const int lz0 = threadIdx.z + 1;

    // Neighboring element offsets and corresponding local node index
    const int ELEM_OFFSETS[8][4] = {
        {-1, -1, -1, 7},  // Element (ix-1, iy-1, iz-1): local node 7 (corner 1,1,1)
        { 0, -1, -1, 6},  // Element (ix,   iy-1, iz-1): local node 6 (corner 0,1,1)
        {-1,  0, -1, 5},  // Element (ix-1, iy,   iz-1): local node 5 (corner 1,0,1)
        { 0,  0, -1, 4},  // Element (ix,   iy,   iz-1): local node 4 (corner 0,0,1)
        {-1, -1,  0, 3},  // Element (ix-1, iy-1, iz  ): local node 3 (corner 1,1,0)
        { 0, -1,  0, 2},  // Element (ix,   iy-1, iz  ): local node 2 (corner 0,1,0)
        {-1,  0,  0, 1},  // Element (ix-1, iy,   iz  ): local node 1 (corner 1,0,0)
        { 0,  0,  0, 0}   // Element (ix,   iy,   iz  ): local node 0 (corner 0,0,0)
    };

    // Accumulate force for this node
    T f[NB_DOFS] = {T(0), T(0), T(0)};

    // Loop over neighboring elements (all guaranteed to exist for this node)
    #pragma unroll
    for (int elem = 0; elem < 8; ++elem) {
        int ex = static_cast<int>(ix) + ELEM_OFFSETS[elem][0];
        int ey = static_cast<int>(iy) + ELEM_OFFSETS[elem][1];
        int ez = static_cast<int>(iz) + ELEM_OFFSETS[elem][2];
        int local_node = ELEM_OFFSETS[elem][3];

        // Get material parameters for this element
        T lam, mu_val;
        if constexpr (Uniform) {
            lam = lam_u;
            mu_val = mu_u;
        } else if (in_grid) {
            Index_t mat_idx =
                ex * mat_stride_x + ey * mat_stride_y + ez * mat_stride_z;
            lam = lambda[mat_idx];
            mu_val = mu[mat_idx];
        } else {
            // A thread beyond the grid only helps stage the tile; its result
            // is discarded. Its elements lie up to a tile past the last
            // plane, past the end of the material fields, so it must not
            // read them (an illegal address whenever the allocation ends on
            // an unmapped page).
            lam = T(0);
            mu_val = T(0);
        }

        // Gather displacements from all 8 nodes of this element. Element
        // offsets are 0 or -1 and node offsets 0 or +1, so every index lands
        // inside the staged tile: [lx0-1, lx0+1] is within [0, SX-1].
        const int elx = lx0 + ELEM_OFFSETS[elem][0];
        const int ely = ly0 + ELEM_OFFSETS[elem][1];
        const int elz = lz0 + ELEM_OFFSETS[elem][2];
        T u[NB_ELEM_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            const int sidx =
                (elx + d_NODE_OFFSET_3D[node][0]) +
                SX * ((ely + d_NODE_OFFSET_3D[node][1]) +
                      SY * (elz + d_NODE_OFFSET_3D[node][2]));
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d) {
                u[node * NB_DOFS + d] = s_u[d][sidx];
            }
        }

        // Compute only the rows of K @ u that correspond to this node; the
        // geometry is read in working precision T (see the 2D kernel).
        const T * __restrict__ Gt = geom_G_3D<T>();
        const T * __restrict__ Vt = geom_V_3D<T>();
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            int row = local_node * NB_DOFS + d;
            T contrib = T(0);
            #pragma unroll
            for (int j = 0; j < NB_ELEM_DOFS; ++j) {
                contrib += (static_cast<T>(2) * mu_val *
                                Gt[row * NB_ELEM_DOFS + j] +
                            lam * Vt[row * NB_ELEM_DOFS + j]) *
                           u[j];
            }
            f[d] += contrib;
        }
    }

    // Write force to output (no atomics needed!)
    if (!in_grid) { return; }
    Index_t base = ix * force_stride_x + iy * force_stride_y + iz * force_stride_z;
    if (increment) {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            force[base + d * force_stride_d] += alpha * f[d];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            force[base + d * force_stride_d] = alpha * f[d];
        }
    }
}

// ============================================================================
// Macro-RHS GPU Kernels (Gather Pattern - No Atomics)
// ============================================================================

// 2D: assemble force = B^T C E_macro = K @ u* with the affine u* folded into
// the constant per-element vectors d_Gu_2D, d_Vu_2D. One thread per node.
template <typename T>
__global__ void isotropic_stiffness_2d_macro_rhs_kernel(
    const T * __restrict__ lambda, const T * __restrict__ mu,
    T * __restrict__ force, Index_t nnx, Index_t nny, Index_t mat_stride_x,
    Index_t mat_stride_y, Index_t force_stride_x, Index_t force_stride_y,
    Index_t force_stride_d, T alpha, bool increment) {

    constexpr int NB_DOFS = 2;
    Index_t ix = global_thread_x();
    Index_t iy = global_thread_y();
    if (ix >= nnx || iy >= nny) return;

    const int ELEM_OFFSETS[4][3] = {
        {-1, -1, 3}, {0, -1, 2}, {-1, 0, 1}, {0, 0, 0}};

    T f[NB_DOFS] = {T(0), T(0)};
    #pragma unroll
    for (int elem = 0; elem < 4; ++elem) {
        int ex = static_cast<int>(ix) + ELEM_OFFSETS[elem][0];
        int ey = static_cast<int>(iy) + ELEM_OFFSETS[elem][1];
        int local_node = ELEM_OFFSETS[elem][2];
        T lam = lambda[ex * mat_stride_x + ey * mat_stride_y];
        T mu_val = mu[ex * mat_stride_x + ey * mat_stride_y];
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            int row = local_node * NB_DOFS + d;
            f[d] += static_cast<T>(2) * mu_val * static_cast<T>(d_Gu_2D[row]) +
                    lam * static_cast<T>(d_Vu_2D[row]);
        }
    }
    Index_t base = ix * force_stride_x + iy * force_stride_y;
    if (increment) {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d)
            force[base + d * force_stride_d] += alpha * f[d];
    } else {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d)
            force[base + d * force_stride_d] = alpha * f[d];
    }
}

// 3D macro RHS (see 2D variant).
template <typename T>
__global__ void isotropic_stiffness_3d_macro_rhs_kernel(
    const T * __restrict__ lambda, const T * __restrict__ mu,
    T * __restrict__ force, Index_t nnx, Index_t nny, Index_t nnz,
    Index_t mat_stride_x, Index_t mat_stride_y, Index_t mat_stride_z,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_z,
    Index_t force_stride_d, T alpha, bool increment) {

    constexpr int NB_DOFS = 3;
    Index_t ix = global_thread_x();
    Index_t iy = global_thread_y();
    Index_t iz = global_thread_z();
    if (ix >= nnx || iy >= nny || iz >= nnz) return;

    const int ELEM_OFFSETS[8][4] = {
        {-1, -1, -1, 7}, {0, -1, -1, 6}, {-1, 0, -1, 5}, {0, 0, -1, 4},
        {-1, -1, 0, 3},  {0, -1, 0, 2},  {-1, 0, 0, 1},  {0, 0, 0, 0}};

    T f[NB_DOFS] = {T(0), T(0), T(0)};
    #pragma unroll
    for (int elem = 0; elem < 8; ++elem) {
        int ex = static_cast<int>(ix) + ELEM_OFFSETS[elem][0];
        int ey = static_cast<int>(iy) + ELEM_OFFSETS[elem][1];
        int ez = static_cast<int>(iz) + ELEM_OFFSETS[elem][2];
        int local_node = ELEM_OFFSETS[elem][3];
        Index_t mat_idx =
            ex * mat_stride_x + ey * mat_stride_y + ez * mat_stride_z;
        T lam = lambda[mat_idx];
        T mu_val = mu[mat_idx];
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d) {
            int row = local_node * NB_DOFS + d;
            f[d] += static_cast<T>(2) * mu_val * static_cast<T>(d_Gu_3D[row]) +
                    lam * static_cast<T>(d_Vu_3D[row]);
        }
    }
    Index_t base =
        ix * force_stride_x + iy * force_stride_y + iz * force_stride_z;
    if (increment) {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d)
            force[base + d * force_stride_d] += alpha * f[d];
    } else {
        #pragma unroll
        for (int d = 0; d < NB_DOFS; ++d)
            force[base + d * force_stride_d] = alpha * f[d];
    }
}

// ============================================================================
// Stress-Average GPU Kernels (two-pass shared-memory reduction)
// ============================================================================

// Block size for the stress-average reduction. Each block launches this many
// threads and tree-reduces in shared memory, so it must be a power of two.
constexpr int AVERAGE_BLOCK_SIZE = 256;

// 2D: each thread grid-strides over owned elements, accumulating the local
// stress σ = C(λ,μ):(E_macro + sym ḡ) in registers; the block then tree-reduces
// the Dim*Dim components in shared memory and writes one partial sum per block
// per component into `partial` (laid out [comp][block]). A second pass
// (isotropic_stiffness_average_final_kernel) sums the partials. This mirrors the
// CG dot-product reductions in linalg_gpu.cc. A tree reduction is used rather
// than global atomics because all threads would contend on the same Dim*Dim
// accumulators, which serialises the updates; on HIP, without a native fp64
// atomicAdd fast path, each update is a compare-and-swap retry loop. The
// result is also deterministic for a fixed launch shape, unlike an atomic sum
// whose order varies between runs. `partial` is *not* scaled by the element volume here -- the
// host does that after the final reduction.
template <typename T>
__global__ void isotropic_stiffness_2d_average_kernel(
    const T * __restrict__ displacement, const T * __restrict__ lambda,
    const T * __restrict__ mu, Index_t nelx, Index_t nely,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y, Real * partial,
    Index_t num_blocks) {

    constexpr int NB_NODES = 4;
    constexpr int NB_DOFS = 2;
    constexpr int DIM = 2;
    constexpr int NCOMP = DIM * DIM;
    const int NODE_OFFSET[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};

    __shared__ Real sh[NCOMP][AVERAGE_BLOCK_SIZE];

    // Per-element stress formed in working precision T; the volume integral is
    // accumulated in double (cross-rank reduction stays double-accurate).
    Real acc[NCOMP];
    #pragma unroll
    for (int k = 0; k < NCOMP; ++k) acc[k] = 0.0;
    Index_t nel = nelx * nely;
    Index_t stride = grid_stride_x();
    for (Index_t e = global_thread_x(); e < nel; e += stride) {
        Index_t ex = e % nelx;
        Index_t ey = e / nelx;
        T u[NB_NODES * NB_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            Index_t nx_pos = ex + NODE_OFFSET[node][0];
            Index_t ny_pos = ey + NODE_OFFSET[node][1];
            Index_t disp_idx = nx_pos * disp_stride_x + ny_pos * disp_stride_y;
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d)
                u[node * NB_DOFS + d] = displacement[disp_idx + d * disp_stride_d];
        }
        Index_t mat_idx = ex * mat_stride_x + ey * mat_stride_y;
        T lam = lambda[mat_idx];
        T mu_val = mu[mat_idx];

        T g[DIM][DIM];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j) {
                T sg = T(0);
                #pragma unroll
                for (int n = 0; n < NB_NODES; ++n)
                    sg += static_cast<T>(d_Dbar_2D[j * NB_NODES + n]) *
                          u[n * NB_DOFS + i];
                g[i][j] = sg;
            }
        T E[DIM][DIM];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j)
                E[i][j] = static_cast<T>(d_Emacro_2D[i * DIM + j]) +
                          static_cast<T>(0.5) * (g[i][j] + g[j][i]);
        T trE = E[0][0] + E[1][1];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j)
                acc[i * DIM + j] += static_cast<Real>(
                    static_cast<T>(2) * mu_val * E[i][j] +
                    (i == j ? lam * trE : T(0)));
    }

    // Tree-reduce each component within the block, then write one partial sum
    // per block per component.
    Index_t tid = threadIdx.x;
    #pragma unroll
    for (int k = 0; k < NCOMP; ++k) sh[k][tid] = acc[k];
    __syncthreads();
    for (int red = blockDim.x / 2; red > 0; red >>= 1) {
        if (tid < red) {
            #pragma unroll
            for (int k = 0; k < NCOMP; ++k) sh[k][tid] += sh[k][tid + red];
        }
        __syncthreads();
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            partial[k * num_blocks + blockIdx.x] = sh[k][0];
    }
}

// 3D stress average (see 2D variant): block tree-reduction into per-block
// partial sums, no global atomics.
template <typename T>
__global__ void isotropic_stiffness_3d_average_kernel(
    const T * __restrict__ displacement, const T * __restrict__ lambda,
    const T * __restrict__ mu, Index_t nelx, Index_t nely, Index_t nelz,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_z,
    Index_t disp_stride_d, Index_t mat_stride_x, Index_t mat_stride_y,
    Index_t mat_stride_z, Real * partial, Index_t num_blocks) {

    constexpr int NB_NODES = 8;
    constexpr int NB_DOFS = 3;
    constexpr int DIM = 3;
    constexpr int NCOMP = DIM * DIM;
    const int NODE_OFFSET[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};

    __shared__ Real sh[NCOMP][AVERAGE_BLOCK_SIZE];

    // Per-element stress in T, volume integral accumulated in double.
    Real acc[NCOMP];
    #pragma unroll
    for (int k = 0; k < NCOMP; ++k) acc[k] = 0.0;

    Index_t nelxy = nelx * nely;
    Index_t nel = nelxy * nelz;
    Index_t stride = grid_stride_x();
    for (Index_t e = global_thread_x(); e < nel; e += stride) {
        Index_t ez = e / nelxy;
        Index_t rem = e - ez * nelxy;
        Index_t ey = rem / nelx;
        Index_t ex = rem % nelx;
        T u[NB_NODES * NB_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            Index_t nx_pos = ex + NODE_OFFSET[node][0];
            Index_t ny_pos = ey + NODE_OFFSET[node][1];
            Index_t nz_pos = ez + NODE_OFFSET[node][2];
            Index_t disp_idx = nx_pos * disp_stride_x + ny_pos * disp_stride_y +
                               nz_pos * disp_stride_z;
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d)
                u[node * NB_DOFS + d] = displacement[disp_idx + d * disp_stride_d];
        }
        Index_t mat_idx =
            ex * mat_stride_x + ey * mat_stride_y + ez * mat_stride_z;
        T lam = lambda[mat_idx];
        T mu_val = mu[mat_idx];

        T g[DIM][DIM];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j) {
                T sg = T(0);
                #pragma unroll
                for (int n = 0; n < NB_NODES; ++n)
                    sg += static_cast<T>(d_Dbar_3D[j * NB_NODES + n]) *
                          u[n * NB_DOFS + i];
                g[i][j] = sg;
            }
        T E[DIM][DIM];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j)
                E[i][j] = static_cast<T>(d_Emacro_3D[i * DIM + j]) +
                          static_cast<T>(0.5) * (g[i][j] + g[j][i]);
        T trE = E[0][0] + E[1][1] + E[2][2];
        #pragma unroll
        for (int i = 0; i < DIM; ++i)
            #pragma unroll
            for (int j = 0; j < DIM; ++j)
                acc[i * DIM + j] += static_cast<Real>(
                    static_cast<T>(2) * mu_val * E[i][j] +
                    (i == j ? lam * trE : T(0)));
    }

    Index_t tid = threadIdx.x;
    #pragma unroll
    for (int k = 0; k < NCOMP; ++k) sh[k][tid] = acc[k];
    __syncthreads();
    for (int red = blockDim.x / 2; red > 0; red >>= 1) {
        if (tid < red) {
            #pragma unroll
            for (int k = 0; k < NCOMP; ++k) sh[k][tid] += sh[k][tid + red];
        }
        __syncthreads();
    }
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < NCOMP; ++k)
            partial[k * num_blocks + blockIdx.x] = sh[k][0];
    }
}

// Final pass for the stress-average reduction: a single block sums each of the
// NCOMP length-`nb` partial-sum segments produced above into out[0..NCOMP), so
// the result is one contiguous NCOMP-element copy back to the host.
template <int NCOMP>
__global__ void isotropic_stiffness_average_final_kernel(
    const Real * partial, Real * out, Index_t nb) {
    __shared__ Real sh[NCOMP][AVERAGE_BLOCK_SIZE];
    Index_t tid = threadIdx.x;
    #pragma unroll
    for (int seg = 0; seg < NCOMP; ++seg) {
        Real sum = 0.0;
        for (Index_t i = tid; i < nb; i += blockDim.x)
            sum += partial[seg * nb + i];
        sh[seg][tid] = sum;
    }
    __syncthreads();
    for (int red = blockDim.x / 2; red > 0; red >>= 1) {
        if (tid < red) {
            #pragma unroll
            for (int seg = 0; seg < NCOMP; ++seg) sh[seg][tid] += sh[seg][tid + red];
        }
        __syncthreads();
    }
    if (tid == 0) {
        #pragma unroll
        for (int seg = 0; seg < NCOMP; ++seg) out[seg] = sh[seg][0];
    }
}

// ============================================================================
// Kernel Wrapper Functions
// ============================================================================

// ============================================================================
// Sensitivity GPU Kernels (per-element bilinear, per-pixel output, no atomics)
// ============================================================================

// 2D: one thread per owned element grid-strides the domain. Each forms the
// total forward/costate element DOF vectors a = u*(Ē)+gather(fwd),
// b = u*(S)+gather(cos), then writes g_shear = aᵀ G b, g_vol = aᵀ V b to the
// per-pixel outputs (distinct pixels ⇒ no atomics).
template <typename T>
__global__ void isotropic_stiffness_2d_sensitivity_kernel(
    const T * __restrict__ fwd, const T * __restrict__ cos,
    T * __restrict__ g_shear, T * __restrict__ g_vol, Index_t nelx,
    Index_t nely, Index_t disp_stride_x, Index_t disp_stride_y,
    Index_t disp_stride_d, Index_t out_stride_x, Index_t out_stride_y) {

    constexpr int NB_NODES = 4;
    constexpr int NB_DOFS = 2;
    constexpr int NB_ELEM_DOFS = NB_NODES * NB_DOFS;
    const int NODE_OFFSET[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};

    Index_t nel = nelx * nely;
    Index_t stride = grid_stride_x();
    for (Index_t e = global_thread_x(); e < nel; e += stride) {
        Index_t ex = e % nelx;
        Index_t ey = e / nelx;
        T a[NB_ELEM_DOFS], b[NB_ELEM_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            Index_t nx_pos = ex + NODE_OFFSET[node][0];
            Index_t ny_pos = ey + NODE_OFFSET[node][1];
            Index_t disp_idx = nx_pos * disp_stride_x + ny_pos * disp_stride_y;
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d) {
                int r = node * NB_DOFS + d;
                Index_t k = disp_idx + d * disp_stride_d;
                a[r] = static_cast<T>(d_ustar_f_2D[r]) + fwd[k];
                b[r] = static_cast<T>(d_ustar_c_2D[r]) + cos[k];
            }
        }
        T gs = T(0), gv = T(0);
        #pragma unroll
        for (int r = 0; r < NB_ELEM_DOFS; ++r) {
            T Gr = T(0), Vr = T(0);
            #pragma unroll
            for (int c = 0; c < NB_ELEM_DOFS; ++c) {
                Gr += static_cast<T>(d_G_2D[r * NB_ELEM_DOFS + c]) * b[c];
                Vr += static_cast<T>(d_V_2D[r * NB_ELEM_DOFS + c]) * b[c];
            }
            gs += a[r] * Gr;
            gv += a[r] * Vr;
        }
        Index_t out_idx = ex * out_stride_x + ey * out_stride_y;
        g_shear[out_idx] = gs;
        g_vol[out_idx] = gv;
    }
}

// 3D sensitivity (see 2D variant).
template <typename T>
__global__ void isotropic_stiffness_3d_sensitivity_kernel(
    const T * __restrict__ fwd, const T * __restrict__ cos,
    T * __restrict__ g_shear, T * __restrict__ g_vol, Index_t nelx,
    Index_t nely, Index_t nelz, Index_t disp_stride_x, Index_t disp_stride_y,
    Index_t disp_stride_z, Index_t disp_stride_d, Index_t out_stride_x,
    Index_t out_stride_y, Index_t out_stride_z) {

    constexpr int NB_NODES = 8;
    constexpr int NB_DOFS = 3;
    constexpr int NB_ELEM_DOFS = NB_NODES * NB_DOFS;
    const int NODE_OFFSET[8][3] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};

    Index_t nelxy = nelx * nely;
    Index_t nel = nelxy * nelz;
    Index_t stride = grid_stride_x();
    for (Index_t e = global_thread_x(); e < nel; e += stride) {
        Index_t ez = e / nelxy;
        Index_t rem = e - ez * nelxy;
        Index_t ey = rem / nelx;
        Index_t ex = rem % nelx;
        T a[NB_ELEM_DOFS], b[NB_ELEM_DOFS];
        #pragma unroll
        for (int node = 0; node < NB_NODES; ++node) {
            Index_t nx_pos = ex + NODE_OFFSET[node][0];
            Index_t ny_pos = ey + NODE_OFFSET[node][1];
            Index_t nz_pos = ez + NODE_OFFSET[node][2];
            Index_t disp_idx = nx_pos * disp_stride_x + ny_pos * disp_stride_y +
                               nz_pos * disp_stride_z;
            #pragma unroll
            for (int d = 0; d < NB_DOFS; ++d) {
                int r = node * NB_DOFS + d;
                Index_t k = disp_idx + d * disp_stride_d;
                a[r] = static_cast<T>(d_ustar_f_3D[r]) + fwd[k];
                b[r] = static_cast<T>(d_ustar_c_3D[r]) + cos[k];
            }
        }
        T gs = T(0), gv = T(0);
        #pragma unroll
        for (int r = 0; r < NB_ELEM_DOFS; ++r) {
            T Gr = T(0), Vr = T(0);
            #pragma unroll
            for (int c = 0; c < NB_ELEM_DOFS; ++c) {
                Gr += static_cast<T>(d_G_3D[r * NB_ELEM_DOFS + c]) * b[c];
                Vr += static_cast<T>(d_V_3D[r * NB_ELEM_DOFS + c]) * b[c];
            }
            gs += a[r] * Gr;
            gv += a[r] * Vr;
        }
        Index_t out_idx =
            ex * out_stride_x + ey * out_stride_y + ez * out_stride_z;
        g_shear[out_idx] = gs;
        g_vol[out_idx] = gv;
    }
}

namespace isotropic_stiffness_kernels {

/**
 * Grow-only device scratch for the two-pass average reduction: per-block
 * partial sums followed by the final NCOMP-sized result.
 *
 * The buffer is cached so that a call does not pay a device malloc/free
 * pair, and it is obtained through device_allocate() so that an external
 * allocator registered with muGrid (e.g. use_cupy_allocator) owns all device
 * memory. Same contract as reduction_scratch in linalg_gpu.cc: each
 * average ends in a blocking device->host copy, so the buffer is free again
 * when the call returns; it is never freed (process-lifetime cache). Not
 * thread-safe, matching muGrid's single-threaded host call sites.
 */
Real * average_scratch(Index_t n_reals) {
    static Real * ptr{nullptr};
    static Index_t cap{0};
    if (n_reals > cap) {
        if (ptr) {
            device_deallocate(ptr);
            // Before allocating: the memory plan may refuse the larger one
            ptr = nullptr;
            cap = 0;
        }
        ptr = static_cast<Real *>(device_allocate(
            n_reals * sizeof(Real), "stiffness-average-scratch"));
        cap = n_reals;
    }
    return ptr;
}

// The geometry matrices (Gu/Vu/Dbar/E_macro/u*) stay in double __constant__
// memory — uploaded as `const Real*` regardless of T — and are cast to T
// inside the kernels. The stiffness matrices G/V, which the apply kernels read
// once per inner-loop term, are instead uploaded in the kernel's working
// precision by the two helpers below. (The sensitivity launchers upload G/V in
// double to d_G_*/d_V_* and the kernels cast per term.) Only the field data
// and the per-element arithmetic are templated on T.

// Upload G/V in working precision T. Called before every launch because the
// matrices depend on the operator's grid_spacing, so a one-shot upload would
// let a second operator with a different spacing silently reuse the first
// one's matrices. cudaMemcpyToSymbol is synchronous for pageable host memory,
// so the local conversion buffers are safe to leave scope.
template <typename T>
void upload_geometry_2d(const Real * G, const Real * V) {
    if constexpr (std::is_same_v<T, float>) {
        float Gf[64], Vf[64];
        for (int i = 0; i < 64; ++i) {
            Gf[i] = static_cast<float>(G[i]);
            Vf[i] = static_cast<float>(V[i]);
        }
        GPU_MEMCPY_TO_SYMBOL(d_G_2D_f, Gf, 64 * sizeof(float));
        GPU_MEMCPY_TO_SYMBOL(d_V_2D_f, Vf, 64 * sizeof(float));
    } else {
        GPU_MEMCPY_TO_SYMBOL(d_G_2D, G, 64 * sizeof(Real));
        GPU_MEMCPY_TO_SYMBOL(d_V_2D, V, 64 * sizeof(Real));
    }
}

template <typename T>
void upload_geometry_3d(const Real * G, const Real * V) {
    if constexpr (std::is_same_v<T, float>) {
        float Gf[576], Vf[576];
        for (int i = 0; i < 576; ++i) {
            Gf[i] = static_cast<float>(G[i]);
            Vf[i] = static_cast<float>(V[i]);
        }
        GPU_MEMCPY_TO_SYMBOL(d_G_3D_f, Gf, 576 * sizeof(float));
        GPU_MEMCPY_TO_SYMBOL(d_V_3D_f, Vf, 576 * sizeof(float));
    } else {
        GPU_MEMCPY_TO_SYMBOL(d_G_3D, G, 576 * sizeof(Real));
        GPU_MEMCPY_TO_SYMBOL(d_V_3D, V, 576 * sizeof(Real));
    }
}

template <typename T>
void isotropic_stiffness_2d_gpu(
    const T* displacement, const T* lambda, const T* mu,
    T* force,
    Index_t nnx, Index_t nny,
    Index_t nelx, Index_t nely,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_d,
    const Real* G, const Real* V,
    T alpha, bool increment) {

    upload_geometry_2d<T>(G, V);

    // Launch stiffness kernel - one thread per interior NODE
    dim3 block(16, 16);
    dim3 grid((nnx + block.x - 1) / block.x, (nny + block.y - 1) / block.y);

    // Alias the kernel so the launch macro does not split the `<T, false>`
    // template-argument comma into separate macro arguments.
    auto kern = isotropic_stiffness_2d_kernel<T, false>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
        displacement, lambda, mu, force,
        nnx, nny,
        disp_stride_x, disp_stride_y, disp_stride_d,
        mat_stride_x, mat_stride_y,
        force_stride_x, force_stride_y, force_stride_d,
        alpha, increment, T(0), T(0));

    // Check for errors
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_2d_gpu_uniform(
    const T* displacement, T lambda, T mu, T* force,
    Index_t nnx, Index_t nny,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_d,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_d,
    const Real* G, const Real* V,
    T alpha, bool increment) {

    upload_geometry_2d<T>(G, V);

    dim3 block(16, 16);
    dim3 grid((nnx + block.x - 1) / block.x, (nny + block.y - 1) / block.y);

    auto kern = isotropic_stiffness_2d_kernel<T, true>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
        displacement, nullptr, nullptr, force,
        nnx, nny,
        disp_stride_x, disp_stride_y, disp_stride_d,
        Index_t{0}, Index_t{0},
        force_stride_x, force_stride_y, force_stride_d,
        alpha, increment, lambda, mu);

    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_3d_gpu(
    const T* displacement, const T* lambda, const T* mu,
    T* force,
    Index_t nnx, Index_t nny, Index_t nnz,
    Index_t nelx, Index_t nely, Index_t nelz,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_z,
    Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y, Index_t mat_stride_z,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_z,
    Index_t force_stride_d,
    const Real* G, const Real* V,
    T alpha, bool increment) {

    upload_geometry_3d<T>(G, V);

    // Launch stiffness kernel - one thread per interior NODE
    dim3 block(STIFFNESS_TILE_X, STIFFNESS_TILE_Y, STIFFNESS_TILE_Z);
    dim3 grid((nnx + block.x - 1) / block.x,
              (nny + block.y - 1) / block.y,
              (nnz + block.z - 1) / block.z);

    auto kern = isotropic_stiffness_3d_kernel<T, false>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
        displacement, lambda, mu, force,
        nnx, nny, nnz,
        disp_stride_x, disp_stride_y, disp_stride_z, disp_stride_d,
        mat_stride_x, mat_stride_y, mat_stride_z,
        force_stride_x, force_stride_y, force_stride_z, force_stride_d,
        alpha, increment, T(0), T(0));

    // Check for errors
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_3d_gpu_uniform(
    const T* displacement, T lambda, T mu, T* force,
    Index_t nnx, Index_t nny, Index_t nnz,
    Index_t disp_stride_x, Index_t disp_stride_y, Index_t disp_stride_z,
    Index_t disp_stride_d,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_z,
    Index_t force_stride_d,
    const Real* G, const Real* V,
    T alpha, bool increment) {

    upload_geometry_3d<T>(G, V);

    dim3 block(STIFFNESS_TILE_X, STIFFNESS_TILE_Y, STIFFNESS_TILE_Z);
    dim3 grid((nnx + block.x - 1) / block.x,
              (nny + block.y - 1) / block.y,
              (nnz + block.z - 1) / block.z);

    auto kern = isotropic_stiffness_3d_kernel<T, true>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
        displacement, nullptr, nullptr, force,
        nnx, nny, nnz,
        disp_stride_x, disp_stride_y, disp_stride_z, disp_stride_d,
        Index_t{0}, Index_t{0}, Index_t{0},
        force_stride_x, force_stride_y, force_stride_z, force_stride_d,
        alpha, increment, lambda, mu);

    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_2d_gpu_macro_rhs(
    const T * lambda, const T * mu, T * force, Index_t nnx,
    Index_t nny, Index_t mat_stride_x, Index_t mat_stride_y,
    Index_t force_stride_x, Index_t force_stride_y, Index_t force_stride_d,
    const Real * Gu, const Real * Vu, T alpha, bool increment) {

    GPU_MEMCPY_TO_SYMBOL(d_Gu_2D, Gu, 8 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_Vu_2D, Vu, 8 * sizeof(Real));

    dim3 block(16, 16);
    dim3 grid((nnx + block.x - 1) / block.x, (nny + block.y - 1) / block.y);
    auto kern = isotropic_stiffness_2d_macro_rhs_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
                      lambda, mu, force, nnx, nny, mat_stride_x, mat_stride_y,
                      force_stride_x, force_stride_y, force_stride_d, alpha,
                      increment);
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_3d_gpu_macro_rhs(
    const T * lambda, const T * mu, T * force, Index_t nnx,
    Index_t nny, Index_t nnz, Index_t mat_stride_x, Index_t mat_stride_y,
    Index_t mat_stride_z, Index_t force_stride_x, Index_t force_stride_y,
    Index_t force_stride_z, Index_t force_stride_d, const Real * Gu,
    const Real * Vu, T alpha, bool increment) {

    GPU_MEMCPY_TO_SYMBOL(d_Gu_3D, Gu, 24 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_Vu_3D, Vu, 24 * sizeof(Real));

    dim3 block(8, 8, 4);
    dim3 grid((nnx + block.x - 1) / block.x, (nny + block.y - 1) / block.y,
              (nnz + block.z - 1) / block.z);
    auto kern = isotropic_stiffness_3d_macro_rhs_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, grid, block,
                      lambda, mu, force, nnx, nny, nnz, mat_stride_x,
                      mat_stride_y, mat_stride_z, force_stride_x,
                      force_stride_y, force_stride_z, force_stride_d, alpha,
                      increment);
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_2d_gpu_average(
    const T * displacement, const T * lambda, const T * mu,
    Index_t nelx, Index_t nely, Index_t disp_stride_x, Index_t disp_stride_y,
    Index_t disp_stride_d, Index_t mat_stride_x, Index_t mat_stride_y,
    const Real * Dbar, const Real * E_macro, Real vol_elem, Real * accum_out) {

    constexpr int NCOMP = 4;
    GPU_MEMCPY_TO_SYMBOL(d_Dbar_2D, Dbar, 8 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_Emacro_2D, E_macro, NCOMP * sizeof(Real));

    // Two-pass reduction (block tree-reduce -> per-block partials -> single
    // final reduce), mirroring the CG dot-product reductions in linalg_gpu.cc.
    // The volume integral is reduced in double (matches the host) regardless of
    // T, so both scratch buffers are allocated in double.
    constexpr int block = AVERAGE_BLOCK_SIZE;
    Index_t nel = nelx * nely;
    Index_t num_blocks = (nel + block - 1) / block;
    if (num_blocks < 1) num_blocks = 1;  // one block still reduces an empty grid

    Real * d_partial{average_scratch(NCOMP * (num_blocks + 1))};
    Real * d_out{d_partial + NCOMP * num_blocks};

    auto kern = isotropic_stiffness_2d_average_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, static_cast<int>(num_blocks), block,
                      displacement, lambda, mu, nelx, nely, disp_stride_x,
                      disp_stride_y, disp_stride_d, mat_stride_x, mat_stride_y,
                      d_partial, num_blocks);
    auto final_kern = isotropic_stiffness_average_final_kernel<NCOMP>;
    GPU_LAUNCH_KERNEL(final_kern, 1, block, d_partial, d_out, num_blocks);

    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }

    GPU_DEVICE_SYNCHRONIZE();
    GPU_MEMCPY_D2H(accum_out, d_out, NCOMP * sizeof(Real));
    for (int k = 0; k < NCOMP; ++k) accum_out[k] *= vol_elem;
}

template <typename T>
void isotropic_stiffness_3d_gpu_average(
    const T * displacement, const T * lambda, const T * mu,
    Index_t nelx, Index_t nely, Index_t nelz, Index_t disp_stride_x,
    Index_t disp_stride_y, Index_t disp_stride_z, Index_t disp_stride_d,
    Index_t mat_stride_x, Index_t mat_stride_y, Index_t mat_stride_z,
    const Real * Dbar, const Real * E_macro, Real vol_elem, Real * accum_out) {

    constexpr int NCOMP = 9;
    GPU_MEMCPY_TO_SYMBOL(d_Dbar_3D, Dbar, 24 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_Emacro_3D, E_macro, NCOMP * sizeof(Real));

    // Two-pass reduction (see the 2D variant): block tree-reduce into per-block
    // partials, then a single final reduce. No global atomics.
    constexpr int block = AVERAGE_BLOCK_SIZE;
    Index_t nel = nelx * nely * nelz;
    Index_t num_blocks = (nel + block - 1) / block;
    if (num_blocks < 1) num_blocks = 1;

    Real * d_partial{average_scratch(NCOMP * (num_blocks + 1))};
    Real * d_out{d_partial + NCOMP * num_blocks};

    auto kern = isotropic_stiffness_3d_average_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, static_cast<int>(num_blocks), block,
                      displacement, lambda, mu, nelx, nely, nelz, disp_stride_x,
                      disp_stride_y, disp_stride_z, disp_stride_d, mat_stride_x,
                      mat_stride_y, mat_stride_z, d_partial, num_blocks);
    auto final_kern = isotropic_stiffness_average_final_kernel<NCOMP>;
    GPU_LAUNCH_KERNEL(final_kern, 1, block, d_partial, d_out, num_blocks);

    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }

    GPU_DEVICE_SYNCHRONIZE();
    GPU_MEMCPY_D2H(accum_out, d_out, NCOMP * sizeof(Real));
    for (int k = 0; k < NCOMP; ++k) accum_out[k] *= vol_elem;
}

template <typename T>
void isotropic_stiffness_2d_gpu_sensitivity(
    const T * fwd, const T * cos, T * g_shear, T * g_vol, Index_t nelx,
    Index_t nely, Index_t disp_stride_x, Index_t disp_stride_y,
    Index_t disp_stride_d, Index_t out_stride_x, Index_t out_stride_y,
    const Real * G, const Real * V, const Real * ustar_f,
    const Real * ustar_c) {

    GPU_MEMCPY_TO_SYMBOL(d_G_2D, G, 64 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_V_2D, V, 64 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_ustar_f_2D, ustar_f, 8 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_ustar_c_2D, ustar_c, 8 * sizeof(Real));

    int block = 256;
    int grid = 1024;
    auto kern = isotropic_stiffness_2d_sensitivity_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, grid, block, fwd, cos, g_shear, g_vol, nelx, nely,
                      disp_stride_x, disp_stride_y, disp_stride_d, out_stride_x,
                      out_stride_y);
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

template <typename T>
void isotropic_stiffness_3d_gpu_sensitivity(
    const T * fwd, const T * cos, T * g_shear, T * g_vol, Index_t nelx,
    Index_t nely, Index_t nelz, Index_t disp_stride_x, Index_t disp_stride_y,
    Index_t disp_stride_z, Index_t disp_stride_d, Index_t out_stride_x,
    Index_t out_stride_y, Index_t out_stride_z, const Real * G, const Real * V,
    const Real * ustar_f, const Real * ustar_c) {

    GPU_MEMCPY_TO_SYMBOL(d_G_3D, G, 576 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_V_3D, V, 576 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_ustar_f_3D, ustar_f, 24 * sizeof(Real));
    GPU_MEMCPY_TO_SYMBOL(d_ustar_c_3D, ustar_c, 24 * sizeof(Real));

    int block = 256;
    int grid = 1024;
    auto kern = isotropic_stiffness_3d_sensitivity_kernel<T>;
    GPU_LAUNCH_KERNEL(kern, grid, block, fwd, cos, g_shear, g_vol, nelx, nely,
                      nelz, disp_stride_x, disp_stride_y, disp_stride_z,
                      disp_stride_d, out_stride_x, out_stride_y, out_stride_z);
    const char * err{gpu_last_error()};
    if (err != nullptr) {
        throw RuntimeError("GPU kernel launch failed: " + std::string(err));
    }
}

}  // namespace isotropic_stiffness_kernels

// ============================================================================
// Class Method Implementations for GPU
// ============================================================================

template <>
template <typename T>
void IsotropicStiffnessOperator<2>::apply_impl(
    const TypedFieldBase<T, DefaultDeviceSpace>& displacement,
    const TypedFieldBase<T, DefaultDeviceSpace>& lambda,
    const TypedFieldBase<T, DefaultDeviceSpace>& mu,
    T alpha,
    TypedFieldBase<T, DefaultDeviceSpace>& force,
    bool increment, Index_t plane_begin, Index_t plane_end) const {

    if (kokkos::kernels_enabled()) {
        this->apply_kokkos(displacement, &lambda, &mu, T(0), T(0), alpha,
                           force, increment, plane_begin, plane_end);
        return;
    }
        DeviceGuard device_guard{displacement.get_device_id()};

    // Validate field collections and ghosts; the dimension-generic checks
    // live in internal::validate_stiffness_fields (isotropic_stiffness.hh).
    internal::check_stiffness_field_shapes<2>(
        {&displacement, &force}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<2>(
        displacement.get_collection(), lambda.get_collection());
    const auto* disp_global_fc = info.disp_fc;
    const auto* mat_global_fc = info.mat_fc;

    // Computable region (node field == material field, guaranteed above).
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    const Index_t nelx = nnx;
    const Index_t nely = nny;

    // Stencil offset: one ghost cell on each side (see validation helper).
    constexpr Index_t STENCIL_LEFT = 1;

    // Node dimensions (for displacement/force fields with ghosts)
    auto nb_with_ghosts = internal::kernel_frame(
            disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mat_nb_with_ghosts = internal::kernel_frame(
            mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = nb_with_ghosts[0];
    Index_t ny = nb_with_ghosts[1];

    // Material field dimensions with ghosts
    Index_t mat_nx = mat_nb_with_ghosts[0];
    Index_t mat_ny = mat_nb_with_ghosts[1];

    // Offset to first computable node (based on stencil requirements)
    Index_t ghost_offset_x = STENCIL_LEFT;
    Index_t ghost_offset_y = STENCIL_LEFT;
    Index_t mat_ghost_offset_x = STENCIL_LEFT;
    Index_t mat_ghost_offset_y = STENCIL_LEFT;

    // GPU uses SoA layout: [d, x, y] (component stride nx·ny, unit x-stride),
    // so adjacent threads along x access adjacent addresses (coalesced).
    Index_t disp_stride_d = nx * ny;
    Index_t disp_stride_x = 1;
    Index_t disp_stride_y = nx;

    Index_t mat_stride_x = 1;
    Index_t mat_stride_y = mat_nx;

    Index_t force_stride_d = nx * ny;
    Index_t force_stride_x = 1;
    Index_t force_stride_y = nx;

    // Offset data pointers to account for left ghosts
    Index_t disp_offset = ghost_offset_x * disp_stride_x +
                          ghost_offset_y * disp_stride_y;
    Index_t force_offset = ghost_offset_x * force_stride_x +
                           ghost_offset_y * force_stride_y;
    Index_t mat_offset = mat_ghost_offset_x * mat_stride_x +
                         mat_ghost_offset_y * mat_stride_y;

    // Only the planes [plane_begin, plane_end) of the kernels' last axis,
    // which is the first grid axis (see apply_planes): start that many
    // planes in, compute fewer.
    const auto planes = internal::plane_range(nny, plane_begin, plane_end);
    if (planes.second == 0) {
        return;
    }
    disp_offset += planes.first * disp_stride_y;
    force_offset += planes.first * force_stride_y;
    mat_offset += planes.first * mat_stride_y;

    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu<T>(
        displacement.view().data() + disp_offset,
        lambda.view().data() + mat_offset,
        mu.view().data() + mat_offset,
        force.view().data() + force_offset,
        nnx, planes.second,  // Number of interior nodes
        nelx, planes.second, // Number of elements (same as nodes)
        disp_stride_x, disp_stride_y, disp_stride_d,
        mat_stride_x, mat_stride_y,
        force_stride_x, force_stride_y, force_stride_d,
        G_matrix.data(), V_matrix.data(),
        alpha, increment);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<3>::apply_impl(
    const TypedFieldBase<T, DefaultDeviceSpace>& displacement,
    const TypedFieldBase<T, DefaultDeviceSpace>& lambda,
    const TypedFieldBase<T, DefaultDeviceSpace>& mu,
    T alpha,
    TypedFieldBase<T, DefaultDeviceSpace>& force,
    bool increment, Index_t plane_begin, Index_t plane_end) const {

    if (kokkos::kernels_enabled()) {
        this->apply_kokkos(displacement, &lambda, &mu, T(0), T(0), alpha,
                           force, increment, plane_begin, plane_end);
        return;
    }
        DeviceGuard device_guard{displacement.get_device_id()};

    // Validate field collections and ghosts; the dimension-generic checks
    // live in internal::validate_stiffness_fields (isotropic_stiffness.hh).
    internal::check_stiffness_field_shapes<3>(
        {&displacement, &force}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<3>(
        displacement.get_collection(), lambda.get_collection());
    const auto* disp_global_fc = info.disp_fc;
    const auto* mat_global_fc = info.mat_fc;

    // Computable region (node field == material field, guaranteed above).
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    const Index_t nnz = info.nb_computable[2];
    const Index_t nelx = nnx;
    const Index_t nely = nny;
    const Index_t nelz = nnz;

    // Stencil offset: one ghost cell on each side (see validation helper).
    constexpr Index_t STENCIL_LEFT = 1;

    // Node dimensions (for displacement/force fields with ghosts)
    auto nb_with_ghosts = internal::kernel_frame(
            disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mat_nb_with_ghosts = internal::kernel_frame(
            mat_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = nb_with_ghosts[0];
    Index_t ny = nb_with_ghosts[1];
    Index_t nz = nb_with_ghosts[2];

    // Material field dimensions with ghosts
    Index_t mat_nx = mat_nb_with_ghosts[0];
    Index_t mat_ny = mat_nb_with_ghosts[1];
    Index_t mat_nz = mat_nb_with_ghosts[2];

    // Offset to first computable node (based on stencil requirements)
    Index_t ghost_offset_x = STENCIL_LEFT;
    Index_t ghost_offset_y = STENCIL_LEFT;
    Index_t ghost_offset_z = STENCIL_LEFT;
    Index_t mat_ghost_offset_x = STENCIL_LEFT;
    Index_t mat_ghost_offset_y = STENCIL_LEFT;
    Index_t mat_ghost_offset_z = STENCIL_LEFT;

    // GPU uses SoA layout: [d, x, y, z]
    Index_t disp_stride_d = nx * ny * nz;
    Index_t disp_stride_x = 1;
    Index_t disp_stride_y = nx;
    Index_t disp_stride_z = nx * ny;

    Index_t mat_stride_x = 1;
    Index_t mat_stride_y = mat_nx;
    Index_t mat_stride_z = mat_nx * mat_ny;

    Index_t force_stride_d = nx * ny * nz;
    Index_t force_stride_x = 1;
    Index_t force_stride_y = nx;
    Index_t force_stride_z = nx * ny;

    // Offset data pointers to account for left ghosts
    Index_t disp_offset = ghost_offset_x * disp_stride_x +
                          ghost_offset_y * disp_stride_y +
                          ghost_offset_z * disp_stride_z;
    Index_t force_offset = ghost_offset_x * force_stride_x +
                           ghost_offset_y * force_stride_y +
                           ghost_offset_z * force_stride_z;
    Index_t mat_offset = mat_ghost_offset_x * mat_stride_x +
                         mat_ghost_offset_y * mat_stride_y +
                         mat_ghost_offset_z * mat_stride_z;

    // Only the planes [plane_begin, plane_end) of the kernels' last axis,
    // which is the first grid axis (see apply_planes): start that many
    // planes in, compute fewer.
    const auto planes = internal::plane_range(nnz, plane_begin, plane_end);
    if (planes.second == 0) {
        return;
    }
    disp_offset += planes.first * disp_stride_z;
    force_offset += planes.first * force_stride_z;
    mat_offset += planes.first * mat_stride_z;

    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu<T>(
        displacement.view().data() + disp_offset,
        lambda.view().data() + mat_offset,
        mu.view().data() + mat_offset,
        force.view().data() + force_offset,
        nnx, nny, planes.second,  // Number of interior nodes
        nelx, nely, planes.second, // Number of elements (same as nodes)
        disp_stride_x, disp_stride_y, disp_stride_z, disp_stride_d,
        mat_stride_x, mat_stride_y, mat_stride_z,
        force_stride_x, force_stride_y, force_stride_z, force_stride_d,
        G_matrix.data(), V_matrix.data(),
        alpha, increment);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<2>::apply_uniform_impl(
    const TypedFieldBase<T, DefaultDeviceSpace>& displacement,
    T lambda, T mu, T alpha,
    TypedFieldBase<T, DefaultDeviceSpace>& force,
    bool increment) const {

    if (kokkos::kernels_enabled()) {
        const TypedFieldBase<T, DefaultDeviceSpace> * no_field{nullptr};
        this->apply_kokkos(displacement, no_field, no_field, lambda, mu,
                           alpha, force, increment);
        return;
    }
    internal::check_stiffness_field_shapes<2>(
        {&displacement, &force}, {});

        DeviceGuard device_guard{displacement.get_device_id()};

    auto& disp_coll = displacement.get_collection();
    auto* disp_global_fc = dynamic_cast<const GlobalFieldCollection*>(&disp_coll);
    if (!disp_global_fc) {
        throw RuntimeError("IsotropicStiffnessOperator2D requires GlobalFieldCollection");
    }

    auto nb_ghosts_left = internal::kernel_frame(
            disp_global_fc->get_nb_ghosts_left());
    auto nb_ghosts_right = internal::kernel_frame(
            disp_global_fc->get_nb_ghosts_right());
    if (nb_ghosts_left[0] < 1 || nb_ghosts_left[1] < 1 ||
        nb_ghosts_right[0] < 1 || nb_ghosts_right[1] < 1) {
        throw RuntimeError("IsotropicStiffnessOperator2D requires at least 1 "
                           "ghost cell on both sides of displacement/force fields");
    }

    constexpr Index_t STENCIL_LEFT = 1;
    constexpr Index_t STENCIL_RIGHT = 1;

    auto nb_with_ghosts = internal::kernel_frame(
            disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nnx = nb_with_ghosts[0] - STENCIL_LEFT - STENCIL_RIGHT;
    Index_t nny = nb_with_ghosts[1] - STENCIL_LEFT - STENCIL_RIGHT;

    Index_t nx = nb_with_ghosts[0];
    Index_t ny = nb_with_ghosts[1];

    // GPU uses SoA layout: [d, x, y]
    Index_t disp_stride_d = nx * ny;
    Index_t disp_stride_x = 1;
    Index_t disp_stride_y = nx;
    Index_t force_stride_d = nx * ny;
    Index_t force_stride_x = 1;
    Index_t force_stride_y = nx;

    Index_t disp_offset = STENCIL_LEFT * disp_stride_x +
                          STENCIL_LEFT * disp_stride_y;
    Index_t force_offset = STENCIL_LEFT * force_stride_x +
                           STENCIL_LEFT * force_stride_y;

    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu_uniform<T>(
        displacement.view().data() + disp_offset, lambda, mu,
        force.view().data() + force_offset,
        nnx, nny,
        disp_stride_x, disp_stride_y, disp_stride_d,
        force_stride_x, force_stride_y, force_stride_d,
        G_matrix.data(), V_matrix.data(),
        alpha, increment);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<3>::apply_uniform_impl(
    const TypedFieldBase<T, DefaultDeviceSpace>& displacement,
    T lambda, T mu, T alpha,
    TypedFieldBase<T, DefaultDeviceSpace>& force,
    bool increment) const {

    if (kokkos::kernels_enabled()) {
        const TypedFieldBase<T, DefaultDeviceSpace> * no_field{nullptr};
        this->apply_kokkos(displacement, no_field, no_field, lambda, mu,
                           alpha, force, increment);
        return;
    }
    internal::check_stiffness_field_shapes<3>(
        {&displacement, &force}, {});

        DeviceGuard device_guard{displacement.get_device_id()};

    auto& disp_coll = displacement.get_collection();
    auto* disp_global_fc = dynamic_cast<const GlobalFieldCollection*>(&disp_coll);
    if (!disp_global_fc) {
        throw RuntimeError("IsotropicStiffnessOperator3D requires GlobalFieldCollection");
    }

    auto nb_ghosts_left = internal::kernel_frame(
            disp_global_fc->get_nb_ghosts_left());
    auto nb_ghosts_right = internal::kernel_frame(
            disp_global_fc->get_nb_ghosts_right());
    if (nb_ghosts_left[0] < 1 || nb_ghosts_left[1] < 1 || nb_ghosts_left[2] < 1 ||
        nb_ghosts_right[0] < 1 || nb_ghosts_right[1] < 1 || nb_ghosts_right[2] < 1) {
        throw RuntimeError("IsotropicStiffnessOperator3D requires at least 1 "
                           "ghost cell on both sides of displacement/force fields");
    }

    constexpr Index_t STENCIL_LEFT = 1;
    constexpr Index_t STENCIL_RIGHT = 1;

    auto nb_with_ghosts = internal::kernel_frame(
            disp_global_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nnx = nb_with_ghosts[0] - STENCIL_LEFT - STENCIL_RIGHT;
    Index_t nny = nb_with_ghosts[1] - STENCIL_LEFT - STENCIL_RIGHT;
    Index_t nnz = nb_with_ghosts[2] - STENCIL_LEFT - STENCIL_RIGHT;

    Index_t nx = nb_with_ghosts[0];
    Index_t ny = nb_with_ghosts[1];
    Index_t nz = nb_with_ghosts[2];

    // GPU uses SoA layout: [d, x, y, z]
    Index_t disp_stride_d = nx * ny * nz;
    Index_t disp_stride_x = 1;
    Index_t disp_stride_y = nx;
    Index_t disp_stride_z = nx * ny;
    Index_t force_stride_d = nx * ny * nz;
    Index_t force_stride_x = 1;
    Index_t force_stride_y = nx;
    Index_t force_stride_z = nx * ny;

    Index_t disp_offset = STENCIL_LEFT * disp_stride_x +
                          STENCIL_LEFT * disp_stride_y +
                          STENCIL_LEFT * disp_stride_z;
    Index_t force_offset = STENCIL_LEFT * force_stride_x +
                           STENCIL_LEFT * force_stride_y +
                           STENCIL_LEFT * force_stride_z;

    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu_uniform<T>(
        displacement.view().data() + disp_offset, lambda, mu,
        force.view().data() + force_offset,
        nnx, nny, nnz,
        disp_stride_x, disp_stride_y, disp_stride_z, disp_stride_d,
        force_stride_x, force_stride_y, force_stride_z, force_stride_d,
        G_matrix.data(), V_matrix.data(),
        alpha, increment);
}

// ---- Streaming homogenization helpers (device) ----

template <>
template <typename T>
void IsotropicStiffnessOperator<2>::apply_macro_rhs_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    const std::array<Real, 4> & E_macro,
    TypedFieldBase<T, DefaultDeviceSpace> & force) const {
    if (kokkos::kernels_enabled()) {
        this->macro_rhs_kokkos(lambda, mu, E_macro, force);
        return;
    }
        DeviceGuard device_guard{lambda.get_device_id()};

    internal::check_stiffness_field_shapes<2>(
        {&force}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<2>(
        force.get_collection(), lambda.get_collection());
    const auto * node_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    constexpr Index_t STENCIL_LEFT = 1;

    auto wg = internal::kernel_frame(
            node_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = wg[0], ny = wg[1];
    Index_t mat_nx = mwg[0];

    // SoA layout: [d, x, y]
    Index_t force_stride_d = nx * ny, force_stride_x = 1, force_stride_y = nx;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx;
    Index_t force_offset =
        STENCIL_LEFT * force_stride_x + STENCIL_LEFT * force_stride_y;
    Index_t mat_offset =
        STENCIL_LEFT * mat_stride_x + STENCIL_LEFT * mat_stride_y;

    ElementMatrix Gu{}, Vu{};
    this->macro_rhs_vectors(E_macro, Gu, Vu);

    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu_macro_rhs<T>(
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset,
        force.view().data() + force_offset, nnx, nny, mat_stride_x,
        mat_stride_y, force_stride_x, force_stride_y, force_stride_d, Gu.data(),
        Vu.data(), static_cast<T>(1), false);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<3>::apply_macro_rhs_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    const std::array<Real, 9> & E_macro,
    TypedFieldBase<T, DefaultDeviceSpace> & force) const {
    if (kokkos::kernels_enabled()) {
        this->macro_rhs_kokkos(lambda, mu, E_macro, force);
        return;
    }
        DeviceGuard device_guard{lambda.get_device_id()};

    internal::check_stiffness_field_shapes<3>(
        {&force}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<3>(
        force.get_collection(), lambda.get_collection());
    const auto * node_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    const Index_t nnz = info.nb_computable[2];
    constexpr Index_t STENCIL_LEFT = 1;

    auto wg = internal::kernel_frame(
            node_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = wg[0], ny = wg[1], nz = wg[2];
    Index_t mat_nx = mwg[0], mat_ny = mwg[1];

    Index_t force_stride_d = nx * ny * nz, force_stride_x = 1,
            force_stride_y = nx, force_stride_z = nx * ny;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx,
            mat_stride_z = mat_nx * mat_ny;
    Index_t force_offset = STENCIL_LEFT * force_stride_x +
                           STENCIL_LEFT * force_stride_y +
                           STENCIL_LEFT * force_stride_z;
    Index_t mat_offset = STENCIL_LEFT * mat_stride_x +
                         STENCIL_LEFT * mat_stride_y +
                         STENCIL_LEFT * mat_stride_z;

    ElementMatrix Gu{}, Vu{};
    this->macro_rhs_vectors(E_macro, Gu, Vu);

    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu_macro_rhs<T>(
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset,
        force.view().data() + force_offset, nnx, nny, nnz, mat_stride_x,
        mat_stride_y, mat_stride_z, force_stride_x, force_stride_y,
        force_stride_z, force_stride_d, Gu.data(), Vu.data(),
        static_cast<T>(1), false);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<2>::assemble_diagonal_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    TypedFieldBase<T, DefaultDeviceSpace> & diagonal) const {
    if (kokkos::kernels_enabled()) {
        this->diagonal_kokkos(lambda, mu, diagonal);
        return;
    }
        DeviceGuard device_guard{lambda.get_device_id()};

    // diag(K) = Σ_e (2μ_e diag(G) + λ_e diag(V)): the macro-RHS gather with the
    // per-element vectors replaced by the diagonals of G, V (see the host impl).
    internal::check_stiffness_field_shapes<2>(
        {&diagonal}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<2>(
        diagonal.get_collection(), lambda.get_collection());
    const auto * node_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    constexpr Index_t STENCIL_LEFT = 1;

    auto wg = internal::kernel_frame(
            node_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = wg[0], ny = wg[1];
    Index_t mat_nx = mwg[0];

    // SoA layout: [d, x, y]
    Index_t force_stride_d = nx * ny, force_stride_x = 1, force_stride_y = nx;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx;
    Index_t force_offset =
        STENCIL_LEFT * force_stride_x + STENCIL_LEFT * force_stride_y;
    Index_t mat_offset =
        STENCIL_LEFT * mat_stride_x + STENCIL_LEFT * mat_stride_y;

    ElementMatrix Gd{}, Vd{};
    for (Index_t r = 0; r < NB_ELEMENT_DOFS; ++r) {
        Gd[r] = G_matrix[r * NB_ELEMENT_DOFS + r];
        Vd[r] = V_matrix[r * NB_ELEMENT_DOFS + r];
    }

    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu_macro_rhs<T>(
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset,
        diagonal.view().data() + force_offset, nnx, nny, mat_stride_x,
        mat_stride_y, force_stride_x, force_stride_y, force_stride_d, Gd.data(),
        Vd.data(), static_cast<T>(1), false);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<3>::assemble_diagonal_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    TypedFieldBase<T, DefaultDeviceSpace> & diagonal) const {
    if (kokkos::kernels_enabled()) {
        this->diagonal_kokkos(lambda, mu, diagonal);
        return;
    }
        DeviceGuard device_guard{lambda.get_device_id()};

    internal::check_stiffness_field_shapes<3>(
        {&diagonal}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<3>(
        diagonal.get_collection(), lambda.get_collection());
    const auto * node_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;
    const Index_t nnx = info.nb_computable[0];
    const Index_t nny = info.nb_computable[1];
    const Index_t nnz = info.nb_computable[2];
    constexpr Index_t STENCIL_LEFT = 1;

    auto wg = internal::kernel_frame(
            node_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());
    Index_t nx = wg[0], ny = wg[1], nz = wg[2];
    Index_t mat_nx = mwg[0], mat_ny = mwg[1];

    Index_t force_stride_d = nx * ny * nz, force_stride_x = 1,
            force_stride_y = nx, force_stride_z = nx * ny;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx,
            mat_stride_z = mat_nx * mat_ny;
    Index_t force_offset = STENCIL_LEFT * force_stride_x +
                           STENCIL_LEFT * force_stride_y +
                           STENCIL_LEFT * force_stride_z;
    Index_t mat_offset = STENCIL_LEFT * mat_stride_x +
                         STENCIL_LEFT * mat_stride_y +
                         STENCIL_LEFT * mat_stride_z;

    ElementMatrix Gd{}, Vd{};
    for (Index_t r = 0; r < NB_ELEMENT_DOFS; ++r) {
        Gd[r] = G_matrix[r * NB_ELEMENT_DOFS + r];
        Vd[r] = V_matrix[r * NB_ELEMENT_DOFS + r];
    }

    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu_macro_rhs<T>(
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset,
        diagonal.view().data() + force_offset, nnx, nny, nnz, mat_stride_x,
        mat_stride_y, mat_stride_z, force_stride_x, force_stride_y,
        force_stride_z, force_stride_d, Gd.data(), Vd.data(),
        static_cast<T>(1), false);
}

template <>
template <typename T>
void IsotropicStiffnessOperator<2>::compute_sensitivity_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & forward_disp,
    const std::array<Real, 4> & forward_macro,
    const TypedFieldBase<T, DefaultDeviceSpace> & costate_disp,
    const std::array<Real, 4> & costate_macro,
    TypedFieldBase<T, DefaultDeviceSpace> & g_shear,
    TypedFieldBase<T, DefaultDeviceSpace> & g_vol) const {
    if (kokkos::kernels_enabled()) {
        this->sensitivity_kokkos(forward_disp, forward_macro, costate_disp,
                                 costate_macro, g_shear, g_vol);
        return;
    }
        DeviceGuard device_guard{forward_disp.get_device_id()};

    internal::check_stiffness_field_shapes<2>(
        {&forward_disp, &costate_disp}, {&g_shear, &g_vol});
    const auto info = internal::validate_stiffness_fields<2>(
        forward_disp.get_collection(), g_shear.get_collection());
    const auto * disp_fc = info.disp_fc;
    const auto * out_fc = info.mat_fc;

    auto disp_gl = internal::kernel_frame(
            disp_fc->get_nb_ghosts_left());
    auto disp_gr = internal::kernel_frame(
            disp_fc->get_nb_ghosts_right());
    auto disp_wg = internal::kernel_frame(
            disp_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto out_gl = internal::kernel_frame(
            out_fc->get_nb_ghosts_left());
    auto out_wg = internal::kernel_frame(
            out_fc->get_nb_subdomain_grid_pts_with_ghosts());

    const Index_t nelx = disp_wg[0] - disp_gl[0] - disp_gr[0];
    const Index_t nely = disp_wg[1] - disp_gl[1] - disp_gr[1];
    Index_t nx = disp_wg[0];
    Index_t out_nx = out_wg[0];

    // SoA layout: [d, x, y]
    Index_t disp_stride_d = nx * (disp_wg[1]);
    Index_t disp_stride_x = 1, disp_stride_y = nx;
    Index_t out_stride_x = 1, out_stride_y = out_nx;
    Index_t disp_offset = disp_gl[0] * disp_stride_x + disp_gl[1] * disp_stride_y;
    Index_t out_offset = out_gl[0] * out_stride_x + out_gl[1] * out_stride_y;

    std::array<Real, NB_ELEMENT_DOFS> ustar_f{}, ustar_c{};
    this->affine_element_dofs(forward_macro, ustar_f);
    this->affine_element_dofs(costate_macro, ustar_c);

    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu_sensitivity<T>(
        forward_disp.view().data() + disp_offset,
        costate_disp.view().data() + disp_offset,
        g_shear.view().data() + out_offset, g_vol.view().data() + out_offset,
        nelx, nely, disp_stride_x, disp_stride_y, disp_stride_d, out_stride_x,
        out_stride_y, G_matrix.data(), V_matrix.data(), ustar_f.data(),
        ustar_c.data());
}

template <>
template <typename T>
void IsotropicStiffnessOperator<3>::compute_sensitivity_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & forward_disp,
    const std::array<Real, 9> & forward_macro,
    const TypedFieldBase<T, DefaultDeviceSpace> & costate_disp,
    const std::array<Real, 9> & costate_macro,
    TypedFieldBase<T, DefaultDeviceSpace> & g_shear,
    TypedFieldBase<T, DefaultDeviceSpace> & g_vol) const {
    if (kokkos::kernels_enabled()) {
        this->sensitivity_kokkos(forward_disp, forward_macro, costate_disp,
                                 costate_macro, g_shear, g_vol);
        return;
    }
        DeviceGuard device_guard{forward_disp.get_device_id()};

    internal::check_stiffness_field_shapes<3>(
        {&forward_disp, &costate_disp}, {&g_shear, &g_vol});
    const auto info = internal::validate_stiffness_fields<3>(
        forward_disp.get_collection(), g_shear.get_collection());
    const auto * disp_fc = info.disp_fc;
    const auto * out_fc = info.mat_fc;

    auto disp_gl = internal::kernel_frame(
            disp_fc->get_nb_ghosts_left());
    auto disp_gr = internal::kernel_frame(
            disp_fc->get_nb_ghosts_right());
    auto disp_wg = internal::kernel_frame(
            disp_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto out_gl = internal::kernel_frame(
            out_fc->get_nb_ghosts_left());
    auto out_wg = internal::kernel_frame(
            out_fc->get_nb_subdomain_grid_pts_with_ghosts());

    const Index_t nelx = disp_wg[0] - disp_gl[0] - disp_gr[0];
    const Index_t nely = disp_wg[1] - disp_gl[1] - disp_gr[1];
    const Index_t nelz = disp_wg[2] - disp_gl[2] - disp_gr[2];
    Index_t nx = disp_wg[0], ny = disp_wg[1], nz = disp_wg[2];
    Index_t out_nx = out_wg[0], out_ny = out_wg[1];

    // SoA layout: [d, x, y, z]
    Index_t disp_stride_d = nx * ny * nz;
    Index_t disp_stride_x = 1, disp_stride_y = nx, disp_stride_z = nx * ny;
    Index_t out_stride_x = 1, out_stride_y = out_nx,
            out_stride_z = out_nx * out_ny;
    Index_t disp_offset = disp_gl[0] * disp_stride_x +
                          disp_gl[1] * disp_stride_y +
                          disp_gl[2] * disp_stride_z;
    Index_t out_offset = out_gl[0] * out_stride_x + out_gl[1] * out_stride_y +
                         out_gl[2] * out_stride_z;

    std::array<Real, NB_ELEMENT_DOFS> ustar_f{}, ustar_c{};
    this->affine_element_dofs(forward_macro, ustar_f);
    this->affine_element_dofs(costate_macro, ustar_c);

    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu_sensitivity<T>(
        forward_disp.view().data() + disp_offset,
        costate_disp.view().data() + disp_offset,
        g_shear.view().data() + out_offset, g_vol.view().data() + out_offset,
        nelx, nely, nelz, disp_stride_x, disp_stride_y, disp_stride_z,
        disp_stride_d, out_stride_x, out_stride_y, out_stride_z,
        G_matrix.data(), V_matrix.data(), ustar_f.data(), ustar_c.data());
}

template <>
template <typename T>
std::array<Real, 4> IsotropicStiffnessOperator<2>::average_stress_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & displacement,
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    const std::array<Real, 4> & E_macro) const {
    if (kokkos::kernels_enabled()) {
        return this->average_stress_kokkos(displacement, lambda, mu,
                                           E_macro);
    }
        DeviceGuard device_guard{displacement.get_device_id()};

    internal::check_stiffness_field_shapes<2>(
        {&displacement}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<2>(
        displacement.get_collection(), lambda.get_collection());
    const auto * disp_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;

    auto gl = internal::kernel_frame(
            disp_fc->get_nb_ghosts_left());
    auto gr = internal::kernel_frame(
            disp_fc->get_nb_ghosts_right());
    auto wg = internal::kernel_frame(
            disp_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mgl = internal::kernel_frame(
            mat_fc->get_nb_ghosts_left());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());

    const Index_t nelx = wg[0] - gl[0] - gr[0];
    const Index_t nely = wg[1] - gl[1] - gr[1];
    Index_t nx = wg[0], ny = wg[1];
    Index_t mat_nx = mwg[0];

    Index_t disp_stride_d = nx * ny, disp_stride_x = 1, disp_stride_y = nx;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx;
    Index_t disp_offset = gl[0] * disp_stride_x + gl[1] * disp_stride_y;
    Index_t mat_offset = mgl[0] * mat_stride_x + mgl[1] * mat_stride_y;

    const Real vol_elem = grid_spacing[0] * grid_spacing[1];
    std::array<Real, 4> accum{};
    isotropic_stiffness_kernels::isotropic_stiffness_2d_gpu_average<T>(
        displacement.view().data() + disp_offset,
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset, nelx,
        nely, disp_stride_x, disp_stride_y, disp_stride_d, mat_stride_x,
        mat_stride_y, Dbar_matrix.data(), E_macro.data(), vol_elem,
        accum.data());
    return accum;
}

template <>
template <typename T>
std::array<Real, 9> IsotropicStiffnessOperator<3>::average_stress_impl(
    const TypedFieldBase<T, DefaultDeviceSpace> & displacement,
    const TypedFieldBase<T, DefaultDeviceSpace> & lambda,
    const TypedFieldBase<T, DefaultDeviceSpace> & mu,
    const std::array<Real, 9> & E_macro) const {
    if (kokkos::kernels_enabled()) {
        return this->average_stress_kokkos(displacement, lambda, mu,
                                           E_macro);
    }
        DeviceGuard device_guard{displacement.get_device_id()};

    internal::check_stiffness_field_shapes<3>(
        {&displacement}, {&lambda, &mu});
    const auto info = internal::validate_stiffness_fields<3>(
        displacement.get_collection(), lambda.get_collection());
    const auto * disp_fc = info.disp_fc;
    const auto * mat_fc = info.mat_fc;

    auto gl = internal::kernel_frame(
            disp_fc->get_nb_ghosts_left());
    auto gr = internal::kernel_frame(
            disp_fc->get_nb_ghosts_right());
    auto wg = internal::kernel_frame(
            disp_fc->get_nb_subdomain_grid_pts_with_ghosts());
    auto mgl = internal::kernel_frame(
            mat_fc->get_nb_ghosts_left());
    auto mwg = internal::kernel_frame(
            mat_fc->get_nb_subdomain_grid_pts_with_ghosts());

    const Index_t nelx = wg[0] - gl[0] - gr[0];
    const Index_t nely = wg[1] - gl[1] - gr[1];
    const Index_t nelz = wg[2] - gl[2] - gr[2];
    Index_t nx = wg[0], ny = wg[1], nz = wg[2];
    Index_t mat_nx = mwg[0], mat_ny = mwg[1];

    Index_t disp_stride_d = nx * ny * nz, disp_stride_x = 1, disp_stride_y = nx,
            disp_stride_z = nx * ny;
    Index_t mat_stride_x = 1, mat_stride_y = mat_nx,
            mat_stride_z = mat_nx * mat_ny;
    Index_t disp_offset = gl[0] * disp_stride_x + gl[1] * disp_stride_y +
                          gl[2] * disp_stride_z;
    Index_t mat_offset = mgl[0] * mat_stride_x + mgl[1] * mat_stride_y +
                         mgl[2] * mat_stride_z;

    const Real vol_elem = grid_spacing[0] * grid_spacing[1] * grid_spacing[2];
    std::array<Real, 9> accum{};
    isotropic_stiffness_kernels::isotropic_stiffness_3d_gpu_average<T>(
        displacement.view().data() + disp_offset,
        lambda.view().data() + mat_offset, mu.view().data() + mat_offset, nelx,
        nely, nelz, disp_stride_x, disp_stride_y, disp_stride_z, disp_stride_d,
        mat_stride_x, mat_stride_y, mat_stride_z, Dbar_matrix.data(),
        E_macro.data(), vol_elem, accum.data());
    return accum;
}

// Explicit instantiations of the per-precision device impls. The (templated)
// kernels and launch wrappers above are instantiated implicitly through these.
#define MUGRID_INSTANTIATE_STIFFNESS_GPU(D, T)                                 \
    template void IsotropicStiffnessOperator<D>::apply_impl<T>(                \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &, T,                      \
        TypedFieldBase<T, DefaultDeviceSpace> &, bool, Index_t,                \
        Index_t) const;                                                        \
    template void IsotropicStiffnessOperator<D>::apply_uniform_impl<T>(        \
        const TypedFieldBase<T, DefaultDeviceSpace> &, T, T, T,                \
        TypedFieldBase<T, DefaultDeviceSpace> &, bool) const;                  \
    template void IsotropicStiffnessOperator<D>::apply_macro_rhs_impl<T>(      \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const std::array<Real, D * D> &,                                       \
        TypedFieldBase<T, DefaultDeviceSpace> &) const;                        \
    template std::array<Real, D * D>                                           \
    IsotropicStiffnessOperator<D>::average_stress_impl<T>(                     \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const std::array<Real, D * D> &) const;                                \
    template void IsotropicStiffnessOperator<D>::assemble_diagonal_impl<T>(    \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        TypedFieldBase<T, DefaultDeviceSpace> &) const;                        \
    template void IsotropicStiffnessOperator<D>::compute_sensitivity_impl<T>(  \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const std::array<Real, D * D> &,                                       \
        const TypedFieldBase<T, DefaultDeviceSpace> &,                         \
        const std::array<Real, D * D> &,                                       \
        TypedFieldBase<T, DefaultDeviceSpace> &,                               \
        TypedFieldBase<T, DefaultDeviceSpace> &) const;
    MUGRID_INSTANTIATE_STIFFNESS_GPU(2, Real)
    MUGRID_INSTANTIATE_STIFFNESS_GPU(3, Real)
    MUGRID_INSTANTIATE_STIFFNESS_GPU(2, Real32)
    MUGRID_INSTANTIATE_STIFFNESS_GPU(3, Real32)
#undef MUGRID_INSTANTIATE_STIFFNESS_GPU

}  // namespace muGrid

#endif  // MUGRID_ENABLE_CUDA || MUGRID_ENABLE_HIP
