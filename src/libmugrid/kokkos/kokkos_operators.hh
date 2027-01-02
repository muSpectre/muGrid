/**
 * @file   kokkos_operators.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  Kernels of the operators through Kokkos: one source for host and device
 *
 * Copyright © 2027 Lars Pastewka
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_OPERATORS_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_OPERATORS_HH_

#include "core/types.hh"
#include "operators/fem_element.hh"

#include <cstdint>

namespace muGrid {
    namespace kokkos {

        /**
         * Whether the operators run the kernels of this header instead of
         * their native ones. Off unless the environment variable
         * MUGRID_KERNEL_BACKEND is "kokkos" when it is first asked (which
         * switches the linear algebra of kokkos_linalg.hh as well), or
         * `set_kernels_enabled(true)`; always off in a build without
         * Kokkos.
         */
        bool kernels_enabled();

        //! Switch the operators between these kernels and the native ones.
        //! Throws a RuntimeError when asked for Kokkos in a build without.
        void set_kernels_enabled(bool enable);

        //! How many kernels of this header were launched so far: what the
        //! tests ask to know that an operator went through Kokkos
        std::uint64_t get_nb_kernel_launches();

        /**
         * The kernels, with the arguments of the native kernels they stand
         * for: pointers to the buffers, extents and strides in the frame of
         * the kernel, whose x is the contiguous axis. Each is written once
         * and runs on the host execution space of Kokkos (`device` < 0) or
         * on that device, where the buffers then are.
         *
         * A kernel takes its lines along x whole on the host, where the
         * loop over a line is what the compiler vectorises, and entry by
         * entry on a device.
         *
         * This header names no Kokkos type; see kokkos_runtime.hh.
         */
        namespace raw {

#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    /* as laplace_kernels::laplace_2d_host */                                  \
    void laplace_2d(int device, const T * input, T * output, Index_t nx,       \
                    Index_t ny, Index_t stride_x, Index_t stride_y,            \
                    const T * w, bool increment);                              \
    /* as laplace_kernels::laplace_3d_host */                                  \
    void laplace_3d(int device, const T * input, T * output, Index_t nx,       \
                    Index_t ny, Index_t nz, Index_t stride_x,                  \
                    Index_t stride_y, Index_t stride_z, const T * w,           \
                    bool increment);                                           \
    /* as transfer_kernels::prolong_gpu; 2-D has ncz = 1 */                    \
    void prolongation(int device, const T * coarse, T * fine, Index_t ncx,          \
                 Index_t ncy, Index_t ncz, Index_t nb_dof, Index_t csx,        \
                 Index_t csy, Index_t csz, Index_t csd, Index_t fsx,           \
                 Index_t fsy, Index_t fsz, Index_t fsd, bool three_d);         \
    /* as transfer_kernels::restrict_gpu */                                    \
    void restriction(int device, const T * fine, T * coarse, Index_t ncx,         \
                  Index_t ncy, Index_t ncz, Index_t nb_dof, Index_t fsx,       \
                  Index_t fsy, Index_t fsz, Index_t fsd, Index_t csx,          \
                  Index_t csy, Index_t csz, Index_t csd, bool three_d);
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

            /**
             * As variable_stencil::apply_host: the arrays hold three
             * extents and strides (kernel axes) and `nb_half` offsets.
             */
#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void variable_stencil(int device, const T * stencil, const T * x, T * y,   \
                          Index_t nb_components, Index_t nb_half,              \
                          const Index_t * nb_interior,                         \
                          const Index_t * node_stride,                         \
                          Index_t node_stride_dof,                             \
                          const Index_t * stencil_stride,                      \
                          Index_t stencil_stride_dof,                          \
                          const Index_t * node_offset,                         \
                          const Index_t * stencil_offset, T alpha,             \
                          bool increment);                                     \
    /* as gpu::apply_convolution_kernel_impl */                                \
    void convolution(int device, const T * nodal_data, T * quad_data,          \
                     T alpha, Index_t nx, Index_t ny, Index_t nz,              \
                     Index_t nodal_base, Index_t quad_base,                    \
                     const Index_t * nodal_stride,                             \
                     const Index_t * quad_stride,                              \
                     const Index_t * quad_indices,                             \
                     const Index_t * nodal_indices, const Real * op_values,    \
                     Index_t nnz);                                             \
    /* as gpu::transpose_convolution_kernel_impl */                            \
    void convolution_transpose(                                                \
        int device, const T * quad_data, T * nodal_data, T alpha, Index_t nx,  \
        Index_t ny, Index_t nz, Index_t nodal_base, Index_t quad_base,         \
        const Index_t * nodal_stride, const Index_t * quad_stride,             \
        const Index_t * quad_indices, const Index_t * nodal_indices,           \
        const Real * op_values, const Index_t * quad_pt_indices,               \
        const Real * weights, Index_t nnz);
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

            /**
             * force = alpha K u (or += ) of the fused isotropic stiffness,
             * node by node from the 2^dim elements around it:
             * K_e = 2 mu_e G + lambda_e V, as the native device kernels.
             * The arrays hold `dim` extents and strides in the frame of
             * the kernel; pointers are at the first computable node and
             * the element before it. `uniform` takes the Lamé constants
             * `lambda_uniform`, `mu_uniform` instead of the fields.
             */
#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void isotropic_stiffness(                                                  \
        int device, int dim, const T * displacement, const T * lambda,         \
        const T * mu, T * force, const Index_t * nb_nodes,                     \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * mat_stride, const Index_t * force_stride,              \
        Index_t force_stride_d, const Real * G, const Real * V, T alpha,       \
        bool increment, bool uniform, T lambda_uniform, T mu_uniform);
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

            /**
             * What else the stiffness operator computes, as its native
             * kernels; extents and strides as for isotropic_stiffness.
             * `stiffness_vectors`: out = sum_e 2 mu_e Gu + lambda_e Vu of
             * the elements around each node (macroscopic right-hand side
             * and diagonal). `stiffness_sensitivity`: a^T G b and a^T V b
             * of each element, where a and b are the fields plus their
             * offsets. `stress_sum`: the Dim x Dim sum of the stresses of
             * the elements, without the volume of an element. The last two
             * take pointers at the first owned pixel.
             */
#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void stiffness_vectors(                                                    \
        int device, int dim, const T * lambda, const T * mu, T * out,          \
        const Index_t * nb_nodes, const Index_t * mat_stride,                  \
        const Index_t * out_stride, Index_t out_stride_d, const Real * Gu,     \
        const Real * Vu);                                                      \
    void stiffness_sensitivity(                                                \
        int device, int dim, const T * forward, const T * costate,             \
        T * g_shear, T * g_vol, const Index_t * nb_elements,                   \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * out_stride, const Real * G, const Real * V,            \
        const Real * offset_a, const Real * offset_b);                         \
    void stress_sum(                                                           \
        int device, int dim, const T * displacement, const T * lambda,         \
        const T * mu, const Index_t * nb_elements,                             \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * mat_stride, const Real * Dbar, const Real * E_macro,   \
        Real * sum);
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

            /**
             * As nodal_moment_kernels::nodal_moments_3d_host, for the
             * elements that have a MomentQuadrature; 2-D has nz = 1 and
             * z strides of 0.
             */
            template <typename T, class Element>
            void nodal_moments(int device, const T * rho, T * moments,
                               T * moment_gradients, Index_t nx, Index_t ny,
                               Index_t nz, Index_t rho_stride_x,
                               Index_t rho_stride_y, Index_t rho_stride_z,
                               Index_t mom_stride_x, Index_t mom_stride_y,
                               Index_t mom_stride_z, Index_t mom_stride_c,
                               T cell_volume);

            //! As fem_gradient_kernels::fem_gradient_gpu
            template <class Element, typename T>
            void fem_gradient(int device, const T * nodal, T * grad,
                              const Index_t * nb, const Index_t * nstride,
                              const Index_t * gstride, Index_t gsq,
                              Index_t gsd, const T * h, T alpha,
                              bool increment);

            //! As fem_gradient_kernels::fem_divergence_gpu; `Element` is a
            //! KernelElement
            template <class Element, typename T>
            void fem_divergence(int device, const T * grad, T * nodal,
                                const Index_t * lo, const Index_t * nb,
                                const Index_t * nstride,
                                const Index_t * gstride, Index_t gsq,
                                Index_t gsd, const T * h,
                                const T * quad_weights, T alpha,
                                bool increment);

        }  // namespace raw
    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_OPERATORS_HH_
