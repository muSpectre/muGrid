/**
 * @file   convolution_kernels_cpu.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   19 Dec 2024
 *
 * @brief  CPU implementations of convolution kernels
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

#ifndef SRC_LIBMUGRID_OPERATORS_CONVOLUTION_KERNELS_CPU_HH_
#define SRC_LIBMUGRID_OPERATORS_CONVOLUTION_KERNELS_CPU_HH_

#include "core/types.hh"
#include "memory/array.hh"

namespace muGrid {

    /**
     * Parameters for grid traversal in convolution kernels. The traversal
     * covers the computable region: every pixel of the ghost-padded buffer
     * whose stencil reach (left/right requirement of the operation) lies
     * inside the buffer. Indices are element offsets into the field buffer.
     */
    struct GridTraversalParams {
        Index_t nx, ny, nz;                 // Extent of the computable region
        Index_t total_pixels;               // nx * ny * nz
        Index_t row_width;                  // nx + ghosts in x direction
        Index_t start_pixel_index;          // First computable pixel (buffer index)
        Index_t nodal_elems_per_pixel;      // DOFs per pixel for nodal field (1 for SoA)
        Index_t quad_elems_per_pixel;       // DOFs per pixel for quad field (1 for SoA)
        Index_t nodal_stride_x, nodal_stride_y, nodal_stride_z;
        Index_t quad_stride_x, quad_stride_y, quad_stride_z;

        // Total elements in fields (needed for SoA indexing)
        Index_t total_nodal_elements;       // Total nodal elements in buffer
        Index_t total_quad_elements;        // Total quad elements in buffer
    };

    /**
     * Sparse operator in Structure-of-Arrays format
     */
    template<typename MemorySpace>
    struct SparseOperatorSoA {
        Index_t size{0};  // Number of non-zeros
        Array<Index_t, MemorySpace> quad_indices;
        Array<Index_t, MemorySpace> nodal_indices;
        Array<Real, MemorySpace> values;
        //! Quadrature-point index (0..nb_quad_pts-1) for each non-zero.
        //! Used by the transpose kernel to look up per-quad-point weights.
        Array<Index_t, MemorySpace> quad_pt_indices;

        //! Default constructor - creates empty operator
        SparseOperatorSoA() = default;

        //! Constructor that allocates arrays of given size
        explicit SparseOperatorSoA(Index_t n)
            : size{n}, quad_indices(n), nodal_indices(n), values(n),
              quad_pt_indices(n) {}

        //! Check if operator is empty
        bool empty() const { return size == 0; }
    };

    namespace cpu {

        /**
         * Number of pixels per block of a grid row. The kernels sweep a row
         * once per stencil entry, which only pays while the row stays in
         * cache; a long row is therefore cut into equal blocks, each swept
         * by all stencil entries before the next. Measured on the element
         * gradients (Zen 5, 48 KiB L1d): about 32 KiB of the wider of the
         * two fields per block, but no fewer than 128 pixels, below which
         * the short loops cost more than the cache gains (3D hexahedron
         * gradient of a vector field, 576 bytes per pixel).
         */
        inline Index_t row_block_size(const GridTraversalParams & params,
                                      const Index_t bytes_per_element) {
            const Index_t block_bytes{32768};
            const Index_t min_pixels{128};
            const Index_t elems{params.quad_stride_x > params.nodal_stride_x
                                    ? params.quad_stride_x
                                    : params.nodal_stride_x};
            Index_t pixels{block_bytes / (elems * bytes_per_element)};
            if (pixels < min_pixels) {
                pixels = min_pixels;
            }
            if (params.nx <= pixels) {
                return params.nx > 0 ? params.nx : 1;
            }
            const Index_t nb_blocks{(params.nx + pixels - 1) / pixels};
            return (params.nx + nb_blocks - 1) / nb_blocks;
        }

        /**
         * @brief Forward convolution kernel for CPU
         *
         * Applies: quad_data += alpha * Op * nodal_data, i.e. for every
         * non-zero i and every computable pixel p
         *   quad[p + quad_indices[i]] += alpha c_i nodal[p + nodal_indices[i]].
         * Cost O(nnz x nx ny nz); each block of an output row is swept nnz
         * times while it is in cache, so the field is read from memory
         * about once.
         *
         * Loop structure: the (z, y) rows of the grid are the outer loops,
         * then blocks of a row (row_block_size), the stencil entries loop
         * inside them and x is innermost. All stencil entries of a block
         * are applied while its data are in cache; with the stencil loop
         * outermost every entry swept the whole field, which streams the
         * field from memory once per non-zero (576 times for the 3D
         * hexahedron gradient) as soon as it exceeds the cache. Every
         * output entry receives its contributions in the order of the
         * stencil entries whatever the blocking, so the result does not
         * depend on it bit for bit.
         */
        // Templated on the field scalar type T (Real or Real32). The sparse
        // operator's coefficients stay in double (`op_values`) and are cast to
        // T at the point of load, so the inner product runs in T.
        template <typename T>
        inline void apply_convolution_kernel(
            const T* MUGRID_RESTRICT nodal_data,
            T* MUGRID_RESTRICT quad_data,
            const T alpha,
            const GridTraversalParams& params,
            const Index_t* MUGRID_RESTRICT quad_indices,
            const Index_t* MUGRID_RESTRICT nodal_indices,
            const Real* MUGRID_RESTRICT op_values,
            const Index_t nnz) {

            const Index_t nx = params.nx;
            const Index_t ny = params.ny;
            const Index_t nz = params.nz;
            const Index_t nodal_base = params.start_pixel_index *
                                       params.nodal_elems_per_pixel;
            const Index_t quad_base = params.start_pixel_index *
                                      params.quad_elems_per_pixel;
            const Index_t nodal_stride_x = params.nodal_stride_x;
            const Index_t nodal_stride_y = params.nodal_stride_y;
            const Index_t nodal_stride_z = params.nodal_stride_z;
            const Index_t quad_stride_x = params.quad_stride_x;
            const Index_t quad_stride_y = params.quad_stride_y;
            const Index_t quad_stride_z = params.quad_stride_z;
            const Index_t block = row_block_size(
                params, static_cast<Index_t>(sizeof(T)));

            // Rows, blocks of a row, stencil entries, x innermost (see above)
            for (Index_t z = 0; z < nz; ++z) {
                for (Index_t y = 0; y < ny; ++y) {
                    const Index_t nodal_row = nodal_base + z * nodal_stride_z + y * nodal_stride_y;
                    const Index_t quad_row = quad_base + z * quad_stride_z + y * quad_stride_y;

                    for (Index_t x0 = 0; x0 < nx; x0 += block) {
                        const Index_t x1 = x0 + block < nx ? x0 + block : nx;
                        for (Index_t i = 0; i < nnz; ++i) {
                            const Index_t nodal_yz = nodal_row + nodal_indices[i];
                            const Index_t quad_yz = quad_row + quad_indices[i];
                            const T scaled_op_val = alpha * static_cast<T>(op_values[i]);

                            // Innermost loop over x - vectorizable with stride access
                            #if defined(_MSC_VER)
                            #pragma loop(ivdep)
                            #elif defined(__clang__)
                            #pragma clang loop vectorize(enable) interleave(enable)
                            #elif defined(__GNUC__) && !defined(__NVCOMPILER)
                            #pragma GCC ivdep
                            #endif
                            for (Index_t x = x0; x < x1; ++x) {
                                quad_data[quad_yz + x * quad_stride_x] +=
                                    scaled_op_val *
                                    nodal_data[nodal_yz + x * nodal_stride_x];
                            }
                        }
                    }
                }
            }
        }

        /**
         * @brief Transpose convolution kernel for CPU
         *
         * Applies: nodal_data += alpha * Op^T * W * quad_data, i.e. for every
         * non-zero i and every computable pixel p
         *   nodal[p + nodal_indices[i]] +=
         *       alpha w_{q(i)} c_i quad[p + quad_indices[i]],
         * where quad_indices of the transpose operator carry the negated
         * stencil offset (a gather from p - s) and w = 1 if `weights` is
         * nullptr. Each pixel writes only its own nodal entries, so the
         * transpose needs no atomics (and the loop runs sequentially here).
         *
         * Loop structure as in apply (rows, blocks, stencil entries, x).
         */
        template <typename T>
        inline void transpose_convolution_kernel(
            const T* MUGRID_RESTRICT quad_data,
            T* MUGRID_RESTRICT nodal_data,
            const T alpha,
            const GridTraversalParams& params,
            const Index_t* MUGRID_RESTRICT quad_indices,
            const Index_t* MUGRID_RESTRICT nodal_indices,
            const Real* MUGRID_RESTRICT op_values,
            const Index_t* MUGRID_RESTRICT quad_pt_indices,
            const Real* MUGRID_RESTRICT weights,  // nullptr → unweighted
            const Index_t nnz) {

            const Index_t nx = params.nx;
            const Index_t ny = params.ny;
            const Index_t nz = params.nz;
            const Index_t nodal_base = params.start_pixel_index *
                                       params.nodal_elems_per_pixel;
            const Index_t quad_base = params.start_pixel_index *
                                      params.quad_elems_per_pixel;
            const Index_t nodal_stride_x = params.nodal_stride_x;
            const Index_t nodal_stride_y = params.nodal_stride_y;
            const Index_t nodal_stride_z = params.nodal_stride_z;
            const Index_t quad_stride_x = params.quad_stride_x;
            const Index_t quad_stride_y = params.quad_stride_y;
            const Index_t quad_stride_z = params.quad_stride_z;
            const Index_t block = row_block_size(
                params, static_cast<Index_t>(sizeof(T)));

            // Rows, blocks of a row, stencil entries, x innermost (as in apply)
            for (Index_t z = 0; z < nz; ++z) {
                for (Index_t y = 0; y < ny; ++y) {
                    const Index_t nodal_row = nodal_base + z * nodal_stride_z + y * nodal_stride_y;
                    const Index_t quad_row = quad_base + z * quad_stride_z + y * quad_stride_y;

                    for (Index_t x0 = 0; x0 < nx; x0 += block) {
                        const Index_t x1 = x0 + block < nx ? x0 + block : nx;
                        for (Index_t i = 0; i < nnz; ++i) {
                            const Index_t nodal_yz = nodal_row + nodal_indices[i];
                            const Index_t quad_yz = quad_row + quad_indices[i];
                            const T w = (weights != nullptr)
                                            ? static_cast<T>(weights[quad_pt_indices[i]])
                                            : T{1};
                            const T scaled_op_val = alpha * w * static_cast<T>(op_values[i]);

                            // Innermost loop over x - vectorizable with stride access
                            #if defined(_MSC_VER)
                            #pragma loop(ivdep)
                            #elif defined(__clang__)
                            #pragma clang loop vectorize(enable) interleave(enable)
                            #elif defined(__GNUC__) && !defined(__NVCOMPILER)
                            #pragma GCC ivdep
                            #endif
                            for (Index_t x = x0; x < x1; ++x) {
                                nodal_data[nodal_yz + x * nodal_stride_x] +=
                                    scaled_op_val *
                                    quad_data[quad_yz + x * quad_stride_x];
                            }
                        }
                    }
                }
            }
        }

    }  // namespace cpu

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_OPERATORS_CONVOLUTION_KERNELS_CPU_HH_
