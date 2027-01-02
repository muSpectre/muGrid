/**
 * @file   kokkos_fourier.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  The per-mode solvers in Fourier space through Kokkos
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_FOURIER_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_FOURIER_HH_

#include "core/types.hh"
#include "memory/memory_space.hh"

#include <complex>

namespace muGrid {
    namespace kokkos {
        /**
         * The kernels of the spectral preconditioners, each written once
         * and run by Kokkos for arrays of `MemorySpace`. The native kernels
         * they stand in for describe the arguments and call them when
         * `linalg::enabled()`:
         *
         *  - `block_thomas`: linalg/block_thomas.hh
         *  - `green_symbol`: linalg/green_symbol.hh
         *  - `block_matvec_hermitian`, `block_matvec_dense`:
         *    linalg/block_matvec.hh (on a device only, like these)
         *  - `pcr_step`, `pcr_final_step`, `pcr_products`: linalg/pcr.hh
         *    (on a device only, like these)
         *
         * Arrays on a device are those of the current device.
         *
         * This header names no Kokkos type; see kokkos_runtime.hh.
         */
        namespace linalg {

            template <typename MemorySpace, Dim_t Dim, typename T>
            void block_thomas(const std::complex<T> * rhs,
                              const std::complex<T> * head,
                              const std::complex<T> * exc,
                              const int * exc_index,
                              const std::complex<T> * A0,
                              const std::complex<T> * A2, std::complex<T> * y,
                              std::complex<T> * out, Index_t nz,
                              Index_t nb_modes, Index_t nb_head,
                              Index_t nb_exc);

            template <typename MemorySpace, Dim_t Dim, typename T>
            void green_symbol(std::complex<T> * field,
                              Index_t stride_component, Index_t stride_mode,
                              const Real * stencil, const Real * const * q,
                              const Index_t * nb_fourier_grid_pts,
                              Real normalisation, Index_t nb_modes);

            template <typename MemorySpace, typename T>
            void block_matvec_hermitian(Index_t n, const T * diag,
                                        const std::complex<T> * upper,
                                        std::complex<T> * field,
                                        Index_t component_stride,
                                        Index_t nb_modes);

            template <typename MemorySpace, typename T>
            void block_matvec_dense(Index_t n, const std::complex<T> * blocks,
                                    std::complex<T> * field,
                                    Index_t component_stride,
                                    Index_t nb_modes);

            template <typename MemorySpace, typename T>
            void pcr_step(Index_t dim, Index_t nb_modes,
                          const std::complex<T> * dinv,
                          const std::complex<T> * a, const std::complex<T> * c,
                          const std::complex<T> * x,
                          const std::complex<T> * from_low,
                          const std::complex<T> * from_high,
                          std::complex<T> * x_out);

            template <typename MemorySpace, typename T>
            void
            pcr_final_step(Index_t dim, Index_t nb_modes,
                           const std::complex<T> * dinv,
                           const std::complex<T> * a,
                           const std::complex<T> * c,
                           const std::complex<T> * x,
                           const std::complex<T> * from_low,
                           const std::complex<T> * from_high,
                           const std::complex<T> * op_right,
                           const std::complex<T> * op_left,
                           std::complex<T> * to_right,
                           std::complex<T> * to_left);

            template <typename MemorySpace, typename T>
            void pcr_products(Index_t dim, Index_t nb_modes,
                              const std::complex<T> * op_right,
                              const std::complex<T> * op_left,
                              const std::complex<T> * x,
                              std::complex<T> * to_right,
                              std::complex<T> * to_left);

        }  // namespace linalg
    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_FOURIER_HH_
