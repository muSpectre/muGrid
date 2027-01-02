/**
 * @file   kokkos_linalg.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  Linear algebra on fields through Kokkos: one source for host and device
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_LINALG_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_LINALG_HH_

#include "field/field_typed.hh"

#include <array>
#include <type_traits>

namespace muGrid {
    namespace kokkos {
        /**
         * The operations of a conjugate-gradients iteration, each written
         * once and run by Kokkos: on its host execution space for host
         * fields and, in a build with CUDA or HIP, on the device for device
         * fields. They do what the functions of the same name in
         * muGrid::linalg do, which call them when `enabled()`:
         *
         *  - `axpy`, `scal`, `axpby` and `copy` act on the whole buffer,
         *    ghosts included;
         *  - `vecdot`, `norm_sq`, `axpy_norm_sq` and `pipelined_cg_dots`
         *    sum over the pixels without ghosts, on this process, in
         *    double also for single precision.
         *
         * Real fields of either precision are covered. Complex fields, and
         * the other operations of muGrid::linalg, keep their native
         * implementations.
         *
         * This header names no Kokkos type; see kokkos_runtime.hh.
         */
        namespace linalg {

            //! Whether fields of scalar type T have kernels here
            template <typename T>
            inline constexpr bool is_ported{std::is_same_v<T, Real> ||
                                            std::is_same_v<T, Real32>};

            /**
             * Whether muGrid::linalg runs these kernels instead of its
             * native ones. Off unless the environment variable
             * MUGRID_LINALG_BACKEND is "kokkos" when it is first asked, or
             * `set_enabled(true)`; always off in a build without Kokkos.
             */
            bool enabled();

            //! Switch between these kernels and the native ones. Throws a
            //! RuntimeError when asked for Kokkos in a build without it.
            void set_enabled(bool enable);

#define MUGRID_KOKKOS_LINALG(T, SPACE)                                         \
    void axpy(T alpha, const TypedFieldBase<T, SPACE> & x,                     \
              TypedFieldBase<T, SPACE> & y);                                   \
    void scal(T alpha, TypedFieldBase<T, SPACE> & x);                          \
    void axpby(T alpha, const TypedFieldBase<T, SPACE> & x, T beta,            \
               TypedFieldBase<T, SPACE> & y);                                  \
    void copy(const TypedFieldBase<T, SPACE> & src,                            \
              TypedFieldBase<T, SPACE> & dst);                                 \
    Real vecdot(const TypedFieldBase<T, SPACE> & a,                            \
                const TypedFieldBase<T, SPACE> & b);                           \
    Real norm_sq(const TypedFieldBase<T, SPACE> & x);                          \
    Real axpy_norm_sq(T alpha, const TypedFieldBase<T, SPACE> & x,             \
                      TypedFieldBase<T, SPACE> & y);                           \
    std::array<Real, 3> pipelined_cg_dots(                                     \
        const TypedFieldBase<T, SPACE> & r,                                    \
        const TypedFieldBase<T, SPACE> & u,                                    \
        const TypedFieldBase<T, SPACE> & w);
            MUGRID_KOKKOS_LINALG(Real, HostSpace)
            MUGRID_KOKKOS_LINALG(Real32, HostSpace)
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
            MUGRID_KOKKOS_LINALG(Real, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG(Real32, DefaultDeviceSpace)
#endif
#undef MUGRID_KOKKOS_LINALG

        }  // namespace linalg
    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_LINALG_HH_
