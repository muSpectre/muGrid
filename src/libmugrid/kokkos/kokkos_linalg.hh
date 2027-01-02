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
#include "linalg/linalg.hh"

#include <array>
#include <complex>

namespace muGrid {
    namespace kokkos {
        /**
         * The operations of muGrid::linalg, each written once and run by
         * Kokkos: on its host execution space for host fields and, in a
         * build with CUDA or HIP, on the device for device fields. They do
         * what the functions of the same name in muGrid::linalg do, which
         * call them when `enabled()`:
         *
         *  - the updates act on the whole buffer, ghosts included;
         *  - the sums and the maximum are over the pixels without ghosts,
         *    on this process, in double also for single precision.
         *
         * `scal_field` is `scal` with a field of factors. `norm_inf` and
         * what follows it are for real fields, the others for real and
         * complex fields, each of either precision.
         *
         * The callers check what is particular to an operation (three
         * components, an output that is none of the inputs); that the
         * fields are alike is checked here.
         *
         * This header names no Kokkos type; see kokkos_runtime.hh.
         */
        namespace linalg {

            using muGrid::linalg::reduction_result_t;

            //! The type of the real part of a T
            template <typename T>
            struct real_of {
                using type = T;
            };
            template <typename T>
            struct real_of<std::complex<T>> {
                using type = T;
            };
            template <typename T>
            using real_of_t = typename real_of<T>::type;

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

#define MUGRID_KOKKOS_LINALG_ALL(T, SPACE)                                     \
    void axpy(T alpha, const TypedFieldBase<T, SPACE> & x,                     \
        TypedFieldBase<T, SPACE> & y);                                         \
    void scal(T alpha, TypedFieldBase<T, SPACE> & x);                          \
    void axpby(T alpha, const TypedFieldBase<T, SPACE> & x, T beta,            \
        TypedFieldBase<T, SPACE> & y);                                         \
    void copy(const TypedFieldBase<T, SPACE> & src,                            \
        TypedFieldBase<T, SPACE> & dst);                                       \
    reduction_result_t<T> vecdot(const TypedFieldBase<T, SPACE> & a,           \
        const TypedFieldBase<T, SPACE> & b);                                   \
    reduction_result_t<T> norm_sq(const TypedFieldBase<T, SPACE> & x);         \
    reduction_result_t<T> axpy_norm_sq(T alpha,                                \
        const TypedFieldBase<T, SPACE> & x, TypedFieldBase<T, SPACE> & y);     \
    void scal_field(const TypedFieldBase<real_of_t<T>, SPACE> & alpha,         \
        TypedFieldBase<T, SPACE> & x);                                         \
    void cross(const TypedFieldBase<T, SPACE> & a,                             \
        const TypedFieldBase<T, SPACE> & b, TypedFieldBase<T, SPACE> & out);
#define MUGRID_KOKKOS_LINALG_REAL(T, SPACE)                                    \
    std::array<Real, 3> pipelined_cg_dots(                                     \
        const TypedFieldBase<T, SPACE> & r,                                    \
        const TypedFieldBase<T, SPACE> & u,                                    \
        const TypedFieldBase<T, SPACE> & w);                                   \
    void leray_project(const TypedFieldBase<T, SPACE> & k,                     \
        const TypedFieldBase<T, SPACE> & invk,                                 \
        const TypedFieldBase<std::complex<T>, SPACE> & N,                      \
        TypedFieldBase<std::complex<T>, SPACE> & out);                         \
    Real norm_inf(const TypedFieldBase<T, SPACE> & x);                         \
    void axpy_clip(T alpha, const TypedFieldBase<T, SPACE> & d,                \
        const TypedFieldBase<T, SPACE> & x, T lower, T upper,                  \
        TypedFieldBase<T, SPACE> & out);                                       \
    void axpy_clip(T alpha, const TypedFieldBase<T, SPACE> & d,                \
        const TypedFieldBase<T, SPACE> & x,                                    \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        TypedFieldBase<T, SPACE> & out);                                       \
    void mask_bound_active(const TypedFieldBase<T, SPACE> & gradient,          \
        const TypedFieldBase<T, SPACE> & x, T lower, T upper,                  \
        const TypedFieldBase<T, SPACE> & v, TypedFieldBase<T, SPACE> & out);   \
    void mask_bound_active(const TypedFieldBase<T, SPACE> & gradient,          \
        const TypedFieldBase<T, SPACE> & x,                                    \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        const TypedFieldBase<T, SPACE> & v, TypedFieldBase<T, SPACE> & out);   \
    void masked_axpy(T alpha, const TypedFieldBase<T, SPACE> & mask,           \
        const TypedFieldBase<T, SPACE> & x, TypedFieldBase<T, SPACE> & y);     \
    std::array<Real, 4> masked_pair_dots(                                      \
        const TypedFieldBase<T, SPACE> & mask,                                 \
        const TypedFieldBase<T, SPACE> & s,                                    \
        const TypedFieldBase<T, SPACE> & y,                                    \
        const TypedFieldBase<T, SPACE> & q);                                   \
    void block_outward(const TypedFieldBase<T, SPACE> & x, T lower, T upper,   \
        TypedFieldBase<T, SPACE> & d, TypedFieldBase<T, SPACE> & mask);        \
    void block_outward(const TypedFieldBase<T, SPACE> & x,                     \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        TypedFieldBase<T, SPACE> & d, TypedFieldBase<T, SPACE> & mask);
            MUGRID_KOKKOS_LINALG_ALL(Real, HostSpace)
            MUGRID_KOKKOS_LINALG_ALL(Real32, HostSpace)
            MUGRID_KOKKOS_LINALG_ALL(Complex, HostSpace)
            MUGRID_KOKKOS_LINALG_ALL(Complex32, HostSpace)
            MUGRID_KOKKOS_LINALG_REAL(Real, HostSpace)
            MUGRID_KOKKOS_LINALG_REAL(Real32, HostSpace)
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
            MUGRID_KOKKOS_LINALG_ALL(Real, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG_ALL(Real32, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG_ALL(Complex, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG_ALL(Complex32, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG_REAL(Real, DefaultDeviceSpace)
            MUGRID_KOKKOS_LINALG_REAL(Real32, DefaultDeviceSpace)
#endif
#undef MUGRID_KOKKOS_LINALG_ALL
#undef MUGRID_KOKKOS_LINALG_REAL

        }  // namespace linalg
    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_LINALG_HH_
