/**
 * @file   kokkos/kokkos_kernels.hh
 *
 * @brief  Kernels dispatched by Kokkos over unmanaged views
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

#ifndef SRC_LIBMUGRID_KOKKOS_KOKKOS_KERNELS_HH_
#define SRC_LIBMUGRID_KOKKOS_KOKKOS_KERNELS_HH_

#include "core/types.hh"
#include "field/field_typed.hh"

namespace muGrid {
    namespace kokkos {

        /**
         * The kernels of the Kokkos gate: one stencil, one reduction. Each
         * wraps the memory of muGrid fields in unmanaged Kokkos views,
         * which own nothing, and dispatches a functor over them: on the
         * host execution space for host fields and, in a build with CUDA
         * or HIP, on the device for device fields, from the same source.
         * They start Kokkos at their first use (kokkos_runtime.hh), on the
         * device of their fields, and throw a RuntimeError in a build
         * without Kokkos.
         *
         * This header names no Kokkos type; see kokkos_runtime.hh.
         */

        /**
         * The Laplace stencil, as LaplaceOperator applies it on the host:
         * `output[i] (+)= scale * (sum of the 2 Dim face neighbours
         * - 2 Dim input[i])` on every point that has all its neighbours in
         * the buffer, ghosts included. Both fields are scalar fields of one
         * global collection in 2 or 3 dimensions with the first axis
         * fastest, and two different fields: a point's result would
         * overwrite a value its neighbours still read.
         */
        void laplace(const TypedFieldBase<Real> & input,
                     TypedFieldBase<Real> & output, Real scale = 1,
                     bool increment = false);
        void laplace(const TypedFieldBase<Real32> & input,
                     TypedFieldBase<Real32> & output, Real32 scale = 1,
                     bool increment = false);

        /**
         * Sum of a[i] b[i] over the interior (ghosts excluded) of this
         * process and over all components and sub-points. The fields live
         * on one global collection. Single
         * precision is multiplied and summed in double and returned so,
         * like linalg::vecdot: the sum of a large grid leaves the range of
         * a float.
         */
        Real vecdot(const TypedFieldBase<Real> & a,
                    const TypedFieldBase<Real> & b);
        Real vecdot(const TypedFieldBase<Real32> & a,
                    const TypedFieldBase<Real32> & b);

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        //! The same kernels on device fields. Kokkos runs on one device per
        //! process: fields on another one than it was started on are
        //! refused.
        void laplace(const TypedFieldBase<Real, DefaultDeviceSpace> & input,
                     TypedFieldBase<Real, DefaultDeviceSpace> & output,
                     Real scale = 1, bool increment = false);
        void laplace(const TypedFieldBase<Real32, DefaultDeviceSpace> & input,
                     TypedFieldBase<Real32, DefaultDeviceSpace> & output,
                     Real32 scale = 1, bool increment = false);
        Real vecdot(const TypedFieldBase<Real, DefaultDeviceSpace> & a,
                    const TypedFieldBase<Real, DefaultDeviceSpace> & b);
        Real vecdot(const TypedFieldBase<Real32, DefaultDeviceSpace> & a,
                    const TypedFieldBase<Real32, DefaultDeviceSpace> & b);
#endif

    }  // namespace kokkos
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_KOKKOS_KOKKOS_KERNELS_HH_
