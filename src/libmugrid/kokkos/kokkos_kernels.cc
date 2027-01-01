/**
 * @file   kokkos/kokkos_kernels.cc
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

#include "kokkos/kokkos_kernels.hh"

#include "collection/field_collection_global.hh"
#include "core/exception.hh"
#include "kokkos/kokkos_runtime.hh"
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

#include <array>
#include <optional>
#include <sstream>
#include <string>

#ifdef MUGRID_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace muGrid {
    namespace kokkos {

        namespace {

            //! The global collection of a field, with its pixels stored
            //! last axis fastest and without gaps
            const GlobalFieldCollection &
            dense_global_collection(const Field & field, const char * name) {
                const auto * collection{
                    dynamic_cast<const GlobalFieldCollection *>(
                        &field.get_collection())};
                if (collection == nullptr) {
                    throw RuntimeError(
                        std::string(name) + ": field '" + field.get_name() +
                        "' must live on a GlobalFieldCollection");
                }
                const auto & strides{
                    collection->get_pixels_with_ghosts().get_strides()};
                const auto & nb_pts{
                    collection->get_nb_subdomain_grid_pts_with_ghosts()};
                Index_t expected{1};
                for (Dim_t d{collection->get_spatial_dim() - 1}; d >= 0;
                     --d) {
                    if (strides[d] != expected) {
                        throw RuntimeError(
                            std::string(name) + ": the pixels of field '" +
                            field.get_name() +
                            "' must be stored with the last axis fastest");
                    }
                    expected *= nb_pts[d];
                }
                return *collection;
            }

#ifdef MUGRID_WITH_KOKKOS

            //! Where Kokkos finds and runs on the fields of a muGrid
            //! memory space
            template <typename MemorySpace>
            struct Spaces;

            template <>
            struct Spaces<HostSpace> {
                using memory = Kokkos::HostSpace;
                // Not the default execution space, which is the device's
                // in a build with a device backend
                using execution = Kokkos::DefaultHostExecutionSpace;
            };

#if defined(MUGRID_ENABLE_CUDA)
#if !defined(KOKKOS_ENABLE_CUDA)
#error "muGrid with CUDA needs a Kokkos with its Cuda backend"
#endif
            template <>
            struct Spaces<CUDASpace> {
                using memory = Kokkos::CudaSpace;
                using execution = Kokkos::Cuda;
            };
#elif defined(MUGRID_ENABLE_HIP)
#if !defined(KOKKOS_ENABLE_HIP)
#error "muGrid with HIP needs a Kokkos with its HIP backend"
#endif
            template <>
            struct Spaces<ROCmSpace> {
                using memory = Kokkos::HIPSpace;
                using execution = Kokkos::HIP;
            };
#endif

            //! A view of memory that belongs to somebody else
            template <typename T, typename MemorySpace>
            using Unmanaged = Kokkos::View<
                T *, typename Spaces<MemorySpace>::memory,
                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

            /**
             * Loops list the pixel indices slowest first, (z, y, x), and the
             * last one is contiguous in memory. `MDRangePolicy` runs its
             * first index fastest by default on a device (its default
             * follows the array layout of the space), which would stride
             * through memory: the order is named.
             */
            template <typename Execution, int Rank>
            using PixelLoop = Kokkos::MDRangePolicy<
                Execution, Kokkos::Rank<Rank, Kokkos::Iterate::Right,
                                        Kokkos::Iterate::Right>>;

            /*
             * The kernels are named functors and not lambdas: in a device
             * build the host instantiations are compiled by the device
             * compiler too, which was measured to make lambdas several
             * times slower there.
             */

            //! 5-point stencil on the flat buffer of a 2-D scalar field
            template <typename T, typename MemorySpace>
            struct Laplace2d {
                Unmanaged<const T, MemorySpace> in;
                Unmanaged<T, MemorySpace> out;
                Index_t nx;
                T scale, centre;
                bool increment;

                KOKKOS_INLINE_FUNCTION void operator()(const Index_t iy,
                                                       const Index_t ix) const {
                    const Index_t i{ix + nx * iy};
                    const T value{scale * (in(i - 1) + in(i + 1) +
                                           in(i - nx) + in(i + nx)) +
                                  centre * in(i)};
                    if (increment) {
                        out(i) += value;
                    } else {
                        out(i) = value;
                    }
                }
            };

            //! 7-point stencil on the flat buffer of a 3-D scalar field
            template <typename T, typename MemorySpace>
            struct Laplace3d {
                Unmanaged<const T, MemorySpace> in;
                Unmanaged<T, MemorySpace> out;
                Index_t nx, nxy;
                T scale, centre;
                bool increment;

                KOKKOS_INLINE_FUNCTION void operator()(const Index_t iz,
                                                       const Index_t iy,
                                                       const Index_t ix) const {
                    const Index_t i{ix + nx * iy + nxy * iz};
                    const T value{scale * (in(i - 1) + in(i + 1) +
                                           in(i - nx) + in(i + nx) +
                                           in(i - nxy) + in(i + nxy)) +
                                  centre * in(i)};
                    if (increment) {
                        out(i) += value;
                    } else {
                        out(i) = value;
                    }
                }
            };

            //! Sum over the values of a pixel of a(i) * b(i), in double
            template <typename T, typename MemorySpace>
            struct Dot {
                Unmanaged<const T, MemorySpace> a, b;
                Index_t nx, nxy, nb_dof, dof_stride;

                KOKKOS_INLINE_FUNCTION void operator()(const Index_t iz,
                                                       const Index_t iy,
                                                       const Index_t ix,
                                                       Real & sum) const {
                    const Index_t base{ix + nx * iy + nxy * iz};
                    for (Index_t dof{0}; dof < nb_dof; ++dof) {
                        const Index_t i{base + dof * dof_stride};
                        sum += static_cast<Real>(a(i)) *
                               static_cast<Real>(b(i));
                    }
                }
            };

            //! The device a field's kernel must run on; -1 for a host field
            template <typename T, typename MemorySpace>
            int device_of(const TypedFieldBase<T, MemorySpace> & field) {
                if constexpr (is_device_space_v<MemorySpace>) {
                    return field.get_device_id();
                } else {
                    (void)field;
                    return -1;
                }
            }

            template <typename T, typename MemorySpace>
            void laplace_impl(const TypedFieldBase<T, MemorySpace> & input,
                              TypedFieldBase<T, MemorySpace> & output,
                              T scale, bool increment) {
                using Execution = typename Spaces<MemorySpace>::execution;
                const char * name{"muGrid::kokkos::laplace"};
                const auto & collection{dense_global_collection(input, name)};
                if (&output.get_collection() != &input.get_collection()) {
                    throw RuntimeError(std::string(name) +
                                       ": both fields must live on the "
                                       "same field collection");
                }
                if (input.view().data() == output.view().data()) {
                    throw RuntimeError(
                        std::string(name) +
                        ": input and output must be different fields");
                }
                for (const Field * field : {
                         static_cast<const Field *>(&input),
                         static_cast<const Field *>(&output)}) {
                    if (field->get_nb_components() * field->get_nb_sub_pts() !=
                        1) {
                        throw RuntimeError(std::string(name) + ": field '" +
                                           field->get_name() +
                                           "' must be a scalar field");
                    }
                }
                const auto dim{collection.get_spatial_dim()};
                if (dim != 2 && dim != 3) {
                    throw RuntimeError(std::string(name) +
                                       " supports 2 and 3 dimensions");
                }
                const auto & nb_pts{
                    collection.get_nb_subdomain_grid_pts_with_ghosts()};
                for (Dim_t d{0}; d < dim; ++d) {
                    if (collection.get_nb_ghosts_left()[d] < 1 ||
                        collection.get_nb_ghosts_right()[d] < 1) {
                        throw RuntimeError(
                            std::string(name) +
                            " needs one ghost layer on every side");
                    }
                }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                // Kokkos selects its device and leaves it selected. Released
                // last, after the fence or the reduction.
                std::optional<DeviceGuard> device_guard;
                if constexpr (is_device_space_v<MemorySpace>) {
                    device_guard.emplace(input.get_device_id());
                }
#endif
                // Kokkos is up from here to the end of the kernel, on the
                // device of the fields
                const ScopedUse use{device_of(input)};

                // x, y, z are the axes of the loops below, x the contiguous
                // one: the grid axes in reverse order
                const Index_t nx{nb_pts[dim - 1]}, ny{nb_pts[dim - 2]};
                const Index_t nz{dim == 3 ? nb_pts[0] : Index_t{1}};
                const std::size_t size{
                    static_cast<std::size_t>(nx * ny * nz)};
                Unmanaged<const T, MemorySpace> in{input.view().data(), size};
                Unmanaged<T, MemorySpace> out{output.view().data(), size};
                const T centre{static_cast<T>(-2 * dim) * scale};

                if (dim == 2) {
                    Kokkos::parallel_for(
                        "muGrid::laplace_2d",
                        PixelLoop<Execution, 2>({Index_t{1}, Index_t{1}},
                                                {ny - 1, nx - 1}),
                        Laplace2d<T, MemorySpace>{in, out, nx, scale, centre,
                                                  increment});
                } else {
                    Kokkos::parallel_for(
                        "muGrid::laplace_3d",
                        PixelLoop<Execution, 3>(
                            {Index_t{1}, Index_t{1}, Index_t{1}},
                            {nz - 1, ny - 1, nx - 1}),
                        Laplace3d<T, MemorySpace>{in, out, nx, nx * ny, scale,
                                                  centre, increment});
                }
                // The caller reads the result next: nothing is left running
                Execution().fence("muGrid::laplace");
            }

            template <typename T, typename MemorySpace>
            Real vecdot_impl(const TypedFieldBase<T, MemorySpace> & a,
                             const TypedFieldBase<T, MemorySpace> & b) {
                using Execution = typename Spaces<MemorySpace>::execution;
                const char * name{"muGrid::kokkos::vecdot"};
                const auto & collection{dense_global_collection(a, name)};
                if (&b.get_collection() != &a.get_collection()) {
                    throw RuntimeError(std::string(name) +
                                       ": both fields must live on the "
                                       "same field collection");
                }
                const Index_t nb_dof{a.get_nb_components() *
                                     a.get_nb_sub_pts()};
                if (b.get_nb_components() * b.get_nb_sub_pts() != nb_dof) {
                    throw RuntimeError(std::string(name) +
                                       ": the fields must have the same "
                                       "number of values per pixel");
                }
                const auto dim{collection.get_spatial_dim()};
                if (dim < 1 || dim > 3) {
                    throw RuntimeError(std::string(name) +
                                       " supports 1, 2 and 3 dimensions");
                }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                // Kokkos selects its device and leaves it selected. Released
                // last, after the fence or the reduction.
                std::optional<DeviceGuard> device_guard;
                if constexpr (is_device_space_v<MemorySpace>) {
                    device_guard.emplace(a.get_device_id());
                }
#endif
                // Kokkos is up from here to the end of the kernel, on the
                // device of the fields
                const ScopedUse use{device_of(a)};

                const auto & nb_pts{
                    collection.get_nb_subdomain_grid_pts_with_ghosts()};
                const auto & left{collection.get_nb_ghosts_left()};
                const auto & right{collection.get_nb_ghosts_right()};
                std::array<Index_t, 3> n{1, 1, 1}, lo{0, 0, 0}, hi{1, 1, 1};
                for (Dim_t d{0}; d < dim; ++d) {
                    // The loop axes are the grid axes in reverse order, so
                    // that the first of them is the contiguous one
                    const Dim_t loop_axis{dim - 1 - d};
                    n[loop_axis] = nb_pts[d];
                    lo[loop_axis] = left[d];
                    hi[loop_axis] = nb_pts[d] - right[d];
                }
                const Index_t nb_pixels{n[0] * n[1] * n[2]};
                // Value `dof` of pixel `p` sits in the block of its own
                const Index_t dof_stride{nb_pixels};
                const std::size_t size{
                    static_cast<std::size_t>(nb_pixels * nb_dof)};
                Unmanaged<const T, MemorySpace> va{a.view().data(), size};
                Unmanaged<const T, MemorySpace> vb{b.view().data(), size};
                const Index_t nx{n[0]}, nxy{n[0] * n[1]};

                // In double also for single precision, as linalg::vecdot
                Real result{0};
                Kokkos::parallel_reduce(
                    "muGrid::vecdot",
                    PixelLoop<Execution, 3>({lo[2], lo[1], lo[0]},
                                            {hi[2], hi[1], hi[0]}),
                    Dot<T, MemorySpace>{va, vb, nx, nxy, nb_dof, dof_stride},
                    result);
                return result;
            }

#else  // MUGRID_WITH_KOKKOS

            template <typename T, typename MemorySpace>
            void laplace_impl(const TypedFieldBase<T, MemorySpace> & input,
                              TypedFieldBase<T, MemorySpace> &, T, bool) {
                dense_global_collection(input, "muGrid::kokkos::laplace");
                ensure_initialized();  // throws: built without Kokkos
            }

            template <typename T, typename MemorySpace>
            Real vecdot_impl(const TypedFieldBase<T, MemorySpace> & a,
                             const TypedFieldBase<T, MemorySpace> &) {
                dense_global_collection(a, "muGrid::kokkos::vecdot");
                ensure_initialized();  // throws: built without Kokkos
                return Real{};
            }

#endif  // MUGRID_WITH_KOKKOS

        }  // namespace

        /* ---------------------------------------------------------------- */
#define MUGRID_KOKKOS_KERNELS(T, SPACE)                                        \
    void laplace(const TypedFieldBase<T, SPACE> & input,                       \
                 TypedFieldBase<T, SPACE> & output, T scale,                   \
                 bool increment) {                                             \
        laplace_impl<T, SPACE>(input, output, scale, increment);               \
    }                                                                          \
    Real vecdot(const TypedFieldBase<T, SPACE> & a,                            \
                const TypedFieldBase<T, SPACE> & b) {                          \
        return vecdot_impl<T, SPACE>(a, b);                                    \
    }

        MUGRID_KOKKOS_KERNELS(Real, HostSpace)
        MUGRID_KOKKOS_KERNELS(Real32, HostSpace)
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
        MUGRID_KOKKOS_KERNELS(Real, DefaultDeviceSpace)
        MUGRID_KOKKOS_KERNELS(Real32, DefaultDeviceSpace)
#endif
#undef MUGRID_KOKKOS_KERNELS

    }  // namespace kokkos
}  // namespace muGrid
