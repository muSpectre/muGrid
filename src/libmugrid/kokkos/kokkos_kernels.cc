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

#include <array>
#include <sstream>
#include <string>

#ifdef MUGRID_WITH_KOKKOS
#include <Kokkos_Core.hpp>
#endif

namespace muGrid {
    namespace kokkos {

        namespace {

            //! The global collection of a field, with its pixels stored
            //! first axis fastest and without gaps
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
                for (Dim_t d{0}; d < collection->get_spatial_dim(); ++d) {
                    if (strides[d] != expected) {
                        throw RuntimeError(
                            std::string(name) + ": the pixels of field '" +
                            field.get_name() +
                            "' must be stored with the first axis fastest");
                    }
                    expected *= nb_pts[d];
                }
                return *collection;
            }

#ifdef MUGRID_WITH_KOKKOS

            //! A view of memory that belongs to somebody else
            template <typename T>
            using Unmanaged = Kokkos::View<
                T *, Kokkos::HostSpace,
                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

            template <typename T>
            void laplace_impl(const TypedFieldBase<T> & input,
                              TypedFieldBase<T> & output, T scale,
                              bool increment) {
                const char * name{"muGrid::kokkos::laplace"};
                const auto & collection{dense_global_collection(input, name)};
                if (&output.get_collection() != &input.get_collection()) {
                    throw RuntimeError(std::string(name) +
                                       ": both fields must live on the "
                                       "same field collection");
                }
                if (input.data() == output.data()) {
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

                // Kokkos is up from here to the end of the kernel
                const ScopedUse use{};

                const Index_t nx{nb_pts[0]}, ny{nb_pts[1]};
                const Index_t nz{dim == 3 ? nb_pts[2] : Index_t{1}};
                const std::size_t size{
                    static_cast<std::size_t>(nx * ny * nz)};
                Unmanaged<const T> in{input.data(), size};
                Unmanaged<T> out{output.data(), size};
                const T centre{static_cast<T>(-2 * dim) * scale};

                if (dim == 2) {
                    Kokkos::parallel_for(
                        "muGrid::laplace_2d",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>(
                            {Index_t{1}, Index_t{1}}, {ny - 1, nx - 1}),
                        KOKKOS_LAMBDA(const Index_t iy, const Index_t ix) {
                            const Index_t i{ix + nx * iy};
                            const T value{scale * (in(i - 1) + in(i + 1) +
                                                   in(i - nx) + in(i + nx)) +
                                          centre * in(i)};
                            if (increment) {
                                out(i) += value;
                            } else {
                                out(i) = value;
                            }
                        });
                } else {
                    const Index_t nxy{nx * ny};
                    Kokkos::parallel_for(
                        "muGrid::laplace_3d",
                        Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
                            {Index_t{1}, Index_t{1}, Index_t{1}},
                            {nz - 1, ny - 1, nx - 1}),
                        KOKKOS_LAMBDA(const Index_t iz, const Index_t iy,
                                      const Index_t ix) {
                            const Index_t i{ix + nx * iy + nxy * iz};
                            const T value{
                                scale * (in(i - 1) + in(i + 1) + in(i - nx) +
                                         in(i + nx) + in(i - nxy) +
                                         in(i + nxy)) +
                                centre * in(i)};
                            if (increment) {
                                out(i) += value;
                            } else {
                                out(i) = value;
                            }
                        });
                }
                // The caller reads the result next: nothing is left running
                Kokkos::fence("muGrid::laplace");
            }

            template <typename T>
            Real vecdot_impl(const TypedFieldBase<T> & a,
                             const TypedFieldBase<T> & b) {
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

                // Kokkos is up from here to the end of the kernel
                const ScopedUse use{};

                const auto & nb_pts{
                    collection.get_nb_subdomain_grid_pts_with_ghosts()};
                const auto & left{collection.get_nb_ghosts_left()};
                const auto & right{collection.get_nb_ghosts_right()};
                std::array<Index_t, 3> n{1, 1, 1}, lo{0, 0, 0}, hi{1, 1, 1};
                for (Dim_t d{0}; d < dim; ++d) {
                    n[d] = nb_pts[d];
                    lo[d] = left[d];
                    hi[d] = nb_pts[d] - right[d];
                }
                const Index_t nb_pixels{n[0] * n[1] * n[2]};
                // Where value `dof` of pixel `p` sits: next to the other
                // values of the pixel, or in the block of its own
                const bool soa{a.get_storage_order() ==
                               StorageOrder::StructureOfArrays};
                const Index_t pixel_stride{soa ? Index_t{1} : nb_dof};
                const Index_t dof_stride{soa ? nb_pixels : Index_t{1}};
                const std::size_t size{
                    static_cast<std::size_t>(nb_pixels * nb_dof)};
                Unmanaged<const T> va{a.data(), size};
                Unmanaged<const T> vb{b.data(), size};
                const Index_t nx{n[0]}, nxy{n[0] * n[1]};

                // In double also for single precision, as linalg::vecdot
                Real result{0};
                Kokkos::parallel_reduce(
                    "muGrid::vecdot",
                    Kokkos::MDRangePolicy<Kokkos::Rank<3>>(
                        {lo[2], lo[1], lo[0]}, {hi[2], hi[1], hi[0]}),
                    KOKKOS_LAMBDA(const Index_t iz, const Index_t iy,
                                  const Index_t ix, Real & sum) {
                        const Index_t base{(ix + nx * iy + nxy * iz) *
                                           pixel_stride};
                        for (Index_t dof{0}; dof < nb_dof; ++dof) {
                            const Index_t i{base + dof * dof_stride};
                            sum += static_cast<Real>(va(i)) *
                                   static_cast<Real>(vb(i));
                        }
                    },
                    result);
                return result;
            }

#else  // MUGRID_WITH_KOKKOS

            template <typename T>
            void laplace_impl(const TypedFieldBase<T> & input,
                              TypedFieldBase<T> &, T, bool) {
                dense_global_collection(input, "muGrid::kokkos::laplace");
                ensure_initialized();  // throws: built without Kokkos
            }

            template <typename T>
            Real vecdot_impl(const TypedFieldBase<T> & a,
                             const TypedFieldBase<T> &) {
                dense_global_collection(a, "muGrid::kokkos::vecdot");
                ensure_initialized();  // throws: built without Kokkos
                return Real{};
            }

#endif  // MUGRID_WITH_KOKKOS

        }  // namespace

        /* ---------------------------------------------------------------- */
        void laplace(const TypedFieldBase<Real> & input,
                     TypedFieldBase<Real> & output, Real scale,
                     bool increment) {
            laplace_impl<Real>(input, output, scale, increment);
        }

        void laplace(const TypedFieldBase<Real32> & input,
                     TypedFieldBase<Real32> & output, Real32 scale,
                     bool increment) {
            laplace_impl<Real32>(input, output, scale, increment);
        }

        /* ---------------------------------------------------------------- */
        Real vecdot(const TypedFieldBase<Real> & a,
                    const TypedFieldBase<Real> & b) {
            return vecdot_impl<Real>(a, b);
        }

        Real vecdot(const TypedFieldBase<Real32> & a,
                    const TypedFieldBase<Real32> & b) {
            return vecdot_impl<Real32>(a, b);
        }

    }  // namespace kokkos
}  // namespace muGrid
