/**
 * @file   kokkos_linalg.cc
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

#include "kokkos/kokkos_linalg.hh"

#include "collection/field_collection_global.hh"
#include "core/exception.hh"
#include "kokkos/kokkos_detail.hh"
#include "kokkos/kokkos_runtime.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>

namespace muGrid {
    namespace kokkos {
        namespace linalg {

            namespace {
                //! -1: not asked yet; 0: native; 1: Kokkos
                std::atomic<int> switch_state{-1};
            }  // namespace

            /* ------------------------------------------------------------ */
            bool enabled() {
                int state{switch_state.load(std::memory_order_relaxed)};
                if (state < 0) {
                    // MUGRID_KERNEL_BACKEND asks for every kernel family
                    const auto asks{[](const char * variable) {
                        const char * asked{std::getenv(variable)};
                        return asked != nullptr &&
                               std::string{asked} == "kokkos";
                    }};
                    state = is_built() && (asks("MUGRID_LINALG_BACKEND") ||
                                           asks("MUGRID_KERNEL_BACKEND"));
                    // a choice made with set_enabled in the meantime stays
                    int current{-1};
                    if (!switch_state.compare_exchange_strong(
                            current, state, std::memory_order_relaxed)) {
                        state = current;
                    }
                }
                return state == 1;
            }

            /* ------------------------------------------------------------ */
            void set_enabled(bool enable) {
                if (enable && !is_built()) {
                    throw RuntimeError(
                        "muGrid was built without Kokkos: its linear "
                        "algebra cannot run through it");
                }
                switch_state.store(enable, std::memory_order_relaxed);
            }

            namespace {

#ifdef MUGRID_WITH_KOKKOS
                using namespace detail;

                //! The fields of an operation must be the same kind of thing
                void check_alike(const char * name, const Field & a,
                                 const Field & b) {
                    if (&a.get_collection() != &b.get_collection()) {
                        throw FieldError(
                            std::string(name) +
                            ": fields must belong to the same collection");
                    }
                    if (a.get_nb_components() != b.get_nb_components() ||
                        a.get_nb_sub_pts() != b.get_nb_sub_pts()) {
                        throw FieldError(
                            std::string(name) +
                            ": fields must have the same number of entries");
                    }
                }

                /**
                 * Where the entries of a field are. The buffer holds
                 * `nb_dof` blocks of `n[0] * n[1] * n[2]` pixels; x, the
                 * first of the three axes, is contiguous in memory (the
                 * last grid axis). The pixels without ghosts are those
                 * from `lo` to `hi`. A local collection is one line of
                 * pixels without ghosts.
                 */
                struct Box {
                    std::array<Index_t, 3> n{1, 1, 1}, lo{0, 0, 0},
                        hi{1, 1, 1};
                    Index_t nb_dof{1};
                    Index_t nb_pixels{1};
                    bool has_ghosts{false};
                    Index_t size() const { return nb_pixels * nb_dof; }
                };

                Box box_of(const char * name, const Field & field) {
                    if (!field.get_collection().is_initialised()) {
                        // it has no pixels yet, and no memory
                        throw FieldError(
                            std::string(name) +
                            ": the FieldCollection for field '" +
                            field.get_name() + "' has not been initialised");
                    }
                    Box box{};
                    box.nb_dof =
                        field.get_nb_components() * field.get_nb_sub_pts();
                    // with ghosts. The buffer of a process without pixels
                    // may have entries, which do not count.
                    box.nb_pixels = field.get_nb_pixels();
                    const auto * collection{
                        dynamic_cast<const GlobalFieldCollection *>(
                            &field.get_collection())};
                    if (collection == nullptr) {
                        box.n[0] = box.hi[0] = box.nb_pixels;
                        return box;
                    }
                    const auto dim{collection->get_spatial_dim()};
                    if (dim > static_cast<Dim_t>(box.n.size())) {
                        throw FieldError(
                            std::string(name) + ": field '" +
                            field.get_name() +
                            "' has a grid of more than three dimensions");
                    }
                    const auto & nb_pts{
                        collection->get_nb_subdomain_grid_pts_with_ghosts()};
                    const auto & strides{
                        collection->get_pixels_with_ghosts().get_strides()};
                    const auto & left{collection->get_nb_ghosts_left()};
                    const auto & right{collection->get_nb_ghosts_right()};
                    Index_t expected{1};
                    for (Dim_t d{dim - 1}; d >= 0; --d) {
                        if (strides[d] != expected) {
                            throw FieldError(
                                std::string(name) + ": the pixels of field '" +
                                field.get_name() +
                                "' must be stored with the last axis "
                                "fastest and without gaps");
                        }
                        expected *= nb_pts[d];
                        // the loop axes are the grid axes in reverse
                        const Dim_t axis{dim - 1 - d};
                        box.n[axis] = nb_pts[d];
                        box.lo[axis] = left[d];
                        box.hi[axis] = nb_pts[d] - right[d];
                        box.has_ghosts |= left[d] > 0 || right[d] > 0;
                    }
                    return box;
                }

                /**
                 * The kernels over a whole buffer take it in pieces: one
                 * entry each on a device, where a thread per entry is what
                 * runs fastest, and a few thousand on the host, where the
                 * loop over a piece is what the compiler vectorises (a
                 * functor called per entry through views is not, in
                 * single precision and in the sums).
                 */
                struct Pieces {
                    Index_t length, size;
                    Index_t count() const {
                        return (size + length - 1) / length;
                    }
                    template <typename MemorySpace>
                    KOKKOS_INLINE_FUNCTION Index_t
                    begin(const Index_t piece) const {
                        if constexpr (is_device_space_v<MemorySpace>) {
                            return piece;
                        } else {
                            return piece * length;
                        }
                    }
                    template <typename MemorySpace>
                    KOKKOS_INLINE_FUNCTION Index_t
                    end(const Index_t piece) const {
                        if constexpr (is_device_space_v<MemorySpace>) {
                            // the compiler knows that there is one entry
                            return piece + 1;
                        } else {
                            const Index_t last{(piece + 1) * length};
                            return last < size ? last : size;
                        }
                    }
                    KOKKOS_INLINE_FUNCTION void
                    range(const Index_t piece, Index_t & first,
                          Index_t & last) const {
                        first = piece * length;
                        last = first + length < size ? first + length : size;
                    }
                };

                /**
                 * The same for the pixels without ghosts: pieces of the
                 * lines along x of every block of a field.
                 */
                struct LinePieces {
                    Index_t length;             //!< entries per piece
                    Index_t nx, nxy, nb_pixels;  //!< strides of y, z, block
                    Index_t lo_x, lo_y, lo_z;    //!< first pixel
                    Index_t ex, ey, ez;          //!< pixels along each axis
                    Index_t nb_dof;
                    Index_t per_line() const {
                        return (ex + length - 1) / length;
                    }
                    Index_t count() const {
                        return nb_dof * ez * ey * per_line();
                    }
                    KOKKOS_INLINE_FUNCTION void
                    range(const Index_t piece, Index_t & first,
                          Index_t & last) const {
                        const Index_t pieces_per_line{(ex + length - 1) /
                                                      length};
                        Index_t line{piece / pieces_per_line};
                        const Index_t start{(piece % pieces_per_line) *
                                            length};
                        const Index_t iy{line % ey};
                        line /= ey;
                        const Index_t iz{line % ez};
                        const Index_t dof{line / ez};
                        const Index_t base{lo_x + nx * (iy + lo_y) +
                                           nxy * (iz + lo_z) +
                                           nb_pixels * dof};
                        first = base + start;
                        last = base + (start + length < ex ? start + length
                                                           : ex);
                    }
                };

                //! Entries per piece where `Execution` runs
                template <typename Execution>
                Index_t piece_length() {
                    const bool on_host{Kokkos::SpaceAccessibility<
                        Execution, Kokkos::HostSpace>::accessible};
                    return on_host ? Index_t{4096} : Index_t{1};
                }

                template <typename Execution>
                Pieces pieces_of(const Index_t size) {
                    return Pieces{piece_length<Execution>(), size};
                }

                /*
                 * Named functors, not lambdas: see kokkos_kernels.cc.
                 */
                template <typename T, typename MemorySpace>
                struct Axpy {
                    T alpha;
                    Unmanaged<const T, MemorySpace> x;
                    Unmanaged<T, MemorySpace> y;
                    Pieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece) const {
                        const T * KOKKOS_RESTRICT in{x.data()};
                        T * KOKKOS_RESTRICT out{y.data()};
                        const Index_t end{pieces.template end<MemorySpace>(piece)};
                        for (Index_t i{pieces.template begin<MemorySpace>(piece)};
                             i < end; ++i) {
                            out[i] += alpha * in[i];
                        }
                    }
                };

                template <typename T, typename MemorySpace>
                struct Scal {
                    T alpha;
                    Unmanaged<T, MemorySpace> x;
                    Pieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece) const {
                        T * KOKKOS_RESTRICT out{x.data()};
                        const Index_t end{pieces.template end<MemorySpace>(piece)};
                        for (Index_t i{pieces.template begin<MemorySpace>(piece)};
                             i < end; ++i) {
                            out[i] *= alpha;
                        }
                    }
                };

                template <typename T, typename MemorySpace>
                struct Axpby {
                    T alpha, beta;
                    Unmanaged<const T, MemorySpace> x;
                    Unmanaged<T, MemorySpace> y;
                    Pieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece) const {
                        const T * KOKKOS_RESTRICT in{x.data()};
                        T * KOKKOS_RESTRICT out{y.data()};
                        const Index_t end{pieces.template end<MemorySpace>(piece)};
                        for (Index_t i{pieces.template begin<MemorySpace>(piece)};
                             i < end; ++i) {
                            out[i] = alpha * in[i] + beta * out[i];
                        }
                    }
                };

                template <typename T, typename MemorySpace>
                struct Copy {
                    Unmanaged<const T, MemorySpace> src;
                    Unmanaged<T, MemorySpace> dst;
                    Pieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece) const {
                        const T * KOKKOS_RESTRICT in{src.data()};
                        T * KOKKOS_RESTRICT out{dst.data()};
                        const Index_t end{pieces.template end<MemorySpace>(piece)};
                        for (Index_t i{pieces.template begin<MemorySpace>(piece)};
                             i < end; ++i) {
                            out[i] = in[i];
                        }
                    }
                };

                /*
                 * The sums keep four partial sums, which is what lets the
                 * loop over a piece use the vector registers without
                 * reordering a sum behind the compiler's back.
                 */

                //! a . b over the entries that `Ranges` lists, in double
                template <typename T, typename MemorySpace, typename Ranges>
                struct Dot {
                    Unmanaged<const T, MemorySpace> a, b;
                    Ranges pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece, Real & sum) const {
                        const T * pa{a.data()};
                        const T * pb{b.data()};
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        Real s0{0}, s1{0}, s2{0}, s3{0};
                        for (; i + 4 <= end; i += 4) {
                            s0 += static_cast<Real>(pa[i]) *
                                  static_cast<Real>(pb[i]);
                            s1 += static_cast<Real>(pa[i + 1]) *
                                  static_cast<Real>(pb[i + 1]);
                            s2 += static_cast<Real>(pa[i + 2]) *
                                  static_cast<Real>(pb[i + 2]);
                            s3 += static_cast<Real>(pa[i + 3]) *
                                  static_cast<Real>(pb[i + 3]);
                        }
                        for (; i < end; ++i) {
                            s0 += static_cast<Real>(pa[i]) *
                                  static_cast<Real>(pb[i]);
                        }
                        sum += (s0 + s1) + (s2 + s3);
                    }
                };

                /**
                 * The pixels as the sums on a device take them: a thread
                 * per pixel, which adds up the entries of that pixel, so
                 * that its position is worked out once for all of them.
                 */
                struct Pixels {
                    Index_t nx, nxy, nb_pixels;  //!< strides of y, z, block
                    Index_t lo_x, lo_y, lo_z;    //!< first pixel
                    Index_t ex, ey, ez;          //!< pixels along each axis
                    Index_t nb_dof;
                    bool whole;  //!< no ghosts: pixels are contiguous
                    Index_t count() const { return ex * ey * ez; }
                    KOKKOS_INLINE_FUNCTION Index_t
                    offset(const Index_t pixel) const {
                        if (whole) {
                            return pixel;
                        }
                        const Index_t line{pixel / ex};
                        const Index_t iz{line / ey};
                        return lo_x + (pixel - line * ex) +
                               nx * (lo_y + (line - iz * ey)) +
                               nxy * (lo_z + iz);
                    }
                };

                //! a . b without ghosts on a device, in double
                template <typename T, typename MemorySpace>
                struct PixelDot {
                    Unmanaged<const T, MemorySpace> a, b;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Real & sum) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            sum += static_cast<Real>(a.data()[i]) *
                                   static_cast<Real>(b.data()[i]);
                            i += pixels.nb_pixels;
                        }
                    }
                };

                //! |x|^2 without ghosts on a device: reads each entry once
                template <typename T, typename MemorySpace>
                struct PixelNormSq {
                    Unmanaged<const T, MemorySpace> x;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Real & sum) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            const Real value{static_cast<Real>(x.data()[i])};
                            sum += value * value;
                            i += pixels.nb_pixels;
                        }
                    }
                };

                /**
                 * y += alpha x over the whole buffer, and |y|^2 without
                 * ghosts, in one pass on a device. `Pixels` are all pixels
                 * of the buffer here; the sum leaves those outside of `lo`
                 * to `hi` out.
                 */
                template <typename T, typename MemorySpace>
                struct PixelAxpyNormSq {
                    T alpha;
                    Unmanaged<const T, MemorySpace> x;
                    Unmanaged<T, MemorySpace> y;
                    Index_t nx, ny, nb_pixels, nb_dof;
                    Index_t lo_x, lo_y, lo_z, hi_x, hi_y, hi_z;
                    bool whole;
                    KOKKOS_INLINE_FUNCTION bool
                    counts(const Index_t pixel) const {
                        if (whole) {
                            return true;
                        }
                        const Index_t line{pixel / nx};
                        const Index_t ix{pixel - line * nx};
                        const Index_t iz{line / ny};
                        const Index_t iy{line - iz * ny};
                        return ix >= lo_x && ix < hi_x && iy >= lo_y &&
                               iy < hi_y && iz >= lo_z && iz < hi_z;
                    }
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Real & sum) const {
                        Real own{0};
                        Index_t i{pixel};
                        for (Index_t dof{0}; dof < nb_dof; ++dof) {
                            const T value{y.data()[i] + alpha * x.data()[i]};
                            y.data()[i] = value;
                            own += static_cast<Real>(value) *
                                   static_cast<Real>(value);
                            i += nb_pixels;
                        }
                        if (counts(pixel)) {
                            sum += own;
                        }
                    }
                };

                //! What one pass of pipelined conjugate gradients sums
                struct Three {
                    Real ru, wu, rr;
                    KOKKOS_INLINE_FUNCTION Three() : ru{0}, wu{0}, rr{0} {}
                    KOKKOS_INLINE_FUNCTION Three &
                    operator+=(const Three & other) {
                        ru += other.ru;
                        wu += other.wu;
                        rr += other.rr;
                        return *this;
                    }
                };

                template <typename T, typename MemorySpace>
                struct ThreeDots {
                    using value_type = Three;
                    Unmanaged<const T, MemorySpace> r, u, w;
                    LinePieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece, Three & sum) const {
                        const T * pr{r.data()};
                        const T * pu{u.data()};
                        const T * pw{w.data()};
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        Real ru{0}, wu{0}, rr{0};
                        for (; i < end; ++i) {
                            const Real ri{static_cast<Real>(pr[i])};
                            const Real ui{static_cast<Real>(pu[i])};
                            ru += ri * ui;
                            wu += static_cast<Real>(pw[i]) * ui;
                            rr += ri * ri;
                        }
                        sum.ru += ru;
                        sum.wu += wu;
                        sum.rr += rr;
                    }
                };

                //! The three sums on a device
                template <typename T, typename MemorySpace>
                struct PixelThreeDots {
                    using value_type = Three;
                    Unmanaged<const T, MemorySpace> r, u, w;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Three & sum) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            const Real ri{static_cast<Real>(r.data()[i])};
                            const Real ui{static_cast<Real>(u.data()[i])};
                            sum.ru += ri * ui;
                            sum.wu += static_cast<Real>(w.data()[i]) * ui;
                            sum.rr += ri * ri;
                            i += pixels.nb_pixels;
                        }
                    }
                };

                /**
                 * Run `body` with Kokkos up on the device of `field`, and
                 * that device selected for what muGrid does itself.
                 */
                template <typename T, typename MemorySpace, typename Body>
                auto on_device_of(const TypedFieldBase<T, MemorySpace> & field,
                                  Body && body) {
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                    // Kokkos selects its device and leaves it selected
                    std::optional<DeviceGuard> device_guard;
                    if constexpr (is_device_space_v<MemorySpace>) {
                        device_guard.emplace(field.get_device_id());
                    }
#endif
                    const ScopedUse use{device_of(field)};
                    return body();
                }

                template <typename Execution>
                using Flat = Kokkos::RangePolicy<Execution,
                                                 Kokkos::IndexType<Index_t>>;

                //! The pixels without ghosts of every block of a field
                template <typename Execution>
                LinePieces lines_of(const Box & box) {
                    const Index_t ex{box.hi[0] - box.lo[0]};
                    const Index_t length{piece_length<Execution>()};
                    return LinePieces{length < ex ? length
                                                  : (ex > 0 ? ex : Index_t{1}),
                                      box.n[0],
                                      box.n[0] * box.n[1],
                                      box.nb_pixels,
                                      box.lo[0],
                                      box.lo[1],
                                      box.lo[2],
                                      ex,
                                      box.hi[1] - box.lo[1],
                                      box.hi[2] - box.lo[2],
                                      box.nb_dof};
                }

                inline Pixels pixels_of(const Box & box) {
                    if (not box.has_ghosts) {
                        // the entries are contiguous: a thread for each
                        return Pixels{1, 1, 0, 0, 0, 0, box.size(), 1, 1, 1,
                                      true};
                    }
                    return Pixels{box.n[0],
                                  box.n[0] * box.n[1],
                                  box.nb_pixels,
                                  box.lo[0],
                                  box.lo[1],
                                  box.lo[2],
                                  box.hi[0] - box.lo[0],
                                  box.hi[1] - box.lo[1],
                                  box.hi[2] - box.lo[2],
                                  box.nb_dof,
                                  false};
                }

                template <typename T, typename MemorySpace>
                Unmanaged<const T, MemorySpace>
                view_of(const TypedFieldBase<T, MemorySpace> & field,
                        const Box & box) {
                    return Unmanaged<const T, MemorySpace>(
                        field.view().data(),
                        static_cast<std::size_t>(box.size()));
                }

                template <typename T, typename MemorySpace>
                Unmanaged<T, MemorySpace>
                view_of(TypedFieldBase<T, MemorySpace> & field,
                        const Box & box) {
                    return Unmanaged<T, MemorySpace>(
                        field.view().data(),
                        static_cast<std::size_t>(box.size()));
                }

                /* -------------------------------------------------------- */
                template <typename T, typename MemorySpace>
                void axpy_impl(T alpha,
                               const TypedFieldBase<T, MemorySpace> & x,
                               TypedFieldBase<T, MemorySpace> & y) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    check_alike("axpy", x, y);
                    const Box box{box_of("axpy", x)};
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    on_device_of(x, [&]() {
                        Kokkos::parallel_for(
                            "muGrid::axpy", Flat<Execution>(0, pieces.count()),
                            Axpy<T, MemorySpace>{alpha, view_of(x, box),
                                                 view_of(y, box), pieces});
                        Execution().fence("muGrid::axpy");
                    });
                }

                template <typename T, typename MemorySpace>
                void scal_impl(T alpha, TypedFieldBase<T, MemorySpace> & x) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    const Box box{box_of("scal", x)};
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    on_device_of(x, [&]() {
                        Kokkos::parallel_for(
                            "muGrid::scal", Flat<Execution>(0, pieces.count()),
                            Scal<T, MemorySpace>{alpha, view_of(x, box),
                                                 pieces});
                        Execution().fence("muGrid::scal");
                    });
                }

                template <typename T, typename MemorySpace>
                void axpby_impl(T alpha,
                                const TypedFieldBase<T, MemorySpace> & x,
                                T beta, TypedFieldBase<T, MemorySpace> & y) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    check_alike("axpby", x, y);
                    const Box box{box_of("axpby", x)};
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    on_device_of(x, [&]() {
                        Kokkos::parallel_for(
                            "muGrid::axpby", Flat<Execution>(0, pieces.count()),
                            Axpby<T, MemorySpace>{alpha, beta,
                                                  view_of(x, box),
                                                  view_of(y, box), pieces});
                        Execution().fence("muGrid::axpby");
                    });
                }

                template <typename T, typename MemorySpace>
                void copy_impl(const TypedFieldBase<T, MemorySpace> & src,
                               TypedFieldBase<T, MemorySpace> & dst) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    check_alike("copy", src, dst);
                    const Box box{box_of("copy", src)};
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    on_device_of(src, [&]() {
                        Kokkos::parallel_for(
                            "muGrid::copy", Flat<Execution>(0, pieces.count()),
                            Copy<T, MemorySpace>{view_of(src, box),
                                                 view_of(dst, box), pieces});
                        Execution().fence("muGrid::copy");
                    });
                }

                //! a . b without ghosts; Kokkos is up
                template <typename T, typename MemorySpace>
                Real dot(const TypedFieldBase<T, MemorySpace> & a,
                         const TypedFieldBase<T, MemorySpace> & b,
                         const Box & box) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    Real result{0};
                    if constexpr (is_device_space_v<MemorySpace>) {
                        const Pixels pixels{pixels_of(box)};
                        const Flat<Execution> policy(0, pixels.count());
                        if (&a == &b) {
                            Kokkos::parallel_reduce(
                                "muGrid::norm_sq", policy,
                                PixelNormSq<T, MemorySpace>{view_of(a, box),
                                                            pixels},
                                result);
                        } else {
                            Kokkos::parallel_reduce(
                                "muGrid::vecdot", policy,
                                PixelDot<T, MemorySpace>{view_of(a, box),
                                                         view_of(b, box),
                                                         pixels},
                                result);
                        }
                    } else if (box.has_ghosts) {
                        const LinePieces lines{lines_of<Execution>(box)};
                        Kokkos::parallel_reduce(
                            "muGrid::vecdot",
                            Flat<Execution>(0, lines.count()),
                            Dot<T, MemorySpace, LinePieces>{
                                view_of(a, box), view_of(b, box), lines},
                            result);
                    } else {
                        Kokkos::parallel_reduce(
                            "muGrid::vecdot",
                            Flat<Execution>(0, pieces.count()),
                            Dot<T, MemorySpace, Pieces>{
                                view_of(a, box), view_of(b, box), pieces},
                            result);
                    }
                    return result;
                }

                template <typename T, typename MemorySpace>
                Real vecdot_impl(const TypedFieldBase<T, MemorySpace> & a,
                                 const TypedFieldBase<T, MemorySpace> & b) {
                    check_alike("vecdot", a, b);
                    const Box box{box_of("vecdot", a)};
                    return on_device_of(a,
                                        [&]() { return dot(a, b, box); });
                }

                template <typename T, typename MemorySpace>
                Real norm_sq_impl(const TypedFieldBase<T, MemorySpace> & x) {
                    const Box box{box_of("norm_sq", x)};
                    return on_device_of(x,
                                        [&]() { return dot(x, x, box); });
                }

                template <typename T, typename MemorySpace>
                Real
                axpy_norm_sq_impl(T alpha,
                                  const TypedFieldBase<T, MemorySpace> & x,
                                  TypedFieldBase<T, MemorySpace> & y) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    check_alike("axpy_norm_sq", x, y);
                    const Box box{box_of("axpy_norm_sq", x)};
                    const Pieces pieces{pieces_of<Execution>(box.size())};
                    return on_device_of(x, [&]() {
                        Real result{0};
                        if constexpr (is_device_space_v<MemorySpace>) {
                            Kokkos::parallel_reduce(
                                "muGrid::axpy_norm_sq",
                                Flat<Execution>(0, box.has_ghosts
                                                       ? box.nb_pixels
                                                       : box.size()),
                                PixelAxpyNormSq<T, MemorySpace>{
                                    alpha, view_of(x, box), view_of(y, box),
                                    box.n[0], box.n[1], box.nb_pixels,
                                    box.has_ghosts ? box.nb_dof : Index_t{1},
                                    box.lo[0], box.lo[1],
                                    box.lo[2], box.hi[0], box.hi[1],
                                    box.hi[2], not box.has_ghosts},
                                result);
                        } else {
                            // Two passes: the update reaches the ghosts and
                            // the sum does not, and the two loops vectorise
                            // while the fused one does not.
                            Kokkos::parallel_for(
                                "muGrid::axpy",
                                Flat<Execution>(0, pieces.count()),
                                Axpy<T, MemorySpace>{alpha, view_of(x, box),
                                                     view_of(y, box),
                                                     pieces});
                            const auto & updated{y};
                            result = dot(updated, updated, box);
                        }
                        return result;
                    });
                }

                template <typename T, typename MemorySpace>
                std::array<Real, 3> pipelined_cg_dots_impl(
                    const TypedFieldBase<T, MemorySpace> & r,
                    const TypedFieldBase<T, MemorySpace> & u,
                    const TypedFieldBase<T, MemorySpace> & w) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    check_alike("pipelined_cg_dots", r, u);
                    check_alike("pipelined_cg_dots", r, w);
                    const Box box{box_of("pipelined_cg_dots", r)};
                    return on_device_of(r, [&]() {
                        Three sums{};
                        if constexpr (is_device_space_v<MemorySpace>) {
                            const Pixels pixels{pixels_of(box)};
                            Kokkos::parallel_reduce(
                                "muGrid::pipelined_cg_dots",
                                Flat<Execution>(0, pixels.count()),
                                PixelThreeDots<T, MemorySpace>{
                                    view_of(r, box), view_of(u, box),
                                    view_of(w, box), pixels},
                                sums);
                        } else {
                            const LinePieces lines{lines_of<Execution>(box)};
                            Kokkos::parallel_reduce(
                                "muGrid::pipelined_cg_dots",
                                Flat<Execution>(0, lines.count()),
                                ThreeDots<T, MemorySpace>{
                                    view_of(r, box), view_of(u, box),
                                    view_of(w, box), lines},
                                sums);
                        }
                        return std::array<Real, 3>{sums.ru, sums.wu,
                                                   sums.rr};
                    });
                }

#else  // MUGRID_WITH_KOKKOS

                //! Throws: muGrid was built without Kokkos
                template <typename... Args>
                void axpy_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void scal_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void axpby_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void copy_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                Real vecdot_impl(Args &&...) {
                    ensure_initialized();
                    return 0;
                }
                template <typename... Args>
                Real norm_sq_impl(Args &&...) {
                    ensure_initialized();
                    return 0;
                }
                template <typename... Args>
                Real axpy_norm_sq_impl(Args &&...) {
                    ensure_initialized();
                    return 0;
                }
                template <typename... Args>
                std::array<Real, 3> pipelined_cg_dots_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }

#endif  // MUGRID_WITH_KOKKOS
            }  // namespace

            /* ------------------------------------------------------------ */
#define MUGRID_KOKKOS_LINALG(T, SPACE)                                         \
    void axpy(T alpha, const TypedFieldBase<T, SPACE> & x,                     \
              TypedFieldBase<T, SPACE> & y) {                                  \
        axpy_impl(alpha, x, y);                                                \
    }                                                                          \
    void scal(T alpha, TypedFieldBase<T, SPACE> & x) { scal_impl(alpha, x); }  \
    void axpby(T alpha, const TypedFieldBase<T, SPACE> & x, T beta,            \
               TypedFieldBase<T, SPACE> & y) {                                 \
        axpby_impl(alpha, x, beta, y);                                         \
    }                                                                          \
    void copy(const TypedFieldBase<T, SPACE> & src,                            \
              TypedFieldBase<T, SPACE> & dst) {                                \
        copy_impl(src, dst);                                                   \
    }                                                                          \
    Real vecdot(const TypedFieldBase<T, SPACE> & a,                            \
                const TypedFieldBase<T, SPACE> & b) {                          \
        return vecdot_impl(a, b);                                              \
    }                                                                          \
    Real norm_sq(const TypedFieldBase<T, SPACE> & x) {                         \
        return norm_sq_impl(x);                                                \
    }                                                                          \
    Real axpy_norm_sq(T alpha, const TypedFieldBase<T, SPACE> & x,             \
                      TypedFieldBase<T, SPACE> & y) {                          \
        return axpy_norm_sq_impl(alpha, x, y);                                 \
    }                                                                          \
    std::array<Real, 3> pipelined_cg_dots(                                     \
        const TypedFieldBase<T, SPACE> & r,                                    \
        const TypedFieldBase<T, SPACE> & u,                                    \
        const TypedFieldBase<T, SPACE> & w) {                                  \
        return pipelined_cg_dots_impl(r, u, w);                                \
    }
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
