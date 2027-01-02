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

                /*
                 * Entry i of what these loops write depends on entry i of
                 * what they read only, so they may be vectorised even when
                 * an output is one of the inputs.
                 */
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__) ||               \
    defined(__NVCOMPILER)
#define MUGRID_INDEPENDENT_ENTRIES
#elif defined(__clang__)
#define MUGRID_INDEPENDENT_ENTRIES                                             \
    _Pragma("clang loop vectorize(enable) interleave(enable)")
#elif defined(__GNUC__)
#define MUGRID_INDEPENDENT_ENTRIES _Pragma("GCC ivdep")
#else
#define MUGRID_INDEPENDENT_ENTRIES
#endif

                /**
                 * What a kernel computes with for entries of type T, and
                 * what it adds them up in. `std::complex` has no operators
                 * for device code; `Kokkos::complex` has the same layout.
                 */
                template <typename T>
                struct Scalar {
                    using value = T;
                    using sum = Real;
                    //! conj(a) b, in double
                    KOKKOS_INLINE_FUNCTION static sum product(const T a,
                                                              const T b) {
                        return static_cast<Real>(a) * static_cast<Real>(b);
                    }
                    //! |a|^2, in double
                    KOKKOS_INLINE_FUNCTION static Real square(const T a) {
                        return product(a, a);
                    }
                };

                template <typename T>
                struct Scalar<Kokkos::complex<T>> {
                    using value = Kokkos::complex<T>;
                    using sum = Kokkos::complex<Real>;
                    KOKKOS_INLINE_FUNCTION static sum product(const value a,
                                                              const value b) {
                        const Real ar{a.real()}, ai{a.imag()};
                        const Real br{b.real()}, bi{b.imag()};
                        return sum{ar * br + ai * bi, ar * bi - ai * br};
                    }
                    KOKKOS_INLINE_FUNCTION static Real square(const value a) {
                        const Real re{a.real()}, im{a.imag()};
                        return re * re + im * im;
                    }
                };

                template <typename T>
                struct Scalar<std::complex<T>> : Scalar<Kokkos::complex<T>> {};

                template <typename T>
                using value_t = typename Scalar<T>::value;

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

                //! a . b over `n` contiguous real entries, in double
                template <typename T>
                KOKKOS_INLINE_FUNCTION Real dot_run(const T * a, const T * b,
                                                    const Index_t n) {
                    Index_t i{0};
                    Real s0{0}, s1{0}, s2{0}, s3{0};
                    for (; i + 4 <= n; i += 4) {
                        s0 += Scalar<T>::product(a[i], b[i]);
                        s1 += Scalar<T>::product(a[i + 1], b[i + 1]);
                        s2 += Scalar<T>::product(a[i + 2], b[i + 2]);
                        s3 += Scalar<T>::product(a[i + 3], b[i + 3]);
                    }
                    for (; i < n; ++i) {
                        s0 += Scalar<T>::product(a[i], b[i]);
                    }
                    return (s0 + s1) + (s2 + s3);
                }

                //! conj(a) . b over `n` contiguous complex entries
                template <typename T>
                KOKKOS_INLINE_FUNCTION Kokkos::complex<Real>
                dot_run(const Kokkos::complex<T> * a,
                        const Kokkos::complex<T> * b, const Index_t n) {
                    // the real part is the product of the real and
                    // imaginary parts as if they were entries
                    const T * ra{reinterpret_cast<const T *>(a)};
                    const T * rb{reinterpret_cast<const T *>(b)};
                    Index_t i{0};
                    Real im0{0}, im1{0}, im2{0}, im3{0};
                    for (; i + 2 <= n; i += 2) {
                        const Index_t j{2 * i};
                        im0 += Scalar<T>::product(ra[j], rb[j + 1]);
                        im1 += Scalar<T>::product(ra[j + 1], rb[j]);
                        im2 += Scalar<T>::product(ra[j + 2], rb[j + 3]);
                        im3 += Scalar<T>::product(ra[j + 3], rb[j + 2]);
                    }
                    for (; i < n; ++i) {
                        im0 += Scalar<T>::product(ra[2 * i], rb[2 * i + 1]);
                        im1 += Scalar<T>::product(ra[2 * i + 1], rb[2 * i]);
                    }
                    return Kokkos::complex<Real>{dot_run(ra, rb, 2 * n),
                                                 (im0 + im2) - (im1 + im3)};
                }

                //! |x|^2 over `n` contiguous entries
                template <typename T>
                KOKKOS_INLINE_FUNCTION Real square_run(const T * x,
                                                       const Index_t n) {
                    return dot_run(x, x, n);
                }
                template <typename T>
                KOKKOS_INLINE_FUNCTION Real
                square_run(const Kokkos::complex<T> * x, const Index_t n) {
                    const T * parts{reinterpret_cast<const T *>(x)};
                    return dot_run(parts, parts, 2 * n);
                }

                //! conj(a) . b over the entries that `Ranges` lists
                template <typename T, typename MemorySpace, typename Ranges>
                struct Dot {
                    Unmanaged<const T, MemorySpace> a, b;
                    Ranges pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece,
                               typename Scalar<T>::sum & sum) const {
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        sum += dot_run(a.data() + i, b.data() + i, end - i);
                    }
                };

                //! |x|^2 over the entries that `Ranges` lists
                template <typename T, typename MemorySpace, typename Ranges>
                struct NormSq {
                    Unmanaged<const T, MemorySpace> x;
                    Ranges pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece, Real & sum) const {
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        sum += square_run(x.data() + i, end - i);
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

                //! conj(a) . b without ghosts on a device, in double
                template <typename T, typename MemorySpace>
                struct PixelDot {
                    Unmanaged<const T, MemorySpace> a, b;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel,
                               typename Scalar<T>::sum & sum) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            sum += Scalar<T>::product(a.data()[i],
                                                      b.data()[i]);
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
                            sum += Scalar<T>::square(x.data()[i]);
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
                            own += Scalar<T>::square(value);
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

                /* ------- operations outside of conjugate gradients ------ */

                /**
                 * Calls `op(i)` for the entries, or pixels, of `pieces`:
                 * an operation that treats each by itself.
                 */
                template <typename Op, typename MemorySpace>
                struct Each {
                    Op op;
                    Pieces pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece) const {
                        const Op entry{op};
                        const Index_t begin{
                            pieces.template begin<MemorySpace>(piece)};
                        const Index_t end{
                            pieces.template end<MemorySpace>(piece)};
                        MUGRID_INDEPENDENT_ENTRIES
                        for (Index_t i = begin; i < end; ++i) {
                            entry(i);
                        }
                    }
                };

                //! x *= alpha with a factor per entry
                template <typename T, typename Factor>
                struct ScalEntry {
                    const Factor * alpha;
                    T * x;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const { x[i] *= alpha[i]; }
                };

                //! x *= alpha with the same `block` factors per component
                template <typename T, typename Factor>
                struct ScalBlocks {
                    const Factor * alpha;
                    T * x;
                    Index_t block;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        x[i] *= alpha[i % block];
                    }
                };

                /**
                 * out = a x b. The three components of a vector are
                 * `stride` entries apart.
                 */
                template <typename T>
                struct Cross {
                    const T * a;
                    const T * b;
                    T * out;
                    Index_t stride;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        const Index_t j{i + stride}, k{i + 2 * stride};
                        const T a0{a[i]}, a1{a[j]}, a2{a[k]};
                        const T b0{b[i]}, b1{b[j]}, b2{b[k]};
                        out[i] = a1 * b2 - a2 * b1;
                        out[j] = a2 * b0 - a0 * b2;
                        out[k] = a0 * b1 - a1 * b0;
                    }
                };

                //! out -= k (invk . N), formed in double
                template <typename T>
                struct LerayProject {
                    const T * k;
                    const T * invk;
                    const Kokkos::complex<T> * N;
                    Kokkos::complex<T> * out;
                    Index_t stride;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel) const {
                        Real re{0}, im{0};
                        for (int c{0}; c < 3; ++c) {
                            const Index_t i{pixel + c * stride};
                            const Real factor{static_cast<Real>(invk[i])};
                            const Kokkos::complex<T> value{N[i]};
                            re += factor * static_cast<Real>(value.real());
                            im += factor * static_cast<Real>(value.imag());
                        }
                        for (int c{0}; c < 3; ++c) {
                            const Index_t i{pixel + c * stride};
                            const Real factor{static_cast<Real>(k[i])};
                            const Kokkos::complex<T> value{out[i]};
                            out[i] = Kokkos::complex<T>{
                                static_cast<T>(
                                    static_cast<Real>(value.real()) -
                                    factor * re),
                                static_cast<T>(
                                    static_cast<Real>(value.imag()) -
                                    factor * im)};
                        }
                    }
                };

                //! A bound: the same for all entries, or a field of them
                template <typename T>
                struct SameBound {
                    T value;
                    KOKKOS_INLINE_FUNCTION T operator[](const Index_t) const {
                        return value;
                    }
                };

                //! out = min(max(x + alpha d, lower), upper)
                template <typename T, typename Bound>
                struct AxpyClip {
                    T alpha;
                    const T * d;
                    const T * x;
                    Bound lower, upper;
                    T * out;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        const T low{lower[i]}, high{upper[i]};
                        const T value{x[i] + alpha * d[i]};
                        const T raised{value < low ? low : value};
                        out[i] = raised > high ? high : raised;
                    }
                };

                /**
                 * out = v, and 0 where x is on a bound and the gradient
                 * pushes it outwards. The conditions are combined without
                 * branches, which lets the host vectorise the loop.
                 */
                template <typename T, typename Bound>
                struct MaskBoundActive {
                    const T * gradient;
                    const T * x;
                    Bound lower, upper;
                    T tolerance;
                    const T * v;
                    T * out;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        const T x_i{x[i]}, g_i{gradient[i]}, v_i{v[i]};
                        const int on_lower{x_i <= lower[i] + tolerance};
                        const int on_upper{x_i >= upper[i] - tolerance};
                        const int down{g_i >= T(0)};
                        const int up{g_i <= T(0)};
                        const int active{(on_lower & down) | (on_upper & up)};
                        out[i] = active ? T(0) : v_i;
                    }
                };

                //! y += alpha mask x
                template <typename T>
                struct MaskedAxpy {
                    T alpha;
                    const T * mask;
                    const T * x;
                    T * y;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        y[i] += alpha * mask[i] * x[i];
                    }
                };

                //! d = mask = 0 where x is free, on a bound and d points out
                template <typename T, typename Bound, typename MemorySpace>
                struct BlockOutward {
                    const T * x;
                    Bound lower, upper;
                    T tolerance;
                    T * d;
                    T * mask;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t i) const {
                        const T x_i{x[i]}, d_i{d[i]}, m_i{mask[i]};
                        const int is_free{m_i != T(0)};
                        const int on_lower{x_i <= lower[i] + tolerance};
                        const int on_upper{x_i >= upper[i] - tolerance};
                        const int down{d_i < T(0)};
                        const int up{d_i > T(0)};
                        const int blocked{
                            is_free & ((on_lower & down) | (on_upper & up))};
                        if constexpr (is_device_space_v<MemorySpace>) {
                            // few are: what does not change is not written
                            if (blocked) {
                                d[i] = mask[i] = T(0);
                            }
                        } else {
                            d[i] = blocked ? T(0) : d_i;
                            mask[i] = blocked ? T(0) : m_i;
                        }
                    }
                };

                //! The larger of the two, and NaN if either is: a plain
                //! comparison would drop a NaN `value`
                KOKKOS_INLINE_FUNCTION Real max_or_nan(const Real largest,
                                                       const Real value) {
                    return (value > largest || value != value) ? value
                                                               : largest;
                }

                /**
                 * max |x| on the host, in 64 bytes of independent lanes
                 * that stay apart until the end: with ghosts a piece is one
                 * line of the grid, too short to put lanes together after
                 * each. A maximum over vector registers keeps or drops a
                 * NaN depending on where it is; the sum of the magnitudes
                 * is NaN exactly if one of them is.
                 */
                template <typename T>
                struct MaxLanes {
                    static constexpr int NB{64 / sizeof(T)};
                    T largest[NB], sum[NB];
                    KOKKOS_INLINE_FUNCTION MaxLanes() {
                        for (int lane{0}; lane < NB; ++lane) {
                            largest[lane] = sum[lane] = 0;
                        }
                    }
                    //! Take the magnitudes of `n` entries in turn
                    void add(const T * x, const Index_t n) {
                        // Eigen, as the compiler does not find vector
                        // instructions for a maximum
                        using Lanes = Eigen::Array<T, NB, 1>;
                        Lanes so_far{Eigen::Map<const Lanes>(largest)};
                        Lanes total{Eigen::Map<const Lanes>(sum)};
                        Index_t i{0};
                        for (; i + NB <= n; i += NB) {
                            const Eigen::Map<const Lanes> values(x + i);
                            so_far = so_far.max(values.abs());
                            total += values.abs();
                        }
                        Eigen::Map<Lanes>{largest} = so_far;
                        Eigen::Map<Lanes>{sum} = total;
                        for (int lane{0}; i < n; ++i, ++lane) {
                            const T magnitude{std::abs(x[i])};
                            largest[lane] = magnitude > largest[lane]
                                                ? magnitude
                                                : largest[lane];
                            sum[lane] += magnitude;
                        }
                    }
                    KOKKOS_INLINE_FUNCTION MaxLanes &
                    operator+=(const MaxLanes & other) {
                        for (int lane = 0; lane < NB; ++lane) {
                            largest[lane] =
                                other.largest[lane] > largest[lane]
                                    ? other.largest[lane]
                                    : largest[lane];
                            sum[lane] += other.sum[lane];
                        }
                        return *this;
                    }
                    Real result() const {
                        Real result{0};
                        for (int lane{0}; lane < NB; ++lane) {
                            result = max_or_nan(result,
                                                sum[lane] != sum[lane]
                                                    ? sum[lane]
                                                    : largest[lane]);
                        }
                        return result;
                    }
                };

                template <typename T, typename Ranges>
                struct MaxAbs {
                    using value_type = MaxLanes<T>;
                    const T * x;
                    Ranges pieces;
                    void operator()(const Index_t piece,
                                    MaxLanes<T> & lanes) const {
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        lanes.add(x + i, end - i);
                    }
                };

                //! max |x| on a device
                template <typename T>
                struct PixelMaxAbs {
                    using value_type = Real;
                    const T * x;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void init(Real & largest) const {
                        largest = 0;
                    }
                    KOKKOS_INLINE_FUNCTION void join(Real & largest,
                                                     const Real & other) const {
                        largest = max_or_nan(largest, other);
                    }
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Real & result) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            result = max_or_nan(result, Kokkos::fabs(x[i]));
                            i += pixels.nb_pixels;
                        }
                    }
                };

                //! The sums of `masked_pair_dots`
                struct Four {
                    Real msy, mss, myy, sq;
                    KOKKOS_INLINE_FUNCTION Four()
                        : msy{0}, mss{0}, myy{0}, sq{0} {}
                    KOKKOS_INLINE_FUNCTION Four &
                    operator+=(const Four & other) {
                        msy += other.msy;
                        mss += other.mss;
                        myy += other.myy;
                        sq += other.sq;
                        return *this;
                    }
                    //! Add what one entry contributes
                    KOKKOS_INLINE_FUNCTION void
                    add(const Real m, const Real s, const Real y,
                        const Real q) {
                        const Real masked_s{m * s};
                        msy += masked_s * y;
                        mss += masked_s * s;
                        myy += m * y * y;
                        sq += s * q;
                    }
                };

                template <typename T, typename Ranges>
                struct MaskedPairDots {
                    using value_type = Four;
                    const T * mask;
                    const T * s;
                    const T * y;
                    const T * q;
                    Ranges pieces;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t piece, Four & sum) const {
                        Index_t i{}, end{};
                        pieces.range(piece, i, end);
                        // independent partial sums, as for the products
                        constexpr int LANES{8};
                        Real msy[LANES] = {}, mss[LANES] = {};
                        Real myy[LANES] = {}, sq[LANES] = {};
                        for (; i + LANES <= end; i += LANES) {
                            for (int lane = 0; lane < LANES; ++lane) {
                                const Real m_i{
                                    static_cast<Real>(mask[i + lane])};
                                const Real s_i{static_cast<Real>(s[i + lane])};
                                const Real y_i{static_cast<Real>(y[i + lane])};
                                const Real q_i{static_cast<Real>(q[i + lane])};
                                const Real masked_s{m_i * s_i};
                                msy[lane] += masked_s * y_i;
                                mss[lane] += masked_s * s_i;
                                myy[lane] += m_i * y_i * y_i;
                                sq[lane] += s_i * q_i;
                            }
                        }
                        Four own{};
                        for (; i < end; ++i) {
                            own.add(mask[i], s[i], y[i], q[i]);
                        }
                        for (int lane{0}; lane < LANES; ++lane) {
                            own.msy += msy[lane];
                            own.mss += mss[lane];
                            own.myy += myy[lane];
                            own.sq += sq[lane];
                        }
                        sum += own;
                    }
                };

                template <typename T>
                struct PixelMaskedPairDots {
                    using value_type = Four;
                    const T * mask;
                    const T * s;
                    const T * y;
                    const T * q;
                    Pixels pixels;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t pixel, Four & sum) const {
                        Index_t i{pixels.offset(pixel)};
                        for (Index_t dof{0}; dof < pixels.nb_dof; ++dof) {
                            sum.add(mask[i], s[i], y[i], q[i]);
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

                //! The entries of a field as the kernels take them
                template <typename T, typename MemorySpace>
                const value_t<T> *
                data_of(const TypedFieldBase<T, MemorySpace> & field) {
                    return reinterpret_cast<const value_t<T> *>(
                        field.view().data());
                }
                template <typename T, typename MemorySpace>
                value_t<T> * data_of(TypedFieldBase<T, MemorySpace> & field) {
                    return reinterpret_cast<value_t<T> *>(field.view().data());
                }

                template <typename T, typename MemorySpace>
                Unmanaged<const value_t<T>, MemorySpace>
                view_of(const TypedFieldBase<T, MemorySpace> & field,
                        const Box & box) {
                    return Unmanaged<const value_t<T>, MemorySpace>(
                        data_of(field),
                        static_cast<std::size_t>(box.size()));
                }

                template <typename T, typename MemorySpace>
                Unmanaged<value_t<T>, MemorySpace>
                view_of(TypedFieldBase<T, MemorySpace> & field,
                        const Box & box) {
                    return Unmanaged<value_t<T>, MemorySpace>(
                        data_of(field),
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
                            Axpy<value_t<T>, MemorySpace>{value_t<T>(alpha), view_of(x, box),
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
                            Scal<value_t<T>, MemorySpace>{value_t<T>(alpha), view_of(x, box),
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
                            Axpby<value_t<T>, MemorySpace>{value_t<T>(alpha), value_t<T>(beta),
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
                            Copy<value_t<T>, MemorySpace>{view_of(src, box),
                                                 view_of(dst, box), pieces});
                        Execution().fence("muGrid::copy");
                    });
                }

                /**
                 * Sum over the pixels of `box` without ghosts; Kokkos is up.
                 * `pixelwise(pixels)` is the functor for a device and
                 * `piecewise(pieces)` the one for the host.
                 */
                template <typename MemorySpace, typename Sum,
                          typename Pixelwise, typename Piecewise>
                void reduce(const char * name, const Box & box,
                            const Pixelwise & pixelwise,
                            const Piecewise & piecewise, Sum & result) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    if constexpr (is_device_space_v<MemorySpace>) {
                        const Pixels pixels{pixels_of(box)};
                        Kokkos::parallel_reduce(
                            name, Flat<Execution>(0, pixels.count()),
                            pixelwise(pixels), result);
                    } else if (box.has_ghosts) {
                        const LinePieces lines{lines_of<Execution>(box)};
                        Kokkos::parallel_reduce(
                            name, Flat<Execution>(0, lines.count()),
                            piecewise(lines), result);
                    } else {
                        const Pieces pieces{pieces_of<Execution>(box.size())};
                        Kokkos::parallel_reduce(
                            name, Flat<Execution>(0, pieces.count()),
                            piecewise(pieces), result);
                    }
                }

                //! |x|^2 without ghosts; Kokkos is up
                template <typename T, typename MemorySpace>
                Real square(const TypedFieldBase<T, MemorySpace> & x,
                            const Box & box) {
                    using V = value_t<T>;
                    const auto view{view_of(x, box)};
                    Real result{0};
                    reduce<MemorySpace>(
                        "muGrid::norm_sq", box,
                        [&](const Pixels & pixels) {
                            return PixelNormSq<V, MemorySpace>{view, pixels};
                        },
                        [&](const auto & pieces) {
                            return NormSq<V, MemorySpace,
                                          std::decay_t<decltype(pieces)>>{
                                view, pieces};
                        },
                        result);
                    return result;
                }

                template <typename T, typename MemorySpace>
                reduction_result_t<T>
                vecdot_impl(const TypedFieldBase<T, MemorySpace> & a,
                            const TypedFieldBase<T, MemorySpace> & b) {
                    using V = value_t<T>;
                    check_alike("vecdot", a, b);
                    const Box box{box_of("vecdot", a)};
                    return on_device_of(a, [&]() -> reduction_result_t<T> {
                        if (&a == &b) {
                            return square(a, box);
                        }
                        const auto va{view_of(a, box)}, vb{view_of(b, box)};
                        typename Scalar<T>::sum result{0};
                        reduce<MemorySpace>(
                            "muGrid::vecdot", box,
                            [&](const Pixels & pixels) {
                                return PixelDot<V, MemorySpace>{va, vb,
                                                                pixels};
                            },
                            [&](const auto & pieces) {
                                return Dot<V, MemorySpace,
                                           std::decay_t<decltype(pieces)>>{
                                    va, vb, pieces};
                            },
                            result);
                        return result;
                    });
                }

                template <typename T, typename MemorySpace>
                reduction_result_t<T>
                norm_sq_impl(const TypedFieldBase<T, MemorySpace> & x) {
                    const Box box{box_of("norm_sq", x)};
                    return on_device_of(x, [&]() { return square(x, box); });
                }

                template <typename T, typename MemorySpace>
                reduction_result_t<T>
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
                                PixelAxpyNormSq<value_t<T>, MemorySpace>{
                                    value_t<T>(alpha), view_of(x, box), view_of(y, box),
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
                                Axpy<value_t<T>, MemorySpace>{value_t<T>(alpha), view_of(x, box),
                                                     view_of(y, box),
                                                     pieces});
                            const auto & updated{y};
                            result = square(updated, box);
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

                /* ------- operations outside of conjugate gradients ------ */

                //! Run `op` for `size` entries or pixels of `field`'s space
                template <typename T, typename MemorySpace, typename Op>
                void for_each(const char * name,
                              const TypedFieldBase<T, MemorySpace> & field,
                              const Index_t size, const Op & op) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    const Pieces pieces{pieces_of<Execution>(size)};
                    on_device_of(field, [&]() {
                        Kokkos::parallel_for(
                            name, Flat<Execution>(0, pieces.count()),
                            Each<Op, MemorySpace>{op, pieces});
                        Execution().fence(name);
                    });
                }

                template <typename T, typename MemorySpace>
                void scal_field_impl(
                    const TypedFieldBase<real_of_t<T>, MemorySpace> & alpha,
                    TypedFieldBase<T, MemorySpace> & x) {
                    using Op = ScalEntry<value_t<T>, real_of_t<T>>;
                    const Box box{box_of("scal", x)};
                    const auto * factors{data_of(alpha)};
                    auto * values{data_of(x)};
                    if (alpha.get_nb_components() == x.get_nb_components()) {
                        for_each("muGrid::scal_field", x, box.size(),
                                 Op{factors, values});
                        return;
                    }
                    // the same factors for the block of each component
                    const Index_t block{box.nb_pixels * x.get_nb_sub_pts()};
                    if constexpr (is_device_space_v<MemorySpace>) {
                        // a single launch
                        for_each("muGrid::scal_field", x, box.size(),
                                 ScalBlocks<value_t<T>, real_of_t<T>>{
                                     factors, values, block});
                    } else {
                        // a loop without a remainder is vectorised
                        for (Index_t c{0}; c < x.get_nb_components(); ++c) {
                            for_each("muGrid::scal_field", x, block,
                                     Op{factors, values + c * block});
                        }
                    }
                }

                template <typename T, typename MemorySpace>
                void cross_impl(const TypedFieldBase<T, MemorySpace> & a,
                                const TypedFieldBase<T, MemorySpace> & b,
                                TypedFieldBase<T, MemorySpace> & out) {
                    const Box box{box_of("cross", a)};
                    const Index_t block{box.nb_pixels * a.get_nb_sub_pts()};
                    for_each("muGrid::cross", a, block,
                             Cross<value_t<T>>{data_of(a), data_of(b),
                                               data_of(out), block});
                }

                template <typename T, typename MemorySpace>
                void leray_project_impl(
                    const TypedFieldBase<T, MemorySpace> & k,
                    const TypedFieldBase<T, MemorySpace> & invk,
                    const TypedFieldBase<std::complex<T>, MemorySpace> & N,
                    TypedFieldBase<std::complex<T>, MemorySpace> & out) {
                    const Box box{box_of("leray_project", out)};
                    const Index_t block{box.nb_pixels * out.get_nb_sub_pts()};
                    for_each("muGrid::leray_project", out, block,
                             LerayProject<T>{data_of(k), data_of(invk),
                                             data_of(N), data_of(out), block});
                }

                //! The bounds of an operation as its functor takes them
                template <typename T>
                SameBound<T> bound_of(const char *, const Field &,
                                      const T value) {
                    return SameBound<T>{value};
                }
                template <typename T, typename MemorySpace>
                const T *
                bound_of(const char * name, const Field & like,
                         const TypedFieldBase<T, MemorySpace> & field) {
                    check_alike(name, like, field);
                    return data_of(field);
                }

                template <typename T, typename MemorySpace, typename Bound>
                void axpy_clip_impl(T alpha,
                                    const TypedFieldBase<T, MemorySpace> & d,
                                    const TypedFieldBase<T, MemorySpace> & x,
                                    const Bound & lower, const Bound & upper,
                                    TypedFieldBase<T, MemorySpace> & out) {
                    check_alike("axpy_clip", x, d);
                    check_alike("axpy_clip", x, out);
                    const Box box{box_of("axpy_clip", x)};
                    const auto low{bound_of("axpy_clip", x, lower)};
                    const auto high{bound_of("axpy_clip", x, upper)};
                    for_each("muGrid::axpy_clip", x, box.size(),
                             AxpyClip<T, std::remove_const_t<decltype(low)>>{
                                 alpha, data_of(d), data_of(x), low, high,
                                 data_of(out)});
                }

                template <typename T, typename MemorySpace, typename Bound>
                void mask_bound_active_impl(
                    const TypedFieldBase<T, MemorySpace> & gradient,
                    const TypedFieldBase<T, MemorySpace> & x,
                    const Bound & lower, const Bound & upper,
                    const TypedFieldBase<T, MemorySpace> & v,
                    TypedFieldBase<T, MemorySpace> & out) {
                    constexpr auto name{"mask_bound_active"};
                    check_alike(name, x, gradient);
                    check_alike(name, x, v);
                    check_alike(name, x, out);
                    const Box box{box_of(name, x)};
                    const auto low{bound_of(name, x, lower)};
                    const auto high{bound_of(name, x, upper)};
                    for_each(
                        "muGrid::mask_bound_active", x, box.size(),
                        MaskBoundActive<T,
                                        std::remove_const_t<decltype(low)>>{
                            data_of(gradient), data_of(x), low, high,
                            static_cast<T>(muGrid::linalg::BOUND_TOLERANCE),
                            data_of(v), data_of(out)});
                }

                template <typename T, typename MemorySpace>
                void
                masked_axpy_impl(T alpha,
                                 const TypedFieldBase<T, MemorySpace> & mask,
                                 const TypedFieldBase<T, MemorySpace> & x,
                                 TypedFieldBase<T, MemorySpace> & y) {
                    check_alike("masked_axpy", y, mask);
                    check_alike("masked_axpy", y, x);
                    const Box box{box_of("masked_axpy", y)};
                    for_each("muGrid::masked_axpy", y, box.size(),
                             MaskedAxpy<T>{alpha, data_of(mask), data_of(x),
                                           data_of(y)});
                }

                template <typename T, typename MemorySpace, typename Bound>
                void
                block_outward_impl(const TypedFieldBase<T, MemorySpace> & x,
                                   const Bound & lower, const Bound & upper,
                                   TypedFieldBase<T, MemorySpace> & d,
                                   TypedFieldBase<T, MemorySpace> & mask) {
                    check_alike("block_outward", x, d);
                    check_alike("block_outward", x, mask);
                    const Box box{box_of("block_outward", x)};
                    const auto low{bound_of("block_outward", x, lower)};
                    const auto high{bound_of("block_outward", x, upper)};
                    for_each(
                        "muGrid::block_outward", x, box.size(),
                        BlockOutward<T, std::remove_const_t<decltype(low)>,
                                     MemorySpace>{
                            data_of(x), low, high,
                            static_cast<T>(muGrid::linalg::BOUND_TOLERANCE),
                            data_of(d), data_of(mask)});
                }

                template <typename T, typename MemorySpace>
                Real norm_inf_impl(const TypedFieldBase<T, MemorySpace> & x) {
                    const Box box{box_of("norm_inf", x)};
                    return on_device_of(x, [&]() {
                        const T * values{data_of(x)};
                        std::conditional_t<is_device_space_v<MemorySpace>,
                                           Real, MaxLanes<T>>
                            result{};
                        reduce<MemorySpace>(
                            "muGrid::norm_inf", box,
                            [&](const Pixels & pixels) {
                                return PixelMaxAbs<T>{values, pixels};
                            },
                            [&](const auto & pieces) {
                                return MaxAbs<T,
                                              std::decay_t<decltype(pieces)>>{
                                    values, pieces};
                            },
                            result);
                        if constexpr (is_device_space_v<MemorySpace>) {
                            return result;
                        } else {
                            return result.result();
                        }
                    });
                }

                template <typename T, typename MemorySpace>
                std::array<Real, 4> masked_pair_dots_impl(
                    const TypedFieldBase<T, MemorySpace> & mask,
                    const TypedFieldBase<T, MemorySpace> & s,
                    const TypedFieldBase<T, MemorySpace> & y,
                    const TypedFieldBase<T, MemorySpace> & q) {
                    for (const auto * other : {&s, &y, &q}) {
                        check_alike("masked_pair_dots", mask, *other);
                    }
                    const Box box{box_of("masked_pair_dots", mask)};
                    return on_device_of(mask, [&]() {
                        Four sums{};
                        reduce<MemorySpace>(
                            "muGrid::masked_pair_dots", box,
                            [&](const Pixels & pixels) {
                                return PixelMaskedPairDots<T>{
                                    data_of(mask), data_of(s), data_of(y),
                                    data_of(q), pixels};
                            },
                            [&](const auto & pieces) {
                                return MaskedPairDots<
                                    T, std::decay_t<decltype(pieces)>>{
                                    data_of(mask), data_of(s), data_of(y),
                                    data_of(q), pieces};
                            },
                            sums);
                        return std::array<Real, 4>{sums.msy, sums.mss,
                                                   sums.myy, sums.sq};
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
                void scal_field_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void cross_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void leray_project_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void axpy_clip_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void mask_bound_active_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void masked_axpy_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void block_outward_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                Real vecdot_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }
                template <typename... Args>
                Real norm_sq_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }
                template <typename... Args>
                Real axpy_norm_sq_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }
                template <typename... Args>
                Real norm_inf_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }
                template <typename... Args>
                std::array<Real, 3> pipelined_cg_dots_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }
                template <typename... Args>
                std::array<Real, 4> masked_pair_dots_impl(Args &&...) {
                    ensure_initialized();
                    return {};
                }

#endif  // MUGRID_WITH_KOKKOS
            }  // namespace

            /* ------------------------------------------------------------ */
#define MUGRID_KOKKOS_LINALG_ALL(T, SPACE)                                     \
    void axpy(T alpha, const TypedFieldBase<T, SPACE> & x,                     \
        TypedFieldBase<T, SPACE> & y) {                                        \
        axpy_impl(alpha, x, y);                                                \
    }                                                                          \
    void scal(T alpha, TypedFieldBase<T, SPACE> & x) {                         \
        scal_impl(alpha, x);                                                   \
    }                                                                          \
    void axpby(T alpha, const TypedFieldBase<T, SPACE> & x, T beta,            \
        TypedFieldBase<T, SPACE> & y) {                                        \
        axpby_impl(alpha, x, beta, y);                                         \
    }                                                                          \
    void copy(const TypedFieldBase<T, SPACE> & src,                            \
        TypedFieldBase<T, SPACE> & dst) {                                      \
        copy_impl(src, dst);                                                   \
    }                                                                          \
    reduction_result_t<T> vecdot(const TypedFieldBase<T, SPACE> & a,           \
        const TypedFieldBase<T, SPACE> & b) {                                  \
        return vecdot_impl(a, b);                                              \
    }                                                                          \
    reduction_result_t<T> norm_sq(const TypedFieldBase<T, SPACE> & x) {        \
        return norm_sq_impl(x);                                                \
    }                                                                          \
    reduction_result_t<T> axpy_norm_sq(T alpha,                                \
        const TypedFieldBase<T, SPACE> & x, TypedFieldBase<T, SPACE> & y) {    \
        return axpy_norm_sq_impl(alpha, x, y);                                 \
    }                                                                          \
    void scal_field(const TypedFieldBase<real_of_t<T>, SPACE> & alpha,         \
        TypedFieldBase<T, SPACE> & x) {                                        \
        scal_field_impl(alpha, x);                                             \
    }                                                                          \
    void cross(const TypedFieldBase<T, SPACE> & a,                             \
        const TypedFieldBase<T, SPACE> & b,                                    \
        TypedFieldBase<T, SPACE> & out) {                                      \
        cross_impl(a, b, out);                                                 \
    }
#define MUGRID_KOKKOS_LINALG_REAL(T, SPACE)                                    \
    std::array<Real, 3> pipelined_cg_dots(                                     \
        const TypedFieldBase<T, SPACE> & r,                                    \
        const TypedFieldBase<T, SPACE> & u,                                    \
        const TypedFieldBase<T, SPACE> & w) {                                  \
        return pipelined_cg_dots_impl(r, u, w);                                \
    }                                                                          \
    void leray_project(const TypedFieldBase<T, SPACE> & k,                     \
        const TypedFieldBase<T, SPACE> & invk,                                 \
        const TypedFieldBase<std::complex<T>, SPACE> & N,                      \
        TypedFieldBase<std::complex<T>, SPACE> & out) {                        \
        leray_project_impl(k, invk, N, out);                                   \
    }                                                                          \
    Real norm_inf(const TypedFieldBase<T, SPACE> & x) {                        \
        return norm_inf_impl(x);                                               \
    }                                                                          \
    void axpy_clip(T alpha, const TypedFieldBase<T, SPACE> & d,                \
        const TypedFieldBase<T, SPACE> & x, T lower, T upper,                  \
        TypedFieldBase<T, SPACE> & out) {                                      \
        axpy_clip_impl(alpha, d, x, lower, upper, out);                        \
    }                                                                          \
    void axpy_clip(T alpha, const TypedFieldBase<T, SPACE> & d,                \
        const TypedFieldBase<T, SPACE> & x,                                    \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        TypedFieldBase<T, SPACE> & out) {                                      \
        axpy_clip_impl(alpha, d, x, lower, upper, out);                        \
    }                                                                          \
    void mask_bound_active(const TypedFieldBase<T, SPACE> & gradient,          \
        const TypedFieldBase<T, SPACE> & x, T lower, T upper,                  \
        const TypedFieldBase<T, SPACE> & v,                                    \
        TypedFieldBase<T, SPACE> & out) {                                      \
        mask_bound_active_impl(gradient, x, lower, upper, v, out);             \
    }                                                                          \
    void mask_bound_active(const TypedFieldBase<T, SPACE> & gradient,          \
        const TypedFieldBase<T, SPACE> & x,                                    \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        const TypedFieldBase<T, SPACE> & v,                                    \
        TypedFieldBase<T, SPACE> & out) {                                      \
        mask_bound_active_impl(gradient, x, lower, upper, v, out);             \
    }                                                                          \
    void masked_axpy(T alpha, const TypedFieldBase<T, SPACE> & mask,           \
        const TypedFieldBase<T, SPACE> & x, TypedFieldBase<T, SPACE> & y) {    \
        masked_axpy_impl(alpha, mask, x, y);                                   \
    }                                                                          \
    std::array<Real, 4> masked_pair_dots(                                      \
        const TypedFieldBase<T, SPACE> & mask,                                 \
        const TypedFieldBase<T, SPACE> & s,                                    \
        const TypedFieldBase<T, SPACE> & y,                                    \
        const TypedFieldBase<T, SPACE> & q) {                                  \
        return masked_pair_dots_impl(mask, s, y, q);                           \
    }                                                                          \
    void block_outward(const TypedFieldBase<T, SPACE> & x, T lower, T upper,   \
        TypedFieldBase<T, SPACE> & d, TypedFieldBase<T, SPACE> & mask) {       \
        block_outward_impl(x, lower, upper, d, mask);                          \
    }                                                                          \
    void block_outward(const TypedFieldBase<T, SPACE> & x,                     \
        const TypedFieldBase<T, SPACE> & lower,                                \
        const TypedFieldBase<T, SPACE> & upper,                                \
        TypedFieldBase<T, SPACE> & d, TypedFieldBase<T, SPACE> & mask) {       \
        block_outward_impl(x, lower, upper, d, mask);                          \
    }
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
