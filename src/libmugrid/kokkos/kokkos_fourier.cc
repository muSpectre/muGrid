/**
 * @file   kokkos_fourier.cc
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

#include "kokkos/kokkos_fourier.hh"

#include "core/exception.hh"
#include "kokkos/kokkos_detail.hh"
#include "kokkos/kokkos_runtime.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <type_traits>

namespace muGrid {
    namespace kokkos {
        namespace linalg {

#ifdef MUGRID_WITH_KOKKOS
            namespace {
                using namespace detail;

                /**
                 * Complex arithmetic on the real and imaginary parts.
                 * Aligned to its size, so that a value moves as one load;
                 * the layout is that of `std::complex`.
                 */
                template <typename T>
                struct alignas(2 * sizeof(T)) Cplx {
                    T re, im;
                };

                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T> cmul(const Cplx<T> a,
                                                         const Cplx<T> b) {
                    return {a.re * b.re - a.im * b.im,
                            a.re * b.im + a.im * b.re};
                }
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T> csub(const Cplx<T> a,
                                                         const Cplx<T> b) {
                    return {a.re - b.re, a.im - b.im};
                }
                //! acc += a b
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION void
                add_product(Cplx<T> & acc, const Cplx<T> a, const Cplx<T> b) {
                    acc.re += a.re * b.re - a.im * b.im;
                    acc.im += a.re * b.im + a.im * b.re;
                }
                //! acc += conj(a) b
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION void
                add_conj_product(Cplx<T> & acc, const Cplx<T> a,
                                 const Cplx<T> b) {
                    acc.re += a.re * b.re + a.im * b.im;
                    acc.im += a.re * b.im - a.im * b.re;
                }
                //! acc -= a b
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION void
                subtract_product(Cplx<T> & acc, const Cplx<T> a,
                                 const Cplx<T> b) {
                    acc.re -= a.re * b.re - a.im * b.im;
                    acc.im -= a.re * b.im + a.im * b.re;
                }

                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION const Cplx<T> *
                in(const std::complex<T> * array) {
                    return reinterpret_cast<const Cplx<T> *>(array);
                }
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T> *
                in(std::complex<T> * array) {
                    return reinterpret_cast<Cplx<T> *>(array);
                }

                //! Kokkos in use where the arrays of MemorySpace are
                template <typename MemorySpace>
                class Use {
                   public:
                    Use() : use{current_device()} {}

                   private:
                    static int current_device() {
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                        if constexpr (is_device_space_v<MemorySpace>) {
                            return gpu_get_device();
                        }
#endif
                        return -1;
                    }
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                    // before `use`: Kokkos leaves its device selected
                    DeviceGuard guard{gpu_get_device()};
#endif
                    ScopedUse use;
                };

                //! Run `functor` for 0 <= i < n; `Traits` go to the policy
                template <typename MemorySpace, typename... Traits,
                          typename Functor>
                void run(const char * name, const Index_t n,
                         const Functor & functor) {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    const Use<MemorySpace> use{};
                    launch_for(
                        name,
                        Kokkos::RangePolicy<Execution,
                                            Kokkos::IndexType<Index_t>,
                                            Traits...>(here<Execution>(), 0, n),
                        functor);
                    fence(here<Execution>(), name);
                }

                //! Keeps arrays that a loop indexes in registers on a device
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define MUGRID_UNROLL _Pragma("unroll")
#else
#define MUGRID_UNROLL
#endif

                /* -------------------------------------------------------- */
                /* Block-Thomas sweep                                       */
                /* -------------------------------------------------------- */

                /**
                 * The sweep for the modes `first` to `first + NB`, which
                 * march the axis together: plane by plane, and the modes of
                 * the group within a plane. On a device a group is one mode
                 * and what it carries from plane to plane stays in
                 * registers. On the host the modes of a group are
                 * neighbours in memory, and what they carry fits the
                 * first-level cache.
                 */
                template <Dim_t Dim, typename T, int NB>
                struct BlockThomas {
                    static constexpr int BLOCK{Dim * Dim};
                    const std::complex<T> * rhs;
                    const std::complex<T> * head;
                    const std::complex<T> * exc;
                    const int * exc_index;
                    const std::complex<T> * A0;
                    const std::complex<T> * A2;
                    std::complex<T> * y;
                    std::complex<T> * out;
                    int nz, nb_modes, nb_head, nb_exc;

                    //! In one piece on a device; an array on the host need
                    //! not be aligned for that
                    KOKKOS_FORCEINLINE_FUNCTION static Cplx<T>
                    load(const std::complex<T> * array, const Index_t i) {
                        if constexpr (NB == 1) {
                            return in(array)[i];
                        } else {
                            const T * parts{
                                reinterpret_cast<const T *>(array + i)};
                            return {parts[0], parts[1]};
                        }
                    }
                    //! The same for what the sweep only reads
                    KOKKOS_FORCEINLINE_FUNCTION static Cplx<T>
                    load_input(const std::complex<T> * array,
                               const Index_t i) {
                        if constexpr (NB == 1) {
                            return load_constant(in(array) + i);
                        } else {
                            return load(array, i);
                        }
                    }
                    KOKKOS_FORCEINLINE_FUNCTION static void
                    store(std::complex<T> * array, const Index_t i,
                          const Cplx<T> value) {
                        if constexpr (NB == 1) {
                            in(array)[i] = value;
                        } else {
                            T * parts{reinterpret_cast<T *>(array + i)};
                            parts[0] = value.re;
                            parts[1] = value.im;
                        }
                    }

                    //! Diagonal inverse of a plane and a mode: from the
                    //! first planes, whose last one holds from there on, or
                    //! from the table of the modes for which it does not
                    KOKKOS_FORCEINLINE_FUNCTION const std::complex<T> *
                    diagonal_inverse(const int plane, const int mode,
                                     const int slot) const {
                        if (slot >= 0) {
                            return exc +
                                   (static_cast<Index_t>(plane) * nb_exc +
                                    slot) *
                                       BLOCK;
                        }
                        const int clamped{plane < nb_head ? plane
                                                          : nb_head - 1};
                        return head +
                               (static_cast<Index_t>(clamped) * nb_modes +
                                mode) *
                                   BLOCK;
                    }
                    KOKKOS_FORCEINLINE_FUNCTION Index_t
                    offset(const int plane, const int mode) const {
                        return (static_cast<Index_t>(plane) * nb_modes +
                                mode) *
                               Dim;
                    }

                    /**
                     * The diagonal inverse of a plane: read at once into
                     * registers on a device, and where it is on the host.
                     */
                    struct Inverse {
                        std::conditional_t<NB == 1, Cplx<T>[BLOCK],
                                           const std::complex<T> *>
                            entries;
                        KOKKOS_FORCEINLINE_FUNCTION void
                        read(const std::complex<T> * from) {
                            if constexpr (NB == 1) {
                                for (int i{0}; i < BLOCK; ++i) {
                                    entries[i] = load_input(from, i);
                                }
                            } else {
                                entries = from;
                            }
                        }
                        KOKKOS_FORCEINLINE_FUNCTION Cplx<T>
                        operator[](const int i) const {
                            if constexpr (NB == 1) {
                                return entries[i];
                            } else {
                                return load(entries, i);
                            }
                        }
                    };

                    //! y_k = rhs_k - A2 Dinv_{k-1} y_{k-1} from plane k on
                    template <int NB_PLANES>
                    KOKKOS_FORCEINLINE_FUNCTION void
                    forward(const int k, const int mode, const int slot,
                            const Cplx<T> (&a2)[BLOCK],
                            Cplx<T> (&previous)[Dim]) const {
                        Cplx<T> value[NB_PLANES][Dim];
                        Inverse dinv[NB_PLANES];
                        MUGRID_UNROLL
                        for (int c = 0; c < NB_PLANES; ++c) {
                            dinv[c].read(
                                diagonal_inverse(k + c - 1, mode, slot));
                            const Index_t at{offset(k + c, mode)};
                            for (int i{0}; i < Dim; ++i) {
                                value[c][i] = load_input(rhs, at + i);
                            }
                        }
                        MUGRID_UNROLL
                        for (int c = 0; c < NB_PLANES; ++c) {
                            Cplx<T> product[Dim];
                            for (int i{0}; i < Dim; ++i) {
                                product[i] = Cplx<T>{0, 0};
                                for (int j{0}; j < Dim; ++j) {
                                    add_product(product[i],
                                                dinv[c][i * Dim + j],
                                                previous[j]);
                                }
                            }
                            const Index_t at{offset(k + c, mode)};
                            for (int i{0}; i < Dim; ++i) {
                                previous[i] = value[c][i];
                                for (int j{0}; j < Dim; ++j) {
                                    subtract_product(previous[i],
                                                     a2[i * Dim + j],
                                                     product[j]);
                                }
                                store(y, at + i, previous[i]);
                            }
                        }
                    }

                    //! out_k = Dinv_k (y_k - A0 out_{k+1}) from plane k down
                    template <int NB_PLANES>
                    KOKKOS_FORCEINLINE_FUNCTION void
                    backward(const int k, const int mode, const int slot,
                             const Cplx<T> (&a0)[BLOCK],
                             Cplx<T> (&previous)[Dim]) const {
                        Cplx<T> value[NB_PLANES][Dim];
                        Inverse dinv[NB_PLANES];
                        MUGRID_UNROLL
                        for (int c = 0; c < NB_PLANES; ++c) {
                            dinv[c].read(diagonal_inverse(k - c, mode, slot));
                            const Index_t at{offset(k - c, mode)};
                            for (int i{0}; i < Dim; ++i) {
                                value[c][i] = load(y, at + i);
                            }
                        }
                        MUGRID_UNROLL
                        for (int c = 0; c < NB_PLANES; ++c) {
                            for (int i{0}; i < Dim; ++i) {
                                for (int j{0}; j < Dim; ++j) {
                                    subtract_product(value[c][i],
                                                     a0[i * Dim + j],
                                                     previous[j]);
                                }
                            }
                            const Index_t at{offset(k - c, mode)};
                            for (int i{0}; i < Dim; ++i) {
                                previous[i] = Cplx<T>{0, 0};
                                for (int j{0}; j < Dim; ++j) {
                                    add_product(previous[i],
                                                dinv[c][i * Dim + j],
                                                value[c][j]);
                                }
                                store(out, at + i, previous[i]);
                            }
                        }
                    }

                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t group) const {
                        // The loads of a plane do not wait for the plane
                        // before. A device takes two planes at a time, so
                        // that their latencies overlap.
                        constexpr int NB_PLANES{NB == 1 ? 2 : 1};
                        const int first{static_cast<int>(group) * NB};
                        // A group of one is known to be one: a loop of
                        // unknown length keeps the arrays below out of the
                        // registers
                        const int nb{NB == 1 || nb_modes - first >= NB
                                         ? NB
                                         : nb_modes - first};
                        Cplx<T> previous[NB][Dim], coupling[NB][BLOCK];
                        int slot[NB];

                        // y_0 = rhs_0
                        for (int m = 0; m < nb; ++m) {
                            slot[m] = exc_index[first + m];
                            for (int i{0}; i < BLOCK; ++i) {
                                coupling[m][i] =
                                    load_input(A2, static_cast<Index_t>(first + m) *
                                                     BLOCK +
                                                 i);
                            }
                            const Index_t at{offset(0, first + m)};
                            for (int i{0}; i < Dim; ++i) {
                                previous[m][i] = load_input(rhs, at + i);
                                store(y, at + i, previous[m][i]);
                            }
                        }
                        int k{1};
                        for (; k + NB_PLANES <= nz; k += NB_PLANES) {
                            for (int m = 0; m < nb; ++m) {
                                forward<NB_PLANES>(k, first + m, slot[m],
                                                   coupling[m], previous[m]);
                            }
                        }
                        if constexpr (NB_PLANES > 1) {
                            for (; k < nz; ++k) {
                                forward<1>(k, first, slot[0], coupling[0],
                                           previous[0]);
                            }
                        }

                        // nothing follows the last plane
                        for (int m = 0; m < nb; ++m) {
                            for (int i{0}; i < BLOCK; ++i) {
                                coupling[m][i] =
                                    load_input(A0, static_cast<Index_t>(first + m) *
                                                     BLOCK +
                                                 i);
                            }
                            for (int i{0}; i < Dim; ++i) {
                                previous[m][i] = Cplx<T>{0, 0};
                            }
                        }
                        k = nz - 1;
                        for (; k + 1 - NB_PLANES >= 0; k -= NB_PLANES) {
                            for (int m = 0; m < nb; ++m) {
                                backward<NB_PLANES>(k, first + m, slot[m],
                                                    coupling[m], previous[m]);
                            }
                        }
                        if constexpr (NB_PLANES > 1) {
                            for (; k >= 0; --k) {
                                backward<1>(k, first, slot[0], coupling[0],
                                            previous[0]);
                            }
                        }
                    }
                };

                int to_int(const char * name, const Index_t value) {
                    if (value > std::numeric_limits<int>::max()) {
                        throw RuntimeError(std::string{name} + ": " +
                                           std::to_string(value) +
                                           " is more than an int holds");
                    }
                    return static_cast<int>(value);
                }

                /* -------------------------------------------------------- */
                /* Inverse symbol of a stencil, evaluated per mode          */
                /* -------------------------------------------------------- */

                //! Accuracy a single-precision attempt must reach, and the
                //! margin on its error estimate; see green_symbol_gpu.cc
                constexpr Real FLOAT_PATH_TOLERANCE{1e-4};
                constexpr Real FLOAT_PATH_SAFETY{2};

                //! exp(-2 pi i f), the phase of a unit offset at frequency f
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T> unit_phase(const T f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                    // exact for the multiples of pi
                    T sine, cosine;
                    if constexpr (std::is_same_v<T, Real32>) {
                        sincospif(T(2) * f, &sine, &cosine);
                    } else {
                        sincospi(T(2) * f, &sine, &cosine);
                    }
                    return {cosine, -sine};
#else
                    const T theta{T(-2) * std::numbers::pi_v<T> * f};
                    return {Kokkos::cos(theta), Kokkos::sin(theta)};
#endif
                }

                //! Phase of the offset d - 1, given that of +1
                template <typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T>
                offset_phase(const Cplx<T> p, const int d) {
                    return d == 0 ? Cplx<T>{p.re, -p.im}
                                  : (d == 1 ? Cplx<T>{T(1), T(0)} : p);
                }

                template <Dim_t Dim, typename T>
                struct Stencil {
                    static constexpr int NB_OFFSETS{Dim == 2 ? 9 : 27};
                    T s[NB_OFFSETS * Dim * Dim];
                };

                /**
                 * Entry `e = (d0, a, b)` of the symbol summed over the
                 * offsets of the axes 1 and 2, which all modes of a line
                 * along axis 0 have in common.
                 */
                template <Dim_t Dim, typename T>
                KOKKOS_FORCEINLINE_FUNCTION Cplx<T>
                line_entry(const Stencil<Dim, T> & stencil, const Cplx<T> p1,
                           const Cplx<T> p2, const int e) {
                    constexpr int BLOCK{Dim * Dim};
                    constexpr int NB_D2{Dim > 2 ? 3 : 1};
                    const int d0{e / BLOCK}, ab{e % BLOCK};
                    Cplx<T> acc{T(0), T(0)};
                    for (int d1{0}; d1 < 3; ++d1) {
                        for (int d2{0}; d2 < NB_D2; ++d2) {
                            Cplx<T> w{offset_phase(p1, d1)};
                            if constexpr (Dim > 2) {
                                w = cmul(w, offset_phase(p2, d2));
                            }
                            const T s{stencil.s[((d0 * 3 + d1) * NB_D2 + d2) *
                                                    BLOCK +
                                                ab]};
                            acc.re += w.re * s;
                            acc.im += w.im * s;
                        }
                    }
                    return acc;
                }

                template <Dim_t Dim, typename T>
                KOKKOS_FORCEINLINE_FUNCTION void
                zero_mode(std::complex<T> * v, const Index_t stride) {
                    T * parts{reinterpret_cast<T *>(v)};
                    for (int a{0}; a < Dim; ++a) {
                        parts[2 * a * stride] = T(0);
                        parts[2 * a * stride + 1] = T(0);
                    }
                }

                /**
                 * v <- normalisation K^-1 v for one mode, in precision C:
                 * K from the sums `P` of its line, its inverse by
                 * cofactors after scaling it by its largest entry (the
                 * determinant would underflow at low frequency).
                 *
                 * With `threshold < 0` the attempt is final: a block that
                 * is singular is taken for the null space and the mode is
                 * zeroed. Otherwise `v` is written, and true returned, only
                 * if the block is positive definite and far enough from
                 * singular for precision C; green_symbol_gpu.cc derives
                 * the test.
                 */
                template <Dim_t Dim, typename C, typename T>
                KOKKOS_INLINE_FUNCTION bool
                finish_mode(std::complex<T> * v, const Index_t stride,
                            const Cplx<C> p0, const Cplx<C> * P,
                            const C normalisation, const C threshold) {
                    const bool final_attempt{!(threshold >= C(0))};
                    constexpr int BLOCK{Dim * Dim};
                    Cplx<C> K[Dim][Dim];
                    C largest{0};
                    for (int a{0}; a < Dim; ++a) {
                        for (int b{0}; b < Dim; ++b) {
                            Cplx<C> acc{C(0), C(0)};
                            for (int d0{0}; d0 < 3; ++d0) {
                                add_product(acc, offset_phase(p0, d0),
                                            P[d0 * BLOCK + a * Dim + b]);
                            }
                            K[a][b] = acc;
                            largest = Kokkos::fmax(
                                largest, Kokkos::fmax(Kokkos::fabs(acc.re),
                                                      Kokkos::fabs(acc.im)));
                        }
                    }
                    if (!(largest > C(0))) {
                        if (final_attempt) {
                            zero_mode<Dim>(v, stride);
                        }
                        return final_attempt;
                    }
                    const C shrink{C(1) / largest};
                    for (int a{0}; a < Dim; ++a) {
                        for (int b{0}; b < Dim; ++b) {
                            K[a][b].re *= shrink;
                            K[a][b].im *= shrink;
                        }
                    }

                    // The inverse is the transposed matrix of cofactors
                    Cplx<C> inverse[Dim][Dim];
                    Cplx<C> det{C(0), C(0)};
                    if constexpr (Dim == 2) {
                        inverse[0][0] = K[1][1];
                        inverse[0][1] = Cplx<C>{-K[0][1].re, -K[0][1].im};
                        inverse[1][0] = Cplx<C>{-K[1][0].re, -K[1][0].im};
                        inverse[1][1] = K[0][0];
                        det = csub(cmul(K[0][0], K[1][1]),
                                   cmul(K[0][1], K[1][0]));
                    } else {
                        for (int i{0}; i < 3; ++i) {
                            for (int j{0}; j < 3; ++j) {
                                const int i1{(i + 1) % 3}, i2{(i + 2) % 3};
                                const int j1{(j + 1) % 3}, j2{(j + 2) % 3};
                                inverse[i][j] =
                                    csub(cmul(K[j1][i1], K[j2][i2]),
                                         cmul(K[j1][i2], K[j2][i1]));
                            }
                        }
                        for (int j{0}; j < 3; ++j) {
                            add_product(det, K[0][j], inverse[j][0]);
                        }
                    }
                    const C magnitude{det.re * det.re + det.im * det.im};
                    if (!(magnitude > C(0))) {
                        if (final_attempt) {
                            zero_mode<Dim>(v, stride);
                        }
                        return final_attempt;
                    }
                    if (!final_attempt) {
                        // Sylvester's criterion, and the sum of the
                        // principal minors
                        bool definite{K[0][0].re > C(0) && det.re > C(0)};
                        C minors{0};
                        if constexpr (Dim == 2) {
                            minors = K[0][0].re + K[1][1].re;
                        } else {
                            definite = definite && inverse[2][2].re > C(0);
                            minors = inverse[0][0].re + inverse[1][1].re +
                                     inverse[2][2].re;
                        }
                        if (!(definite &&
                              det.re * largest >= threshold * minors)) {
                            return false;
                        }
                    }

                    // normalisation / (largest det)
                    const C f{normalisation * shrink / magnitude};
                    const Cplx<C> scale{det.re * f, -det.im * f};
                    T * parts{reinterpret_cast<T *>(v)};
                    Cplx<C> source[Dim];
                    for (int a{0}; a < Dim; ++a) {
                        source[a] = Cplx<C>{
                            static_cast<C>(parts[2 * a * stride]),
                            static_cast<C>(parts[2 * a * stride + 1])};
                    }
                    for (int a{0}; a < Dim; ++a) {
                        Cplx<C> acc{C(0), C(0)};
                        for (int b{0}; b < Dim; ++b) {
                            add_product(acc, inverse[a][b], source[b]);
                        }
                        const Cplx<C> result{cmul(acc, scale)};
                        parts[2 * a * stride] = static_cast<T>(result.re);
                        parts[2 * a * stride + 1] = static_cast<T>(result.im);
                    }
                    return true;
                }

                /**
                 * A team takes `nb_per_team` consecutive modes. It first
                 * works out the sums of the lines along axis 0 that these
                 * lie on, together, in its scratch memory, and then each
                 * thread finishes its own modes in registers. On the host a
                 * team is one thread and its modes are one line.
                 *
                 * Double precision throughout, but for float32 fields on a
                 * device: there (`MIXED`) a mode is finished in single
                 * precision first and redone in double where that is not
                 * accurate, which is at the few longest wavelengths.
                 */
                template <Dim_t Dim, typename T, typename MemorySpace>
                struct GreenSymbol {
                    using Execution = typename Spaces<MemorySpace>::execution;
                    //! Threads of a team on a device. The compiler is told:
                    //! it allows for four times as many otherwise, each
                    //! with a quarter of the registers.
                    static constexpr int MAX_TEAM{256};
                    using Policy =
                        Kokkos::TeamPolicy<Execution,
                                           Kokkos::LaunchBounds<MAX_TEAM>>;
                    using Member = typename Policy::member_type;
                    static constexpr bool MIXED{
                        std::is_same_v<T, Real32> &&
                        is_device_space_v<MemorySpace>};
                    using First = std::conditional_t<MIXED, Real32, Real>;
                    //! sums per line
                    static constexpr int NP{3 * Dim * Dim};

                    std::complex<T> * field;
                    Index_t stride_component, stride_mode, nb_modes;
                    const Real * q[3];
                    int n0, n1, nb_per_team, max_lines;
                    Real normalisation;
                    Real32 normalisation_32, threshold;
                    Stencil<Dim, Real> stencil;
                    Stencil<Dim, Real32> stencil_32;

                    template <typename C>
                    KOKKOS_FORCEINLINE_FUNCTION const Stencil<Dim, C> &
                    get_stencil() const {
                        if constexpr (std::is_same_v<C, Real>) {
                            return stencil;
                        } else {
                            return stencil_32;
                        }
                    }

                    std::size_t scratch_size() const {
                        // and room to align each of the arrays
                        return max_lines * NP *
                                   (sizeof(Cplx<First>) +
                                    (MIXED ? sizeof(Cplx<Real>) : 0)) +
                               128;
                    }

                    //! The sums of the lines from `line` on
                    template <typename C>
                    KOKKOS_INLINE_FUNCTION void
                    sum_lines(const Member & team, const int line,
                              const int nb_lines, Cplx<C> * sums) const {
                        // the line that this thread has the phases of
                        int known{-1};
                        Cplx<C> p1{C(1), C(0)}, p2{C(1), C(0)};
                        Kokkos::parallel_for(
                            Kokkos::TeamThreadRange(team, nb_lines * NP),
                            [&](const int w) {
                                const int i{line + w / NP};
                                if (i != known) {
                                    known = i;
                                    p1 = unit_phase(
                                        static_cast<C>(load_constant(q[1] + i % n1)));
                                    if constexpr (Dim > 2) {
                                        p2 = unit_phase(
                                            static_cast<C>(load_constant(q[2] + i / n1)));
                                    }
                                }
                                sums[w] = line_entry<Dim, C>(
                                    get_stencil<C>(), p1, p2, w % NP);
                            });
                        team.team_barrier();
                    }

                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Member & team) const {
                        const Index_t first{
                            static_cast<Index_t>(team.league_rank()) *
                            nb_per_team};
                        const int nb{static_cast<int>(
                            nb_modes - first < nb_per_team ? nb_modes - first
                                                           : nb_per_team)};
                        const int line{static_cast<int>(first / n0)};
                        // of the first mode in its line
                        const int start{static_cast<int>(
                            first - static_cast<Index_t>(line) * n0)};
                        const int nb_lines{(start + nb - 1) / n0 + 1};

                        auto * sums{static_cast<Cplx<First> *>(
                            team.team_scratch(0).get_shmem_aligned(
                                max_lines * NP * sizeof(Cplx<First>),
                                alignof(Cplx<First>)))};
                        // whether single precision failed for some mode
                        auto * retry{static_cast<int *>(
                            team.team_scratch(0).get_shmem_aligned(
                                sizeof(int), alignof(int)))};
                        if (team.team_rank() == 0) {
                            *retry = 0;
                        }
                        sum_lines(team, line, nb_lines, sums);

                        // The mode of zero frequency is the null space of
                        // the operator, and projected out. The tables may
                        // have it at any index.
                        const auto is_zero{[&](const int i, const int j) {
                            bool zero{load_constant(q[0] + j) == Real(0) &&
                                      load_constant(q[1] + i % n1) == Real(0)};
                            if constexpr (Dim > 2) {
                                zero = zero && load_constant(q[2] + i / n1) == Real(0);
                            }
                            return zero;
                        }};

                        if constexpr (not MIXED) {
                            Kokkos::parallel_for(
                                Kokkos::TeamThreadRange(team, nb),
                                [&](const int m) {
                                    const int i{(start + m) / n0};
                                    const int j{(start + m) - i * n0};
                                    auto * v{field +
                                             (first + m) * stride_mode};
                                    if (is_zero(line + i, j)) {
                                        zero_mode<Dim>(v, stride_component);
                                        return;
                                    }
                                    finish_mode<Dim, Real>(
                                        v, stride_component,
                                        unit_phase(load_constant(q[0] + j)), sums + i * NP,
                                        normalisation, Real(-1));
                                });
                        } else {
                            // Single precision first. What it cannot do is
                            // told apart by a test on the same numbers in
                            // the second pass, which few teams need.
                            auto * rejected{static_cast<bool *>(
                                team.team_scratch(0).get_shmem_aligned(
                                    nb_per_team * sizeof(bool),
                                    alignof(bool)))};
                            Kokkos::parallel_for(
                                Kokkos::TeamThreadRange(team, nb),
                                [&](const int m) {
                                    const int i{(start + m) / n0};
                                    const int j{(start + m) - i * n0};
                                    auto * v{field +
                                             (first + m) * stride_mode};
                                    rejected[m] = false;
                                    if (is_zero(line + i, j)) {
                                        zero_mode<Dim>(v, stride_component);
                                        return;
                                    }
                                    if (not finish_mode<Dim, Real32>(
                                            v, stride_component,
                                            unit_phase(static_cast<Real32>(
                                                load_constant(q[0] + j))),
                                            sums + i * NP, normalisation_32,
                                            threshold)) {
                                        rejected[m] = true;
                                        Kokkos::atomic_store(retry, 1);
                                    }
                                });
                            team.team_barrier();
                            if (*retry == 0) {
                                return;
                            }
                            auto * sums_64{static_cast<Cplx<Real> *>(
                                team.team_scratch(0).get_shmem_aligned(
                                    max_lines * NP * sizeof(Cplx<Real>),
                                    alignof(Cplx<Real>)))};
                            sum_lines(team, line, nb_lines, sums_64);
                            Kokkos::parallel_for(
                                Kokkos::TeamThreadRange(team, nb),
                                [&](const int m) {
                                    if (not rejected[m]) {
                                        return;
                                    }
                                    const int i{(start + m) / n0};
                                    const int j{(start + m) - i * n0};
                                    finish_mode<Dim, Real>(
                                        field + (first + m) * stride_mode,
                                        stride_component,
                                        unit_phase(load_constant(q[0] + j)), sums_64 + i * NP,
                                        normalisation, Real(-1));
                                });
                        }
                    }
                };

                /* -------------------------------------------------------- */
                /* Products with a block per mode                           */
                /* -------------------------------------------------------- */

                template <int N, typename T>
                struct HermitianProduct {
                    const T * diag;
                    const Cplx<T> * upper;
                    Cplx<T> * field;
                    Index_t stride, nb_modes;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t m) const {
                        Cplx<T> s[N], z[N];
                        for (int i{0}; i < N; ++i) {
                            s[i] = field[i * stride + m];
                        }
                        for (int i{0}; i < N; ++i) {
                            const T d{load_constant(diag + i * nb_modes + m)};
                            z[i] = Cplx<T>{d * s[i].re, d * s[i].im};
                        }
                        // an entry above the diagonal is read once, for
                        // itself and its conjugate below
                        int p{0};
                        for (int i{0}; i < N; ++i) {
                            for (int j{i + 1}; j < N; ++j, ++p) {
                                const Cplx<T> k{load_constant(upper + p * nb_modes + m)};
                                add_product(z[i], k, s[j]);
                                add_conj_product(z[j], k, s[i]);
                            }
                        }
                        for (int i{0}; i < N; ++i) {
                            field[i * stride + m] = z[i];
                        }
                    }
                };

                template <int N, typename T>
                struct DenseProduct {
                    const Cplx<T> * blocks;
                    Cplx<T> * field;
                    Index_t stride, nb_modes;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t m) const {
                        Cplx<T> s[N], z[N];
                        for (int i{0}; i < N; ++i) {
                            s[i] = field[i * stride + m];
                            z[i] = Cplx<T>{T(0), T(0)};
                        }
                        for (int i{0}; i < N; ++i) {
                            for (int j{0}; j < N; ++j) {
                                add_product(z[i],
                                            load_constant(
                                                blocks +
                                                (i * N + j) * nb_modes + m),
                                            s[j]);
                            }
                        }
                        for (int i{0}; i < N; ++i) {
                            field[i * stride + m] = z[i];
                        }
                    }
                };

                //! Calls `body` with `n`, 1 to 4, as a constant
                template <typename Body>
                void with_components(const Index_t n, const Body & body) {
                    switch (n) {
                    case 1: body(std::integral_constant<int, 1>{}); break;
                    case 2: body(std::integral_constant<int, 2>{}); break;
                    case 3: body(std::integral_constant<int, 3>{}); break;
                    default: body(std::integral_constant<int, 4>{}); break;
                    }
                }

                /* -------------------------------------------------------- */
                /* Parallel cyclic reduction                                */
                /* -------------------------------------------------------- */

                //! What the two neighbours need of `x`
                template <int D, typename T>
                struct Neighbours {
                    const Cplx<T> * op_right;
                    const Cplx<T> * op_left;
                    Cplx<T> * to_right;
                    Cplx<T> * to_left;
                    KOKKOS_FORCEINLINE_FUNCTION void
                    write(const Index_t k, const Index_t M,
                          const Cplx<T> (&x)[2 * D]) const {
                        for (int i{0}; i < D; ++i) {
                            Cplx<T> right{T(0), T(0)}, left{T(0), T(0)};
                            for (int j{0}; j < 2 * D; ++j) {
                                const Index_t at{(i * 2 * D + j) * M + k};
                                add_product(right, load_constant(op_right + at), x[j]);
                                add_product(left, load_constant(op_left + at), x[j]);
                            }
                            to_right[i * M + k] = right;
                            to_left[i * M + k] = left;
                        }
                    }
                };

                /**
                 * One level, x' = D^-1 x - A lo - C hi. `FINAL` levels
                 * write what the neighbours need of x', others x' itself,
                 * which may be where x is: a mode is read before it is
                 * written.
                 */
                template <int D, typename T, bool FINAL>
                struct PcrLevel {
                    const Cplx<T> * dinv;
                    const Cplx<T> * a;
                    const Cplx<T> * c;
                    const Cplx<T> * x;
                    const Cplx<T> * from_low;
                    const Cplx<T> * from_high;
                    Cplx<T> * x_out;
                    Neighbours<D, T> neighbours;
                    Index_t M;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t k) const {
                        constexpr int m{2 * D};
                        Cplx<T> xv[m], lo[D], hi[D], result[m];
                        for (int i{0}; i < m; ++i) {
                            xv[i] = x[i * M + k];
                        }
                        for (int i{0}; i < D; ++i) {
                            lo[i] = load_constant(from_low + i * M + k);
                            hi[i] = load_constant(from_high + i * M + k);
                        }
                        for (int i{0}; i < m; ++i) {
                            Cplx<T> acc{T(0), T(0)};
                            for (int j{0}; j < m; ++j) {
                                add_product(acc, load_constant(
                                                dinv + (i * m + j) * M + k),
                                            xv[j]);
                            }
                            for (int j{0}; j < D; ++j) {
                                subtract_product(
                                    acc,
                                    load_constant(a + (i * D + j) * M + k),
                                    lo[j]);
                                subtract_product(
                                    acc,
                                    load_constant(c + (i * D + j) * M + k),
                                    hi[j]);
                            }
                            result[i] = acc;
                        }
                        if constexpr (FINAL) {
                            neighbours.write(k, M, result);
                        } else {
                            for (int i{0}; i < m; ++i) {
                                x_out[i * M + k] = result[i];
                            }
                        }
                    }
                };

                template <int D, typename T>
                struct PcrProducts {
                    const Cplx<T> * x;
                    Neighbours<D, T> neighbours;
                    Index_t M;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t k) const {
                        Cplx<T> xv[2 * D];
                        for (int j{0}; j < 2 * D; ++j) {
                            xv[j] = x[j * M + k];
                        }
                        neighbours.write(k, M, xv);
                    }
                };

                //! Calls `body` with `dim`, 2 or 3, as a constant
                template <typename Body>
                void with_dim(const Index_t dim, const Body & body) {
                    if (dim == 2) {
                        body(std::integral_constant<int, 2>{});
                    } else {
                        body(std::integral_constant<int, 3>{});
                    }
                }
            }  // namespace

            /* ------------------------------------------------------------ */
            template <typename MemorySpace, Dim_t Dim, typename T>
            void block_thomas(const std::complex<T> * rhs,
                              const std::complex<T> * head,
                              const std::complex<T> * exc,
                              const int * exc_index,
                              const std::complex<T> * A0,
                              const std::complex<T> * A2, std::complex<T> * y,
                              std::complex<T> * out, Index_t nz,
                              Index_t nb_modes, Index_t nb_head,
                              Index_t nb_exc) {
                if (nz == 0 || nb_modes == 0) {
                    return;
                }
                constexpr int NB{is_device_space_v<MemorySpace> ? 1 : 256};
                // One warp per block: few modes march many planes each, and
                // more blocks keep more of the processors busy
#if defined(MUGRID_ENABLE_HIP)
                using Bounds = Kokkos::LaunchBounds<64>;
#else
                using Bounds = Kokkos::LaunchBounds<32>;
#endif
                constexpr auto name{"muGrid::block_thomas"};
                run<MemorySpace, Bounds>(
                    name, (nb_modes + NB - 1) / NB,
                    BlockThomas<Dim, T, NB>{
                        rhs, head, exc, exc_index, A0, A2, y, out,
                        to_int(name, nz),
                        to_int(name, nb_modes), to_int(name, nb_head),
                        to_int(name, nb_exc)});
            }

            /* ------------------------------------------------------------ */
            template <typename MemorySpace, Dim_t Dim, typename T>
            void green_symbol(std::complex<T> * field,
                              Index_t stride_component, Index_t stride_mode,
                              const Real * stencil, const Real * const * q,
                              const Index_t * nb_fourier_grid_pts,
                              Real normalisation, Index_t nb_modes) {
                if (nb_modes == 0) {
                    return;
                }
                constexpr auto name{"muGrid::green_symbol"};
                using Kernel = GreenSymbol<Dim, T, MemorySpace>;
                constexpr int NB_OFFSETS{Stencil<Dim, Real>::NB_OFFSETS};
                constexpr int BLOCK{Dim * Dim};
                Kernel kernel{};
                // The largest absolute sum of a block entry over the
                // offsets bounds the rounding error of the phase sum
                Real largest{0};
                for (int ab{0}; ab < BLOCK; ++ab) {
                    Real sum{0};
                    for (int d{0}; d < NB_OFFSETS; ++d) {
                        const Real value{stencil[d * BLOCK + ab]};
                        kernel.stencil.s[d * BLOCK + ab] = value;
                        kernel.stencil_32.s[d * BLOCK + ab] =
                            static_cast<Real32>(value);
                        sum += std::abs(value);
                    }
                    largest = std::max(largest, sum);
                }
                kernel.threshold = static_cast<Real32>(
                    FLOAT_PATH_SAFETY *
                    std::numeric_limits<Real32>::epsilon() * largest /
                    FLOAT_PATH_TOLERANCE);
                kernel.normalisation = normalisation;
                kernel.normalisation_32 = static_cast<Real32>(normalisation);
                kernel.field = field;
                kernel.stride_component = stride_component;
                kernel.stride_mode = stride_mode;
                kernel.nb_modes = nb_modes;
                for (Dim_t d{0}; d < Dim; ++d) {
                    kernel.q[d] = q[d];
                }
                kernel.n0 = to_int(name, nb_fourier_grid_pts[0]);
                kernel.n1 = to_int(name, nb_fourier_grid_pts[1]);
                to_int(name, nb_modes / kernel.n0);  // the lines

                int team_size{1};
                kernel.nb_per_team = kernel.n0;
                kernel.max_lines = 1;
                if constexpr (is_device_space_v<MemorySpace>) {
                    // As many modes as threads, on a handful of lines: with
                    // the lines short, fewer of them
                    constexpr int MAX_LINES{16};
                    team_size = static_cast<int>(std::min<Index_t>(
                        {Kernel::MAX_TEAM, nb_modes,
                         static_cast<Index_t>(MAX_LINES - 2) * kernel.n0 +
                             1}));
                    kernel.nb_per_team = team_size;
                    kernel.max_lines = (team_size - 1) / kernel.n0 + 2;
                }
                const Index_t nb_teams{(nb_modes + kernel.nb_per_team - 1) /
                                       kernel.nb_per_team};
                const Use<MemorySpace> use{};
                typename Kernel::Policy policy(here<typename Kernel::Execution>(),
                                               to_int(name, nb_teams),
                                               team_size);
                policy.set_scratch_size(
                    0, Kokkos::PerTeam(kernel.scratch_size() +
                                       (Kernel::MIXED ? kernel.nb_per_team
                                                      : 0)));
                launch_for(name, policy, kernel);
                fence(here<typename Kernel::Execution>(), name);
            }

            /* ------------------------------------------------------------ */
            template <typename MemorySpace, typename T>
            void block_matvec_hermitian(Index_t n, const T * diag,
                                        const std::complex<T> * upper,
                                        std::complex<T> * field,
                                        Index_t component_stride,
                                        Index_t nb_modes) {
                with_components(n, [&](const auto nb) {
                    run<MemorySpace>(
                        "muGrid::block_matvec_hermitian", nb_modes,
                        HermitianProduct<decltype(nb)::value, T>{
                            diag, in(upper), in(field), component_stride,
                            nb_modes});
                });
            }

            template <typename MemorySpace, typename T>
            void block_matvec_dense(Index_t n, const std::complex<T> * blocks,
                                    std::complex<T> * field,
                                    Index_t component_stride,
                                    Index_t nb_modes) {
                with_components(n, [&](const auto nb) {
                    run<MemorySpace>(
                        "muGrid::block_matvec_dense", nb_modes,
                        DenseProduct<decltype(nb)::value, T>{
                            in(blocks), in(field), component_stride,
                            nb_modes});
                });
            }

            /* ------------------------------------------------------------ */
            template <typename MemorySpace, typename T>
            void pcr_step(Index_t dim, Index_t nb_modes,
                          const std::complex<T> * dinv,
                          const std::complex<T> * a, const std::complex<T> * c,
                          const std::complex<T> * x,
                          const std::complex<T> * from_low,
                          const std::complex<T> * from_high,
                          std::complex<T> * x_out) {
                with_dim(dim, [&](const auto d) {
                    run<MemorySpace>(
                        "muGrid::pcr_step", nb_modes,
                        PcrLevel<decltype(d)::value, T, false>{
                            in(dinv), in(a), in(c), in(x), in(from_low),
                            in(from_high), in(x_out), {}, nb_modes});
                });
            }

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
                           std::complex<T> * to_left) {
                with_dim(dim, [&](const auto d) {
                    constexpr int D{decltype(d)::value};
                    run<MemorySpace>(
                        "muGrid::pcr_final_step", nb_modes,
                        PcrLevel<D, T, true>{
                            in(dinv), in(a), in(c), in(x), in(from_low),
                            in(from_high), nullptr,
                            Neighbours<D, T>{in(op_right), in(op_left),
                                             in(to_right), in(to_left)},
                            nb_modes});
                });
            }

            template <typename MemorySpace, typename T>
            void pcr_products(Index_t dim, Index_t nb_modes,
                              const std::complex<T> * op_right,
                              const std::complex<T> * op_left,
                              const std::complex<T> * x,
                              std::complex<T> * to_right,
                              std::complex<T> * to_left) {
                with_dim(dim, [&](const auto d) {
                    constexpr int D{decltype(d)::value};
                    run<MemorySpace>(
                        "muGrid::pcr_products", nb_modes,
                        PcrProducts<D, T>{
                            in(x),
                            Neighbours<D, T>{in(op_right), in(op_left),
                                             in(to_right), in(to_left)},
                            nb_modes});
                });
            }

#else  // MUGRID_WITH_KOKKOS

            // Throw: muGrid was built without Kokkos
            template <typename MemorySpace, Dim_t Dim, typename T>
            void block_thomas(const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const int *, const std::complex<T> *,
                const std::complex<T> *, std::complex<T> *,
                std::complex<T> *, Index_t, Index_t, Index_t, Index_t) {
                ensure_initialized();
            }
            template <typename MemorySpace, Dim_t Dim, typename T>
            void green_symbol(std::complex<T> *, Index_t, Index_t,
                const Real *, const Real * const *, const Index_t *, Real,
                Index_t) {
                ensure_initialized();
            }
            template <typename MemorySpace, typename T>
            void block_matvec_hermitian(Index_t, const T *,
                const std::complex<T> *, std::complex<T> *, Index_t,
                Index_t) {
                ensure_initialized();
            }
            template <typename MemorySpace, typename T>
            void block_matvec_dense(Index_t, const std::complex<T> *,
                std::complex<T> *, Index_t, Index_t) {
                ensure_initialized();
            }
            template <typename MemorySpace, typename T>
            void pcr_step(Index_t, Index_t, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const std::complex<T> *, std::complex<T> *) {
                ensure_initialized();
            }
            template <typename MemorySpace, typename T>
            void pcr_final_step(Index_t, Index_t, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                const std::complex<T> *, std::complex<T> *,
                std::complex<T> *) {
                ensure_initialized();
            }
            template <typename MemorySpace, typename T>
            void pcr_products(Index_t, Index_t, const std::complex<T> *,
                const std::complex<T> *, const std::complex<T> *,
                std::complex<T> *, std::complex<T> *) {
                ensure_initialized();
            }

#endif  // MUGRID_WITH_KOKKOS

            /* ------------------------------------------------------------ */
#define MUGRID_KOKKOS_SWEEPS(SPACE, T)                                         \
    template void block_thomas<SPACE, 2, T>(const std::complex<T> *,           \
        const std::complex<T> *, const std::complex<T> *, const int *,         \
        const std::complex<T> *, const std::complex<T> *, std::complex<T> *,   \
        std::complex<T> *, Index_t, Index_t, Index_t, Index_t);                \
    template void block_thomas<SPACE, 3, T>(const std::complex<T> *,           \
        const std::complex<T> *, const std::complex<T> *, const int *,         \
        const std::complex<T> *, const std::complex<T> *, std::complex<T> *,   \
        std::complex<T> *, Index_t, Index_t, Index_t, Index_t);                \
    template void green_symbol<SPACE, 2, T>(std::complex<T> *, Index_t,        \
        Index_t, const Real *, const Real * const *, const Index_t *, Real,    \
        Index_t);                                                              \
    template void green_symbol<SPACE, 3, T>(std::complex<T> *, Index_t,        \
        Index_t, const Real *, const Real * const *, const Index_t *, Real,    \
        Index_t);
#define MUGRID_KOKKOS_PRODUCTS(SPACE, T)                                       \
    template void block_matvec_hermitian<SPACE, T>(Index_t, const T *,         \
        const std::complex<T> *, std::complex<T> *, Index_t, Index_t);         \
    template void block_matvec_dense<SPACE, T>(Index_t,                        \
        const std::complex<T> *, std::complex<T> *, Index_t, Index_t);         \
    template void pcr_step<SPACE, T>(Index_t, Index_t,                         \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, const std::complex<T> *, std::complex<T> *);  \
    template void pcr_final_step<SPACE, T>(Index_t, Index_t,                   \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, const std::complex<T> *, std::complex<T> *,   \
        std::complex<T> *);                                                    \
    template void pcr_products<SPACE, T>(Index_t, Index_t,                     \
        const std::complex<T> *, const std::complex<T> *,                      \
        const std::complex<T> *, std::complex<T> *, std::complex<T> *);
            MUGRID_KOKKOS_SWEEPS(HostSpace, Real)
            MUGRID_KOKKOS_SWEEPS(HostSpace, Real32)
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
            MUGRID_KOKKOS_SWEEPS(DefaultDeviceSpace, Real)
            MUGRID_KOKKOS_SWEEPS(DefaultDeviceSpace, Real32)
            MUGRID_KOKKOS_PRODUCTS(DefaultDeviceSpace, Real)
            MUGRID_KOKKOS_PRODUCTS(DefaultDeviceSpace, Real32)
#endif
#undef MUGRID_KOKKOS_SWEEPS
#undef MUGRID_KOKKOS_PRODUCTS

        }  // namespace linalg
    }  // namespace kokkos
}  // namespace muGrid
