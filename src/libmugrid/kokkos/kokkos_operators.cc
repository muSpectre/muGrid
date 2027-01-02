/**
 * @file   kokkos_operators.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   02 Jan 2027
 *
 * @brief  Kernels of the operators through Kokkos: one source for host and device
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

#include "kokkos/kokkos_operators.hh"

#include "core/exception.hh"
#include "kokkos/kokkos_detail.hh"
#include "kokkos/kokkos_linalg.hh"
#include "kokkos/kokkos_runtime.hh"
#include "operators/convolution_kernels_cpu.hh"
#include "operators/nodal_moments.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>

namespace muGrid {
    namespace kokkos {

        namespace {
            //! -1: not asked yet; 0: native; 1: Kokkos
            std::atomic<int> switch_state{-1};
            std::atomic<std::uint64_t> nb_launches{0};
        }  // namespace

        /* ---------------------------------------------------------------- */
        bool kernels_enabled() {
            int state{switch_state.load(std::memory_order_relaxed)};
            if (state < 0) {
                const char * asked{std::getenv("MUGRID_KERNEL_BACKEND")};
                state = is_built() && (asked == nullptr ||
                                       std::string{asked} != "native");
                // a choice made with set_kernels_enabled meanwhile stays
                int current{-1};
                if (!switch_state.compare_exchange_strong(
                        current, state, std::memory_order_relaxed)) {
                    state = current;
                }
            }
            return state == 1;
        }

        /* ---------------------------------------------------------------- */
        void set_kernels_enabled(bool enable) {
            if (enable && !is_built()) {
                throw RuntimeError("muGrid was built without Kokkos: its "
                                   "operators cannot run through it");
            }
            switch_state.store(enable, std::memory_order_relaxed);
        }

        /* ---------------------------------------------------------------- */
        std::uint64_t get_nb_kernel_launches() {
            return nb_launches.load(std::memory_order_relaxed);
        }

        namespace raw {
            namespace {
#ifdef MUGRID_WITH_KOKKOS
                using namespace detail;

//! Unroll the loop that follows: its arrays then stay in registers
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define MUGRID_UNROLL _Pragma("unroll")
#else
#define MUGRID_UNROLL
#endif

                using HostExecution = Spaces<HostSpace>::execution;

                /**
                 * Run `kernel(execution space)` where the buffers are: on
                 * the host, or on device `device`, with Kokkos up and that
                 * device selected for what muGrid does itself.
                 */
                template <typename Kernel>
                void run_on(int device, Kernel && kernel) {
                    nb_launches.fetch_add(1, std::memory_order_relaxed);
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
                    if (device >= 0) {
                        // Kokkos selects its device and leaves it selected
                        const DeviceGuard device_guard{device};
                        const ScopedUse use{device};
                        kernel(here<Spaces<DefaultDeviceSpace>::execution>());
                        return;
                    }
#endif
                    if (device >= 0) {
                        throw RuntimeError(
                            "This build of muGrid has no device kernels");
                    }
                    const ScopedUse use{-1};
                    kernel(HostExecution{});
                }

                //! Calls `body(line, x0, x1)` for a whole line
                template <typename Body>
                struct WholeLine {
                    Body body;
                    Index_t x_lo, x_hi;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line) const {
                        body(line, x_lo, x_hi);
                    }
                };

                //! Calls `body(line, x0, x1)` for one entry of a line
                template <typename Body>
                struct LineEntry {
                    Body body;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x) const {
                        body(line, x, x + 1);
                    }
                };

                //! Lines, and entries of each, in a block of device threads:
                //! the kernels read neighbouring lines, which the threads
                //! of a block then find in the cache
                constexpr Index_t BLOCK_LINES{8};
                constexpr Index_t BLOCK_ENTRIES{32};

                /**
                 * `body(line, x0, x1)` for the entries x_lo <= x < x_hi of
                 * `nb_lines` lines: a line per call on the host, an entry
                 * per call on a device. Returns when it is done.
                 */
                template <typename Execution, typename Body>
                void for_lines(const Execution & execution, const char * name,
                               Index_t nb_lines, Index_t x_lo, Index_t x_hi,
                               const Body & body) {
                    if (nb_lines <= 0 || x_hi <= x_lo) {
                        return;
                    }
                    if constexpr (Kokkos::SpaceAccessibility<
                                      Execution,
                                      Kokkos::HostSpace>::accessible) {
                        launch_for(
                            name,
                            Kokkos::RangePolicy<Execution,
                                                Kokkos::IndexType<Index_t>>(
                                execution, 0, nb_lines),
                            WholeLine<Body>{body, x_lo, x_hi});
                    } else {
                        using Bounds = Kokkos::Array<Index_t, 2>;
                        launch_for(
                            name,
                            Kokkos::MDRangePolicy<
                                Execution,
                                Kokkos::Rank<2, Kokkos::Iterate::Right,
                                             Kokkos::Iterate::Right>,
                                Kokkos::IndexType<Index_t>>(
                                execution, Bounds{0, x_lo},
                                Bounds{nb_lines, x_hi},
                                Bounds{BLOCK_LINES, BLOCK_ENTRIES}),
                            LineEntry<Body>{body});
                    }
                    fence(execution, name);
                }

                //! Calls `body(line, x, x + 1, sum)` for one entry
                template <typename Body>
                struct LineEntrySum {
                    using value_type = typename Body::value_type;
                    Body body;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x,
                               value_type & sum) const {
                        body(line, x, x + 1, sum);
                    }
                };

                //! Calls `body(line, x0, x1, sum)` for a whole line
                template <typename Body>
                struct WholeLineSum {
                    using value_type = typename Body::value_type;
                    Body body;
                    Index_t x_hi;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, value_type & sum) const {
                        body(line, 0, x_hi, sum);
                    }
                };

                //! As for_lines from x = 0, and adds up what `body` adds to
                //! its last argument
                template <typename Execution, typename Body>
                typename Body::value_type
                sum_lines(const Execution & execution, const char * name,
                          Index_t nb_lines, Index_t nb_x, const Body & body) {
                    typename Body::value_type result{};
                    if (nb_lines <= 0 || nb_x <= 0) {
                        return result;
                    }
                    if constexpr (Kokkos::SpaceAccessibility<
                                      Execution,
                                      Kokkos::HostSpace>::accessible) {
                        launch_reduce(
                            name,
                            Kokkos::RangePolicy<Execution,
                                                Kokkos::IndexType<Index_t>>(
                                execution, 0, nb_lines),
                            WholeLineSum<Body>{body, nb_x}, result);
                    } else {
                        using Bounds = Kokkos::Array<Index_t, 2>;
                        launch_reduce(
                            name,
                            Kokkos::MDRangePolicy<
                                Execution,
                                Kokkos::Rank<2, Kokkos::Iterate::Right,
                                             Kokkos::Iterate::Right>,
                                Kokkos::IndexType<Index_t>>(
                                execution, Bounds{0, 0},
                                Bounds{nb_lines, nb_x},
                                Bounds{BLOCK_LINES, BLOCK_ENTRIES}),
                            LineEntrySum<Body>{body}, result);
                    }
                    return result;
                }

                /* -------------------------------------------------------- */
                template <typename T>
                struct Laplace2 {
                    const T * input;
                    T * output;
                    Index_t stride_x, stride_y;
                    T wx, wy, wc;
                    bool increment;
                    //! line: iy - 1
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const T * KOKKOS_RESTRICT in{input +
                                                     (line + 1) * stride_y};
                        T * KOKKOS_RESTRICT out{output +
                                                (line + 1) * stride_y};
                        for (Index_t ix{x0}; ix < x1; ++ix) {
                            const Index_t i{ix * stride_x};
                            const T result{
                                wx * (in[i - stride_x] + in[i + stride_x]) +
                                wy * (in[i - stride_y] + in[i + stride_y]) +
                                wc * in[i]};
                            if (increment) {
                                out[i] += result;
                            } else {
                                out[i] = result;
                            }
                        }
                    }
                };

                template <typename T>
                struct Laplace3 {
                    const T * input;
                    T * output;
                    Index_t ny_inner;
                    Index_t stride_x, stride_y, stride_z;
                    T wx, wy, wz, wc;
                    bool increment;
                    //! line: (iy - 1) + ny_inner * (iz - 1)
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t offset{(line % ny_inner + 1) * stride_y +
                                             (line / ny_inner + 1) * stride_z};
                        const T * KOKKOS_RESTRICT in{input + offset};
                        T * KOKKOS_RESTRICT out{output + offset};
                        for (Index_t ix{x0}; ix < x1; ++ix) {
                            const Index_t i{ix * stride_x};
                            const T result{
                                wx * (in[i - stride_x] + in[i + stride_x]) +
                                wy * (in[i - stride_y] + in[i + stride_y]) +
                                wz * (in[i - stride_z] + in[i + stride_z]) +
                                wc * in[i]};
                            if (increment) {
                                out[i] += result;
                            } else {
                                out[i] = result;
                            }
                        }
                    }
                };

                template <typename T>
                void laplace_2d_impl(int device, const T * input, T * output,
                                     Index_t nx, Index_t ny, Index_t stride_x,
                                     Index_t stride_y, const T * w,
                                     bool increment) {
                    const T wx{w[0]}, wy{w[1]};
                    const Laplace2<T> body{
                        input,    output, stride_x,
                        stride_y, wx,     wy,
                        static_cast<T>(-2) * (wx + wy), increment};
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::laplace_2d", ny - 2, 1,
                                  nx - 1, body);
                    });
                }

                template <typename T>
                void laplace_3d_impl(int device, const T * input, T * output,
                                     Index_t nx, Index_t ny, Index_t nz,
                                     Index_t stride_x, Index_t stride_y,
                                     Index_t stride_z, const T * w,
                                     bool increment) {
                    const T wx{w[0]}, wy{w[1]}, wz{w[2]};
                    const Laplace3<T> body{
                        input,    output,   ny - 2, stride_x,
                        stride_y, stride_z, wx,     wy,
                        wz,       static_cast<T>(-2) * (wx + wy + wz),
                        increment};
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::laplace_3d",
                                  (ny - 2) * (nz - 2), 1, nx - 1, body);
                    });
                }

                /* -------------------------------------------------------- */
                //! The coarse line of a transfer kernel: cy, cz and dof
                struct CoarseLine {
                    Index_t ncy, ncz;
                    KOKKOS_INLINE_FUNCTION void
                    split(const Index_t line, Index_t & cy, Index_t & cz,
                          Index_t & dof) const {
                        cy = line % ncy;
                        const Index_t rest{line / ncy};
                        cz = rest % ncz;
                        dof = rest / ncz;
                    }
                };

                /**
                 * Writes the 2^Dim fine nodes 2c + o of each coarse cell:
                 * f(2c + o) = 2^-|o| sum_{s <= o} u(c + s)
                 */
                template <typename T>
                struct Prolong {
                    const T * coarse;
                    T * fine;
                    CoarseLine lines;
                    Index_t csx, csy, csz, csd, fsx, fsy, fsz, fsd;
                    bool three_d;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        Index_t cy{}, cz{}, dof{};
                        lines.split(line, cy, cz, dof);
                        const T * KOKKOS_RESTRICT c{coarse + dof * csd +
                                                    cy * csy + cz * csz};
                        T * KOKKOS_RESTRICT f{fine + dof * fsd +
                                              2 * (cy * fsy + cz * fsz)};
                        const T half{static_cast<T>(0.5)};
                        const T quarter{static_cast<T>(0.25)};
                        const T eighth{static_cast<T>(0.125)};
                        for (Index_t cx{x0}; cx < x1; ++cx) {
                            const Index_t ci{cx * csx};
                            const Index_t fi{2 * cx * fsx};
                            const T c000{c[ci]};
                            const T c100{c[ci + csx]};
                            const T c010{c[ci + csy]};
                            const T c110{c[ci + csx + csy]};
                            f[fi] = c000;
                            f[fi + fsx] = half * (c000 + c100);
                            f[fi + fsy] = half * (c000 + c010);
                            f[fi + fsx + fsy] =
                                quarter * (c000 + c100 + c010 + c110);
                            if (three_d) {
                                const T c001{c[ci + csz]};
                                const T c101{c[ci + csx + csz]};
                                const T c011{c[ci + csy + csz]};
                                const T c111{c[ci + csx + csy + csz]};
                                f[fi + fsz] = half * (c000 + c001);
                                f[fi + fsx + fsz] =
                                    quarter * (c000 + c100 + c001 + c101);
                                f[fi + fsy + fsz] =
                                    quarter * (c000 + c010 + c001 + c011);
                                f[fi + fsx + fsy + fsz] =
                                    eighth * (c000 + c100 + c010 + c001 +
                                              c110 + c101 + c011 + c111);
                            }
                        }
                    }
                };

                //! The [1/2, 1, 1/2]^Dim weighted sum of the 3^Dim fine
                //! nodes around 2c
                template <typename T>
                struct Restrict {
                    const T * fine;
                    T * coarse;
                    CoarseLine lines;
                    Index_t fsx, fsy, fsz, fsd, csx, csy, csz, csd;
                    bool three_d;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        Index_t cy{}, cz{}, dof{};
                        lines.split(line, cy, cz, dof);
                        const T * KOKKOS_RESTRICT f{fine + dof * fsd +
                                                    2 * (cy * fsy + cz * fsz)};
                        T * KOKKOS_RESTRICT c{coarse + dof * csd + cy * csy +
                                              cz * csz};
                        const T half{static_cast<T>(0.5)};
                        const int z_reach{three_d ? 1 : 0};
                        for (Index_t cx{x0}; cx < x1; ++cx) {
                            const Index_t fi{2 * cx * fsx};
                            T acc{0};
                            for (int oz{-z_reach}; oz <= z_reach; ++oz) {
                                const T wz{oz == 0 ? static_cast<T>(1)
                                                   : half};
                                for (int oy{-1}; oy <= 1; ++oy) {
                                    const T wyz{
                                        (oy == 0 ? static_cast<T>(1) : half) *
                                        wz};
                                    const Index_t row{fi + oy * fsy +
                                                      oz * fsz};
                                    // Each entry by its own weight: the
                                    // sum of a row can overflow where the
                                    // result does not
                                    const T side{half * wyz};
                                    acc += side * f[row - fsx] +
                                           wyz * f[row] +
                                           side * f[row + fsx];
                                }
                            }
                            c[cx * csx] = acc;
                        }
                    }
                };

                template <typename T>
                void prolong_impl(int device, const T * coarse, T * fine,
                                  Index_t ncx, Index_t ncy, Index_t ncz,
                                  Index_t nb_dof, Index_t csx, Index_t csy,
                                  Index_t csz, Index_t csd, Index_t fsx,
                                  Index_t fsy, Index_t fsz, Index_t fsd,
                                  bool three_d) {
                    const Prolong<T> body{coarse, fine, CoarseLine{ncy, ncz},
                                          csx,    csy,  csz,
                                          csd,    fsx,  fsy,
                                          fsz,    fsd,  three_d};
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::prolong",
                                  ncy * ncz * nb_dof, 0, ncx, body);
                    });
                }

                template <typename T>
                void restrict_impl(int device, const T * fine, T * coarse,
                                   Index_t ncx, Index_t ncy, Index_t ncz,
                                   Index_t nb_dof, Index_t fsx, Index_t fsy,
                                   Index_t fsz, Index_t fsd, Index_t csx,
                                   Index_t csy, Index_t csz, Index_t csd,
                                   bool three_d) {
                    const Restrict<T> body{fine, coarse, CoarseLine{ncy, ncz},
                                           fsx,  fsy,    fsz,
                                           fsd,  csx,    csy,
                                           csz,  csd,    three_d};
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::restrict",
                                  ncy * ncz * nb_dof, 0, ncx, body);
                    });
                }

                /* -------------------------------------------------------- */
                //! Most stored offsets of a variable stencil: (3^3 - 1) / 2
                constexpr Index_t MAX_HALF{13};

                template <typename T, Index_t NC>
                struct VariableStencil {
                    const T * stencil;
                    const T * x;
                    T * y;
                    Index_t nb_half, n1;
                    Index_t node_stride[3], stencil_stride[3];
                    Index_t nd, sd;
                    Index_t node_offset[MAX_HALF], stencil_offset[MAX_HALF];
                    T alpha;
                    bool increment;
                    //! line: k1 + n1 * k2
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        constexpr Index_t NN{NC * NC};
                        const Index_t k1{line % n1};
                        const Index_t k2{line / n1};
                        const Index_t centre{nb_half * NN};
                        for (Index_t k0{x0}; k0 < x1; ++k0) {
                            const Index_t n{k0 * node_stride[0] +
                                            k1 * node_stride[1] +
                                            k2 * node_stride[2]};
                            const Index_t e{k0 * stencil_stride[0] +
                                            k1 * stencil_stride[1] +
                                            k2 * stencil_stride[2]};
                            T acc[NC];
                            for (Index_t i{0}; i < NC; ++i) {
                                acc[i] = T{0};
                            }
                            Index_t t{centre};
                            for (Index_t i{0}; i < NC; ++i) {
                                for (Index_t j{i}; j < NC; ++j, ++t) {
                                    const T c{load_constant(stencil + e +
                                                          t * sd)};
                                    acc[i] += c * load_constant(x + n + j * nd);
                                    if (j != i) {
                                        acc[j] += c * load_constant(
                                                          x + n + i * nd);
                                    }
                                }
                            }
                            for (Index_t k{0}; k < nb_half; ++k) {
                                const T * a_plus{stencil + e + k * NN * sd};
                                const T * a_minus{stencil + e -
                                                  stencil_offset[k] +
                                                  k * NN * sd};
                                const T * x_plus{x + n + node_offset[k]};
                                const T * x_minus{x + n - node_offset[k]};
                                for (Index_t i{0}; i < NC; ++i) {
                                    for (Index_t j{0}; j < NC; ++j) {
                                        acc[i] +=
                                            load_constant(
                                                a_plus + (i * NC + j) * sd) *
                                                load_constant(x_plus +
                                                              j * nd) +
                                            load_constant(
                                                a_minus + (j * NC + i) * sd) *
                                                load_constant(x_minus +
                                                              j * nd);
                                    }
                                }
                            }
                            for (Index_t i{0}; i < NC; ++i) {
                                T & out{y[n + i * nd]};
                                out = increment ? out + alpha * acc[i]
                                                : alpha * acc[i];
                            }
                        }
                    }
                };

                template <typename T, Index_t NC>
                void variable_stencil_nc(
                    int device, const T * stencil, const T * x, T * y,
                    Index_t nb_half, const Index_t * nb_interior,
                    const Index_t * node_stride, Index_t node_stride_dof,
                    const Index_t * stencil_stride,
                    Index_t stencil_stride_dof, const Index_t * node_offset,
                    const Index_t * stencil_offset, T alpha,
                    bool increment) {
                    if (nb_half > MAX_HALF) {
                        throw RuntimeError(
                            "variable stencil: too many stored offsets");
                    }
                    VariableStencil<T, NC> body{};
                    body.stencil = stencil;
                    body.x = x;
                    body.y = y;
                    body.nb_half = nb_half;
                    body.n1 = nb_interior[1];
                    for (int a{0}; a < 3; ++a) {
                        body.node_stride[a] = node_stride[a];
                        body.stencil_stride[a] = stencil_stride[a];
                    }
                    body.nd = node_stride_dof;
                    body.sd = stencil_stride_dof;
                    for (Index_t k{0}; k < nb_half; ++k) {
                        body.node_offset[k] = node_offset[k];
                        body.stencil_offset[k] = stencil_offset[k];
                    }
                    body.alpha = alpha;
                    body.increment = increment;
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::variable_stencil",
                                  nb_interior[1] * nb_interior[2], 0,
                                  nb_interior[0], body);
                    });
                }

                template <typename T>
                void variable_stencil_impl(
                    int device, const T * stencil, const T * x, T * y,
                    Index_t nb_components, Index_t nb_half,
                    const Index_t * nb_interior, const Index_t * node_stride,
                    Index_t node_stride_dof, const Index_t * stencil_stride,
                    Index_t stencil_stride_dof, const Index_t * node_offset,
                    const Index_t * stencil_offset, T alpha,
                    bool increment) {
                    switch (nb_components) {
                    case 1:
                        variable_stencil_nc<T, 1>(
                            device, stencil, x, y, nb_half, nb_interior,
                            node_stride, node_stride_dof, stencil_stride,
                            stencil_stride_dof, node_offset, stencil_offset,
                            alpha, increment);
                        break;
                    case 2:
                        variable_stencil_nc<T, 2>(
                            device, stencil, x, y, nb_half, nb_interior,
                            node_stride, node_stride_dof, stencil_stride,
                            stencil_stride_dof, node_offset, stencil_offset,
                            alpha, increment);
                        break;
                    case 3:
                        variable_stencil_nc<T, 3>(
                            device, stencil, x, y, nb_half, nb_interior,
                            node_stride, node_stride_dof, stencil_stride,
                            stencil_stride_dof, node_offset, stencil_offset,
                            alpha, increment);
                        break;
                    default:
                        throw RuntimeError{"VariableStencilOperator: "
                                           "nb_components must be 1, 2 or 3"};
                    }
                }

                /* -------------------------------------------------------- */
                //! The sparse operator of the generic stencil, pixel by
                //! pixel; `transpose` swaps what is read and written
                template <typename T>
                struct Convolution {
                    const T * from;
                    T * to;
                    T alpha;
                    Index_t ny;
                    Index_t from_base, to_base;
                    Index_t from_stride[3], to_stride[3];
                    const Index_t * from_indices;
                    const Index_t * to_indices;
                    const Real * op_values;
                    const Index_t * quad_pt_indices;
                    const Real * weights;
                    Index_t nnz;
                    Index_t piece;  //!< entries of a line swept at a time
                    //! line: y + ny * z
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t y{line % ny};
                        const Index_t z{line / ny};
                        const Index_t from_line{from_base +
                                                z * from_stride[2] +
                                                y * from_stride[1]};
                        const Index_t to_line{to_base + z * to_stride[2] +
                                              y * to_stride[1]};
                        // Pieces of a line that stay in cache, and all
                        // coefficients on each: the loop over x is what the
                        // compiler vectorises. A device has one x per call.
                        for (Index_t xs{x0}; xs < x1; xs += piece) {
                            const Index_t xe{x1 - xs < piece ? x1
                                                             : xs + piece};
                            for (Index_t i{0}; i < nnz; ++i) {
                                const T w{weights != nullptr
                                              ? static_cast<T>(
                                                    load_constant(
                                                        weights +
                                                        load_constant(
                                                            quad_pt_indices +
                                                            i)))
                                              : T{1}};
                                const T scaled{alpha * w *
                                               static_cast<T>(
                                                   load_constant(op_values +
                                                                 i))};
                                const T * KOKKOS_RESTRICT in{
                                    from + from_line +
                                    load_constant(from_indices + i)};
                                T * KOKKOS_RESTRICT out{to + to_line +
                                                        load_constant(
                                                            to_indices + i)};
                                for (Index_t x{xs}; x < xe; ++x) {
                                    out[x * to_stride[0]] +=
                                        scaled *
                                        load_constant(in +
                                                      x * from_stride[0]);
                                }
                            }
                        }
                    }
                };

                template <typename T>
                void convolution_impl(
                    int device, const T * from, T * to, T alpha, Index_t nx,
                    Index_t ny, Index_t nz, Index_t from_base,
                    Index_t to_base, const Index_t * from_stride,
                    const Index_t * to_stride, const Index_t * from_indices,
                    const Index_t * to_indices, const Real * op_values,
                    const Index_t * quad_pt_indices, const Real * weights,
                    Index_t nnz) {
                    Convolution<T> body{};
                    body.from = from;
                    body.to = to;
                    body.alpha = alpha;
                    body.ny = ny;
                    body.from_base = from_base;
                    body.to_base = to_base;
                    for (int a{0}; a < 3; ++a) {
                        body.from_stride[a] = from_stride[a];
                        body.to_stride[a] = to_stride[a];
                    }
                    body.from_indices = from_indices;
                    body.to_indices = to_indices;
                    body.op_values = op_values;
                    body.quad_pt_indices = quad_pt_indices;
                    body.weights = weights;
                    body.nnz = nnz;
                    GridTraversalParams line{};
                    line.nx = nx;
                    line.nodal_stride_x = from_stride[0];
                    line.quad_stride_x = to_stride[0];
                    body.piece = cpu::row_block_size(
                        line, static_cast<Index_t>(sizeof(T)));
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::convolution", ny * nz,
                                  0, nx, body);
                    });
                }

                /* -------------------------------------------------------- */
                template <typename T, class Element>
                struct NodalMoments {
                    using Q = MomentQuadrature<Element>;
                    const T * rho;
                    T * moments;
                    T * moment_gradients;
                    Index_t ny;
                    Index_t rs[3], ms[3];
                    Index_t mom_stride_c;
                    T cell_volume;
                    // The quadrature in the precision of the kernel, held
                    // by the kernel: the tables of the element are host
                    // data that a device cannot read
                    T N[Q::NbQuad][Q::NbNodes];
                    T W[Q::NbQuad];
                    //! Offset of corner n of a cell from its first corner
                    KOKKOS_INLINE_FUNCTION Index_t
                    shift(const Index_t n) const {
                        constexpr Index_t D{Q::SpatialDim};
                        Index_t s{fem_node_offset(n, D - 1) * rs[0] +
                                  fem_node_offset(n, D - 2) * rs[1]};
                        if (D == 3) {
                            s += fem_node_offset(n, 0) * rs[2];
                        }
                        return s;
                    }
                    //! line: iy + ny * iz
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t iy{line % ny};
                        const Index_t iz{line / ny};
                        for (Index_t ix{x0}; ix < x1; ++ix) {
                            const Index_t r0{ix * rs[0] + iy * rs[1] +
                                             iz * rs[2]};
                            T value[NB_NODAL_MOMENTS]{};
                            T grad[NB_NODAL_MOMENTS]{};
                            // the cells around the node: it is their
                            // corner c
                            for (Index_t c{0}; c < Q::NbNodes; ++c) {
                                const Index_t e0{r0 - shift(c)};
                                for (Index_t q{0}; q < Q::NbQuad; ++q) {
                                    T rho_q{};
                                    for (Index_t n{0}; n < Q::NbNodes; ++n) {
                                        rho_q +=
                                            N[q][n] *
                                            load_constant(rho + e0 +
                                                          shift(n));
                                    }
                                    const T w{W[q]};
                                    if (c == 0) {
                                        T pv{rho_q * rho_q};
                                        for (Index_t j{0};
                                             j < NB_NODAL_MOMENTS; ++j) {
                                            value[j] += w * pv;
                                            pv *= rho_q;
                                        }
                                    }
                                    const T wN{w * N[q][c]};
                                    T p{rho_q};
                                    for (Index_t j{0}; j < NB_NODAL_MOMENTS;
                                         ++j) {
                                        grad[j] +=
                                            wN *
                                            static_cast<T>(
                                                j + FIRST_NODAL_MOMENT) *
                                            p;
                                        p *= rho_q;
                                    }
                                }
                            }
                            const Index_t m0{ix * ms[0] + iy * ms[1] +
                                             iz * ms[2]};
                            for (Index_t j{0}; j < NB_NODAL_MOMENTS; ++j) {
                                moments[m0 + j * mom_stride_c] =
                                    value[j] * cell_volume;
                                moment_gradients[m0 + j * mom_stride_c] =
                                    grad[j] * cell_volume;
                            }
                        }
                    }
                };

                template <typename T, class Element>
                void nodal_moments_impl(
                    int device, const T * rho, T * moments,
                    T * moment_gradients, Index_t nx, Index_t ny, Index_t nz,
                    Index_t rho_stride_x, Index_t rho_stride_y,
                    Index_t rho_stride_z, Index_t mom_stride_x,
                    Index_t mom_stride_y, Index_t mom_stride_z,
                    Index_t mom_stride_c, T cell_volume) {
                    using Q = MomentQuadrature<Element>;
                    NodalMoments<T, Element> body{
                        rho,
                        moments,
                        moment_gradients,
                        ny,
                        {rho_stride_x, rho_stride_y, rho_stride_z},
                        {mom_stride_x, mom_stride_y, mom_stride_z},
                        mom_stride_c,
                        cell_volume,
                        {},
                        {}};
                    for (Index_t q{0}; q < Q::NbQuad; ++q) {
                        body.W[q] = static_cast<T>(Q::weight(q));
                        for (Index_t n{0}; n < Q::NbNodes; ++n) {
                            body.N[q][n] = static_cast<T>(Q::shape(q, n));
                        }
                    }
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::nodal_moments", ny * nz,
                                  0, nx, body);
                    });
                }

                /* -------------------------------------------------------- */
                // The B matrix of an element is known when compiling: its
                // zeros are dropped from the sums, which unroll.

                //! sum_n B[q][d][n] u[n]
                template <typename T, class E, Index_t q, Index_t d,
                          Index_t n = 0>
                KOKKOS_FORCEINLINE_FUNCTION T bsum(const T * u) {
                    if constexpr (n == E::NbNodes) {
                        return T(0);
                    } else {
                        constexpr Real b = E::B[q][d][n];
                        if constexpr (b != Real(0)) {
                            return static_cast<T>(b) * u[n] +
                                   bsum<T, E, q, d, n + 1>(u);
                        } else {
                            return bsum<T, E, q, d, n + 1>(u);
                        }
                    }
                }

                template <typename T, class E, Index_t k = 0>
                KOKKOS_FORCEINLINE_FUNCTION void
                grad_store(const T * u, T * grad, Index_t base, Index_t gsq,
                           Index_t gsd, const T * inv_h, bool increment) {
                    constexpr Index_t Dim = E::SpatialDim;
                    if constexpr (k == E::NbQuad * Dim) {
                        return;
                    } else {
                        constexpr Index_t q = k / Dim;
                        constexpr Index_t d = k % Dim;
                        const T v{bsum<T, E, q, d>(u) * inv_h[d]};
                        const Index_t idx{base + q * gsq + d * gsd};
                        if (increment) {
                            grad[idx] += v;
                        } else {
                            grad[idx] = v;
                        }
                        grad_store<T, E, k + 1>(u, grad, base, gsq, gsd,
                                                inv_h, increment);
                    }
                }

                //! What the quadrature points of one cell give its corner m
                template <typename T, class E, Index_t m, Index_t k = 0>
                KOKKOS_FORCEINLINE_FUNCTION T
                div_node(const T * g, Index_t base, Index_t gsq, Index_t gsd,
                         const T (&coeff)[E::NbQuad][E::SpatialDim]) {
                    constexpr Index_t Dim = E::SpatialDim;
                    if constexpr (k == E::NbQuad * Dim) {
                        return T(0);
                    } else {
                        constexpr Index_t q = k / Dim;
                        constexpr Index_t d = k % Dim;
                        constexpr Real b = E::B[q][d][m];
                        const T rest{div_node<T, E, m, k + 1>(g, base, gsq,
                                                              gsd, coeff)};
                        if constexpr (b != Real(0)) {
                            return coeff[q][d] * static_cast<T>(b) *
                                       load_constant(g + base + q * gsq +
                                                     d * gsd) +
                                   rest;
                        } else {
                            return rest;
                        }
                    }
                }

                //! The cells around a node, of which it is corner `po`
                template <typename T, class E, Index_t po = 0>
                KOKKOS_FORCEINLINE_FUNCTION T
                div_gather(const T * g, const Index_t * c,
                           const Index_t * gstride, Index_t gsq, Index_t gsd,
                           const T (&coeff)[E::NbQuad][E::SpatialDim]) {
                    constexpr Index_t Dim = E::SpatialDim;
                    if constexpr (po == (Index_t(1) << Dim)) {
                        return T(0);
                    } else {
                        Index_t base{0};
                        for (Index_t d{0}; d < Dim; ++d) {
                            base += (c[d] - kernel_node_offset<Dim>(po, d)) *
                                    gstride[d];
                        }
                        return div_node<T, E, po>(g, base, gsq, gsd, coeff) +
                               div_gather<T, E, po + 1>(g, c, gstride, gsq,
                                                        gsd, coeff);
                    }
                }

                //! Splits a line into the indices of all axes but the last
                template <Index_t Dim>
                KOKKOS_INLINE_FUNCTION void
                split_line(const Index_t line, const Index_t * extent,
                           Index_t * c) {
                    Index_t rest{line};
                    for (Index_t d{Dim - 2}; d >= 0; --d) {
                        c[d] = rest % extent[d];
                        rest /= extent[d];
                    }
                }

                template <typename T, class E>
                struct FemGradient {
                    const T * nodal;
                    T * grad;
                    Index_t extent[E::SpatialDim];  //!< cells per axis
                    Index_t nstride[E::SpatialDim];
                    Index_t gstride[E::SpatialDim];
                    Index_t gsq, gsd;
                    T inv_h[E::SpatialDim];
                    bool increment;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        constexpr Index_t Dim = E::SpatialDim;
                        Index_t c[Dim];
                        split_line<Dim>(line, extent, c);
                        Index_t nbase{0}, gbase{0};
                        for (Index_t d{0}; d < Dim - 1; ++d) {
                            nbase += c[d] * nstride[d];
                            gbase += c[d] * gstride[d];
                        }
                        Index_t node[E::NbNodes];
                        for (Index_t n{0}; n < E::NbNodes; ++n) {
                            node[n] = 0;
                            for (Index_t d{0}; d < Dim; ++d) {
                                node[n] += ((n >> d) & 1) * nstride[d];
                            }
                        }
                        for (Index_t x{x0}; x < x1; ++x) {
                            T u[E::NbNodes];
                            for (Index_t n{0}; n < E::NbNodes; ++n) {
                                u[n] = load_constant(
                                    nodal + nbase + x * nstride[Dim - 1] +
                                    node[n]);
                            }
                            grad_store<T, E>(u, grad,
                                             gbase + x * gstride[Dim - 1],
                                             gsq, gsd, inv_h, increment);
                        }
                    }
                };

                template <typename T, class E>
                struct FemDivergence {
                    const T * g;
                    T * nodal;
                    Index_t lo[E::SpatialDim];
                    Index_t extent[E::SpatialDim];  //!< owned nodes
                    Index_t nstride[E::SpatialDim];
                    Index_t gstride[E::SpatialDim];
                    Index_t gsq, gsd;
                    T coeff[E::NbQuad][E::SpatialDim];
                    bool increment;
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        constexpr Index_t Dim = E::SpatialDim;
                        Index_t c[Dim];
                        split_line<Dim>(line, extent, c);
                        Index_t base{0};
                        for (Index_t d{0}; d < Dim - 1; ++d) {
                            c[d] += lo[d];
                            base += c[d] * nstride[d];
                        }
                        for (Index_t x{x0}; x < x1; ++x) {
                            c[Dim - 1] = x + lo[Dim - 1];
                            const T contrib{div_gather<T, E>(
                                g, c, gstride, gsq, gsd, coeff)};
                            const Index_t idx{base +
                                              c[Dim - 1] * nstride[Dim - 1]};
                            if (increment) {
                                nodal[idx] += contrib;
                            } else {
                                nodal[idx] = contrib;
                            }
                        }
                    }
                };

                /**
                 * Whether the quadrature points of `E` lie in two layers
                 * along the contiguous axis, in each of which the corners
                 * 2k and 2k + 1 share a gradient across the axis in the
                 * same proportion and take opposite ones along it. This is
                 * so for the full Q1 elements, whose shape functions are
                 * products. `layer_share` is the part of corner 2k.
                 */
                template <class E>
                constexpr Real layer_share(const Index_t q) {
                    return E::B[q][0][0] / (E::B[q][0][0] + E::B[q][0][1]);
                }

                template <class E>
                constexpr bool has_layers() {
                    constexpr Index_t Dim{E::SpatialDim};
                    constexpr Real tolerance{1e-14};
                    if (E::NbQuad != (Index_t{1} << Dim)) {
                        return false;
                    }
                    const auto differ{[](const Real a, const Real b) {
                        return a - b > tolerance || b - a > tolerance;
                    }};
                    for (Index_t q{0}; q < E::NbQuad; ++q) {
                        const Real share{layer_share<E>(
                            q < E::NbQuad / 2 ? 0 : E::NbQuad / 2)};
                        for (Index_t n{0}; n < E::NbNodes; n += 2) {
                            for (Index_t d{0}; d < Dim - 1; ++d) {
                                const Real lower{E::B[q][d][n]};
                                const Real upper{E::B[q][d][n + 1]};
                                if (differ(lower, share * (lower + upper))) {
                                    return false;
                                }
                            }
                            if (differ(E::B[q][Dim - 1][n],
                                       -E::B[q][Dim - 1][n + 1])) {
                                return false;
                            }
                        }
                    }
                    return true;
                }

                /**
                 * `FemDivergence` for a host, in loops over x that the
                 * compiler vectorises. A node gathers from the 2^Dim cells
                 * around it (a scatter from the cells would need fewer
                 * operations, but threads would write to the same node).
                 *
                 * With the full Q1 elements that is a lot to compute. Both
                 * corners of a cell along the line need the same products,
                 * see `has_layers`: `PIECE` nodes of a line are worked on
                 * at a time, and for the cells along them the shares of
                 * both corners are computed together.
                 */
                template <typename T, class E>
                struct HostFemDivergence {
                    static constexpr Index_t DIM{E::SpatialDim};
                    static constexpr Index_t NB_QUAD{E::NbQuad};
                    static constexpr Index_t NB_LAYER{NB_QUAD / 2};
                    static constexpr Index_t PIECE{64};

                    FemDivergence<T, E> node;
                    //! Of a pair of corners 2k and 2k + 1: the larger of
                    //! their weights across the line, or the weight of the
                    //! second one along it
                    T weight[E::NbNodes / 2][NB_QUAD][DIM];
                    //! What the corners get of the product with the larger
                    //! weight across the line, by layer: one of them all of
                    //! it. (With shares of the sum of both weights, the
                    //! product could overflow where those of the corners do
                    //! not.)
                    T to_lower[2], to_upper[2];

                    explicit HostFemDivergence(
                        const FemDivergence<T, E> & node)
                        : node{node}, weight{}, to_lower{}, to_upper{} {
                        if constexpr (has_layers<E>()) {
                            Real larger[2];
                            for (Index_t layer{0}; layer < 2; ++layer) {
                                const Real share{
                                    layer_share<E>(layer * NB_LAYER)};
                                larger[layer] =
                                    std::max(share, Real(1) - share);
                                to_lower[layer] =
                                    static_cast<T>(share / larger[layer]);
                                to_upper[layer] = static_cast<T>(
                                    (Real(1) - share) / larger[layer]);
                            }
                            for (Index_t k{0}; k < E::NbNodes / 2; ++k) {
                                for (Index_t q{0}; q < NB_QUAD; ++q) {
                                    for (Index_t d{0}; d < DIM; ++d) {
                                        Real factor{E::B[q][d][2 * k + 1]};
                                        if (d < DIM - 1) {
                                            factor += E::B[q][d][2 * k];
                                            factor *= larger[q / NB_LAYER];
                                        }
                                        weight[k][q][d] =
                                            node.coeff[q][d] *
                                            static_cast<T>(factor);
                                    }
                                }
                            }
                        }
                    }

                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        if (node.nstride[DIM - 1] != 1 ||
                            node.gstride[DIM - 1] != 1) {
                            node(line, x0, x1);
                            return;
                        }
                        Index_t c[DIM];
                        split_line<DIM>(line, node.extent, c);
                        Index_t base{node.lo[DIM - 1]};
                        for (Index_t d{0}; d < DIM - 1; ++d) {
                            c[d] += node.lo[d];
                            base += c[d] * node.nstride[d];
                        }
                        if constexpr (has_layers<E>()) {
                            for (Index_t x{x0}; x < x1; x += PIECE) {
                                piece(c, x, x1 - x < PIECE ? x1 - x : PIECE,
                                      node.nodal + base + x);
                            }
                        } else if (node.increment) {
                            whole<true>(c, node.nodal + base + x0, x0,
                                        x1 - x0);
                        } else {
                            whole<false>(c, node.nodal + base + x0, x0,
                                         x1 - x0);
                        }
                    }

                 private:
                    //! All terms of a node in one loop over the line
                    template <bool Increment>
                    KOKKOS_INLINE_FUNCTION void
                    whole(const Index_t * c, T * KOKKOS_RESTRICT out,
                          const Index_t x0, const Index_t n) const {
                        // Copies: the compiler sees that the loop does not
                        // write to them
                        T coeff[NB_QUAD][DIM];
                        for (Index_t q{0}; q < NB_QUAD; ++q) {
                            for (Index_t d{0}; d < DIM; ++d) {
                                coeff[q][d] = node.coeff[q][d];
                            }
                        }
                        Index_t stride[DIM], first[DIM];
                        for (Index_t d{0}; d < DIM - 1; ++d) {
                            stride[d] = node.gstride[d];
                            first[d] = c[d];
                        }
                        stride[DIM - 1] = 1;
                        first[DIM - 1] = node.lo[DIM - 1] + x0;
                        const T * const g{node.g};
                        const Index_t gsq{node.gsq}, gsd{node.gsd};
                        MUGRID_INDEPENDENT_ENTRIES
                        for (Index_t i = 0; i < n; ++i) {
                            Index_t at[DIM];
                            for (Index_t d{0}; d < DIM; ++d) {
                                at[d] = first[d] + (d == DIM - 1 ? i : 0);
                            }
                            const T sum{div_gather<T, E>(g, at, stride, gsq,
                                                         gsd, coeff)};
                            if constexpr (Increment) {
                                out[i] += sum;
                            } else {
                                out[i] = sum;
                            }
                        }
                    }

                    //! The `n` nodes of a line from x on
                    KOKKOS_INLINE_FUNCTION void
                    piece(Index_t * c, const Index_t x, const Index_t n,
                          T * KOKKOS_RESTRICT out) const {
                        // What the n + 1 cells from x - 1 on give to their
                        // lower and to their upper node along the line
                        T lower[PIECE + 1], upper[PIECE + 1];
                        for (Index_t i{0}; i <= n; ++i) {
                            lower[i] = T(0);
                            upper[i] = T(0);
                        }
                        c[DIM - 1] = node.lo[DIM - 1] + x - 1;
                        for (Index_t pair{0}; pair < E::NbNodes / 2; ++pair) {
                            for (int layer{0}; layer < 2; ++layer) {
                                add_layer(
                                    c, pair, layer, n + 1, lower, upper,
                                    std::make_index_sequence<
                                        NB_LAYER * (DIM - 1)>{},
                                    std::make_index_sequence<NB_LAYER>{});
                            }
                        }
                        if (node.increment) {
                            for (Index_t i{0}; i < n; ++i) {
                                out[i] += lower[i + 1] + upper[i];
                            }
                        } else {
                            for (Index_t i{0}; i < n; ++i) {
                                out[i] = lower[i + 1] + upper[i];
                            }
                        }
                    }

                    /**
                     * Adds what a layer of quadrature points gives to the
                     * nodes that are corner 2 * `pair` and the next one of
                     * `nb` cells in a line. `A` counts the
                     * points and the directions across the line, `L` the
                     * points for the direction along it.
                     */
                    template <std::size_t... A, std::size_t... L>
                    KOKKOS_FORCEINLINE_FUNCTION void
                    add_layer(const Index_t * c, const Index_t pair,
                              const int layer, const Index_t nb,
                              T * KOKKOS_RESTRICT lower,
                              T * KOKKOS_RESTRICT upper,
                              std::index_sequence<A...>,
                              std::index_sequence<L...>) const {
                        const Index_t q0{layer * NB_LAYER};
                        const T * first{node.g + q0 * node.gsq};
                        for (Index_t d{0}; d < DIM; ++d) {
                            first += (c[d] -
                                      (d == DIM - 1
                                           ? 0
                                           : kernel_node_offset<DIM>(2 * pair,
                                                                     d))) *
                                     node.gstride[d];
                        }
                        const T * const across[]{
                            first + (A % NB_LAYER) * node.gsq +
                            (A / NB_LAYER) * node.gsd...};
                        const T * const along[]{first + L * node.gsq +
                                                (DIM - 1) * node.gsd...};
                        const T a[]{weight[pair][q0 + A % NB_LAYER]
                                          [A / NB_LAYER]...};
                        const T l[]{weight[pair][q0 + L][DIM - 1]...};
                        const T part_lower{to_lower[layer]};
                        const T part_upper{to_upper[layer]};
                        MUGRID_INDEPENDENT_ENTRIES
                        for (Index_t i = 0; i < nb; ++i) {
                            const T both{((a[A] * across[A][i]) + ...)};
                            const T difference{((l[L] * along[L][i]) + ...)};
                            lower[i] += part_lower * both - difference;
                            upper[i] += part_upper * both + difference;
                        }
                    }
                };

                template <class E, typename T>
                void fem_gradient_impl(
                    int device, const T * nodal, T * grad, const Index_t * nb,
                    const Index_t * nstride, const Index_t * gstride,
                    Index_t gsq, Index_t gsd, const T * h, T alpha,
                    bool increment) {
                    constexpr Index_t Dim = E::SpatialDim;
                    FemGradient<T, E> body{};
                    body.nodal = nodal;
                    body.grad = grad;
                    Index_t nb_lines{1};
                    for (Index_t d{0}; d < Dim; ++d) {
                        // a cell needs the node after it
                        body.extent[d] = nb[d] - 1;
                        body.nstride[d] = nstride[d];
                        body.gstride[d] = gstride[d];
                        body.inv_h[d] = alpha / h[d];
                        if (body.extent[d] <= 0) {
                            return;
                        }
                        if (d < Dim - 1) {
                            nb_lines *= body.extent[d];
                        }
                    }
                    body.gsq = gsq;
                    body.gsd = gsd;
                    body.increment = increment;
                    run_on(device, [&](const auto & execution) {
                        for_lines(execution, "muGrid::fem_gradient", nb_lines,
                                  0, body.extent[Dim - 1], body);
                    });
                }

                template <class E, typename T>
                void fem_divergence_impl(
                    int device, const T * grad, T * nodal, const Index_t * lo,
                    const Index_t * nb, const Index_t * nstride,
                    const Index_t * gstride, Index_t gsq, Index_t gsd,
                    const T * h, const T * quad_weights, T alpha,
                    bool increment) {
                    constexpr Index_t Dim = E::SpatialDim;
                    FemDivergence<T, E> body{};
                    body.g = grad;
                    body.nodal = nodal;
                    Index_t nb_lines{1};
                    for (Index_t d{0}; d < Dim; ++d) {
                        body.lo[d] = lo[d];
                        body.extent[d] = nb[d];
                        body.nstride[d] = nstride[d];
                        body.gstride[d] = gstride[d];
                        if (nb[d] == 0) {
                            return;  // empty subdomain
                        }
                        if (d < Dim - 1) {
                            nb_lines *= nb[d];
                        }
                    }
                    body.gsq = gsq;
                    body.gsd = gsd;
                    for (Index_t q{0}; q < E::NbQuad; ++q) {
                        for (Index_t d{0}; d < Dim; ++d) {
                            body.coeff[q][d] = alpha * quad_weights[q] / h[d];
                        }
                    }
                    body.increment = increment;
                    run_on(device, [&](const auto & execution) {
                        using Execution = std::decay_t<decltype(execution)>;
                        const auto run{[&](const auto & lines) {
                            for_lines(execution, "muGrid::fem_divergence",
                                      nb_lines, 0, body.extent[Dim - 1],
                                      lines);
                        }};
                        if constexpr (Kokkos::SpaceAccessibility<
                                          Execution,
                                          Kokkos::HostSpace>::accessible) {
                            run(HostFemDivergence<T, E>{body});
                        } else {
                            run(body);
                        }
                    });
                }

                /* -------------------------------------------------------- */
                /**
                 * The fused isotropic stiffness. A node gathers from the
                 * 2^Dim elements around it, of which it is corner `corner`
                 * (x the lowest bit), the rows of K_e u_e that are its
                 * own. `Piece` nodes of a line are worked on at a time,
                 * coefficient by coefficient, so the loops over x are what
                 * the compiler vectorises. A device has kernels of its own
                 * for the same sums, `StiffnessNode` and `StiffnessTile`.
                 */
                template <typename T, int Dim, int Piece>
                struct Stiffness {
                    static constexpr int NB_NODES{1 << Dim};
                    static constexpr int NB_ELEM_DOFS{NB_NODES * Dim};
                    const T * u;
                    const T * lambda;
                    const T * mu;
                    T * force;
                    Index_t ny;
                    Index_t us[3], ms[3], fs[3];
                    Index_t ud, fd;
                    T alpha, lambda_uniform, mu_uniform;
                    bool increment, uniform;
                    T G[NB_ELEM_DOFS * NB_ELEM_DOFS];
                    T V[NB_ELEM_DOFS * NB_ELEM_DOFS];

                    //! Offset of corner `corner` of an element from its
                    //! first one
                    KOKKOS_INLINE_FUNCTION Index_t
                    corner_offset(const int corner,
                                  const Index_t * stride) const {
                        Index_t offset{0};
                        for (int a{0}; a < Dim; ++a) {
                            offset += ((corner >> a) & 1) * stride[a];
                        }
                        return offset;
                    }

                    //! line: iy + ny * iz
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t iy{line % ny};
                        const Index_t iz{line / ny};
                        const Index_t u_line{iy * us[1] +
                                             (Dim == 3 ? iz * us[2] : 0)};
                        const Index_t m_line{iy * ms[1] +
                                             (Dim == 3 ? iz * ms[2] : 0)};
                        const Index_t f_line{iy * fs[1] +
                                             (Dim == 3 ? iz * fs[2] : 0)};
                        for (Index_t xs{x0}; xs < x1; xs += Piece) {
                            const int n{static_cast<int>(
                                x1 - xs < Piece ? x1 - xs : Piece)};
                            T f[Dim][Piece];
                            for (int d{0}; d < Dim; ++d) {
                                for (int i{0}; i < n; ++i) {
                                    f[d][i] = T(0);
                                }
                            }
                            for (int corner{0}; corner < NB_NODES; ++corner) {
                                // the element of which the node is `corner`
                                const T * KOKKOS_RESTRICT ue{
                                    u + u_line + xs * us[0] -
                                    corner_offset(corner, us)};
                                const Index_t me{m_line + xs * ms[0] -
                                                 corner_offset(corner, ms)};
                                for (int d{0}; d < Dim; ++d) {
                                    const int row{(corner * Dim + d) *
                                                  NB_ELEM_DOFS};
                                    T gu[Piece], vu[Piece];
                                    for (int i{0}; i < n; ++i) {
                                        gu[i] = T(0);
                                        vu[i] = T(0);
                                    }
                                    for (int node{0}; node < NB_NODES;
                                         ++node) {
                                        const Index_t at{
                                            corner_offset(node, us)};
                                        for (int c{0}; c < Dim; ++c) {
                                            const T g{G[row + node * Dim +
                                                        c]};
                                            const T v{V[row + node * Dim +
                                                        c]};
                                            if (g == T(0) && v == T(0)) {
                                                continue;
                                            }
                                            const T * KOKKOS_RESTRICT uc{
                                                ue + at + c * ud};
                                            for (int i{0}; i < n; ++i) {
                                                const T value{
                                                    load_constant(
                                                        uc + i * us[0])};
                                                gu[i] += g * value;
                                                vu[i] += v * value;
                                            }
                                        }
                                    }
                                    if (uniform) {
                                        for (int i{0}; i < n; ++i) {
                                            f[d][i] +=
                                                T(2) * mu_uniform * gu[i] +
                                                lambda_uniform * vu[i];
                                        }
                                    } else {
                                        for (int i{0}; i < n; ++i) {
                                            f[d][i] +=
                                                T(2) *
                                                    load_constant(
                                                        mu + me +
                                                        i * ms[0]) *
                                                    gu[i] +
                                                load_constant(lambda + me +
                                                              i * ms[0]) *
                                                    vu[i];
                                        }
                                    }
                                }
                            }
                            for (int d{0}; d < Dim; ++d) {
                                T * KOKKOS_RESTRICT out{
                                    force + f_line + xs * fs[0] + d * fd};
                                if (increment) {
                                    for (int i{0}; i < n; ++i) {
                                        out[i * fs[0]] += alpha * f[d][i];
                                    }
                                } else {
                                    for (int i{0}; i < n; ++i) {
                                        out[i * fs[0]] = alpha * f[d][i];
                                    }
                                }
                            }
                        }
                    }
                };

                /**
                 * What `body` adds up for one node, for a device: `f` from
                 * `value(c, x, y, z)`, component c of the displacement of
                 * the neighbour x, y, z (-1, 0 or 1) away. Everything
                 * unrolls.
                 */
                template <bool Uniform, typename T, int Dim, typename Value>
                KOKKOS_FORCEINLINE_FUNCTION void
                stiffness_gather(const Stiffness<T, Dim, 1> & body,
                                 const Index_t material, const Value & value,
                                 T * f) {
                    constexpr int NB_NODES{1 << Dim};
                    constexpr int NB_ELEM_DOFS{NB_NODES * Dim};
                    MUGRID_UNROLL
                    for (int corner = 0; corner < NB_NODES; ++corner) {
                        // the element of which the node is `corner`
                        T two_mu{T(2) * body.mu_uniform};
                        T lam{body.lambda_uniform};
                        if constexpr (not Uniform) {
                            const Index_t at{
                                material -
                                body.corner_offset(corner, body.ms)};
                            two_mu = T(2) * load_constant(body.mu + at);
                            lam = load_constant(body.lambda + at);
                        }
                        MUGRID_UNROLL
                        for (int d = 0; d < Dim; ++d) {
                            const int row{(corner * Dim + d) * NB_ELEM_DOFS};
                            T gu{0}, vu{0};
                            MUGRID_UNROLL
                            for (int j = 0; j < NB_ELEM_DOFS; ++j) {
                                const int node{j / Dim};
                                const T uj{value(
                                    j % Dim, (node & 1) - (corner & 1),
                                    ((node >> 1) & 1) - ((corner >> 1) & 1),
                                    ((node >> 2) & 1) - ((corner >> 2) & 1))};
                                gu += body.G[row + j] * uj;
                                vu += body.V[row + j] * uj;
                            }
                            f[d] += two_mu * gu + lam * vu;
                        }
                    }
                }

                //! Writes the force of the node at `out`
                template <typename T, int Dim>
                KOKKOS_FORCEINLINE_FUNCTION void
                stiffness_store(const Stiffness<T, Dim, 1> & body,
                                const Index_t out, const T * f) {
                    MUGRID_UNROLL
                    for (int d = 0; d < Dim; ++d) {
                        T & force{body.force[out + d * body.fd]};
                        force = body.increment ? force + body.alpha * f[d]
                                               : body.alpha * f[d];
                    }
                }

                //! The stiffness in 2D on a device, a node per thread,
                //! which loads the nine displacements it needs once
                template <typename T, bool Uniform>
                struct StiffnessNode {
                    Stiffness<T, 2, 1> s;

                    //! The displacements around the node
                    struct Neighbours {
                        T u[2][9];
                        KOKKOS_FORCEINLINE_FUNCTION T
                        operator()(const int c, const int x, const int y,
                                   const int /*z*/) const {
                            return this->u[c][x + 1 + 3 * (y + 1)];
                        }
                    };

                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t iy, const Index_t ix,
                               const Index_t /*ix + 1*/) const {
                        const T * centre{s.u + ix * s.us[0] + iy * s.us[1]};
                        Neighbours neighbours;
                        MUGRID_UNROLL
                        for (int i = 0; i < 18; ++i) {
                            neighbours.u[i / 9][i % 9] = load_constant(
                                centre + (i % 3 - 1) * s.us[0] +
                                (i % 9 / 3 - 1) * s.us[1] + i / 9 * s.ud);
                        }
                        T f[2]{T(0), T(0)};
                        stiffness_gather<Uniform>(
                            s, ix * s.ms[0] + iy * s.ms[1], neighbours, f);
                        stiffness_store(s, ix * s.fs[0] + iy * s.fs[1], f);
                    }
                };

                /**
                 * The same in 3D for a team of device threads, a node per
                 * thread: a tile of nodes, whose displacements the team
                 * first copies with a halo of one node to its scratch
                 * memory. 27 threads need each of them.
                 */
                template <typename T, bool Uniform, typename Execution>
                struct StiffnessTile {
                    static constexpr int TX{8}, TY{8}, TZ{4};
                    static constexpr int NB_THREADS{TX * TY * TZ};
                    static constexpr int SX{TX + 2}, SY{TY + 2}, SZ{TZ + 2};
                    static constexpr int NB_STAGED{SX * SY * SZ};
                    // Two teams at a time per compute unit, for one to
                    // work while the other waits
                    using Policy =
                        Kokkos::TeamPolicy<Execution,
                                           Kokkos::LaunchBounds<NB_THREADS,
                                                                2>>;
                    using Member = typename Policy::member_type;
                    using Scratch = Kokkos::View<
                        T *, typename Execution::scratch_memory_space,
                        Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

                    Stiffness<T, 3, 1> s;
                    int nb[3];     //!< nodes
                    int tiles[2];  //!< tiles along x and y

                    //! The displacements around a node of the tile
                    struct Neighbours {
                        const T * u[3];
                        KOKKOS_FORCEINLINE_FUNCTION T
                        operator()(const int c, const int x, const int y,
                                   const int z) const {
                            return this->u[c][x + SX * (y + SY * z)];
                        }
                    };

                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Member & team) const {
                        const Scratch staged[3]{
                            Scratch{team.team_scratch(0), NB_STAGED},
                            Scratch{team.team_scratch(0), NB_STAGED},
                            Scratch{team.team_scratch(0), NB_STAGED}};
                        const int tile{static_cast<int>(team.league_rank())};
                        const int rank{static_cast<int>(team.team_rank())};
                        const int bx{tile % tiles[0] * TX};
                        const int by{tile / tiles[0] % tiles[1] * TY};
                        const int bz{tile / tiles[0] / tiles[1] * TZ};
                        for (int i{rank}; i < NB_STAGED; i += NB_THREADS) {
                            // There is one layer of ghosts: threads past
                            // the end of the grid stay within it
                            const int x{Kokkos::min(bx - 1 + i % SX, nb[0])};
                            const int y{
                                Kokkos::min(by - 1 + i / SX % SY, nb[1])};
                            const int z{
                                Kokkos::min(bz - 1 + i / (SX * SY), nb[2])};
                            const Index_t at{x * s.us[0] + y * s.us[1] +
                                             z * s.us[2]};
                            MUGRID_UNROLL
                            for (int c = 0; c < 3; ++c) {
                                staged[c](i) =
                                    load_constant(s.u + at + c * s.ud);
                            }
                        }
                        team.team_barrier();

                        const int tx{rank % TX};
                        const int ty{rank / TX % TY};
                        const int tz{rank / (TX * TY)};
                        const Index_t ix{bx + tx}, iy{by + ty}, iz{bz + tz};
                        if (ix >= nb[0] || iy >= nb[1] || iz >= nb[2]) {
                            return;
                        }
                        const int own{tx + 1 +
                                      SX * (ty + 1 + SY * (tz + 1))};
                        const Neighbours neighbours{
                            {staged[0].data() + own, staged[1].data() + own,
                             staged[2].data() + own}};
                        T f[3]{T(0), T(0), T(0)};
                        stiffness_gather<Uniform>(
                            s,
                            ix * s.ms[0] + iy * s.ms[1] + iz * s.ms[2],
                            neighbours, f);
                        stiffness_store(s,
                                        ix * s.fs[0] + iy * s.fs[1] +
                                            iz * s.fs[2],
                                        f);
                    }
                };

                template <bool Uniform, typename T, typename Execution>
                void stiffness_tiles(const Execution & execution,
                                     const char * name,
                                     const Stiffness<T, 3, 1> & body,
                                     const Index_t * nb_nodes) {
                    using Tile = StiffnessTile<T, Uniform, Execution>;
                    Tile tile{body, {}, {}};
                    for (int a{0}; a < 3; ++a) {
                        tile.nb[a] = static_cast<int>(nb_nodes[a]);
                        if (tile.nb[a] <= 0) {
                            return;
                        }
                    }
                    tile.tiles[0] = (tile.nb[0] + Tile::TX - 1) / Tile::TX;
                    tile.tiles[1] = (tile.nb[1] + Tile::TY - 1) / Tile::TY;
                    const int tiles_z{(tile.nb[2] + Tile::TZ - 1) / Tile::TZ};
                    typename Tile::Policy policy{
                        execution, tile.tiles[0] * tile.tiles[1] * tiles_z,
                        Tile::NB_THREADS};
                    policy.set_scratch_size(
                        0, Kokkos::PerTeam(
                               3 * Tile::Scratch::shmem_size(
                                       Tile::NB_STAGED)));
                    launch_for(name, policy, tile);
                    fence(execution, name);
                }

                template <typename T, int Dim, int Piece, typename Execution>
                void stiffness_run(
                    const Execution & execution, const T * displacement,
                    const T * lambda, const T * mu, T * force,
                    const Index_t * nb_nodes, const Index_t * disp_stride,
                    Index_t disp_stride_d, const Index_t * mat_stride,
                    const Index_t * force_stride, Index_t force_stride_d,
                    const Real * G, const Real * V, T alpha, bool increment,
                    bool uniform, T lambda_uniform, T mu_uniform) {
                    Stiffness<T, Dim, Piece> body{};
                    body.u = displacement;
                    body.lambda = lambda;
                    body.mu = mu;
                    body.force = force;
                    body.ny = nb_nodes[1];
                    for (int a{0}; a < 3; ++a) {
                        body.us[a] = a < Dim ? disp_stride[a] : 0;
                        body.ms[a] = a < Dim && !uniform ? mat_stride[a] : 0;
                        body.fs[a] = a < Dim ? force_stride[a] : 0;
                    }
                    body.ud = disp_stride_d;
                    body.fd = force_stride_d;
                    body.alpha = alpha;
                    body.lambda_uniform = lambda_uniform;
                    body.mu_uniform = mu_uniform;
                    body.increment = increment;
                    body.uniform = uniform;
                    constexpr int NN{Stiffness<T, Dim, Piece>::NB_ELEM_DOFS *
                                     Stiffness<T, Dim, Piece>::NB_ELEM_DOFS};
                    for (int i{0}; i < NN; ++i) {
                        body.G[i] = static_cast<T>(G[i]);
                        body.V[i] = static_cast<T>(V[i]);
                    }
                    const char * name{"muGrid::isotropic_stiffness"};
                    if constexpr (Piece > 1) {
                        for_lines(execution, name,
                                  nb_nodes[1] * (Dim == 3 ? nb_nodes[2] : 1),
                                  0, nb_nodes[0], body);
                    } else if constexpr (Dim == 2) {
                        if (uniform) {
                            for_lines(execution, name, nb_nodes[1], 0,
                                      nb_nodes[0],
                                      StiffnessNode<T, true>{body});
                        } else {
                            for_lines(execution, name, nb_nodes[1], 0,
                                      nb_nodes[0],
                                      StiffnessNode<T, false>{body});
                        }
                    } else {
                        if (uniform) {
                            stiffness_tiles<true>(execution, name, body,
                                                  nb_nodes);
                        } else {
                            stiffness_tiles<false>(execution, name, body,
                                                   nb_nodes);
                        }
                    }
                }

                //! Nodes of a line the host works on at a time
                constexpr int STIFFNESS_PIECE{128};

                //! Calls `kernel(execution, dim, piece)` for `dim` and the
                //! piece of the place, both as integral constants
                template <int HostPiece, typename Kernel>
                void run_stiffness(const int device, const int dim,
                                   const Kernel & kernel) {
                    if (dim != 2 && dim != 3) {
                        throw RuntimeError(
                            "isotropic stiffness: 2 or 3 dimensions");
                    }
                    run_on(device, [&](const auto & execution) {
                        using Execution =
                            std::remove_cv_t<std::remove_reference_t<
                                decltype(execution)>>;
                        constexpr bool on_host{Kokkos::SpaceAccessibility<
                            Execution, Kokkos::HostSpace>::accessible};
                        const std::integral_constant<
                            int, on_host ? HostPiece : 1>
                            piece{};
                        if (dim == 2) {
                            kernel(execution, std::integral_constant<int, 2>{},
                                   piece);
                        } else {
                            kernel(execution, std::integral_constant<int, 3>{},
                                   piece);
                        }
                    });
                }

                template <typename T>
                void isotropic_stiffness_impl(
                    int device, int dim, const T * displacement,
                    const T * lambda, const T * mu, T * force,
                    const Index_t * nb_nodes, const Index_t * disp_stride,
                    Index_t disp_stride_d, const Index_t * mat_stride,
                    const Index_t * force_stride, Index_t force_stride_d,
                    const Real * G, const Real * V, T alpha, bool increment,
                    bool uniform, T lambda_uniform, T mu_uniform) {
                    run_stiffness<STIFFNESS_PIECE>(
                        device, dim,
                        [&](const auto & execution, auto d, auto piece) {
                            stiffness_run<T, decltype(d)::value,
                                          decltype(piece)::value>(
                                execution, displacement, lambda, mu, force,
                                nb_nodes, disp_stride, disp_stride_d,
                                mat_stride, force_stride, force_stride_d, G,
                                V, alpha, increment, uniform, lambda_uniform,
                                mu_uniform);
                        });
                }

                /* -------------------------------------------------------- */
                // What else the stiffness operator computes; corner and
                // node n of an element are at
                // (n & 1, (n >> 1) & 1, (n >> 2) & 1).

                //! Strides and lines of a field for these kernels; the
                //! entries of a line are contiguous, which the compiler
                //! needs to know to vectorise
                struct Lattice {
                    Index_t y, z;
                    Index_t d;  //!< between components
                    KOKKOS_FORCEINLINE_FUNCTION Index_t
                    line(const Index_t iy, const Index_t iz) const {
                        return iy * this->y + iz * this->z;
                    }
                    KOKKOS_FORCEINLINE_FUNCTION Index_t
                    corner(const int n) const {
                        return (n & 1) + ((n >> 1) & 1) * this->y +
                               ((n >> 2) & 1) * this->z;
                    }
                };

                inline Lattice lattice(const int dim, const Index_t * stride,
                                       const Index_t stride_d) {
                    if (stride[0] != 1) {
                        throw RuntimeError("isotropic stiffness: the pixels "
                                           "of a line are not contiguous");
                    }
                    return {stride[1], dim == 3 ? stride[2] : 0, stride_d};
                }

                /**
                 * out = sum_e 2 mu_e Gu + lambda_e Vu over the elements
                 * around a node, with vectors Gu, Vu that are the same for
                 * all elements
                 */
                template <typename T, int Dim>
                struct StiffnessVectors {
                    static constexpr int NB_NODES{1 << Dim};
                    const T * lambda;
                    const T * mu;
                    T * out;
                    Index_t ny;
                    Lattice m, o;
                    T two_gu[NB_NODES * Dim];
                    T vu[NB_NODES * Dim];
                    //! line: iy + ny * iz
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t iy{line % ny}, iz{line / ny};
                        const Index_t pixel{m.line(iy, iz)};
                        T * KOKKOS_RESTRICT to{out + o.line(iy, iz)};
                        for (Index_t x{x0}; x < x1; ++x) {
                            T f[Dim]{};
                            MUGRID_UNROLL
                            for (int corner = 0; corner < NB_NODES;
                                 ++corner) {
                                // the element of which the node is `corner`
                                const Index_t at{pixel + x -
                                                 m.corner(corner)};
                                const T mu_e{load_constant(mu + at)};
                                const T lambda_e{load_constant(lambda + at)};
                                MUGRID_UNROLL
                                for (int d = 0; d < Dim; ++d) {
                                    f[d] += two_gu[corner * Dim + d] * mu_e +
                                            vu[corner * Dim + d] * lambda_e;
                                }
                            }
                            MUGRID_UNROLL
                            for (int d = 0; d < Dim; ++d) {
                                to[x + d * o.d] = f[d];
                            }
                        }
                    }
                };

                /**
                 * g_shear = a^T G b and g_vol = a^T V b of every element,
                 * with a and b the displacements of its nodes in two
                 * fields, each with an offset per node that is the same for
                 * all elements. `Piece` elements of a line at a time, as in
                 * `Stiffness`; 1 on a device, where the loops unroll.
                 */
                template <typename T, int Dim, int Piece>
                struct StiffnessSensitivity {
                    static constexpr int NB_NODES{1 << Dim};
                    static constexpr int NB_ELEM_DOFS{NB_NODES * Dim};
                    const T * forward;
                    const T * costate;
                    T * g_shear;
                    T * g_vol;
                    Index_t ny;
                    Lattice u, o;
                    T offset_a[NB_ELEM_DOFS];
                    T offset_b[NB_ELEM_DOFS];
                    T G[NB_ELEM_DOFS * NB_ELEM_DOFS];
                    T V[NB_ELEM_DOFS * NB_ELEM_DOFS];
                    //! line: ey + ny * ez
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1) const {
                        const Index_t ey{line % ny}, ez{line / ny};
                        for (Index_t xs{x0}; xs < x1; xs += Piece) {
                            const int n{static_cast<int>(
                                x1 - xs < Piece ? x1 - xs : Piece)};
                            T a[NB_ELEM_DOFS][Piece], b[NB_ELEM_DOFS][Piece];
                            const Index_t first{u.line(ey, ez) +
                                                xs};
                            MUGRID_UNROLL
                            for (int r = 0; r < NB_ELEM_DOFS; ++r) {
                                const Index_t at{first + u.corner(r / Dim) +
                                                 r % Dim * u.d};
                                for (int i{0}; i < n; ++i) {
                                    const Index_t k{at + i};
                                    a[r][i] = offset_a[r] +
                                              load_constant(forward + k);
                                    b[r][i] = offset_b[r] +
                                              load_constant(costate + k);
                                }
                            }
                            T shear[Piece], vol[Piece];
                            for (int i{0}; i < n; ++i) {
                                shear[i] = T(0);
                                vol[i] = T(0);
                            }
                            MUGRID_UNROLL
                            for (int r = 0; r < NB_ELEM_DOFS; ++r) {
                                T gb[Piece], vb[Piece];
                                for (int i{0}; i < n; ++i) {
                                    gb[i] = T(0);
                                    vb[i] = T(0);
                                }
                                MUGRID_UNROLL
                                for (int c = 0; c < NB_ELEM_DOFS; ++c) {
                                    const T g{G[r * NB_ELEM_DOFS + c]};
                                    const T v{V[r * NB_ELEM_DOFS + c]};
                                    for (int i{0}; i < n; ++i) {
                                        gb[i] += g * b[c][i];
                                        vb[i] += v * b[c][i];
                                    }
                                }
                                for (int i{0}; i < n; ++i) {
                                    shear[i] += a[r][i] * gb[i];
                                    vol[i] += a[r][i] * vb[i];
                                }
                            }
                            const Index_t out{o.line(ey, ez) +
                                              xs};
                            for (int i{0}; i < n; ++i) {
                                g_shear[out + i] = shear[i];
                                g_vol[out + i] = vol[i];
                            }
                        }
                    }
                };

                //! Sums of the entries of a tensor
                template <int N>
                struct TensorSum {
                    Real value[N];
                    KOKKOS_INLINE_FUNCTION TensorSum() {
                        MUGRID_UNROLL
                        for (int k = 0; k < N; ++k) {
                            value[k] = Real(0);
                        }
                    }
                    KOKKOS_INLINE_FUNCTION TensorSum &
                    operator+=(const TensorSum & other) {
                        MUGRID_UNROLL
                        for (int k = 0; k < N; ++k) {
                            value[k] += other.value[k];
                        }
                        return *this;
                    }
                };

                /**
                 * The sum over the elements of the stress
                 * 2 mu E + lambda tr(E) 1, where E is a macroscopic strain
                 * plus the symmetric gradient averaged over the element;
                 * each stress in the precision of the fields, the sum in
                 * double
                 */
                template <typename T, int Dim>
                struct StressSum {
                    static constexpr int NB_NODES{1 << Dim};
                    using value_type = TensorSum<Dim * Dim>;
                    const T * displacement;
                    const T * lambda;
                    const T * mu;
                    Index_t ny;
                    Lattice u, m;
                    T Dbar[Dim * NB_NODES];
                    T E_macro[Dim * Dim];
                    //! line: ey + ny * ez
                    KOKKOS_INLINE_FUNCTION void
                    operator()(const Index_t line, const Index_t x0,
                               const Index_t x1, value_type & sum) const {
                        const Index_t ey{line % ny}, ez{line / ny};
                        const Index_t first{u.line(ey, ez)};
                        const Index_t pixel{m.line(ey, ez)};
                        value_type line_sum{};
                        for (Index_t x{x0}; x < x1; ++x) {
                            // Short nested loops, which the host compiler
                            // unrolls as well
                            T value[NB_NODES][Dim];
                            MUGRID_UNROLL
                            for (int node = 0; node < NB_NODES; ++node) {
                                const Index_t at{first + x + u.corner(node)};
                                MUGRID_UNROLL
                                for (int c = 0; c < Dim; ++c) {
                                    value[node][c] = load_constant(
                                        displacement + at + c * u.d);
                                }
                            }
                            T g[Dim][Dim];  // d u_i / d x_j
                            MUGRID_UNROLL
                            for (int i = 0; i < Dim; ++i) {
                                MUGRID_UNROLL
                                for (int j = 0; j < Dim; ++j) {
                                    T entry{0};
                                    MUGRID_UNROLL
                                    for (int node = 0; node < NB_NODES;
                                         ++node) {
                                        entry += Dbar[j * NB_NODES + node] *
                                                 value[node][i];
                                    }
                                    g[i][j] = entry;
                                }
                            }
                            T E[Dim * Dim];
                            T trace{0};
                            MUGRID_UNROLL
                            for (int i = 0; i < Dim; ++i) {
                                MUGRID_UNROLL
                                for (int j = 0; j < Dim; ++j) {
                                    E[i * Dim + j] =
                                        E_macro[i * Dim + j] +
                                        static_cast<T>(0.5) *
                                            (g[i][j] + g[j][i]);
                                }
                                trace += E[i * (Dim + 1)];
                            }
                            const T two_mu{T(2) *
                                           load_constant(mu + pixel + x)};
                            const T pressure{
                                load_constant(lambda + pixel + x) * trace};
                            MUGRID_UNROLL
                            for (int k = 0; k < Dim * Dim; ++k) {
                                line_sum.value[k] += static_cast<Real>(
                                    two_mu * E[k] +
                                    (k % (Dim + 1) == 0 ? pressure : T(0)));
                            }
                        }
                        sum += line_sum;
                    }
                };

                //! Elements of a line the host works on at a time
                constexpr int ELEMENT_PIECE{32};

                template <typename T>
                void stiffness_vectors_impl(
                    int device, int dim, const T * lambda, const T * mu,
                    T * out, const Index_t * nb_nodes,
                    const Index_t * mat_stride, const Index_t * out_stride,
                    Index_t out_stride_d, const Real * Gu, const Real * Vu) {
                    run_stiffness<1>(
                        device, dim,
                        [&](const auto & execution, auto d, auto) {
                            constexpr int Dim{decltype(d)::value};
                            StiffnessVectors<T, Dim> body{};
                            body.lambda = lambda;
                            body.mu = mu;
                            body.out = out;
                            body.ny = nb_nodes[1];
                            body.m = lattice(Dim, mat_stride, 0);
                            body.o = lattice(Dim, out_stride, out_stride_d);
                            for (int r{0}; r < Dim << Dim; ++r) {
                                body.two_gu[r] = static_cast<T>(2 * Gu[r]);
                                body.vu[r] = static_cast<T>(Vu[r]);
                            }
                            for_lines(execution, "muGrid::stiffness_vectors",
                                      nb_nodes[1] *
                                          (Dim == 3 ? nb_nodes[2] : 1),
                                      0, nb_nodes[0], body);
                        });
                }

                template <typename T>
                void stiffness_sensitivity_impl(
                    int device, int dim, const T * forward,
                    const T * costate, T * g_shear, T * g_vol,
                    const Index_t * nb_elements, const Index_t * disp_stride,
                    Index_t disp_stride_d, const Index_t * out_stride,
                    const Real * G, const Real * V, const Real * offset_a,
                    const Real * offset_b) {
                    run_stiffness<ELEMENT_PIECE>(
                        device, dim,
                        [&](const auto & execution, auto d, auto piece) {
                            constexpr int Dim{decltype(d)::value};
                            using Body = StiffnessSensitivity<
                                T, Dim, decltype(piece)::value>;
                            constexpr int N{Body::NB_ELEM_DOFS};
                            Body body{};
                            body.forward = forward;
                            body.costate = costate;
                            body.g_shear = g_shear;
                            body.g_vol = g_vol;
                            body.ny = nb_elements[1];
                            body.u = lattice(Dim, disp_stride, disp_stride_d);
                            body.o = lattice(Dim, out_stride, 0);
                            for (int r{0}; r < N; ++r) {
                                body.offset_a[r] = static_cast<T>(offset_a[r]);
                                body.offset_b[r] = static_cast<T>(offset_b[r]);
                            }
                            for (int i{0}; i < N * N; ++i) {
                                body.G[i] = static_cast<T>(G[i]);
                                body.V[i] = static_cast<T>(V[i]);
                            }
                            for_lines(execution,
                                      "muGrid::stiffness_sensitivity",
                                      nb_elements[1] *
                                          (Dim == 3 ? nb_elements[2] : 1),
                                      0, nb_elements[0], body);
                        });
                }

                template <typename T>
                void stress_sum_impl(
                    int device, int dim, const T * displacement,
                    const T * lambda, const T * mu,
                    const Index_t * nb_elements, const Index_t * disp_stride,
                    Index_t disp_stride_d, const Index_t * mat_stride,
                    const Real * Dbar, const Real * E_macro, Real * sum) {
                    run_stiffness<1>(
                        device, dim,
                        [&](const auto & execution, auto d, auto) {
                            constexpr int Dim{decltype(d)::value};
                            StressSum<T, Dim> body{};
                            body.displacement = displacement;
                            body.lambda = lambda;
                            body.mu = mu;
                            body.ny = nb_elements[1];
                            body.u = lattice(Dim, disp_stride, disp_stride_d);
                            body.m = lattice(Dim, mat_stride, 0);
                            for (int i{0}; i < Dim << Dim; ++i) {
                                body.Dbar[i] = static_cast<T>(Dbar[i]);
                            }
                            for (int k{0}; k < Dim * Dim; ++k) {
                                body.E_macro[k] = static_cast<T>(E_macro[k]);
                            }
                            const auto result{sum_lines(
                                execution, "muGrid::stress_sum",
                                nb_elements[1] *
                                    (Dim == 3 ? nb_elements[2] : 1),
                                nb_elements[0], body)};
                            for (int k{0}; k < Dim * Dim; ++k) {
                                sum[k] = result.value[k];
                            }
                        });
                }

#else  // MUGRID_WITH_KOKKOS

                //! Throws: muGrid was built without Kokkos
                template <typename... Args>
                void laplace_2d_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void laplace_3d_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void prolong_impl(Args &&...) { ensure_initialized(); }
                template <typename... Args>
                void restrict_impl(Args &&...) { ensure_initialized(); }
                template <typename T, typename... Args>
                void variable_stencil_impl(int, const T *, Args &&...) {
                    ensure_initialized();
                }
                template <typename T, typename... Args>
                void convolution_impl(int, const T *, Args &&...) {
                    ensure_initialized();
                }
                template <typename T, class Element, typename... Args>
                void nodal_moments_impl(Args &&...) { ensure_initialized(); }
                template <class E, typename T, typename... Args>
                void fem_gradient_impl(Args &&...) { ensure_initialized(); }
                template <class E, typename T, typename... Args>
                void fem_divergence_impl(Args &&...) { ensure_initialized(); }
                template <typename T, typename... Args>
                void isotropic_stiffness_impl(int, int, const T *,
                                              Args &&...) {
                    ensure_initialized();
                }
                template <typename T, typename... Args>
                void stiffness_vectors_impl(int, int, const T *, Args &&...) {
                    ensure_initialized();
                }
                template <typename T, typename... Args>
                void stiffness_sensitivity_impl(int, int, const T *,
                                                Args &&...) {
                    ensure_initialized();
                }
                template <typename T, typename... Args>
                void stress_sum_impl(int, int, const T *, Args &&...) {
                    ensure_initialized();
                }

#endif  // MUGRID_WITH_KOKKOS
            }  // namespace

#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void laplace_2d(int device, const T * input, T * output, Index_t nx,       \
                    Index_t ny, Index_t stride_x, Index_t stride_y,            \
                    const T * w, bool increment) {                             \
        laplace_2d_impl(device, input, output, nx, ny, stride_x, stride_y, w,  \
                        increment);                                            \
    }                                                                          \
    void laplace_3d(int device, const T * input, T * output, Index_t nx,       \
                    Index_t ny, Index_t nz, Index_t stride_x,                  \
                    Index_t stride_y, Index_t stride_z, const T * w,           \
                    bool increment) {                                          \
        laplace_3d_impl(device, input, output, nx, ny, nz, stride_x,           \
                        stride_y, stride_z, w, increment);                     \
    }                                                                          \
    void prolongation(int device, const T * coarse, T * fine, Index_t ncx,          \
                 Index_t ncy, Index_t ncz, Index_t nb_dof, Index_t csx,        \
                 Index_t csy, Index_t csz, Index_t csd, Index_t fsx,           \
                 Index_t fsy, Index_t fsz, Index_t fsd, bool three_d) {        \
        prolong_impl(device, coarse, fine, ncx, ncy, ncz, nb_dof, csx, csy,    \
                     csz, csd, fsx, fsy, fsz, fsd, three_d);                   \
    }                                                                          \
    void restriction(int device, const T * fine, T * coarse, Index_t ncx,         \
                  Index_t ncy, Index_t ncz, Index_t nb_dof, Index_t fsx,       \
                  Index_t fsy, Index_t fsz, Index_t fsd, Index_t csx,          \
                  Index_t csy, Index_t csz, Index_t csd, bool three_d) {       \
        restrict_impl(device, fine, coarse, ncx, ncy, ncz, nb_dof, fsx, fsy,   \
                      fsz, fsd, csx, csy, csz, csd, three_d);                  \
    }
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void variable_stencil(int device, const T * stencil, const T * x, T * y,   \
                          Index_t nb_components, Index_t nb_half,              \
                          const Index_t * nb_interior,                         \
                          const Index_t * node_stride,                         \
                          Index_t node_stride_dof,                             \
                          const Index_t * stencil_stride,                      \
                          Index_t stencil_stride_dof,                          \
                          const Index_t * node_offset,                         \
                          const Index_t * stencil_offset, T alpha,             \
                          bool increment) {                                    \
        variable_stencil_impl<T>(device, stencil, x, y, nb_components,         \
                                 nb_half, nb_interior, node_stride,            \
                                 node_stride_dof, stencil_stride,              \
                                 stencil_stride_dof, node_offset,              \
                                 stencil_offset, alpha, increment);            \
    }                                                                          \
    void convolution(int device, const T * nodal_data, T * quad_data,          \
                     T alpha, Index_t nx, Index_t ny, Index_t nz,              \
                     Index_t nodal_base, Index_t quad_base,                    \
                     const Index_t * nodal_stride,                             \
                     const Index_t * quad_stride,                              \
                     const Index_t * quad_indices,                             \
                     const Index_t * nodal_indices, const Real * op_values,    \
                     Index_t nnz) {                                            \
        convolution_impl<T>(device, nodal_data, quad_data, alpha, nx, ny, nz,  \
                            nodal_base, quad_base, nodal_stride, quad_stride,  \
                            nodal_indices, quad_indices, op_values,            \
                            static_cast<const Index_t *>(nullptr),             \
                            static_cast<const Real *>(nullptr), nnz);          \
    }                                                                          \
    void convolution_transpose(                                                \
        int device, const T * quad_data, T * nodal_data, T alpha, Index_t nx,  \
        Index_t ny, Index_t nz, Index_t nodal_base, Index_t quad_base,         \
        const Index_t * nodal_stride, const Index_t * quad_stride,             \
        const Index_t * quad_indices, const Index_t * nodal_indices,           \
        const Real * op_values, const Index_t * quad_pt_indices,               \
        const Real * weights, Index_t nnz) {                                   \
        convolution_impl<T>(device, quad_data, nodal_data, alpha, nx, ny, nz,  \
                            quad_base, nodal_base, quad_stride, nodal_stride,  \
                            quad_indices, nodal_indices, op_values,            \
                            quad_pt_indices, weights, nnz);                    \
    }
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void isotropic_stiffness(                                                  \
        int device, int dim, const T * displacement, const T * lambda,         \
        const T * mu, T * force, const Index_t * nb_nodes,                     \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * mat_stride, const Index_t * force_stride,              \
        Index_t force_stride_d, const Real * G, const Real * V, T alpha,       \
        bool increment, bool uniform, T lambda_uniform, T mu_uniform) {        \
        isotropic_stiffness_impl<T>(                                           \
            device, dim, displacement, lambda, mu, force, nb_nodes,            \
            disp_stride, disp_stride_d, mat_stride, force_stride,              \
            force_stride_d, G, V, alpha, increment, uniform, lambda_uniform,   \
            mu_uniform);                                                       \
    }
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

#define MUGRID_KOKKOS_OPERATORS(T)                                             \
    void stiffness_vectors(                                                    \
        int device, int dim, const T * lambda, const T * mu, T * out,          \
        const Index_t * nb_nodes, const Index_t * mat_stride,                  \
        const Index_t * out_stride, Index_t out_stride_d, const Real * Gu,     \
        const Real * Vu) {                                                     \
        stiffness_vectors_impl<T>(                                             \
            device, dim, lambda, mu, out, nb_nodes, mat_stride, out_stride,    \
            out_stride_d, Gu, Vu);                                             \
    }                                                                          \
    void stiffness_sensitivity(                                                \
        int device, int dim, const T * forward, const T * costate,             \
        T * g_shear, T * g_vol, const Index_t * nb_elements,                   \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * out_stride, const Real * G, const Real * V,            \
        const Real * offset_a, const Real * offset_b) {                        \
        stiffness_sensitivity_impl<T>(                                         \
            device, dim, forward, costate, g_shear, g_vol, nb_elements,        \
            disp_stride, disp_stride_d, out_stride, G, V, offset_a, offset_b); \
    }                                                                          \
    void stress_sum(                                                           \
        int device, int dim, const T * displacement, const T * lambda,         \
        const T * mu, const Index_t * nb_elements,                             \
        const Index_t * disp_stride, Index_t disp_stride_d,                    \
        const Index_t * mat_stride, const Real * Dbar, const Real * E_macro,   \
        Real * sum) {                                                          \
        stress_sum_impl<T>(                                                    \
            device, dim, displacement, lambda, mu, nb_elements, disp_stride,   \
            disp_stride_d, mat_stride, Dbar, E_macro, sum);                    \
    }
            MUGRID_KOKKOS_OPERATORS(Real)
            MUGRID_KOKKOS_OPERATORS(Real32)
#undef MUGRID_KOKKOS_OPERATORS

            template <typename T, class Element>
            void nodal_moments(int device, const T * rho, T * moments,
                               T * moment_gradients, Index_t nx, Index_t ny,
                               Index_t nz, Index_t rho_stride_x,
                               Index_t rho_stride_y, Index_t rho_stride_z,
                               Index_t mom_stride_x, Index_t mom_stride_y,
                               Index_t mom_stride_z, Index_t mom_stride_c,
                               T cell_volume) {
                nodal_moments_impl<T, Element>(
                    device, rho, moments, moment_gradients, nx, ny, nz,
                    rho_stride_x, rho_stride_y, rho_stride_z, mom_stride_x,
                    mom_stride_y, mom_stride_z, mom_stride_c, cell_volume);
            }

            template <class Element, typename T>
            void fem_gradient(int device, const T * nodal, T * grad,
                              const Index_t * nb, const Index_t * nstride,
                              const Index_t * gstride, Index_t gsq,
                              Index_t gsd, const T * h, T alpha,
                              bool increment) {
                fem_gradient_impl<Element, T>(device, nodal, grad, nb,
                                              nstride, gstride, gsq, gsd, h,
                                              alpha, increment);
            }

            template <class Element, typename T>
            void fem_divergence(int device, const T * grad, T * nodal,
                                const Index_t * lo, const Index_t * nb,
                                const Index_t * nstride,
                                const Index_t * gstride, Index_t gsq,
                                Index_t gsd, const T * h,
                                const T * quad_weights, T alpha,
                                bool increment) {
                fem_divergence_impl<Element, T>(
                    device, grad, nodal, lo, nb, nstride, gstride, gsq, gsd,
                    h, quad_weights, alpha, increment);
            }

#define MUGRID_KOKKOS_MOMENTS(T, E)                                            \
    template void nodal_moments<T, E>(                                         \
        int, const T *, T *, T *, Index_t, Index_t, Index_t, Index_t, Index_t, \
        Index_t, Index_t, Index_t, Index_t, Index_t, T);
            MUGRID_KOKKOS_MOMENTS(Real, Q1Quad2D)
            MUGRID_KOKKOS_MOMENTS(Real, P1Tri2D)
            MUGRID_KOKKOS_MOMENTS(Real32, Q1Quad2D)
            MUGRID_KOKKOS_MOMENTS(Real32, P1Tri2D)
            MUGRID_KOKKOS_MOMENTS(Real, Q1Hex3D)
            MUGRID_KOKKOS_MOMENTS(Real, P1Tet3D)
            MUGRID_KOKKOS_MOMENTS(Real32, Q1Hex3D)
            MUGRID_KOKKOS_MOMENTS(Real32, P1Tet3D)
#undef MUGRID_KOKKOS_MOMENTS

#define MUGRID_KOKKOS_FEM(E, T)                                                \
    template void fem_gradient<E, T>(                                          \
        int, const T *, T *, const Index_t *, const Index_t *,                 \
        const Index_t *, Index_t, Index_t, const T *, T, bool);                \
    template void fem_divergence<KernelElement<E>, T>(                         \
        int, const T *, T *, const Index_t *, const Index_t *,                 \
        const Index_t *, const Index_t *, Index_t, Index_t, const T *,         \
        const T *, T, bool);
            MUGRID_KOKKOS_FEM(P1Tri2D, Real)
            MUGRID_KOKKOS_FEM(P1Tet3D, Real)
            MUGRID_KOKKOS_FEM(Q1Quad2D, Real)
            MUGRID_KOKKOS_FEM(Q1Hex3D, Real)
            MUGRID_KOKKOS_FEM(Q1Hex3DReduced, Real)
            MUGRID_KOKKOS_FEM(P1Tri2D, Real32)
            MUGRID_KOKKOS_FEM(P1Tet3D, Real32)
            MUGRID_KOKKOS_FEM(Q1Quad2D, Real32)
            MUGRID_KOKKOS_FEM(Q1Hex3D, Real32)
            MUGRID_KOKKOS_FEM(Q1Hex3DReduced, Real32)
#undef MUGRID_KOKKOS_FEM

        }  // namespace raw
    }  // namespace kokkos
}  // namespace muGrid
