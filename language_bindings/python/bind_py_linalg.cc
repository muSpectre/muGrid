/**
 * @file   bind_py_linalg.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   29 Dec 2025
 *
 * @brief  Python bindings for linear algebra operations on fields
 *
 * Copyright © 2024 Lars Pastewka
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

#include "bind_py_declarations.hh"
#include "core/types.hh"
#include "field/field_typed.hh"
#include "linalg/linalg.hh"
#include "linalg/block_matvec.hh"
#include "linalg/block_thomas.hh"
#include "linalg/pcr.hh"
#include "linalg/green_symbol.hh"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cstdint>
#include <pybind11/complex.h>
#include <pybind11/stl.h>

using muGrid::Real;
using muGrid::Complex;
using muGrid::TypedField;
using muGrid::HostSpace;
using pybind11::literals::operator""_a;

namespace py = pybind11;

// Type aliases for host fields
using RealFieldHost = TypedField<Real, HostSpace>;
using ComplexFieldHost = TypedField<Complex, HostSpace>;
using muGrid::Real32;
using muGrid::Complex32;
using Real32FieldHost = TypedField<Real32, HostSpace>;
using Complex32FieldHost = TypedField<Complex32, HostSpace>;

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
using DeviceSpace = muGrid::DefaultDeviceSpace;
using RealFieldDevice = TypedField<Real, DeviceSpace>;
using ComplexFieldDevice = TypedField<Complex, DeviceSpace>;
using Real32FieldDevice = TypedField<Real32, DeviceSpace>;
using Complex32FieldDevice = TypedField<Complex32, DeviceSpace>;
#endif

namespace {

    /**
     * Bind the fused block-Thomas sweep for one block size and precision.
     *
     * The arrays are handed over as buffers rather than muGrid fields: they
     * live in Fourier space with a mode axis rather than a pixel axis, so no
     * field collection describes them. Shapes are checked here so a mismatch
     * fails with a message instead of walking off the end of a buffer.
     */
    template <muGrid::Dim_t Dim, typename T>
    void bind_block_thomas(py::module & mod, const char * name) {
        using Arr = py::array_t<std::complex<T>,
                                py::array::c_style | py::array::forcecast>;
        // Outputs are written in place, so they must not be converted: a
        // forcecast output of the wrong dtype or layout is a temporary copy,
        // the sweep writes into that, and the caller's array comes back
        // untouched without an error. Without forcecast and with noconvert()
        // below, such an array is rejected instead.
        using OutArr = py::array_t<std::complex<T>, py::array::c_style>;
        mod.def(
            name,
            [](Arr rhs, Arr head, Arr exc,
               py::array_t<int, py::array::c_style | py::array::forcecast>
                   exc_index,
               Arr A0, Arr A2, OutArr y, OutArr out) {
                // Every buffer_info must be taken while the GIL is held:
                // `request()` reenters the Python buffer protocol.
                const auto r = rhs.request();
                const auto h = head.request();
                const auto e = exc.request();
                const auto xi = exc_index.request();
                const auto a0 = A0.request();
                const auto a2 = A2.request();
                const auto ys = y.request();
                const auto os = out.request();

                if (r.ndim != 3 || r.shape[2] != Dim) {
                    throw muGrid::RuntimeError{
                        "block_thomas: rhs must be (nz, nb_modes, Dim)"};
                }
                const muGrid::Index_t nz{r.shape[0]};
                const muGrid::Index_t nb_modes{r.shape[1]};
                if (h.ndim != 4 || h.shape[1] != nb_modes || h.shape[2] != Dim ||
                    h.shape[3] != Dim) {
                    throw muGrid::RuntimeError{
                        "block_thomas: head must be (nb_head, nb_modes, Dim, "
                        "Dim)"};
                }
                if (e.ndim != 4 || e.shape[0] != nz || e.shape[2] != Dim ||
                    e.shape[3] != Dim) {
                    throw muGrid::RuntimeError{
                        "block_thomas: exc must be (nz, nb_exc, Dim, Dim)"};
                }
                const muGrid::Index_t nb_head{h.shape[0]};
                const muGrid::Index_t nb_exc{e.shape[1]};
                if (ys.size != r.size || os.size != r.size) {
                    throw muGrid::RuntimeError{
                        "block_thomas: y and out must match rhs in size"};
                }
                if (a0.size != nb_modes * Dim * Dim ||
                    a2.size != nb_modes * Dim * Dim) {
                    throw muGrid::RuntimeError{
                        "block_thomas: A0 and A2 must be (nb_modes, Dim, Dim)"};
                }
                if (xi.ndim != 1 || xi.shape[0] != nb_modes) {
                    throw muGrid::RuntimeError{
                        "block_thomas: exc_index must have one entry per mode"};
                }
                if (!y.writeable() || !out.writeable()) {
                    throw muGrid::RuntimeError{
                        "block_thomas: y and out must be writeable"};
                }
                // A slot must address `exc`; a negative one reads `head`,
                // which then must have a plane (nb_head == 0 indexed -1).
                {
                    const auto * idx{static_cast<const int *>(xi.ptr)};
                    for (muGrid::Index_t m{0}; m < nb_modes; ++m) {
                        if (idx[m] >= nb_exc) {
                            throw muGrid::RuntimeError{
                                "block_thomas: exc_index entry beyond exc"};
                        }
                        if (idx[m] < 0 && nb_head == 0) {
                            throw muGrid::RuntimeError{
                                "block_thomas: a mode reads head, which has "
                                "no plane"};
                        }
                    }
                }

                const auto * rhs_p = static_cast<const std::complex<T> *>(r.ptr);
                const auto * head_p = static_cast<const std::complex<T> *>(h.ptr);
                const auto * exc_p = static_cast<const std::complex<T> *>(e.ptr);
                const auto * idx_p = static_cast<const int *>(xi.ptr);
                const auto * a0_p = static_cast<const std::complex<T> *>(a0.ptr);
                const auto * a2_p = static_cast<const std::complex<T> *>(a2.ptr);
                auto * y_p = static_cast<std::complex<T> *>(ys.ptr);
                auto * out_p = static_cast<std::complex<T> *>(os.ptr);

                py::gil_scoped_release release{};
                muGrid::block_thomas::sweep<Dim, T>(
                    rhs_p, head_p, exc_p, idx_p, a0_p, a2_p, y_p, out_p, nz,
                    nb_modes, nb_head, nb_exc);
            },
            "rhs"_a, "head"_a, "exc"_a, "exc_index"_a, "A0"_a, "A2"_a,
            py::arg("y").noconvert(), py::arg("out").noconvert(),
            "Fused block-Thomas sweep along the distributed axis, batched over "
            "Fourier modes. Host counterpart of the device kernel: two passes "
            "over memory instead of the 4*nz an elementwise formulation costs.");
    }

    /**
     * Bind the per-mode inverse-symbol application for one block size and
     * precision.
     *
     * Like the block-Thomas binding this takes buffers rather than muGrid
     * fields: the array lives in Fourier space with a mode axis, which no
     * field collection describes. The frequency tables come in as a list of
     * one 1D array per axis -- passing a frequency per mode would be 809 MB at
     * 512^3 in single precision, which would give back most of what evaluating
     * the symbol instead of storing it saves.
     */
    template <muGrid::Dim_t Dim, typename T>
    void bind_green_symbol(py::module & mod, const char * name) {
        // `field` is modified in place, so it is taken without conversion
        // (see bind_block_thomas): a forcecast copy would absorb the result.
        using Arr = py::array_t<std::complex<T>, py::array::c_style>;
        // The symbol is evaluated in double for either field precision, so
        // its inputs are double too (see green_symbol.hh).
        using RArr =
            py::array_t<Real, py::array::c_style | py::array::forcecast>;
        mod.def(
            name,
            [](Arr field, muGrid::Index_t stride_component,
               muGrid::Index_t stride_mode, RArr stencil,
               std::vector<RArr> q,
               std::vector<muGrid::Index_t> nb_fourier_grid_pts,
               Real normalisation) {
                const auto f = field.request();
                const auto st = stencil.request();

                if (static_cast<muGrid::Dim_t>(q.size()) != Dim ||
                    static_cast<muGrid::Dim_t>(nb_fourier_grid_pts.size()) !=
                        Dim) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol: need one frequency table and one "
                        "mode count per dimension"};
                }
                muGrid::Index_t nb_modes{1};
                for (auto n : nb_fourier_grid_pts) {
                    nb_modes *= n;
                }
                const muGrid::Index_t nb_offsets{(Dim == 2) ? 9 : 27};
                if (st.size != nb_offsets * Dim * Dim) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol: stencil must be 3^Dim x Dim x "
                        "Dim"};
                }
                if (!field.writeable()) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol: field must be writeable"};
                }
                // The kernel addresses component a of mode m at
                // a * stride_component + m * stride_mode
                if (stride_component < 0 || stride_mode < 0 ||
                    (nb_modes > 0 &&
                     (Dim - 1) * stride_component +
                             (nb_modes - 1) * stride_mode >=
                         f.size)) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol: the strides address elements "
                        "beyond the field"};
                }

                std::vector<py::buffer_info> qb;
                std::vector<const Real *> qp;
                qb.reserve(Dim);
                qp.reserve(Dim);
                for (muGrid::Dim_t d = 0; d < Dim; ++d) {
                    qb.push_back(q[d].request());
                    if (qb.back().size != nb_fourier_grid_pts[d]) {
                        throw muGrid::RuntimeError{
                            "apply_green_symbol: frequency table length does "
                            "not match the mode count of its axis"};
                    }
                    qp.push_back(static_cast<const Real *>(qb.back().ptr));
                }

                auto * field_p = static_cast<std::complex<T> *>(f.ptr);
                const auto * stencil_p = static_cast<const Real *>(st.ptr);

                py::gil_scoped_release release{};
                muGrid::green_symbol::apply_inverse<Dim, T>(
                    field_p, stride_component, stride_mode, stencil_p,
                    qp.data(), nb_fourier_grid_pts.data(), normalisation,
                    nb_modes);
            },
            py::arg("field").noconvert(), "stride_component"_a,
            "stride_mode"_a, "stencil"_a, "q"_a, "nb_fourier_grid_pts"_a,
            "normalisation"_a,
            "Apply the inverse symbol of a uniform stencil operator to a "
            "Fourier field, in place, evaluating the symbol per mode instead "
            "of reading a stored one. The q = 0 block is the rigid-body null "
            "space and is projected out. The symbol is built and inverted in "
            "double for either field precision; stencil, q and normalisation "
            "are taken in double.");
    }

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    /**
     * Bind the device sweep for one block size and precision.
     *
     * Unlike the host binding this takes raw device addresses as integers,
     * because the buffers are CuPy arrays rather than muGrid fields and nothing
     * in the buffer protocol describes device memory. The caller passes
     * `array.data.ptr`. Nothing here can validate those addresses, so the
     * Python side is responsible for the shapes.
     */
    template <muGrid::Dim_t Dim, typename T>
    void bind_block_thomas_gpu(py::module & mod, const char * name) {
        mod.def(
            name,
            [](std::uintptr_t rhs, std::uintptr_t head, std::uintptr_t exc,
               std::uintptr_t exc_index, std::uintptr_t A0, std::uintptr_t A2,
               std::uintptr_t y, std::uintptr_t out, muGrid::Index_t nz,
               muGrid::Index_t nb_modes, muGrid::Index_t nb_head,
               muGrid::Index_t nb_exc) {
                py::gil_scoped_release release{};
                muGrid::block_thomas::sweep_gpu<Dim, T>(
                    reinterpret_cast<const std::complex<T> *>(rhs),
                    reinterpret_cast<const std::complex<T> *>(head),
                    reinterpret_cast<const std::complex<T> *>(exc),
                    reinterpret_cast<const int *>(exc_index),
                    reinterpret_cast<const std::complex<T> *>(A0),
                    reinterpret_cast<const std::complex<T> *>(A2),
                    reinterpret_cast<std::complex<T> *>(y),
                    reinterpret_cast<std::complex<T> *>(out), nz, nb_modes,
                    nb_head, nb_exc);
            },
            "rhs"_a, "head"_a, "exc"_a, "exc_index"_a, "A0"_a, "A2"_a, "y"_a,
            "out"_a, "nz"_a, "nb_modes"_a, "nb_head"_a, "nb_exc"_a,
            "Fused block-Thomas sweep on the device. Arguments are device "
            "addresses (CuPy `array.data.ptr`), not buffers.");
    }

    /**
     * Bind the device inverse-symbol application for one block size and
     * precision.
     *
     * The field and the per-axis frequency tables are device addresses, for
     * the same reason as in the sweep above. The stencil stays a host array:
     * the kernel takes it by value, in constant memory, so there is no device
     * copy to keep alive. The Fourier buffer on a device is
     * structure-of-arrays, so the caller passes `stride_component = nb_modes`
     * and `stride_mode = 1` -- the opposite of the host binding.
     */
    /**
     * Bind the device per-mode block product for one precision. Device
     * addresses as integers, as for the sweep; see `linalg/block_matvec.hh`
     * for the layouts.
     */
    template <typename T>
    void bind_block_matvec_gpu(py::module & mod, const char * hermitian_name,
                               const char * dense_name) {
        mod.def(
            hermitian_name,
            [](muGrid::Index_t n, std::uintptr_t diag, std::uintptr_t upper,
               std::uintptr_t field, muGrid::Index_t component_stride,
               muGrid::Index_t nb_modes) {
                py::gil_scoped_release release{};
                muGrid::block_matvec::hermitian_gpu<T>(
                    n, reinterpret_cast<const T *>(diag),
                    reinterpret_cast<const std::complex<T> *>(upper),
                    reinterpret_cast<std::complex<T> *>(field),
                    component_stride, nb_modes);
            },
            "n"_a, "diag"_a, "upper"_a, "field"_a, "component_stride"_a,
            "nb_modes"_a,
            "In-place z_i = sum_j K_ij s_j per Fourier mode with Hermitian "
            "blocks: real diagonal (n, nb_modes) and packed strict upper "
            "triangle (n(n-1)/2, nb_modes). Device addresses, not buffers.");
        mod.def(
            dense_name,
            [](muGrid::Index_t n, std::uintptr_t blocks, std::uintptr_t field,
               muGrid::Index_t component_stride, muGrid::Index_t nb_modes) {
                py::gil_scoped_release release{};
                muGrid::block_matvec::dense_gpu<T>(
                    n, reinterpret_cast<const std::complex<T> *>(blocks),
                    reinterpret_cast<std::complex<T> *>(field),
                    component_stride, nb_modes);
            },
            "n"_a, "blocks"_a, "field"_a, "component_stride"_a, "nb_modes"_a,
            "In-place z_i = sum_j K_ij s_j per Fourier mode with general "
            "blocks (n, n, nb_modes). Device addresses, not buffers.");
    }

    /**
     * Bind the device fused PCR level of the hybrid preconditioner for one
     * precision. Device addresses as integers, as for the sweep; see
     * `linalg/pcr.hh` for the layouts.
     */
    template <typename T>
    void bind_pcr_gpu(py::module & mod, const char * step_name,
                      const char * final_name, const char * products_name) {
        using C = std::complex<T>;
        mod.def(
            step_name,
            [](muGrid::Index_t dim, muGrid::Index_t nb_modes,
               std::uintptr_t dinv, std::uintptr_t a, std::uintptr_t c,
               std::uintptr_t x, std::uintptr_t from_low,
               std::uintptr_t from_high, std::uintptr_t x_out) {
                py::gil_scoped_release release{};
                muGrid::pcr::step_gpu<T>(
                    dim, nb_modes, reinterpret_cast<const C *>(dinv),
                    reinterpret_cast<const C *>(a),
                    reinterpret_cast<const C *>(c),
                    reinterpret_cast<const C *>(x),
                    reinterpret_cast<const C *>(from_low),
                    reinterpret_cast<const C *>(from_high),
                    reinterpret_cast<C *>(x_out));
            },
            "dim"_a, "nb_modes"_a, "dinv"_a, "a"_a, "c"_a, "x"_a,
            "from_low"_a, "from_high"_a, "x_out"_a,
            "One PCR level, x_out = D^-1 x - A~ from_low - C~ from_high per "
            "Fourier mode (x_out may be x). Device addresses, not buffers.");
        mod.def(
            final_name,
            [](muGrid::Index_t dim, muGrid::Index_t nb_modes,
               std::uintptr_t dinv, std::uintptr_t a, std::uintptr_t c,
               std::uintptr_t x, std::uintptr_t from_low,
               std::uintptr_t from_high, std::uintptr_t op_right,
               std::uintptr_t op_left, std::uintptr_t to_right,
               std::uintptr_t to_left) {
                py::gil_scoped_release release{};
                muGrid::pcr::final_step_gpu<T>(
                    dim, nb_modes, reinterpret_cast<const C *>(dinv),
                    reinterpret_cast<const C *>(a),
                    reinterpret_cast<const C *>(c),
                    reinterpret_cast<const C *>(x),
                    reinterpret_cast<const C *>(from_low),
                    reinterpret_cast<const C *>(from_high),
                    reinterpret_cast<const C *>(op_right),
                    reinterpret_cast<const C *>(op_left),
                    reinterpret_cast<C *>(to_right),
                    reinterpret_cast<C *>(to_left));
            },
            "dim"_a, "nb_modes"_a, "dinv"_a, "a"_a, "c"_a, "x"_a,
            "from_low"_a, "from_high"_a, "op_right"_a, "op_left"_a,
            "to_right"_a, "to_left"_a,
            "The last PCR level fused with the closing solve: writes the "
            "products the two neighbours need, to_right and to_left. Device "
            "addresses, not buffers.");
        mod.def(
            products_name,
            [](muGrid::Index_t dim, muGrid::Index_t nb_modes,
               std::uintptr_t op_right, std::uintptr_t op_left,
               std::uintptr_t x, std::uintptr_t to_right,
               std::uintptr_t to_left) {
                py::gil_scoped_release release{};
                muGrid::pcr::products_gpu<T>(
                    dim, nb_modes, reinterpret_cast<const C *>(op_right),
                    reinterpret_cast<const C *>(op_left),
                    reinterpret_cast<const C *>(x),
                    reinterpret_cast<C *>(to_right),
                    reinterpret_cast<C *>(to_left));
            },
            "dim"_a, "nb_modes"_a, "op_right"_a, "op_left"_a, "x"_a,
            "to_right"_a, "to_left"_a,
            "The neighbour products alone, to_right = op_right x and "
            "to_left = op_left x per mode. Device addresses, not buffers.");
    }

    template <muGrid::Dim_t Dim, typename T>
    void bind_green_symbol_gpu(py::module & mod, const char * name) {
        using RArr =
            py::array_t<Real, py::array::c_style | py::array::forcecast>;
        mod.def(
            name,
            [](std::uintptr_t field, muGrid::Index_t stride_component,
               muGrid::Index_t stride_mode, RArr stencil,
               std::vector<std::uintptr_t> q,
               std::vector<muGrid::Index_t> nb_fourier_grid_pts,
               Real normalisation) {
                const auto st = stencil.request();
                if (static_cast<muGrid::Dim_t>(q.size()) != Dim ||
                    static_cast<muGrid::Dim_t>(nb_fourier_grid_pts.size()) !=
                        Dim) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol_gpu: need one frequency table and "
                        "one mode count per dimension"};
                }
                const muGrid::Index_t nb_offsets{(Dim == 2) ? 9 : 27};
                if (st.size != nb_offsets * Dim * Dim) {
                    throw muGrid::RuntimeError{
                        "apply_green_symbol_gpu: stencil must be 3^Dim x Dim "
                        "x Dim"};
                }
                muGrid::Index_t nb_modes{1};
                for (auto n : nb_fourier_grid_pts) {
                    nb_modes *= n;
                }
                std::vector<const Real *> qp;
                qp.reserve(Dim);
                for (auto p : q) {
                    qp.push_back(reinterpret_cast<const Real *>(p));
                }
                const auto * stencil_p = static_cast<const Real *>(st.ptr);
                py::gil_scoped_release release{};
                muGrid::green_symbol::apply_inverse_gpu<Dim, T>(
                    reinterpret_cast<std::complex<T> *>(field),
                    stride_component, stride_mode, stencil_p, qp.data(),
                    nb_fourier_grid_pts.data(), normalisation, nb_modes);
            },
            "field"_a, "stride_component"_a, "stride_mode"_a, "stencil"_a,
            "q"_a, "nb_fourier_grid_pts"_a, "normalisation"_a,
            "Device counterpart of apply_green_symbol. `field` and each entry "
            "of `q` are device addresses (CuPy `array.data.ptr`); the stencil "
            "is a host array. The frequency tables must be float64 for every "
            "field precision: the symbol is evaluated in double.");
    }
#endif

}  // namespace

void add_linalg_functions(py::module &mod) {
    // Create linalg submodule
    auto linalg = mod.def_submodule("linalg",
        R"pbdoc(
        Linear algebra operations for muGrid fields.

        This module provides efficient linear algebra operations that operate
        directly on muGrid fields, avoiding the overhead of creating non-contiguous
        views. Operations follow the Array API specification where applicable:
        https://data-apis.org/array-api/latest/

        For fields with ghost regions (GlobalFieldCollection), reduction operations
        (vecdot, norm_sq) only iterate over the interior region to ensure correct
        MPI-parallel semantics. Update operations (axpy, axpby, scal, copy) operate on
        the full buffer for efficiency.

        Note: These functions return local (process-local) results for parallel
        computations. Use comm.sum() to reduce across MPI ranks.
        )pbdoc");

    bind_green_symbol<2, Real>(linalg, "apply_green_symbol_2d");
    bind_green_symbol<3, Real>(linalg, "apply_green_symbol_3d");
    bind_green_symbol<2, Real32>(linalg, "apply_green_symbol_2d_f32");
    bind_green_symbol<3, Real32>(linalg, "apply_green_symbol_3d_f32");
    bind_block_thomas<2, Real>(linalg, "block_thomas_2d");
    bind_block_thomas<3, Real>(linalg, "block_thomas_3d");
    bind_block_thomas<2, Real32>(linalg, "block_thomas_2d_f32");
    bind_block_thomas<3, Real32>(linalg, "block_thomas_3d_f32");
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    bind_block_thomas_gpu<2, Real>(linalg, "block_thomas_gpu_2d");
    bind_block_thomas_gpu<3, Real>(linalg, "block_thomas_gpu_3d");
    bind_block_thomas_gpu<2, Real32>(linalg, "block_thomas_gpu_2d_f32");
    bind_block_thomas_gpu<3, Real32>(linalg, "block_thomas_gpu_3d_f32");
    // Launch shape of the device sweep, for tests that must reach its chunk
    // tail: the prefetch depth, the largest block, and the block it launches
    // on the current device.
    linalg.attr("block_thomas_gpu_chunk") =
        muGrid::block_thomas::DEVICE_CHUNK;
    linalg.attr("block_thomas_gpu_threads") =
        muGrid::block_thomas::DEVICE_THREADS;
    linalg.def("block_thomas_gpu_launch_threads",
               &muGrid::block_thomas::launch_threads,
               "Threads per block the device block-Thomas sweep launches on "
               "the current device: one warp, at most 64.");
    bind_block_matvec_gpu<Real>(linalg, "block_matvec_hermitian_gpu",
                                "block_matvec_dense_gpu");
    bind_block_matvec_gpu<Real32>(linalg, "block_matvec_hermitian_gpu_f32",
                                  "block_matvec_dense_gpu_f32");
    linalg.attr("block_matvec_gpu_max_components") =
        muGrid::block_matvec::MAX_COMPONENTS;
    bind_pcr_gpu<Real>(linalg, "pcr_step_gpu", "pcr_final_step_gpu",
                       "pcr_products_gpu");
    bind_pcr_gpu<Real32>(linalg, "pcr_step_gpu_f32", "pcr_final_step_gpu_f32",
                         "pcr_products_gpu_f32");
    bind_green_symbol_gpu<2, Real>(linalg, "apply_green_symbol_gpu_2d");
    bind_green_symbol_gpu<3, Real>(linalg, "apply_green_symbol_gpu_3d");
    bind_green_symbol_gpu<2, Real32>(linalg, "apply_green_symbol_gpu_2d_f32");
    bind_green_symbol_gpu<3, Real32>(linalg, "apply_green_symbol_gpu_3d_f32");
#endif

    // --- Real field operations (host) ---

    linalg.def("vecdot",
        static_cast<Real (*)(const RealFieldHost&, const RealFieldHost&)>(
            &muGrid::linalg::vecdot<Real, HostSpace>),
        "a"_a, "b"_a,
        R"pbdoc(
        Compute vector dot product of two real fields (interior only).

        Computes sum_i(a[i] * b[i]) over all interior pixels and components.
        Ghost regions are excluded for correct MPI-parallel semantics.

        Parameters
        ----------
        a : RealField
            First field (host memory)
        b : RealField
            Second field (must have same shape as a)

        Returns
        -------
        float
            Local dot product (not MPI-reduced)

        Notes
        -----
        Following Array API vecdot semantics:
        https://data-apis.org/array-api/latest/API_specification/generated/array_api.vecdot.html
        )pbdoc");

    linalg.def("norm_sq",
        static_cast<Real (*)(const RealFieldHost&)>(
            &muGrid::linalg::norm_sq<Real, HostSpace>),
        "x"_a,
        R"pbdoc(
        Compute squared L2 norm of a real field (interior only).

        Equivalent to vecdot(x, x).

        Parameters
        ----------
        x : RealField
            Input field (host memory)

        Returns
        -------
        float
            Local squared norm (not MPI-reduced)
        )pbdoc");

    linalg.def("pipelined_cg_dots",
        static_cast<std::array<Real, 3> (*)(
            const RealFieldHost&, const RealFieldHost&, const RealFieldHost&)>(
            &muGrid::linalg::pipelined_cg_dots<Real, HostSpace>),
        "r"_a, "u"_a, "w"_a,
        R"pbdoc(
        Fused interior reduction for pipelined CG: returns [(r,u), (w,u), (r,r)]
        in a single pass (one device->host copy on the GPU). Local, not
        MPI-reduced.
        )pbdoc");

    linalg.def("axpy",
        static_cast<void (*)(Real, const RealFieldHost&, RealFieldHost&)>(
            &muGrid::linalg::axpy<Real, HostSpace>),
        "alpha"_a, "x"_a, "y"_a,
        R"pbdoc(
        AXPY operation: y = alpha * x + y (full buffer).

        Parameters
        ----------
        alpha : float
            Scalar multiplier
        x : RealField
            Input field (host memory)
        y : RealField
            Input/output field (modified in place)
        )pbdoc");

    linalg.def("scal",
        static_cast<void (*)(Real, RealFieldHost&)>(
            &muGrid::linalg::scal<Real, HostSpace>),
        "alpha"_a, "x"_a,
        R"pbdoc(
        Scale operation: x = alpha * x (full buffer).

        Parameters
        ----------
        alpha : float
            Scalar multiplier
        x : RealField
            Input/output field (modified in place)
        )pbdoc");

    linalg.def("axpby",
        static_cast<void (*)(Real, const RealFieldHost&, Real, RealFieldHost&)>(
            &muGrid::linalg::axpby<Real, HostSpace>),
        "alpha"_a, "x"_a, "beta"_a, "y"_a,
        R"pbdoc(
        AXPBY operation: y = alpha * x + beta * y (full buffer).

        Combined scale-and-add that is more efficient than separate scal + axpy
        because it reads and writes each element only once.

        Parameters
        ----------
        alpha : float
            Scalar multiplier for x
        x : RealField
            Input field (host memory)
        beta : float
            Scalar multiplier for y
        y : RealField
            Input/output field (modified in place)
        )pbdoc");

    linalg.def("copy",
        static_cast<void (*)(const RealFieldHost&, RealFieldHost&)>(
            &muGrid::linalg::copy<Real, HostSpace>),
        "src"_a, "dst"_a,
        R"pbdoc(
        Copy operation: dst = src (full buffer).

        Parameters
        ----------
        src : RealField
            Source field (host memory)
        dst : RealField
            Destination field (modified in place)
        )pbdoc");

    linalg.def("axpy_norm_sq",
        static_cast<Real (*)(Real, const RealFieldHost&, RealFieldHost&)>(
            &muGrid::linalg::axpy_norm_sq<Real, HostSpace>),
        "alpha"_a, "x"_a, "y"_a,
        R"pbdoc(
        Fused AXPY + norm_sq: y = alpha * x + y, returns ||y||² (interior only).

        This fused operation computes both the AXPY update and the squared norm
        of the result in a single pass through memory. More efficient than
        separate axpy() + norm_sq() calls.

        Parameters
        ----------
        alpha : float
            Scalar multiplier
        x : RealField
            Input field (host memory)
        y : RealField
            Input/output field (modified in place)

        Returns
        -------
        float
            Squared norm of y after update (local, not MPI-reduced)
        )pbdoc");

    // --- Complex field operations (host) ---

    linalg.def("vecdot",
        static_cast<Complex (*)(const ComplexFieldHost&, const ComplexFieldHost&)>(
            &muGrid::linalg::vecdot<Complex, HostSpace>),
        "a"_a, "b"_a,
        "Compute vector dot product of two complex fields (interior only).");

    linalg.def("norm_sq",
        static_cast<Complex (*)(const ComplexFieldHost&)>(
            &muGrid::linalg::norm_sq<Complex, HostSpace>),
        "x"_a,
        "Compute squared L2 norm of a complex field (interior only).");

    linalg.def("axpy",
        static_cast<void (*)(Complex, const ComplexFieldHost&, ComplexFieldHost&)>(
            &muGrid::linalg::axpy<Complex, HostSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "AXPY operation for complex fields: y = alpha * x + y.");

    linalg.def("scal",
        static_cast<void (*)(Complex, ComplexFieldHost&)>(
            &muGrid::linalg::scal<Complex, HostSpace>),
        "alpha"_a, "x"_a,
        "Scale operation for complex fields: x = alpha * x.");

    linalg.def("axpby",
        static_cast<void (*)(Complex, const ComplexFieldHost&, Complex, ComplexFieldHost&)>(
            &muGrid::linalg::axpby<Complex, HostSpace>),
        "alpha"_a, "x"_a, "beta"_a, "y"_a,
        "AXPBY operation for complex fields: y = alpha * x + beta * y.");

    linalg.def("copy",
        static_cast<void (*)(const ComplexFieldHost&, ComplexFieldHost&)>(
            &muGrid::linalg::copy<Complex, HostSpace>),
        "src"_a, "dst"_a,
        "Copy operation for complex fields: dst = src.");

    linalg.def("axpy_norm_sq",
        static_cast<Complex (*)(Complex, const ComplexFieldHost&, ComplexFieldHost&)>(
            &muGrid::linalg::axpy_norm_sq<Complex, HostSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "Fused AXPY + norm_sq for complex fields: y = alpha * x + y, returns ||y||².");

    linalg.def("scal",
        static_cast<void (*)(const RealFieldHost&, ComplexFieldHost&)>(
            &muGrid::linalg::scal<HostSpace>),
        "alpha"_a, "x"_a,
        R"pbdoc(
        Scale operation with per-pixel multiplier: x[c, i] *= alpha[c, i].

        Overload of scal() where alpha is a real field on the same
        collection. A single-component alpha is broadcast over the
        components of x (e.g. the inverse symbol of an operator in a
        Fourier-space preconditioner); an alpha with x's number of
        components is applied elementwise.

        Parameters
        ----------
        alpha : RealField
            Real field of multipliers (1 or x's number of components)
        x : ComplexField
            Complex input/output field (modified in place)
        )pbdoc");

    linalg.def("scal",
        static_cast<void (*)(const RealFieldHost&, RealFieldHost&)>(
            &muGrid::linalg::scal<HostSpace>),
        "alpha"_a, "x"_a,
        R"pbdoc(
        Scale operation with per-pixel multiplier: x[c, i] *= alpha[c, i].

        Real-field variant; together with copy() this runs a Jacobi
        preconditioner (z = D^-1 r) without leaving the field's device.

        Parameters
        ----------
        alpha : RealField
            Real field of multipliers (1 or x's number of components)
        x : RealField
            Real input/output field (modified in place)
        )pbdoc");

    // --- Fused per-pixel vector operations (host) ---

    linalg.def("cross",
        static_cast<void (*)(const RealFieldHost&, const RealFieldHost&,
                             RealFieldHost&)>(
            &muGrid::linalg::cross<Real, HostSpace>),
        "a"_a, "b"_a, "out"_a,
        R"pbdoc(
        Per-pixel three-vector cross product: out = a x b (real fields).

        Single-pass kernel for three-component fields; `out` must be distinct
        from `a` and `b` (the cross product cannot be formed in place).
        )pbdoc");

    linalg.def("cross",
        static_cast<void (*)(const ComplexFieldHost&, const ComplexFieldHost&,
                             ComplexFieldHost&)>(
            &muGrid::linalg::cross<Complex, HostSpace>),
        "a"_a, "b"_a, "out"_a,
        "Per-pixel three-vector cross product out = a x b (complex fields).");

    linalg.def("leray_project",
        static_cast<void (*)(const RealFieldHost&, const RealFieldHost&,
                             const ComplexFieldHost&, ComplexFieldHost&)>(
            &muGrid::linalg::leray_project<HostSpace>),
        "k"_a, "invk"_a, "N"_a, "out"_a,
        R"pbdoc(
        Fused Leray projection update: out[c] -= k[c] * sum_d(invk[d] * N[d]).

        Removes the longitudinal part of a Fourier-space vector field in one
        pass. `k` is the wavevector field and `invk = k/|k|^2`; both are real
        three-component fields. `N` and `out` are complex three-component
        fields; `out` may alias `N`.
        )pbdoc");

    // Single-precision field-valued scal + Leray projection.
    linalg.def("scal",
        static_cast<void (*)(const Real32FieldHost &, Complex32FieldHost &)>(
            &muGrid::linalg::scal<HostSpace>),
        "alpha"_a, "x"_a,
        "Scale a complex64 field by a real float32 field (per-component).");
    linalg.def("scal",
        static_cast<void (*)(const Real32FieldHost &, Real32FieldHost &)>(
            &muGrid::linalg::scal<HostSpace>),
        "alpha"_a, "x"_a,
        "Scale a float32 field by a real float32 field (per-component).");
    linalg.def("leray_project",
        static_cast<void (*)(const Real32FieldHost &, const Real32FieldHost &,
                             const Complex32FieldHost &, Complex32FieldHost &)>(
            &muGrid::linalg::leray_project<HostSpace>),
        "k"_a, "invk"_a, "N"_a, "out"_a,
        "Single-precision (float32) fused Leray projection update.");

    // --- Single-precision (float32) host operations ---
    // Generic CG building blocks for Real32 and Complex32 fields. pybind
    // dispatches by argument dtype, so these share the Python names above.
#define MUGRID_BIND_LINALG_HOST(F, T)                                          \
    linalg.def("vecdot",                                                       \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(                 \
            const F&, const F&)>(                                              \
            &muGrid::linalg::vecdot<T, HostSpace>), "a"_a, "b"_a);             \
    linalg.def("norm_sq",                                                      \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(const F&)>(      \
            &muGrid::linalg::norm_sq<T, HostSpace>),                           \
        "x"_a);                                                                \
    linalg.def("axpy",                                                         \
        static_cast<void (*)(T, const F&, F&)>(                                \
            &muGrid::linalg::axpy<T, HostSpace>), "alpha"_a, "x"_a, "y"_a);    \
    linalg.def("scal",                                                         \
        static_cast<void (*)(T, F&)>(&muGrid::linalg::scal<T, HostSpace>),     \
        "alpha"_a, "x"_a);                                                     \
    linalg.def("axpby",                                                        \
        static_cast<void (*)(T, const F&, T, F&)>(                             \
            &muGrid::linalg::axpby<T, HostSpace>),                             \
        "alpha"_a, "x"_a, "beta"_a, "y"_a);                                    \
    linalg.def("copy",                                                         \
        static_cast<void (*)(const F&, F&)>(                                   \
            &muGrid::linalg::copy<T, HostSpace>), "src"_a, "dst"_a);           \
    linalg.def("axpy_norm_sq",                                                 \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(                 \
            T, const F&, F&)>(                                                 \
            &muGrid::linalg::axpy_norm_sq<T, HostSpace>),                      \
        "alpha"_a, "x"_a, "y"_a);                                              \
    linalg.def("cross",                                                        \
        static_cast<void (*)(const F&, const F&, F&)>(                         \
            &muGrid::linalg::cross<T, HostSpace>), "a"_a, "b"_a, "out"_a);
    MUGRID_BIND_LINALG_HOST(Real32FieldHost, Real32)
    MUGRID_BIND_LINALG_HOST(Complex32FieldHost, Complex32)
#undef MUGRID_BIND_LINALG_HOST
    linalg.def("pipelined_cg_dots",
        static_cast<std::array<Real, 3> (*)(
            const Real32FieldHost&, const Real32FieldHost&,
            const Real32FieldHost&)>(
            &muGrid::linalg::pipelined_cg_dots<Real32, HostSpace>),
        "r"_a, "u"_a, "w"_a,
        "Fused interior reduction for pipelined CG (float32).");

    // --- Kernels for bound-constrained optimisation (host) ---
    // norm_inf, axpy_clip and mask_bound_active for float64 and float32
    // fields; the bounds are two scalars or two fields.
#define MUGRID_BIND_BOUND_KERNELS(F, T, S)                                     \
    linalg.def("norm_inf",                                                     \
        static_cast<Real (*)(const F&)>(&muGrid::linalg::norm_inf<T, S>),      \
        "x"_a);                                                                \
    linalg.def("axpy_clip",                                                    \
        static_cast<void (*)(T, const F&, const F&, T, T, F&)>(                \
            &muGrid::linalg::axpy_clip<T, S>),                                 \
        "alpha"_a, "d"_a, "x"_a, "lower"_a, "upper"_a, "out"_a);               \
    linalg.def("axpy_clip",                                                    \
        static_cast<void (*)(T, const F&, const F&, const F&, const F&, F&)>(  \
            &muGrid::linalg::axpy_clip<T, S>),                                 \
        "alpha"_a, "d"_a, "x"_a, "lower"_a, "upper"_a, "out"_a);               \
    linalg.def("mask_bound_active",                                            \
        static_cast<void (*)(const F&, const F&, T, T, const F&, F&)>(         \
            &muGrid::linalg::mask_bound_active<T, S>),                         \
        "gradient"_a, "x"_a, "lower"_a, "upper"_a, "v"_a, "out"_a);            \
    linalg.def("mask_bound_active",                                            \
        static_cast<void (*)(const F&, const F&, const F&, const F&,           \
                             const F&, F&)>(                                   \
            &muGrid::linalg::mask_bound_active<T, S>),                         \
        "gradient"_a, "x"_a, "lower"_a, "upper"_a, "v"_a, "out"_a);            \
    linalg.def("masked_axpy",                                                  \
        static_cast<void (*)(T, const F&, const F&, F&)>(                      \
            &muGrid::linalg::masked_axpy<T, S>),                               \
        "alpha"_a, "mask"_a, "x"_a, "y"_a);                                    \
    linalg.def("masked_pair_dots",                                             \
        static_cast<std::array<Real, 4> (*)(const F&, const F&, const F&,      \
                                            const F&)>(                        \
            &muGrid::linalg::masked_pair_dots<T, S>),                          \
        "mask"_a, "s"_a, "y"_a, "q"_a);                                        \
    linalg.def("block_outward",                                                \
        static_cast<void (*)(const F&, T, T, F&, F&)>(                         \
            &muGrid::linalg::block_outward<T, S>),                             \
        "x"_a, "lower"_a, "upper"_a, "d"_a, "mask"_a);                         \
    linalg.def("block_outward",                                                \
        static_cast<void (*)(const F&, const F&, const F&, F&, F&)>(           \
            &muGrid::linalg::block_outward<T, S>),                             \
        "x"_a, "lower"_a, "upper"_a, "d"_a, "mask"_a);
    MUGRID_BIND_BOUND_KERNELS(RealFieldHost, Real, HostSpace)
    MUGRID_BIND_BOUND_KERNELS(Real32FieldHost, Real32, HostSpace)
#undef MUGRID_BIND_BOUND_KERNELS

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    // --- Real field operations (device) ---

    linalg.def("vecdot",
        static_cast<Real (*)(const RealFieldDevice&, const RealFieldDevice&)>(
            &muGrid::linalg::vecdot<Real, DeviceSpace>),
        "a"_a, "b"_a,
        "Compute vector dot product of two real fields on device (GPU).");

    linalg.def("norm_sq",
        static_cast<Real (*)(const RealFieldDevice&)>(
            &muGrid::linalg::norm_sq<Real, DeviceSpace>),
        "x"_a,
        "Compute squared L2 norm of a real field on device (GPU).");

    linalg.def("pipelined_cg_dots",
        static_cast<std::array<Real, 3> (*)(const RealFieldDevice&,
                                            const RealFieldDevice&,
                                            const RealFieldDevice&)>(
            &muGrid::linalg::pipelined_cg_dots<Real, DeviceSpace>),
        "r"_a, "u"_a, "w"_a,
        "Fused interior reduction for pipelined CG on device (GPU): one kernel "
        "and one device->host copy returning [(r,u), (w,u), (r,r)].");

    linalg.def("axpy",
        static_cast<void (*)(Real, const RealFieldDevice&, RealFieldDevice&)>(
            &muGrid::linalg::axpy<Real, DeviceSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "AXPY operation on device (GPU): y = alpha * x + y.");

    linalg.def("scal",
        static_cast<void (*)(Real, RealFieldDevice&)>(
            &muGrid::linalg::scal<Real, DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale operation on device (GPU): x = alpha * x.");

    linalg.def("axpby",
        static_cast<void (*)(Real, const RealFieldDevice&, Real, RealFieldDevice&)>(
            &muGrid::linalg::axpby<Real, DeviceSpace>),
        "alpha"_a, "x"_a, "beta"_a, "y"_a,
        "AXPBY operation on device (GPU): y = alpha * x + beta * y.");

    linalg.def("copy",
        static_cast<void (*)(const RealFieldDevice&, RealFieldDevice&)>(
            &muGrid::linalg::copy<Real, DeviceSpace>),
        "src"_a, "dst"_a,
        "Copy operation on device (GPU): dst = src.");

    linalg.def("axpy_norm_sq",
        static_cast<Real (*)(Real, const RealFieldDevice&, RealFieldDevice&)>(
            &muGrid::linalg::axpy_norm_sq<Real, DeviceSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "Fused AXPY + norm_sq on device (GPU): y = alpha * x + y, returns ||y||².");

    linalg.def("scal",
        static_cast<void (*)(const RealFieldDevice&, ComplexFieldDevice&)>(
            &muGrid::linalg::scal<DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale by a per-pixel real field on device (GPU): "
        "x[c, i] *= alpha[c, i].");

    linalg.def("scal",
        static_cast<void (*)(const RealFieldDevice&, RealFieldDevice&)>(
            &muGrid::linalg::scal<DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale a real field by a per-pixel real field on device (GPU): "
        "x[c, i] *= alpha[c, i].");

    // --- Complex field operations (device) ---

    linalg.def("vecdot",
        static_cast<Complex (*)(const ComplexFieldDevice&, const ComplexFieldDevice&)>(
            &muGrid::linalg::vecdot<Complex, DeviceSpace>),
        "a"_a, "b"_a,
        "Compute vector dot product of two complex fields on device (GPU).");

    linalg.def("norm_sq",
        static_cast<Complex (*)(const ComplexFieldDevice&)>(
            &muGrid::linalg::norm_sq<Complex, DeviceSpace>),
        "x"_a,
        "Compute squared L2 norm of a complex field on device (GPU).");

    linalg.def("axpy",
        static_cast<void (*)(Complex, const ComplexFieldDevice&, ComplexFieldDevice&)>(
            &muGrid::linalg::axpy<Complex, DeviceSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "AXPY operation for complex fields on device (GPU): y = alpha * x + y.");

    linalg.def("scal",
        static_cast<void (*)(Complex, ComplexFieldDevice&)>(
            &muGrid::linalg::scal<Complex, DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale operation for complex fields on device (GPU): x = alpha * x.");

    linalg.def("axpby",
        static_cast<void (*)(Complex, const ComplexFieldDevice&, Complex, ComplexFieldDevice&)>(
            &muGrid::linalg::axpby<Complex, DeviceSpace>),
        "alpha"_a, "x"_a, "beta"_a, "y"_a,
        "AXPBY operation for complex fields on device (GPU): y = alpha * x + beta * y.");

    linalg.def("copy",
        static_cast<void (*)(const ComplexFieldDevice&, ComplexFieldDevice&)>(
            &muGrid::linalg::copy<Complex, DeviceSpace>),
        "src"_a, "dst"_a,
        "Copy operation for complex fields on device (GPU): dst = src.");

    linalg.def("axpy_norm_sq",
        static_cast<Complex (*)(Complex, const ComplexFieldDevice&, ComplexFieldDevice&)>(
            &muGrid::linalg::axpy_norm_sq<Complex, DeviceSpace>),
        "alpha"_a, "x"_a, "y"_a,
        "Fused AXPY + norm_sq for complex fields on device (GPU): y = alpha * x + y, returns ||y||².");

    // --- Fused per-pixel vector operations (device) ---

    linalg.def("cross",
        static_cast<void (*)(const RealFieldDevice&, const RealFieldDevice&,
                             RealFieldDevice&)>(
            &muGrid::linalg::cross<Real, DeviceSpace>),
        "a"_a, "b"_a, "out"_a,
        "Per-pixel three-vector cross product out = a x b for real fields on "
        "device (GPU).");

    linalg.def("cross",
        static_cast<void (*)(const ComplexFieldDevice&, const ComplexFieldDevice&,
                             ComplexFieldDevice&)>(
            &muGrid::linalg::cross<Complex, DeviceSpace>),
        "a"_a, "b"_a, "out"_a,
        "Per-pixel three-vector cross product out = a x b for complex fields "
        "on device (GPU).");

    linalg.def("leray_project",
        static_cast<void (*)(const RealFieldDevice&, const RealFieldDevice&,
                             const ComplexFieldDevice&, ComplexFieldDevice&)>(
            &muGrid::linalg::leray_project<DeviceSpace>),
        "k"_a, "invk"_a, "N"_a, "out"_a,
        "Fused Leray projection out[c] -= k[c] * sum_d(invk[d] * N[d]) for "
        "complex fields with real coefficients on device (GPU).");

    // --- Single-precision (float32) device CG building blocks ---
#define MUGRID_BIND_LINALG_DEVICE(F, T)                                        \
    linalg.def("vecdot",                                                       \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(                 \
            const F&, const F&)>(                                              \
            &muGrid::linalg::vecdot<T, DeviceSpace>), "a"_a, "b"_a);           \
    linalg.def("norm_sq",                                                      \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(const F&)>(      \
            &muGrid::linalg::norm_sq<T, DeviceSpace>),                         \
        "x"_a);                                                                \
    linalg.def("axpy",                                                         \
        static_cast<void (*)(T, const F&, F&)>(                                \
            &muGrid::linalg::axpy<T, DeviceSpace>), "alpha"_a, "x"_a, "y"_a);  \
    linalg.def("scal",                                                         \
        static_cast<void (*)(T, F&)>(&muGrid::linalg::scal<T, DeviceSpace>),   \
        "alpha"_a, "x"_a);                                                     \
    linalg.def("axpby",                                                        \
        static_cast<void (*)(T, const F&, T, F&)>(                             \
            &muGrid::linalg::axpby<T, DeviceSpace>),                           \
        "alpha"_a, "x"_a, "beta"_a, "y"_a);                                    \
    linalg.def("copy",                                                         \
        static_cast<void (*)(const F&, F&)>(                                   \
            &muGrid::linalg::copy<T, DeviceSpace>), "src"_a, "dst"_a);         \
    linalg.def("axpy_norm_sq",                                                 \
        static_cast<muGrid::linalg::reduction_result_t<T> (*)(                 \
            T, const F&, F&)>(                                                 \
            &muGrid::linalg::axpy_norm_sq<T, DeviceSpace>),                    \
        "alpha"_a, "x"_a, "y"_a);                                              \
    linalg.def("cross",                                                        \
        static_cast<void (*)(const F&, const F&, F&)>(                         \
            &muGrid::linalg::cross<T, DeviceSpace>), "a"_a, "b"_a, "out"_a);
    MUGRID_BIND_LINALG_DEVICE(Real32FieldDevice, Real32)
    MUGRID_BIND_LINALG_DEVICE(Complex32FieldDevice, Complex32)
#undef MUGRID_BIND_LINALG_DEVICE

    // Single-precision pipelined CG dots + field-valued scal + Leray
    // projection on device (custom kernels, double-accumulated reductions).
    linalg.def("pipelined_cg_dots",
        static_cast<std::array<Real, 3> (*)(const Real32FieldDevice&,
                                            const Real32FieldDevice&,
                                            const Real32FieldDevice&)>(
            &muGrid::linalg::pipelined_cg_dots<Real32, DeviceSpace>),
        "r"_a, "u"_a, "w"_a,
        "Fused interior reduction for pipelined CG on device (GPU), float32 "
        "fields with double-accumulated dot products: [(r,u), (w,u), (r,r)].");

    linalg.def("scal",
        static_cast<void (*)(const Real32FieldDevice&, Complex32FieldDevice&)>(
            &muGrid::linalg::scal<DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale a complex64 field by a per-pixel float32 field on device (GPU): "
        "x[c, i] *= alpha[c, i].");

    linalg.def("scal",
        static_cast<void (*)(const Real32FieldDevice&, Real32FieldDevice&)>(
            &muGrid::linalg::scal<DeviceSpace>),
        "alpha"_a, "x"_a,
        "Scale a float32 field by a per-pixel float32 field on device (GPU): "
        "x[c, i] *= alpha[c, i].");

    linalg.def("leray_project",
        static_cast<void (*)(const Real32FieldDevice&, const Real32FieldDevice&,
                             const Complex32FieldDevice&,
                             Complex32FieldDevice&)>(
            &muGrid::linalg::leray_project<DeviceSpace>),
        "k"_a, "invk"_a, "N"_a, "out"_a,
        "Fused Leray projection out[c] -= k[c] * sum_d(invk[d] * N[d]) for "
        "complex64 fields with float32 coefficients on device (GPU).");
    // --- Kernels for bound-constrained optimisation (device) ---
    // norm_inf, axpy_clip and mask_bound_active for float64 and float32
    // fields; the bounds are two scalars or two fields.
#define MUGRID_BIND_BOUND_KERNELS(F, T, S)                                     \
    linalg.def("norm_inf",                                                     \
        static_cast<Real (*)(const F&)>(&muGrid::linalg::norm_inf<T, S>),      \
        "x"_a);                                                                \
    linalg.def("axpy_clip",                                                    \
        static_cast<void (*)(T, const F&, const F&, T, T, F&)>(                \
            &muGrid::linalg::axpy_clip<T, S>),                                 \
        "alpha"_a, "d"_a, "x"_a, "lower"_a, "upper"_a, "out"_a);               \
    linalg.def("axpy_clip",                                                    \
        static_cast<void (*)(T, const F&, const F&, const F&, const F&, F&)>(  \
            &muGrid::linalg::axpy_clip<T, S>),                                 \
        "alpha"_a, "d"_a, "x"_a, "lower"_a, "upper"_a, "out"_a);               \
    linalg.def("mask_bound_active",                                            \
        static_cast<void (*)(const F&, const F&, T, T, const F&, F&)>(         \
            &muGrid::linalg::mask_bound_active<T, S>),                         \
        "gradient"_a, "x"_a, "lower"_a, "upper"_a, "v"_a, "out"_a);            \
    linalg.def("mask_bound_active",                                            \
        static_cast<void (*)(const F&, const F&, const F&, const F&,           \
                             const F&, F&)>(                                   \
            &muGrid::linalg::mask_bound_active<T, S>),                         \
        "gradient"_a, "x"_a, "lower"_a, "upper"_a, "v"_a, "out"_a);            \
    linalg.def("masked_axpy",                                                  \
        static_cast<void (*)(T, const F&, const F&, F&)>(                      \
            &muGrid::linalg::masked_axpy<T, S>),                               \
        "alpha"_a, "mask"_a, "x"_a, "y"_a);                                    \
    linalg.def("masked_pair_dots",                                             \
        static_cast<std::array<Real, 4> (*)(const F&, const F&, const F&,      \
                                            const F&)>(                        \
            &muGrid::linalg::masked_pair_dots<T, S>),                          \
        "mask"_a, "s"_a, "y"_a, "q"_a);                                        \
    linalg.def("block_outward",                                                \
        static_cast<void (*)(const F&, T, T, F&, F&)>(                         \
            &muGrid::linalg::block_outward<T, S>),                             \
        "x"_a, "lower"_a, "upper"_a, "d"_a, "mask"_a);                         \
    linalg.def("block_outward",                                                \
        static_cast<void (*)(const F&, const F&, const F&, F&, F&)>(           \
            &muGrid::linalg::block_outward<T, S>),                             \
        "x"_a, "lower"_a, "upper"_a, "d"_a, "mask"_a);
    MUGRID_BIND_BOUND_KERNELS(RealFieldDevice, Real, DeviceSpace)
    MUGRID_BIND_BOUND_KERNELS(Real32FieldDevice, Real32, DeviceSpace)
#undef MUGRID_BIND_BOUND_KERNELS
#endif
}
