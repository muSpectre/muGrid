/**
 * @file   bind_py_kokkos.cc
 *
 * @brief  Python bindings for Kokkos inside muGrid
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

#include "bind_py_declarations.hh"

#include "field/field_typed.hh"
#include "kokkos/kokkos_kernels.hh"
#include "kokkos/kokkos_linalg.hh"
#include "kokkos/kokkos_operators.hh"
#include "kokkos/kokkos_runtime.hh"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

using muGrid::HostSpace;
using muGrid::Real;
using muGrid::Real32;
using RealFieldHost = muGrid::TypedField<Real, HostSpace>;
using Real32FieldHost = muGrid::TypedField<Real32, HostSpace>;
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
using RealFieldDevice = muGrid::TypedField<Real, muGrid::DefaultDeviceSpace>;
using Real32FieldDevice =
    muGrid::TypedField<Real32, muGrid::DefaultDeviceSpace>;
#endif

void add_kokkos(py::module & mod) {
  namespace kokkos = muGrid::kokkos;

  mod.attr("has_kokkos") = kokkos::is_built();

  auto sub{mod.def_submodule(
      "kokkos",
      R"pbdoc(
      Kokkos inside muGrid.

      Kokkos is built into muGrid and is started and stopped by muGrid alone:
      at the first use, after MPI, and again before MPI is finalised or the
      process exits. It is never started at import. The functions here are
      the kernels of the Kokkos gate; they raise a RuntimeError in a build
      without Kokkos (see ``muGrid.has_kokkos``).
      )pbdoc")};

  sub.def(
      "state",
      []() -> std::string {
        switch (kokkos::get_state()) {
        case kokkos::State::NotBuilt:
          return "not built";
        case kokkos::State::NotStarted:
          return "not started";
        case kokkos::State::Running:
          return "running";
        default:
          return "finalized";
        }
      },
      "\"not built\", \"not started\", \"running\" or \"finalized\".");
  sub.def("ensure_initialized", &kokkos::ensure_initialized,
          "device_id"_a = -1,
          R"pbdoc(
          Start Kokkos if it is not running.

          MPI is taken as it is or, in a build with MPI, started; another
          copy of Kokkos in the process is refused. Raises a RuntimeError
          if Kokkos or muGrid has been torn down already: Kokkos starts
          once per process.

          In a build with a device backend, `device_id` is the GPU Kokkos
          starts on (default: device 0) and stays on. A process whose
          fields are on another GPU calls this with that device before
          the first Kokkos kernel on a host field, which would otherwise
          start Kokkos on device 0.
          )pbdoc");
  sub.def("backend", &kokkos::get_backend,
          "Name of the default execution space, e.g. \"OpenMP\" or, in a "
          "build with a device backend, \"Cuda\".");
  sub.def("host_backend", &kokkos::get_host_backend,
          "Name of the execution space of host fields, e.g. \"OpenMP\".");
  sub.def("device_id", &kokkos::get_device_id,
          "The device Kokkos runs on, or -1 if it does not run or has no "
          "device backend. Kokkos runs on one device per process.");
  sub.def("version", &kokkos::get_version,
          "Version of the Kokkos that is built in.");
  sub.def("concurrency", &kokkos::get_concurrency,
          "Number of threads of the default execution space.");
  sub.def("find_foreign_kokkos", &kokkos::find_foreign_kokkos,
          "Loaded libraries, other than muGrid, that export Kokkos.");
  sub.def("kernels_enabled", &kokkos::kernels_enabled,
          "Whether the operators run their Kokkos kernels instead of the "
          "native ones: off unless the environment variable "
          "MUGRID_KERNEL_BACKEND is \"kokkos\" or set_kernels_enabled(True).");
  sub.def("set_kernels_enabled", &kokkos::set_kernels_enabled, "enable"_a,
          "Switch the operators between their Kokkos kernels and the native "
          "ones. Raises a RuntimeError when asked for Kokkos in a build "
          "without.");
  sub.def("nb_kernel_launches", &kokkos::get_nb_kernel_launches,
          "Number of operator kernels launched through Kokkos so far.");
  sub.def("linalg_enabled", &kokkos::linalg::enabled,
          "Whether muGrid.linalg runs its conjugate-gradients operations "
          "(axpy, scal, axpby, copy, vecdot, norm_sq, axpy_norm_sq, "
          "pipelined_cg_dots) on real fields through Kokkos instead of the "
          "native kernels. Off unless the environment variable "
          "MUGRID_LINALG_BACKEND is \"kokkos\" or set_linalg_enabled(True).");
  sub.def("set_linalg_enabled", &kokkos::linalg::set_enabled, "enable"_a,
          "Switch muGrid.linalg between the Kokkos kernels and the native "
          "ones. Raises a RuntimeError for True in a build without Kokkos.");

  sub.def(
      "laplace",
      [](const RealFieldHost & input, RealFieldHost & output, Real scale,
         bool increment) { kokkos::laplace(input, output, scale, increment); },
      "input"_a, "output"_a, "scale"_a = 1.0, "increment"_a = false,
      R"pbdoc(
      The Laplace stencil on a scalar field, dispatched by Kokkos.

      ``output (+)= scale * (sum of the face neighbours - 2 dim * input)``
      on every point with all its neighbours in the buffer, as
      ``LaplaceOperator(scale)`` computes it.
      )pbdoc");
  sub.def(
      "laplace",
      [](const Real32FieldHost & input, Real32FieldHost & output, Real32 scale,
         bool increment) { kokkos::laplace(input, output, scale, increment); },
      "input"_a, "output"_a, "scale"_a = 1.0f, "increment"_a = false);
  sub.def(
      "vecdot",
      [](const RealFieldHost & a, const RealFieldHost & b) {
        return kokkos::vecdot(a, b);
      },
      "a"_a, "b"_a,
      R"pbdoc(
      Sum of ``a * b`` over the interior of this process, all components
      and sub-points, reduced by Kokkos.
      )pbdoc");
  sub.def(
      "vecdot",
      [](const Real32FieldHost & a, const Real32FieldHost & b) {
        return kokkos::vecdot(a, b);
      },
      "a"_a, "b"_a);

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
  // The same kernels on device fields, dispatched on the device
  sub.def(
      "laplace",
      [](const RealFieldDevice & input, RealFieldDevice & output, Real scale,
         bool increment) { kokkos::laplace(input, output, scale, increment); },
      "input"_a, "output"_a, "scale"_a = 1.0, "increment"_a = false);
  sub.def(
      "laplace",
      [](const Real32FieldDevice & input, Real32FieldDevice & output,
         Real32 scale, bool increment) {
        kokkos::laplace(input, output, scale, increment);
      },
      "input"_a, "output"_a, "scale"_a = 1.0f, "increment"_a = false);
  sub.def(
      "vecdot",
      [](const RealFieldDevice & a, const RealFieldDevice & b) {
        return kokkos::vecdot(a, b);
      },
      "a"_a, "b"_a);
  sub.def(
      "vecdot",
      [](const Real32FieldDevice & a, const Real32FieldDevice & b) {
        return kokkos::vecdot(a, b);
      },
      "a"_a, "b"_a);
#endif
}
