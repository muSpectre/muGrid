/**
 * @file   bind_py_declarations.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   10 Oct 2019
 *
 * @brief  header for python bindings for the common part of µGrid
 *
 * Copyright © 2018 Till Junge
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
 * * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */

#ifndef LANGUAGE_BINDINGS_LIBMUGRID_PYTHON_BIND_PY_DECLARATIONS_HH_
#define LANGUAGE_BINDINGS_LIBMUGRID_PYTHON_BIND_PY_DECLARATIONS_HH_

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "core/types.hh"

namespace pybind11 {
  namespace detail {
    //! A shape is a Python sequence of integers, as the vector it was
    template <>
    struct type_caster<muGrid::Shape_t>
        : list_caster<muGrid::Shape_t, muGrid::Index_t> {};
  }  // namespace detail
}  // namespace pybind11

namespace py = pybind11;

void add_common_mugrid(py::module & mod);
void add_communicator(py::module & mod);
void add_device_classes(py::module & mod);
void add_decomposition_classes(py::module & mod);
void add_field_classes(py::module & mod);
void add_state_field_classes(py::module & mod);
void add_field_collection_classes(py::module & mod);
void add_convolution_operator_classes(py::module & mod);
void add_file_io_classes(py::module & mod);
void add_fft_classes(py::module & mod);
void add_linalg_functions(py::module & mod);
void add_kokkos(py::module & mod);

#endif  // LANGUAGE_BINDINGS_LIBMUGRID_PYTHON_BIND_PY_DECLARATIONS_HH_
