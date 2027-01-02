/**
 * @file   bind_py_file_io.cc
 *
 * @author Richard Leute <richard.leute@imtek.uni-freiburg.de>
 *
 * @date   11 Sep 2020
 *
 * @brief  Python bindings for the file I/O
 *
 * Copyright © 2020 Till Junge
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

#include "bind_py_declarations.hh"
#include "mpi/communicator.hh"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#ifdef WITH_NETCDF_IO
#include "collection/field_collection.hh"
#include "io/file_io_netcdf.hh"

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using muGrid::FileFrame;
using muGrid::FileIONetCDF;
using muGrid::Index_t;
using muGrid::dataset::DataType;
using pybind11::literals::operator""_a;
namespace py = pybind11;

namespace {
  using FrameVariable = FileIONetCDF::FrameVariable;

  //! Type of a per-frame variable for a numpy dtype
  DataType data_type_of(const py::dtype & dtype) {
    static const std::map<std::pair<char, py::ssize_t>, DataType> types{
        {{'u', 1}, DataType::Uint8},   {{'i', 2}, DataType::Int16},
        {{'u', 2}, DataType::Uint16},  {{'i', 4}, DataType::Int32},
        {{'u', 4}, DataType::Uint32},  {{'i', 8}, DataType::Int64},
        {{'u', 8}, DataType::Uint64},  {{'f', 4}, DataType::Float32},
        {{'f', 8}, DataType::Float64}};
    auto location{types.find({dtype.kind(), dtype.itemsize()})};
    if (location == types.end()) {
      throw muGrid::FileIOError(
          "A per-frame variable cannot have the dtype " +
          py::cast<std::string>(py::str(py::handle(dtype))) + ".");
    }
    return location->second;
  }

  py::dtype dtype_of(DataType type) {
    return py::dtype(muGrid::dataset::name_of(type));
  }

  //! A numpy array that views the buffer of a per-frame variable. Its base
  //! keeps the file object alive.
  py::array frame_variable_view(FileIONetCDF & file, const std::string & name) {
    FrameVariable & variable{file.get_frame_variable(name)};
    return py::array(dtype_of(variable.type),
                     std::vector<py::ssize_t>(variable.shape.begin(),
                                              variable.shape.end()),
                     variable.buffer.data(), py::cast(&file));
  }

  /**
   * Store keyword values in the buffers of the per-frame variables they
   * name and return the names. None marks a value as missing. Every value
   * is checked before a buffer is touched: the name, the shape, a same-kind
   * cast to the dtype and, for None, that there is a fill value.
   */
  std::vector<std::string> set_frame_values(FileIONetCDF & file,
                                            const py::kwargs & values) {
    py::module_ np{py::module_::import("numpy")};
    std::vector<std::string> names{};
    std::vector<std::pair<py::array, py::object>> assignments{};
    std::vector<FrameVariable *> missing{};
    for (const auto & item : values) {
      const std::string name{py::cast<std::string>(item.first)};
      py::array view{frame_variable_view(file, name)};
      names.push_back(name);
      if (item.second.is_none()) {
        FrameVariable & variable{file.get_frame_variable(name)};
        if (variable.fill_value.empty()) {
          throw py::value_error("The per-frame variable '" + name +
                                "' has no fill value in the file and cannot "
                                "be written as missing (None).");
        }
        missing.push_back(&variable);
        continue;
      }
      py::object value{np.attr("asarray")(item.second)};
      if (not py::cast<bool>(np.attr("can_cast")(
              value.attr("dtype"), view.attr("dtype"), "same_kind"))) {
        throw py::type_error(
            "Cannot store a value of dtype " +
            py::cast<std::string>(py::str(value.attr("dtype"))) +
            " in the per-frame variable '" + name + "' of dtype " +
            py::cast<std::string>(py::str(view.attr("dtype"))) + ".");
      }
      // raises ValueError if the value does not fit the shape
      np.attr("broadcast_to")(value, view.attr("shape"));
      assignments.emplace_back(view, value);
    }
    for (auto & [view, value] : assignments) {
      np.attr("copyto")(view, value, "casting"_a = "same_kind");
    }
    for (auto * variable : missing) {
      variable->fill_buffer();
    }
    return names;
  }

  //! Write a frame: the keyword values, with the named fields and variables
  //! or, without names, with everything registered
  void write_frame(FileIONetCDF & file, Index_t frame,
                   const py::object & names, const py::kwargs & values) {
    const auto value_names{set_frame_values(file, values)};
    if (names.is_none()) {
      file.write(frame);
      return;
    }
    auto selected{py::cast<std::vector<std::string>>(names)};
    for (const auto & name : value_names) {
      if (std::find(selected.begin(), selected.end(), name) ==
          selected.end()) {
        selected.push_back(name);
      }
    }
    file.write(frame, selected);
  }

  void read_frame(FileIONetCDF & file, Index_t frame,
                  const py::object & names) {
    if (names.is_none()) {
      file.read(frame);
    } else {
      file.read(frame, py::cast<std::vector<std::string>>(names));
    }
  }

  constexpr const char * write_doc{
      R"(Write a frame: the fields and per-frame variables in `field_names`, or
everything registered. A per-frame variable gets its value for this frame as a
keyword argument, e.g. write(iteration=12, objective=0.5), and is then written
too. The value stays for later frames until it is set again. None marks it as
missing: the fill value of the variable is stored. Nothing is stored before
all keyword values are checked (name, shape, same-kind cast to the dtype).)"};

  //! A scalar is an attribute with one value
  FileIONetCDF::AttributeValue attribute_value(const py::object & value) {
    if (py::isinstance<py::str>(value)) {
      return py::cast<std::string>(value);
    }
    py::object values{py::module_::import("numpy").attr("atleast_1d")(value)};
    const char kind{py::cast<py::dtype>(values.attr("dtype")).kind()};
    if (kind == 'f') {
      return py::cast<std::vector<muGrid::Real>>(values);
    }
    if (kind != 'i' and kind != 'u' and kind != 'b') {
      throw py::type_error("An attribute is a string, or numbers.");
    }
    if (py::cast<py::ssize_t>(values.attr("size")) == 0) {
      // no values, so no smallest and largest one
      return std::vector<muGrid::Int>{};
    }
    // the smallest of the three integer types that holds the values
    const auto lowest{py::cast<long long>(values.attr("min")())};  // NOLINT
    const auto highest{py::cast<long long>(values.attr("max")())};  // NOLINT
    if (lowest >= -2147483648LL and highest <= 2147483647LL) {
      return py::cast<std::vector<muGrid::Int>>(values);
    }
    if (lowest >= 0 and highest <= 4294967295LL) {
      return py::cast<std::vector<muGrid::Uint>>(values);
    }
    return py::cast<std::vector<Index_t>>(values);
  }
}  // namespace

void add_file_io_classes(py::module & mod) {
  // reported by muGrid.build_info()
  mod.attr("netcdf_backend") = muGrid::dataset::netcdf_library().first;
  mod.attr("netcdf_version") = muGrid::dataset::netcdf_library().second;

  py::class_<FileFrame>(mod, "FileFrame")
      .def_property_readonly("index", &FileFrame::get_index)
      .def("read",
           [](FileFrame & frame, const py::object & names) {
             if (names.is_none()) {
               frame.read();
             } else {
               frame.read(py::cast<std::vector<std::string>>(names));
             }
           },
           "field_names"_a = py::none())
      .def("write",
           [](FileFrame & frame, const py::object & names,
              const py::kwargs & values) {
             write_frame(frame.get_parent(), frame.get_index(), names, values);
           },
           "field_names"_a = py::none(), write_doc);

  py::class_<FileIONetCDF> file(mod, "FileIONetCDF");
  py::enum_<FileIONetCDF::OpenMode>(file, "OpenMode")
      .value("Read", FileIONetCDF::OpenMode::Read)
      .value("Write", FileIONetCDF::OpenMode::Write)
      .value("Overwrite", FileIONetCDF::OpenMode::Overwrite)
      .value("Append", FileIONetCDF::OpenMode::Append)
      .export_values();

  file.def(py::init<const std::string &, FileIONetCDF::OpenMode,
                    muGrid::Communicator>(),
           "file_name"_a, "open_mode"_a,
           "communicator"_a = muGrid::Communicator())
      .def("register_field_collection",
           [](FileIONetCDF & file, muGrid::FieldCollection & collection,
              const std::optional<std::vector<std::string>> & field_names,
              const std::map<std::string, std::vector<std::string>> &
                  component_names) {
             file.register_field_collection(
                 collection, field_names.value_or(collection.list_fields()),
                 component_names);
           },
           "field_collection"_a, "field_names"_a = py::none(),
           "component_names"_a =
               std::map<std::string, std::vector<std::string>>{},
           R"(Register the named fields of a collection, or all of them if
`field_names` is None; an empty list registers none. A global
collection must come first. `component_names` maps a field name to the names
of its component axes, in the place of the automatic ones.)")
      .def(
          "register_frame_variable",
          [](FileIONetCDF & file, const std::string & name,
             const std::vector<Index_t> & shape, const py::object & type,
             const py::object & fill_value) {
            const py::dtype dtype{py::dtype::from_args(type)};
            py::array fill(dtype, std::vector<py::ssize_t>{});
            if (not fill_value.is_none()) {
              // same-kind cast of a single value, as for the values
              py::module_::import("numpy").attr("copyto")(
                  fill, fill_value, "casting"_a = "same_kind");
            }
            file.register_frame_variable(
                name, shape, data_type_of(dtype),
                fill_value.is_none() ? nullptr : fill.data());
            return frame_variable_view(file, name);
          },
          "name"_a, "shape"_a, "dtype"_a, "fill_value"_a = py::none(),
          R"(Register a quantity without grid that has one value per frame, the
same on every process. Returns a numpy array that views its buffer: what is
assigned to it is written with the next frame, and a read sets it.)")
      .def("frame_variable", &frame_variable_view, "name"_a,
           "The numpy view of a per-frame variable")
      .def(
          "frame_variable_fill_value",
          [](FileIONetCDF & file, const std::string & name) -> py::object {
            FrameVariable & variable{file.get_frame_variable(name)};
            if (variable.fill_value.empty()) {
              return py::none();
            }
            py::array fill(dtype_of(variable.type),
                           std::vector<py::ssize_t>{});
            std::memcpy(fill.mutable_data(), variable.fill_value.data(),
                        variable.fill_value.size());
            return fill.attr("__getitem__")(py::tuple());
          },
          "name"_a,
          "The value that marks a missing one, or None if there is none")
      .def("register_coordinate", &FileIONetCDF::register_coordinate, "axis"_a,
           "values"_a, "units"_a = "",
           "Positions of the grid points of the whole domain along an axis")
      .def("append_frame", &FileIONetCDF::append_frame, py::keep_alive<0, 1>())
      .def("__getitem__", &FileIONetCDF::operator[], "frame_index"_a,
           py::keep_alive<0, 1>())
      .def("__len__", &FileIONetCDF::size)
      .def("read", &read_frame, "frame"_a, "field_names"_a = py::none())
      .def("write", &write_frame, "frame"_a, "field_names"_a = py::none(),
           write_doc)
      .def("sync", &FileIONetCDF::sync,
           "Have the file on disk reflect what was written")
      .def("close", &FileIONetCDF::close)
      .def_property_readonly("is_open", &FileIONetCDF::is_open)
      .def_property_readonly("communicator", &FileIONetCDF::get_communicator)
      .def_property_readonly("staging_buffer_size",
                             &FileIONetCDF::get_staging_buffer_size,
                             "Size in bytes of the staging buffer")
      .def(
          "write_global_attribute",
          [](FileIONetCDF & file, const std::string & name,
             const py::object & value) {
            file.write_global_attribute(name, attribute_value(value));
          },
          "att_name"_a, "value"_a)
      .def(
          "update_global_attribute",
          [](FileIONetCDF & file, const std::string & old_name,
             const std::string & new_name, const py::object & value) {
            file.update_global_attribute(old_name, new_name,
                                         attribute_value(value));
          },
          "old_att_name"_a, "new_att_name"_a, "value"_a)
      .def("read_global_attribute", &FileIONetCDF::read_global_attribute,
           "att_name"_a)
      .def("read_global_attribute_names",
           &FileIONetCDF::read_global_attribute_names)
      .def("read_global_attributes", [](FileIONetCDF & file) {
        py::dict attributes{};
        for (auto & name : file.read_global_attribute_names()) {
          attributes[py::str(name)] = file.read_global_attribute(name);
        }
        return attributes;
      });
}

#else  // WITH_NETCDF_IO

void add_file_io_classes(pybind11::module &) {}

#endif  // WITH_NETCDF_IO
