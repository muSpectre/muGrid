/**
 * @file   dataset.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   01 Jan 2027
 *
 * @brief  Dataset model of a file: dimensions, variables, attributes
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

#include "io/dataset.hh"

#include "collection/field_collection.hh"
#include "core/units.hh"
#include "field/field.hh"

#include <algorithm>
#include <sstream>

namespace muGrid {
  namespace dataset {

    /* -------------------------------------------------------------------- */
    std::size_t size_of(DataType type) {
      switch (type) {
      case DataType::Uint8:
        return 1;
      case DataType::Int16:
      case DataType::Uint16:
        return 2;
      case DataType::Int32:
      case DataType::Uint32:
      case DataType::Float32:
        return 4;
      default:
        return 8;
      }
    }

    /* -------------------------------------------------------------------- */
    const char * name_of(DataType type) {
      static const char * names[]{"uint8",  "int16", "uint16",
                                  "int32",  "uint32", "int64",
                                  "uint64", "float32", "float64"};
      return names[static_cast<int>(type)];
    }

    /* -------------------------------------------------------------------- */
    DataType data_type_of(TypeDescriptor type) {
      switch (type) {
      case TypeDescriptor::Int:
        return DataType::Int32;
      case TypeDescriptor::Uint:
        return DataType::Uint32;
      case TypeDescriptor::Index:
        return DataType::Int64;
      case TypeDescriptor::Uint8:
        return DataType::Uint8;
      case TypeDescriptor::Real32:
        return DataType::Float32;
      case TypeDescriptor::Real:
        return DataType::Float64;
      default:
        throw FileIOError(
            std::string("A field of type ") + type_descriptor_name(type) +
            " cannot be stored in a file. Store the real and the imaginary "
            "part of a complex field as two real fields.");
      }
    }

    /* -------------------------------------------------------------------- */
    bool converts_exactly(DataType from, DataType to) {
      auto is_float{[](DataType t) {
        return t == DataType::Float32 or t == DataType::Float64;
      }};
      auto is_unsigned{[](DataType t) {
        return t == DataType::Uint8 or t == DataType::Uint16 or
               t == DataType::Uint32 or t == DataType::Uint64;
      }};
      if (from == to) {
        return true;
      }
      if (is_float(from) != is_float(to)) {
        return false;
      }
      if (is_float(from) or is_unsigned(from) == is_unsigned(to)) {
        return size_of(to) > size_of(from);
      }
      // an unsigned integer fits a larger signed one
      return is_unsigned(from) and size_of(to) > size_of(from);
    }

    /* -------------------------------------------------------------------- */
    const AttributeValue * find_attribute(const Attributes & attributes,
                                          const std::string & name) {
      for (auto & [key, value] : attributes) {
        if (key == name) {
          return &value;
        }
      }
      return nullptr;
    }

    /* -------------------------------------------------------------------- */
    void set_attribute(Attributes & attributes, const std::string & name,
                       AttributeValue value) {
      for (auto & [key, old] : attributes) {
        if (key == name) {
          old = std::move(value);
          return;
        }
      }
      attributes.emplace_back(name, std::move(value));
    }

    /* -------------------------------------------------------------------- */
    const Dimension * Schema::find_dimension(const std::string & name) const {
      for (auto & dimension : this->dimensions) {
        if (dimension.name == name) {
          return &dimension;
        }
      }
      return nullptr;
    }

    /* -------------------------------------------------------------------- */
    const Variable * Schema::find_variable(const std::string & name) const {
      for (auto & variable : this->variables) {
        if (variable.name == name) {
          return &variable;
        }
      }
      return nullptr;
    }

    namespace {
      //! A variable named like a dimension is its coordinate
      void check_coordinate(const std::string & name,
                            const Variable & variable) {
        if (variable.dimensions != std::vector<std::string>{name}) {
          throw FileIOError("'" + name +
                            "' names both a dimension and a variable that is "
                            "not the coordinate of that dimension. Rename "
                            "the field, the sub-point tag or the component "
                            "axis.");
        }
      }
    }  // namespace

    /* -------------------------------------------------------------------- */
    void Schema::add_dimension(const std::string & name, Index_t size,
                               bool unlimited) {
      if (auto * present{this->find_dimension(name)}) {
        if (present->unlimited != unlimited or
            (not unlimited and present->size != size)) {
          std::stringstream error{};
          error << "Dimension '" << name << "' has length " << present->size
                << " and is now asked for with length " << size
                << ". Dimensions are shared by name: give one of the two "
                   "another name.";
          throw FileIOError(error.str());
        }
        return;
      }
      if (auto * variable{this->find_variable(name)}) {
        check_coordinate(name, *variable);
      }
      this->dimensions.push_back(Dimension{name, size, unlimited});
    }

    /* -------------------------------------------------------------------- */
    Variable & Schema::add_variable(Variable variable) {
      if (this->find_variable(variable.name)) {
        throw FileIOError("A variable named '" + variable.name +
                          "' is registered already.");
      }
      for (auto & name : variable.dimensions) {
        if (not this->find_dimension(name)) {
          throw FileIOError("Variable '" + variable.name +
                            "' uses the unknown dimension '" + name + "'.");
        }
      }
      if (this->find_dimension(variable.name)) {
        check_coordinate(variable.name, variable);
      }
      this->variables.push_back(std::move(variable));
      return this->variables.back();
    }

    /* -------------------------------------------------------------------- */
    std::vector<Index_t> Schema::shape_of(const Variable & variable) const {
      std::vector<Index_t> shape{};
      for (auto & name : variable.dimensions) {
        shape.push_back(this->find_dimension(name)->size);
      }
      return shape;
    }

    /* -------------------------------------------------------------------- */
    std::vector<std::string> grid_dimension_names(Index_t spatial_dim) {
      static const std::vector<std::string> names{"x", "y", "z"};
      return {names.begin(), names.begin() + spatial_dim};
    }

    /* -------------------------------------------------------------------- */
    std::vector<std::string>
    component_dimension_names(const Shape_t & shape, Index_t spatial_dim,
                              const std::vector<std::string> & names) {
      if (not names.empty()) {
        if (names.size() != shape.size()) {
          std::stringstream error{};
          error << names.size() << " names were given for " << shape.size()
                << " component axes.";
          throw FileIOError(error.str());
        }
        return names;
      }
      static const std::vector<std::string> tensor_indices{"i", "j", "k", "l"};
      std::vector<std::string> result{};
      for (size_t axis{0}; axis < shape.size(); ++axis) {
        const Index_t size{shape[axis]};
        if (size == spatial_dim and axis < tensor_indices.size()) {
          result.push_back(tensor_indices[axis]);
          continue;
        }
        std::string name{"c" + std::to_string(size)};
        if (std::count(shape.begin(), shape.end(), size) > 1) {
          name += "_" + std::to_string(axis);
        }
        result.push_back(name);
      }
      return result;
    }

    /* -------------------------------------------------------------------- */
    Variable & add_field(Schema & schema, const Field & field,
                         const std::vector<std::string> & point_dimensions,
                         Index_t spatial_dim,
                         const std::vector<std::string> & component_names) {
      Variable variable{field.get_name(),
                        data_type_of(field.get_type_descriptor()),
                        {frame_dimension}};
      const Shape_t shape{field.get_components_shape()};
      const auto names{
          component_dimension_names(shape, spatial_dim, component_names)};
      try {
        for (size_t axis{0}; axis < shape.size(); ++axis) {
          schema.add_dimension(names[axis], shape[axis]);
          variable.dimensions.push_back(names[axis]);
        }
        const std::string & tag{field.get_sub_division_tag()};
        if (tag != PixelTag) {
          schema.add_dimension(tag, field.get_nb_sub_pts());
          variable.dimensions.push_back(tag);
        }
        variable.dimensions.insert(variable.dimensions.end(),
                                   point_dimensions.begin(),
                                   point_dimensions.end());
        std::stringstream unit{};
        unit << field.get_physical_unit();
        if (unit.str() != "no unit provided") {
          variable.attributes.emplace_back("units", unit.str());
        }
        return schema.add_variable(std::move(variable));
      } catch (const FileIOError & error) {
        throw FileIOError("Field '" + field.get_name() + "': " + error.what());
      }
    }

  }  // namespace dataset
}  // namespace muGrid
