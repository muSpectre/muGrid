/**
 * @file   dataset.hh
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

#ifndef SRC_LIBMUGRID_IO_DATASET_HH_
#define SRC_LIBMUGRID_IO_DATASET_HH_

#include "core/exception.hh"
#include "core/types.hh"
#include "core/type_descriptor.hh"
#include "mpi/communicator.hh"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace muGrid {

  //! Error of the file I/O
  class FileIOError : public RuntimeError {
   public:
    using RuntimeError::RuntimeError;
  };

  class Field;

  /**
   * What a file holds, in the terms of NetCDF and xarray: named dimensions,
   * variables over these dimensions, and attributes. Plain data: nothing in
   * here depends on an I/O library.
   *
   * A field becomes one variable over
   *
   *     (frame, <component axes>, <sub-point tag>, x, y, z)
   *
   * which is the order of the entries in memory, so that a rank's part of a
   * field is one contiguous block of the file. Dimensions are shared between
   * variables by name:
   *
   *   - `frame` is the unlimited dimension.
   *   - `x`, `y`, `z` are the grid axes.
   *   - A sub-point tag other than `pixel` is a dimension of that name.
   *   - A component axis as long as the grid has dimensions is named `i`,
   *     `j`, `k`, `l` by its position. Any other one is named `c<size>`,
   *     with its position appended (`c6_0`, `c6_1`) if the variable has
   *     several of that size.
   *   - A field of a local collection has one point dimension, named after
   *     the collection, in place of the grid axes. A variable of that name
   *     holds the index of each point in the grid ("compression by
   *     gathering" of the CF conventions).
   */
  namespace dataset {

    //! How a file is opened
    enum class OpenMode { Read, Write, Overwrite, Append };

    //! Type of the elements of a variable
    enum class DataType : std::uint8_t {
      Uint8,
      Int16,
      Uint16,
      Int32,
      Uint32,
      Int64,
      Uint64,
      Float32,
      Float64
    };

    //! Size of one element in bytes
    std::size_t size_of(DataType type);

    //! Name as numpy spells it, e.g. "float64"
    const char * name_of(DataType type);

    //! Type that stores the elements of a field. Raises FileIOError for
    //! complex fields, which the file format cannot hold.
    DataType data_type_of(TypeDescriptor type);

    //! The bytes of the value that NetCDF readers take for "nothing was
    //! written here" unless the variable declares another one
    std::vector<char> default_fill_value(DataType type);

    //! True if every value of `from` is a value of `to`
    bool converts_exactly(DataType from, DataType to);

    //! Value of an attribute
    using AttributeValue =
        std::variant<std::string, std::vector<Int>, std::vector<Uint>,
                     std::vector<Index_t>, std::vector<Real>>;

    using Attributes = std::vector<std::pair<std::string, AttributeValue>>;

    //! Entry `name` of `attributes`, or nullptr
    const AttributeValue * find_attribute(const Attributes & attributes,
                                          const std::string & name);

    //! Set entry `name` of `attributes`, appending it if it is new
    void set_attribute(Attributes & attributes, const std::string & name,
                       AttributeValue value);

    struct Dimension {
      std::string name;
      Index_t size;           //!< for the unlimited one: its present length
      bool unlimited{false};
    };

    struct Variable {
      std::string name;
      DataType type;
      std::vector<std::string> dimensions;
      Attributes attributes{};
      //! the bytes of one element marking a missing value, or empty
      std::vector<char> fill_value{};
    };

    struct Schema {
      std::vector<Dimension> dimensions{};
      std::vector<Variable> variables{};
      Attributes attributes{};

      const Dimension * find_dimension(const std::string & name) const;
      const Variable * find_variable(const std::string & name) const;

      //! Add a dimension. One of that name and size may exist already;
      //! one of that name and another size raises FileIOError.
      void add_dimension(const std::string & name, Index_t size,
                         bool unlimited = false);

      //! Add a variable; its dimensions must exist. Raises FileIOError if
      //! the name is taken by a variable, or by a dimension of which this
      //! is not the coordinate (a variable over that dimension alone).
      Variable & add_variable(Variable variable);

      //! Lengths of the dimensions of a variable
      std::vector<Index_t> shape_of(const Variable & variable) const;
    };

    //! Name of the unlimited dimension
    constexpr const char * frame_dimension{"frame"};

    //! Names of the grid axes: the first `spatial_dim` of x, y, z
    std::vector<std::string> grid_dimension_names(Index_t spatial_dim);

    /**
     * Names of the dimensions for axes of lengths `shape`, by the rule in
     * the description of this namespace. A non-empty `names` is used
     * instead and must have one entry per axis.
     */
    std::vector<std::string>
    component_dimension_names(const Shape_t & shape, Index_t spatial_dim,
                              const std::vector<std::string> & names = {});

    /**
     * Add the variable of `field` to `schema`, along with the dimensions of
     * its components and sub-points. `point_dimensions` are the dimensions
     * of the pixels, which must exist: the grid axes, or the one of a local
     * collection.
     */
    Variable & add_field(Schema & schema, const Field & field,
                         const std::vector<std::string> & point_dimensions,
                         Index_t spatial_dim,
                         const std::vector<std::string> & component_names = {});

    /**
     * A file that holds a dataset. Blocks of a variable are addressed as in
     * NetCDF, by the index of their first element and their extent along
     * each dimension, and are contiguous in memory, last dimension fastest.
     * On several processes every call is collective.
     */
    class Backend {
     public:
      virtual ~Backend() = default;

      //! What the file holds
      virtual Schema inquire() = 0;

      //! Create every dimension, variable and attribute of `schema` that
      //! the file does not have
      virtual void define(const Schema & schema) = 0;

      //! Write a block. `type` is the type of the elements of `data`.
      virtual void put(const std::string & variable,
                       const std::vector<Index_t> & start,
                       const std::vector<Index_t> & count, const void * data,
                       DataType type) = 0;

      //! Read a block, converted to `type`
      virtual void get(const std::string & variable,
                       const std::vector<Index_t> & start,
                       const std::vector<Index_t> & count, void * data,
                       DataType type) = 0;

      //! Read several blocks, one after the other in `data`
      virtual void get_blocks(const std::string & variable,
                       const std::vector<std::vector<Index_t>> & starts,
                       const std::vector<std::vector<Index_t>> & counts,
                       void * data, DataType type) = 0;

      //! Set a global attribute, renaming it from `old_name` if that is
      //! not empty
      virtual void set_attribute(const std::string & name,
                                 const AttributeValue & value,
                                 const std::string & old_name = "") = 0;

      //! Have the file on disk reflect what was written
      virtual void sync() = 0;

      virtual void close() = 0;
    };

    //! Open a NetCDF file: through PnetCDF if µGrid was built with MPI,
    //! through the serial NetCDF library if not. Both write the CDF-5 format.
    std::unique_ptr<Backend> open_netcdf(const std::string & file_name,
                                         OpenMode open_mode,
                                         const Communicator & comm);

    //! Name ("PnetCDF" or "NetCDF") and version of the library behind
    //! open_netcdf
    std::pair<std::string, std::string> netcdf_library();

  }  // namespace dataset
}  // namespace muGrid

#endif  // SRC_LIBMUGRID_IO_DATASET_HH_
