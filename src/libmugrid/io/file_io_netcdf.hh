/**
 * @file   file_io_netcdf.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   01 Jan 2027
 *
 * @brief  Frames of fields in a NetCDF file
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

#ifndef SRC_LIBMUGRID_IO_FILE_IO_NETCDF_HH_
#define SRC_LIBMUGRID_IO_FILE_IO_NETCDF_HH_

#include "io/dataset.hh"

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace muGrid {

  class FieldCollection;
  class GlobalFieldCollection;
  class LocalFieldCollection;
  class FileIONetCDF;

  //! One frame of a file: a handle that reads and writes it
  class FileFrame {
   public:
    FileFrame(FileIONetCDF & parent, Index_t frame)
        : parent{parent}, frame{frame} {}

    //! read the named fields and per-frame variables
    void read(const std::vector<std::string> & names) const;
    //! read everything that is registered
    void read() const;
    //! write the named fields and per-frame variables
    void write(const std::vector<std::string> & names) const;
    //! write everything that is registered
    void write() const;

    Index_t get_index() const { return this->frame; }
    FileIONetCDF & get_parent() const { return this->parent; }

   protected:
    FileIONetCDF & parent;
    Index_t frame;
  };

  /**
   * A NetCDF file of frames. Each frame holds the fields of the registered
   * collections, and the per-frame variables. How they map to NetCDF
   * dimensions and variables is described with muGrid::dataset.
   *
   * Every process of the communicator registers the same collections and
   * variables in the same order and makes the same calls. Ghost pixels are
   * not written, nor is the decomposition: a file can be read with another
   * number of processes than it was written with.
   *
   * The file is written from the buffers of the fields. The exceptions
   * go through one staging buffer, which grows at registration only (see
   * get_staging_buffer_size): fields with ghost pixels, fields on a device,
   * and fields of a local collection that is read in another order than it
   * was written.
   */
  class FileIONetCDF {
   public:
    using OpenMode = dataset::OpenMode;
    using DataType = dataset::DataType;
    using AttributeValue = dataset::AttributeValue;

    //! A quantity without grid that has one value per frame, the same on
    //! every process: an iteration count, a time, an applied strain
    struct FrameVariable {
      DataType type;
      std::vector<Index_t> shape;
      //! the value that the next write stores, and that a read sets
      std::vector<char> buffer;
      //! the bytes of the value that marks a missing one, or empty
      std::vector<char> fill_value;
      //! mark the value as missing; raises FileIOError without a
      //! `fill_value`
      void fill_buffer();
    };

    FileIONetCDF(const std::string & file_name, OpenMode open_mode,
                 Communicator comm = Communicator());
    FileIONetCDF(const FileIONetCDF & other) = delete;
    FileIONetCDF & operator=(const FileIONetCDF & other) = delete;
    ~FileIONetCDF();

    /**
     * Register fields of a collection: those named (none if `field_names`
     * is empty), or all of them without `field_names`. A global
     * collection must come first; it defines the grid. Fields
     * behind a state field are fields like any other here: the file does
     * not record which of them is the current one.
     *
     * `component_names` names the component axes of a field in the place
     * of the automatic names, e.g. `{"stress", {"voigt"}}`.
     */
    void register_field_collection(FieldCollection & collection);
    void register_field_collection(
        FieldCollection & collection,
        const std::vector<std::string> & field_names,
        const std::map<std::string, std::vector<std::string>> &
            component_names = {});

    /**
     * Register a per-frame variable. Its fill value is `fill_value`, an
     * element of `type`, or the default of NetCDF; on a file that exists
     * it is the one that the file declares, if any.
     */
    FrameVariable & register_frame_variable(const std::string & name,
                                            const std::vector<Index_t> & shape,
                                            DataType type,
                                            const void * fill_value = nullptr);

    FrameVariable & get_frame_variable(const std::string & name);

    //! Give grid axis `axis` a coordinate variable: the positions of the
    //! grid points of the whole domain along it
    void register_coordinate(Index_t axis, const std::vector<Real> & values,
                             const std::string & units = "");

    //! Add a frame at the end
    FileFrame append_frame();
    //! A frame; negative indices count from the end
    FileFrame operator[](Index_t frame);
    //! Number of frames
    Index_t size() const;

    void read(Index_t frame, const std::vector<std::string> & names);
    void read(Index_t frame);
    void write(Index_t frame, const std::vector<std::string> & names);
    void write(Index_t frame);

    //! Have the file on disk reflect what was written
    void sync();
    void close();
    bool is_open() const;

    //! Add a global attribute
    void write_global_attribute(const std::string & name,
                                AttributeValue value);
    //! Change the value of a global attribute, and its name
    void update_global_attribute(const std::string & old_name,
                                 const std::string & new_name,
                                 AttributeValue value);
    AttributeValue read_global_attribute(const std::string & name) const;
    std::vector<std::string> read_global_attribute_names() const;

    //! Dimensions, variables and attributes of the file, including what
    //! is registered and not yet written
    dataset::Schema get_schema() const;

    //! Size in bytes of the staging buffer
    std::size_t get_staging_buffer_size() const;

    Communicator & get_communicator() { return this->comm; }

   protected:
    //! Points of a local collection in the file
    struct PointSet {
      const FieldCollection * collection{nullptr};
      Index_t offset{0};  //!< where the points of this process start
      //! Whether the file holds the points in another order, on any
      //! process. Then: the local points sorted by position in the file,
      //! and the runs of adjacent positions (first position, length) they
      //! form.
      bool scattered{false};
      std::vector<Index_t> order{};
      std::vector<std::array<Index_t, 2>> runs{};
    };

    struct FieldVariable {
      Field * field;
      DataType type;
      std::vector<Index_t> start, count;  //!< block in the file, per frame
      Index_t nb_entries;                 //!< entries per pixel
      //! global collection: the box without ghosts in the buffer
      std::array<Index_t, 3> buffer_shape{1, 1, 1}, shape{1, 1, 1},
          ghosts{0, 0, 0};
      bool packed{false};  //!< whether the block differs from the buffer
      bool staged{false};  //!< whether the block goes through the staging
      std::shared_ptr<const PointSet> points{};  //!< local collection
    };

    //! A variable without frames, written once: coordinates and indices
    struct StaticVariable {
      std::string name;
      std::vector<Index_t> start, count;
      std::vector<char> data;
      DataType type;
    };

    void require_open() const;
    void require_writable(const std::string & what) const;
    Index_t checked_frame(Index_t frame) const;
    void register_global(GlobalFieldCollection & collection);
    std::shared_ptr<const PointSet>
    register_local(LocalFieldCollection & collection);
    void register_field(Field & field,
                        const std::shared_ptr<const PointSet> & points,
                        const std::vector<std::string> & component_names);
    void define();
    void transfer(Index_t frame, const std::vector<std::string> * names,
                  bool write);
    void transfer_field(const std::string & name, FieldVariable & variable,
                        Index_t frame, bool write);
    void close_locked();

    std::string file_name;
    OpenMode open_mode;
    Communicator comm;
    std::unique_ptr<dataset::Backend> backend{};
    dataset::Schema schema{};
    bool schema_changed{false};  //!< the schema holds more than the file
    bool modified{false};        //!< this object wrote to the file
    Index_t nb_frames{0};

    //! the grid: empty until a global collection is registered
    std::vector<Index_t> domain_shape{}, subdomain_shape{},
        subdomain_location{};

    std::map<std::string, FieldVariable> fields{};
    std::map<std::string, FrameVariable> frame_variables{};
    std::map<std::string, std::shared_ptr<const PointSet>> point_sets{};
    std::vector<StaticVariable> static_variables{};
    std::vector<char> staging{};

    //! One thread at a time uses the file. Never held while waiting for
    //! the teardown of the runtime, which takes it to close the file.
    mutable std::mutex mutex{};
    std::size_t teardown_token{0};
  };

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_IO_FILE_IO_NETCDF_HH_
