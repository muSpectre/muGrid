/**
 * @file   file_io_netcdf.cc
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

#include "io/file_io_netcdf.hh"

#include "collection/field_collection_global.hh"
#include "collection/field_collection_local.hh"
#include "core/runtime.hh"
#include "core/version.hh"
#include "field/field.hh"
#include "memory/array.hh"
#include "mpi/mpi_environment.hh"

#include <algorithm>
#include <array>
#include <cstring>
#include <ctime>
#include <numeric>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace muGrid {

  namespace {
    using dataset::DataType;
    using dataset::OpenMode;

    Index_t product(const std::vector<Index_t> & values) {
      return std::accumulate(values.begin(), values.end(), Index_t{1},
                             std::multiplies<Index_t>());
    }

    std::string to_string(const std::vector<Index_t> & values) {
      std::stringstream text{};
      text << "(";
      for (size_t i{0}; i < values.size(); ++i) {
        text << (i ? ", " : "") << values[i];
      }
      text << ")";
      return text.str();
    }

    std::vector<Index_t> to_vector(const DynGridIndex & index) {
      std::vector<Index_t> values{};
      for (int i{0}; i < index.get_dim(); ++i) {
        values.push_back(index[i]);
      }
      return values;
    }

    /**
     * Date and time as the file stores them. They are those of the first
     * process on all of them: the processes read their clocks at different
     * moments, and only those on which an attribute has changed would take
     * part in defining it again, which is collective.
     */
    std::pair<std::string, std::string> now(const Communicator & comm) {
      const std::time_t time{std::time(nullptr)};
      const std::tm local{*std::localtime(&time)};
      std::array<int, 6> fields{local.tm_mday, local.tm_mon, local.tm_year,
                                local.tm_hour, local.tm_min, local.tm_sec};
      comm.bcast(fields.data(), fields.size(), TypeDescriptor::Int, 0,
                 BufferLocation::Host);
      std::tm shared{};
      shared.tm_mday = fields[0];
      shared.tm_mon = fields[1];
      shared.tm_year = fields[2];
      shared.tm_hour = fields[3];
      shared.tm_min = fields[4];
      shared.tm_sec = fields[5];
      const auto text{[&shared](const char * format) {
        char buffer[64];
        std::strftime(buffer, sizeof(buffer), format, &shared);
        return std::string{buffer};
      }};
      return {text("%d-%m-%Y (d-m-Y)"), text("%H:%M:%S (H:M:S)")};
    }

    //! True if the buffer of the field cannot be read by the host
    bool on_device_only(const Field & field) {
      return field.is_on_device() and not field.is_host_accessible();
    }

    //! Copy the whole buffer of a device field to or from host memory
    void copy_device_buffer([[maybe_unused]] const Field & field,
                            [[maybe_unused]] char * host,
                            [[maybe_unused]] std::size_t nb_bytes,
                            [[maybe_unused]] bool to_host) {
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
      char * device{static_cast<char *>(field.get_void_data_ptr(false))};
      if (to_host) {
        deep_copy<char, HostSpace, DefaultDeviceSpace>(host, device, nb_bytes);
      } else {
        deep_copy<char, DefaultDeviceSpace, HostSpace>(device, host, nb_bytes);
      }
#else
      throw FileIOError("Field '" + field.get_name() +
                        "' is on a device, which this build does not support.");
#endif
    }
  }  // namespace

  /* ---------------------------------------------------------------------- */
  void FileFrame::read(const std::vector<std::string> & names) const {
    this->parent.read(this->frame, names);
  }
  void FileFrame::read() const { this->parent.read(this->frame); }
  void FileFrame::write(const std::vector<std::string> & names) const {
    this->parent.write(this->frame, names);
  }
  void FileFrame::write() const { this->parent.write(this->frame); }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::FrameVariable::fill_buffer() {
    if (this->fill_value.empty()) {
      throw FileIOError("This per-frame variable has no value that marks a "
                        "missing one: the file declares none for its type.");
    }
    for (size_t i{0}; i < this->buffer.size(); ++i) {
      this->buffer[i] = this->fill_value[i % this->fill_value.size()];
    }
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::FileIONetCDF(const std::string & file_name, OpenMode open_mode,
                             Communicator comm)
      : file_name{file_name}, open_mode{open_mode}, comm{comm},
        backend{dataset::open_netcdf(file_name, open_mode, comm)} {
    if (open_mode == OpenMode::Read or open_mode == OpenMode::Append) {
      this->schema = this->backend->inquire();
      for (auto & dimension : this->schema.dimensions) {
        if (dimension.unlimited) {
          this->nb_frames = dimension.size;
        }
      }
    } else {
      this->schema.add_dimension(dataset::frame_dimension, 0, true);
      auto & attributes{this->schema.attributes};
      const auto [date, time]{now(this->comm)};
      attributes.emplace_back("creation_date", date);
      attributes.emplace_back("creation_time", time);
      attributes.emplace_back("last_modified_date", date);
      attributes.emplace_back("last_modified_time", time);
      attributes.emplace_back("muGrid_version_info", version::info());
      attributes.emplace_back("muGrid_git_hash", std::string{version::hash()});
      attributes.emplace_back("muGrid_description",
                              std::string{version::description()});
      attributes.emplace_back("muGrid_git_branch_is_dirty",
                              version::is_dirty() ? "true" : "false");
      this->schema_changed = true;
    }
    // A file that is open when MPI is finalised, or when the process ends
    // with this object alive (Python does not destroy every object at
    // exit), would lose what the library has not written yet: the number
    // of frames and, with PnetCDF, buffered data. The runtime closes it.
    this->teardown_token = Runtime::get().on_teardown(
        "NetCDF file '" + file_name + "'", [this]() {
#ifdef WITH_MPI
          // PnetCDF calls MPI: one caller at a time
          std::lock_guard<std::mutex> mpi_lock{mpi_call_mutex()};
#endif
          std::lock_guard<std::mutex> lock{this->mutex};
          this->close_locked();
        });
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::~FileIONetCDF() {
    // First, and without the lock: if the teardown is closing this file on
    // another thread, this waits until it is through
    Runtime::get().cancel(this->teardown_token);
    // A parallel file is closed through MPI, which would abort once MPI is
    // finalised; the handle is left to the operating system then
    if (this->backend and not mpi_finalized()) {
      try {
        this->close_locked();
      } catch (...) {  // NOLINT: a destructor must not throw
      }
    } else if (this->backend) {
      // not the destructor of the backend either: it closes the file
      (void)this->backend.release();  // NOLINT
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::require_open() const {
    if (not this->backend) {
      throw FileIOError("The file '" + this->file_name + "' is closed.");
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::require_writable(const std::string & what) const {
    this->require_open();
    if (this->open_mode == OpenMode::Read) {
      throw FileIOError("Cannot " + what + ": the file '" + this->file_name +
                        "' is open for reading only.");
    }
  }

  /* ---------------------------------------------------------------------- */
  Index_t FileIONetCDF::checked_frame(Index_t frame) const {
    const Index_t index{frame < 0 ? frame + this->nb_frames : frame};
    if (index < 0 or index >= this->nb_frames) {
      std::stringstream error{};
      error << "Frame " << frame << " does not exist: the file '"
            << this->file_name << "' has " << this->nb_frames
            << " frames. Add one with append_frame() before writing to it.";
      throw FileIOError(error.str());
    }
    return index;
  }

  /* ---------------------------------------------------------------------- */
  void
  FileIONetCDF::register_field_collection(FieldCollection & collection) {
    this->register_field_collection(collection, collection.list_fields());
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_field_collection(
      FieldCollection & collection,
      const std::vector<std::string> & field_names,
      const std::map<std::string, std::vector<std::string>> &
          component_names) {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_open();
    if (not collection.is_initialised()) {
      throw FileIOError("Initialise the field collection before registering "
                        "it with a file.");
    }
    // a registration that fails leaves nothing behind
    auto restore{[this, saved = std::make_tuple(
                            this->schema, this->schema_changed,
                            this->domain_shape, this->subdomain_shape,
                            this->subdomain_location, this->fields,
                            this->point_sets, this->static_variables)]() {
      std::tie(this->schema, this->schema_changed, this->domain_shape,
               this->subdomain_shape, this->subdomain_location, this->fields,
               this->point_sets, this->static_variables) = saved;
    }};
    try {
      std::shared_ptr<const PointSet> points{};
      if (collection.get_domain() == FieldCollection::ValidityDomain::Global) {
        this->register_global(
            dynamic_cast<GlobalFieldCollection &>(collection));
      } else {
        points = this->register_local(
            dynamic_cast<LocalFieldCollection &>(collection));
      }
      for (auto & [name, unused] : component_names) {
        if (std::find(field_names.begin(), field_names.end(), name) ==
            field_names.end()) {
          throw FileIOError("Component names were given for '" + name +
                            "', which is not among the fields to register.");
        }
      }
      for (auto & name : field_names) {
        auto location{component_names.find(name)};
        this->register_field(collection.get_field(name), points,
                             location == component_names.end()
                                 ? std::vector<std::string>{}
                                 : location->second);
      }
    } catch (...) {
      restore();
      throw;
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_global(GlobalFieldCollection & collection) {
    const auto shape{to_vector(collection.get_nb_domain_grid_pts())};
    if (this->domain_shape.empty()) {
      this->domain_shape = shape;
      this->subdomain_shape =
          to_vector(collection.get_nb_subdomain_grid_pts_without_ghosts());
      this->subdomain_location =
          to_vector(collection.get_subdomain_locations_without_ghosts());
    } else if (shape != this->domain_shape or
               to_vector(
                   collection.get_subdomain_locations_without_ghosts()) !=
                   this->subdomain_location or
               to_vector(
                   collection.get_nb_subdomain_grid_pts_without_ghosts()) !=
                   this->subdomain_shape) {
      throw FileIOError("All global field collections of a file must have "
                        "the same grid and the same decomposition: " +
                        to_string(shape) + " does not go with " +
                        to_string(this->domain_shape) + ".");
    }
  }

  /* ---------------------------------------------------------------------- */
  std::shared_ptr<const FileIONetCDF::PointSet>
  FileIONetCDF::register_local(LocalFieldCollection & collection) {
    const std::string & name{collection.get_name()};
    if (auto location{this->point_sets.find(name)};
        location != this->point_sets.end()) {
      if (location->second->collection != &collection) {
        throw FileIOError("Two local collections named '" + name +
                          "' cannot go into one file: the name is that of "
                          "their dimension.");
      }
      return location->second;
    }
    if (this->domain_shape.empty()) {
      throw FileIOError("Register a global field collection before the "
                        "local collection '" + name +
                        "': it defines the grid that the pixels of the local "
                        "one are part of.");
    }
    // pixels are numbered within the subdomain without ghosts, last axis
    // fastest; the file numbers them like that within the domain
    const auto dim{this->domain_shape.size()};
    std::vector<Index_t> ids{collection.get_pixel_ids()};
    for (auto & id : ids) {
      Index_t rest{id}, global{0}, weight{1};
      for (size_t axis{dim}; axis-- > 0;) {
        const Index_t coordinate{rest % this->subdomain_shape[axis] +
                                 this->subdomain_location[axis]};
        rest /= this->subdomain_shape[axis];
        global += weight * coordinate;
        weight *= this->domain_shape[axis];
      }
      id = global;
    }
    const Index_t nb_local{static_cast<Index_t>(ids.size())};
    const Index_t nb_points{this->comm.sum(nb_local)};
    PointSet points{};
    points.collection = &collection;
    points.offset = this->comm.cumulative_sum(nb_local) - nb_local;

    const auto * index{this->schema.find_variable(name)};
    if (index == nullptr) {
      this->require_writable("add the local collection '" + name + "'");
      if (nb_points == 0) {
        // NetCDF takes a dimension of length zero for the unlimited one
        throw FileIOError("The local collection '" + name + "' has no pixels "
                          "on any process, which the file format cannot "
                          "store. Do not register it.");
      }
      // compression by gathering, CF conventions section 8.2. The file may
      // have no global field, which would define these dimensions.
      std::string compress{};
      const auto grid_names{dataset::grid_dimension_names(dim)};
      for (size_t axis{0}; axis < dim; ++axis) {
        this->schema.add_dimension(grid_names[axis], this->domain_shape[axis]);
        compress += (compress.empty() ? "" : " ") + grid_names[axis];
      }
      this->schema.add_dimension(name, nb_points);
      this->schema.add_variable(dataset::Variable{
          name, DataType::Int64, {name}, {{"compress", compress}}});
      this->schema_changed = true;
      std::vector<char> data(nb_local * sizeof(Index_t));
      std::memcpy(data.data(), ids.data(), data.size());
      this->static_variables.push_back(StaticVariable{
          name, {points.offset}, {nb_local}, std::move(data),
          DataType::Int64});
    } else {
      const auto * compress{
          dataset::find_attribute(index->attributes, "compress")};
      if (compress == nullptr) {
        throw FileIOError(
            "'" + name + "' names a variable that is not the index of a "
            "local collection (it has no attribute 'compress'). Files of "
            "µGrid 1.7 and older are read for the fields of global "
            "collections and per-frame variables, not for local ones.");
      }
      // The index numbers the pixels of the grid that the attribute names.
      // On another grid the same numbers are other pixels.
      std::vector<Index_t> stored_grid{};
      if (const auto * names{std::get_if<std::string>(compress)}) {
        std::istringstream stream{*names};
        for (std::string axis{}; stream >> axis;) {
          const auto * dimension{this->schema.find_dimension(axis)};
          stored_grid.push_back(dimension == nullptr ? 0 : dimension->size);
        }
      }
      if (stored_grid != this->domain_shape) {
        throw FileIOError("The file holds the local collection '" + name +
                          "' on a grid of " + to_string(stored_grid) +
                          " pixels and not of " +
                          to_string(this->domain_shape) + ".");
      }
      // The file has the collection. Every process looks for its points
      // where it would have written them; only if one does not find them
      // there do all read the whole index.
      if (this->schema.shape_of(*index) != std::vector<Index_t>{nb_points}) {
        throw FileIOError(
            "The local collection '" + name + "' has " +
            std::to_string(nb_points) + " pixels and the file has " +
            to_string(this->schema.shape_of(*index)) + " of them.");
      }
      std::vector<Index_t> stored(nb_local);
      this->backend->get(name, {points.offset}, {nb_local}, stored.data(),
                         DataType::Int64);
      if (this->comm.min(static_cast<int>(stored == ids)) == 0) {
        if (this->open_mode != OpenMode::Read) {
          throw FileIOError(
              "The file holds the pixels of the local collection '" + name +
              "' in another order. Frames can be appended only with the "
              "decomposition and the order of pixels that the file was "
              "written with.");
        }
        stored.resize(nb_points);
        this->backend->get(name, {0}, {nb_points}, stored.data(),
                           DataType::Int64);
        std::unordered_map<Index_t, Index_t> position_of{};
        for (Index_t position{0}; position < nb_points; ++position) {
          position_of[stored[position]] = position;
        }
        std::vector<Index_t> positions(nb_local);
        int found{1};
        for (Index_t point{0}; point < nb_local; ++point) {
          auto location{position_of.find(ids[point])};
          found &= location != position_of.end();
          positions[point] = found ? location->second : 0;
        }
        if (this->comm.min(found) == 0) {
          throw FileIOError("The local collection '" + name +
                            "' has pixels that the one in the file lacks.");
        }
        points.scattered = true;
        points.order.resize(nb_local);
        std::iota(points.order.begin(), points.order.end(), 0);
        std::sort(points.order.begin(), points.order.end(),
                  [&positions](Index_t a, Index_t b) {
                    return positions[a] < positions[b];
                  });
        for (auto point : points.order) {
          if (not points.runs.empty() and
              points.runs.back()[0] + points.runs.back()[1] ==
                  positions[point]) {
            ++points.runs.back()[1];
          } else {
            points.runs.push_back({positions[point], 1});
          }
        }
      }
    }
    return this->point_sets
        .emplace(name, std::make_shared<const PointSet>(std::move(points)))
        .first->second;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_field(
      Field & field, const std::shared_ptr<const PointSet> & points,
      const std::vector<std::string> & component_names) {
    const std::string & name{field.get_name()};
    if (this->fields.count(name) or this->frame_variables.count(name)) {
      throw FileIOError("'" + name + "' is registered already.");
    }
    FieldVariable variable{&field,
                           dataset::data_type_of(field.get_type_descriptor()),
                           {}, {}, field.get_nb_components() *
                                       field.get_nb_sub_pts()};
    if (variable.nb_entries <= 0) {
      // NetCDF takes a dimension of length zero for the unlimited one
      throw FileIOError("The field '" + name + "' has no entries per pixel, "
                        "which the file format cannot store. Do not register "
                        "it.");
    }
    // where the pixels of this process are in the file
    std::vector<std::string> point_dimensions{};
    std::vector<Index_t> point_shape{};
    if (points) {
      const auto & collection{
          dynamic_cast<const LocalFieldCollection &>(field.get_collection())};
      point_dimensions = {collection.get_name()};
      point_shape = {this->schema.find_dimension(collection.get_name())->size};
      variable.start = {points->offset};
      variable.count = {field.get_collection().get_nb_pixels()};
      variable.points = points;
      variable.staged = points->scattered;
    } else {
      const auto & collection{dynamic_cast<const GlobalFieldCollection &>(
          field.get_collection())};
      const auto dim{this->domain_shape.size()};
      point_dimensions = dataset::grid_dimension_names(dim);
      point_shape = this->domain_shape;
      variable.start = this->subdomain_location;
      variable.count = this->subdomain_shape;
      for (size_t axis{0}; axis < dim; ++axis) {
        // the last axis stays the last of the three
        const auto slot{3 - dim + axis};
        variable.buffer_shape[slot] =
            collection.get_nb_subdomain_grid_pts_with_ghosts()[axis];
        variable.shape[slot] = this->subdomain_shape[axis];
        variable.ghosts[slot] = collection.get_nb_ghosts_left()[axis];
      }
      variable.staged = variable.buffer_shape != variable.shape;
    }
    variable.packed = variable.staged;
    variable.staged |= on_device_only(field);

    // the axes before those of the pixels, as the file has them or gets them
    const auto * stored{this->schema.find_variable(name)};
    if (stored == nullptr) {
      this->require_writable("add the field '" + name + "'");
      for (size_t axis{0}; axis < point_shape.size(); ++axis) {
        this->schema.add_dimension(point_dimensions[axis], point_shape[axis]);
      }
      stored = &dataset::add_field(this->schema, field, point_dimensions,
                                   this->domain_shape.size(), component_names);
      this->schema_changed = true;
    } else {
      const bool read_only{this->open_mode == OpenMode::Read};
      if (not(read_only
                  ? dataset::converts_exactly(stored->type, variable.type)
                  : stored->type == variable.type)) {
        throw FileIOError(
            std::string{"'"} + name + "' is stored as " +
            dataset::name_of(stored->type) + " and the field is " +
            dataset::name_of(variable.type) +
            (read_only ? ": reading it would lose digits."
                       : ": appending needs the type of the file."));
      }
    }
    const auto shape{this->schema.shape_of(*stored)};
    const auto nb_leading{static_cast<Index_t>(shape.size()) - 1 -
                          static_cast<Index_t>(point_shape.size())};
    const bool has_frames{not stored->dimensions.empty() and
                          this->schema.find_dimension(stored->dimensions[0])
                              ->unlimited};
    if (not has_frames or nb_leading < 0 or
        not std::equal(point_shape.begin(), point_shape.end(),
                       shape.begin() + 1 + nb_leading) or
        product({shape.begin() + 1, shape.begin() + 1 + nb_leading}) !=
            variable.nb_entries) {
      throw FileIOError(
          "Variable '" + name + "' of the file has shape " + to_string(shape) +
          (has_frames ? " with" : " without") +
          " frames. That is not a field with " +
          std::to_string(variable.nb_entries) + " entries per pixel on " +
          to_string(point_shape) + " pixels.");
    }
    variable.start.insert(variable.start.begin(), nb_leading, 0);
    variable.count.insert(variable.count.begin(), shape.begin() + 1,
                          shape.begin() + 1 + nb_leading);

    // The staging buffer holds the block of the file. For a device field
    // the whole buffer of the field comes first.
    if (variable.staged) {
      const std::size_t size{field.get_element_size_in_bytes()};
      this->staging.resize(std::max(
          this->staging.size(),
          size * ((variable.packed ? product(variable.count) : 0) +
                  (on_device_only(field) ? variable.nb_entries *
                                               field.get_nb_buffer_pixels()
                                         : 0))));
    }
    this->fields.emplace(name, std::move(variable));
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::FrameVariable & FileIONetCDF::register_frame_variable(
      const std::string & name, const std::vector<Index_t> & shape,
      DataType type, const void * fill_value) {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_open();
    if (this->fields.count(name) or this->frame_variables.count(name)) {
      throw FileIOError("'" + name + "' is registered already.");
    }
    if (std::any_of(shape.begin(), shape.end(),
                    [](Index_t length) { return length <= 0; })) {
      // NetCDF takes a dimension of length zero for the unlimited one
      throw FileIOError("The per-frame variable '" + name + "' has shape " +
                        to_string(shape) + ". Every axis needs a length of "
                        "at least one.");
    }
    FrameVariable variable{
        type, shape, std::vector<char>(product(shape) * dataset::size_of(type)),
        {}};
    if (const auto * stored{this->schema.find_variable(name)}) {
      auto stored_shape{this->schema.shape_of(*stored)};
      const bool has_frames{
          not stored->dimensions.empty() and
          this->schema.find_dimension(stored->dimensions[0])->unlimited};
      if (not has_frames or
          std::vector<Index_t>{stored_shape.begin() + 1,
                               stored_shape.end()} != shape) {
        throw FileIOError("Variable '" + name + "' of the file has shape " +
                          to_string(stored_shape) +
                          ", which is not that of a per-frame variable of "
                          "shape " + to_string(shape) + ".");
      }
      if (not dataset::converts_exactly(stored->type, type) or
          (this->open_mode != OpenMode::Read and stored->type != type)) {
        throw FileIOError(std::string{"'"} + name + "' is stored as " +
                          dataset::name_of(stored->type) +
                          " and is registered as " + dataset::name_of(type) +
                          ".");
      }
      if (stored->type == type) {
        variable.fill_value = stored->fill_value;
      }
    } else {
      this->require_writable("add the per-frame variable '" + name + "'");
      variable.fill_value = dataset::default_fill_value(type);
      if (fill_value != nullptr) {
        std::memcpy(variable.fill_value.data(), fill_value,
                    variable.fill_value.size());
      }
      dataset::Variable definition{name, type, {dataset::frame_dimension}};
      const Shape_t axes(shape.begin(), shape.end());
      const auto names{dataset::component_dimension_names(
          axes, this->domain_shape.size())};
      // a registration that fails leaves no dimensions behind
      auto extended{this->schema};
      for (size_t axis{0}; axis < shape.size(); ++axis) {
        extended.add_dimension(names[axis], shape[axis]);
        definition.dimensions.push_back(names[axis]);
      }
      definition.fill_value = variable.fill_value;
      extended.add_variable(std::move(definition));
      this->schema = std::move(extended);
      this->schema_changed = true;
    }
    return this->frame_variables.emplace(name, std::move(variable))
        .first->second;
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::FrameVariable &
  FileIONetCDF::get_frame_variable(const std::string & name) {
    std::lock_guard<std::mutex> lock{this->mutex};
    auto location{this->frame_variables.find(name)};
    if (location == this->frame_variables.end()) {
      throw FileIOError("No per-frame variable named '" + name +
                        "' is registered (register_frame_variable).");
    }
    return location->second;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_coordinate(Index_t axis,
                                         const std::vector<Real> & values,
                                         const std::string & units) {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_writable("add a coordinate");
    const auto dim{static_cast<Index_t>(this->domain_shape.size())};
    if (axis < 0 or axis >= dim or
        static_cast<Index_t>(values.size()) != this->domain_shape[axis]) {
      std::stringstream error{};
      error << "The coordinate of axis " << axis << " has " << values.size()
            << " values, and the grid of the file is "
            << to_string(this->domain_shape)
            << " (a global field collection must be registered first).";
      throw FileIOError(error.str());
    }
    const std::string name{dataset::grid_dimension_names(dim)[axis]};
    if (this->schema.find_variable(name)) {
      return;  // the file has it: appending leaves it as it is
    }
    dataset::Variable variable{name, DataType::Float64, {name}};
    if (not units.empty()) {
      variable.attributes.emplace_back("units", units);
    }
    this->schema.add_dimension(name, this->domain_shape[axis]);
    this->schema.add_variable(std::move(variable));
    this->schema_changed = true;
    // written by the first process; the others take part with nothing
    const bool writer{this->comm.rank() == 0};
    std::vector<char> data(writer ? values.size() * sizeof(Real) : 0);
    std::memcpy(data.data(), values.data(), data.size());
    this->static_variables.push_back(StaticVariable{
        name, {0}, {writer ? static_cast<Index_t>(values.size()) : 0},
        std::move(data), DataType::Float64});
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define() {
    if (this->schema_changed) {
      this->backend->define(this->schema);
      for (auto & variable : this->static_variables) {
        this->backend->put(variable.name, variable.start, variable.count,
                           variable.data.data(), variable.type);
      }
      this->static_variables.clear();
      this->schema_changed = false;
      this->modified = true;
    }
  }

  /* ---------------------------------------------------------------------- */
  FileFrame FileIONetCDF::append_frame() {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_writable("append a frame");
    return FileFrame{*this, this->nb_frames++};
  }

  /* ---------------------------------------------------------------------- */
  FileFrame FileIONetCDF::operator[](Index_t frame) {
    std::lock_guard<std::mutex> lock{this->mutex};
    return FileFrame{*this, this->checked_frame(frame)};
  }

  /* ---------------------------------------------------------------------- */
  Index_t FileIONetCDF::size() const {
    std::lock_guard<std::mutex> lock{this->mutex};
    return this->nb_frames;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::read(Index_t frame,
                          const std::vector<std::string> & names) {
    this->transfer(frame, &names, false);
  }
  void FileIONetCDF::read(Index_t frame) {
    this->transfer(frame, nullptr, false);
  }
  void FileIONetCDF::write(Index_t frame,
                           const std::vector<std::string> & names) {
    this->transfer(frame, &names, true);
  }
  void FileIONetCDF::write(Index_t frame) {
    this->transfer(frame, nullptr, true);
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::transfer(Index_t frame,
                              const std::vector<std::string> * names,
                              bool write) {
    std::lock_guard<std::mutex> lock{this->mutex};
    if (write) {
      this->require_writable("write a frame");
    } else {
      this->require_open();
    }
    frame = this->checked_frame(frame);
    if (names != nullptr) {
      for (auto & name : *names) {
        if (not this->fields.count(name) and
            not this->frame_variables.count(name)) {
          throw FileIOError("'" + name +
                            "' is neither a registered field nor a "
                            "registered per-frame variable.");
        }
      }
    }
    auto selected{[names](const std::string & name) {
      return names == nullptr or
             std::find(names->begin(), names->end(), name) != names->end();
    }};
    this->define();
    for (auto & [name, variable] : this->fields) {
      if (selected(name)) {
        this->transfer_field(name, variable, frame, write);
      }
    }
    for (auto & [name, variable] : this->frame_variables) {
      if (not selected(name)) {
        continue;
      }
      std::vector<Index_t> start(variable.shape.size() + 1, 0);
      std::vector<Index_t> count{variable.shape};
      count.insert(count.begin(), 1);
      start[0] = frame;
      if (write) {
        // the value is the same on every process: the first one writes it
        if (this->comm.rank() != 0) {
          std::fill(count.begin(), count.end(), 0);
        }
        this->backend->put(name, start, count, variable.buffer.data(),
                           variable.type);
      } else {
        this->backend->get(name, start, count, variable.buffer.data(),
                           variable.type);
      }
    }
    this->modified |= write;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::transfer_field(const std::string & name,
                                    FieldVariable & variable, Index_t frame,
                                    bool write) {
    Field & field{*variable.field};
    const std::size_t size{field.get_element_size_in_bytes()};
    const Index_t nb_buffer_pixels{field.get_nb_buffer_pixels()};
    std::vector<Index_t> start{variable.start}, count{variable.count};
    start.insert(start.begin(), frame);
    count.insert(count.begin(), 1);

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    if (field.is_on_device()) {
      // The host does not order itself after the kernels that use the field,
      // which matters where it accesses the buffer in place.
      DeviceGuard device_guard{field.get_device_id()};
      GPU_STREAM_SYNCHRONIZE_DEFAULT();
    }
#endif

    if (not variable.staged) {
      // the buffer of the field is the block of the file
      void * data{field.get_void_data_ptr(not field.is_on_device())};
      if (write) {
        this->backend->put(name, start, count, data, variable.type);
      } else {
        this->backend->get(name, start, count, data, variable.type);
      }
      return;
    }

    // `buffer` is the buffer of the field, or a copy of that of a device
    // field at the start of the staging buffer; `block` is what the file
    // gets: behind it, or the copy itself if there is nothing to leave out or
    // to reorder. Otherwise a read copies the buffer from the device as well,
    // for the ghost pixels that the file does not have.
    const bool device{on_device_only(field)};
    const std::size_t buffer_size{size * variable.nb_entries *
                                  nb_buffer_pixels};
    char * buffer{device ? this->staging.data()
                         : static_cast<char *>(field.get_void_data_ptr(
                               not field.is_on_device()))};
    char * const block{this->staging.data() +
                       (device and variable.packed ? buffer_size : 0)};
    if (device and (write or variable.packed)) {
      copy_device_buffer(field, buffer, buffer_size, true);
    }
    // copy the rows of the box without ghosts, or the points in the order
    // of the file, between `buffer` and `block`
    auto copy{[&](bool to_block) {
      char * packed{block};
      auto move{[&](Index_t first, Index_t nb_elements) {
        char * in_buffer{buffer + size * first};
        std::memcpy(to_block ? packed : in_buffer,
                    to_block ? in_buffer : packed, size * nb_elements);
        packed += size * nb_elements;
      }};
      if (variable.points and variable.points->scattered) {
        Index_t point{0};
        for (auto & run : variable.points->runs) {
          for (Index_t entry{0}; entry < variable.nb_entries; ++entry) {
            for (Index_t i{0}; i < run[1]; ++i) {
              move(entry * nb_buffer_pixels +
                       variable.points->order[point + i],
                   1);
            }
          }
          point += run[1];
        }
      } else if (variable.points) {
        move(0, variable.nb_entries * nb_buffer_pixels);
      } else {
        const auto & full{variable.buffer_shape};
        const auto & box{variable.shape};
        const auto & ghosts{variable.ghosts};
        for (Index_t entry{0}; entry < variable.nb_entries; ++entry) {
          for (Index_t i{0}; i < box[0]; ++i) {
            for (Index_t j{0}; j < box[1]; ++j) {
              move(entry * nb_buffer_pixels +
                       ((i + ghosts[0]) * full[1] + j + ghosts[1]) * full[2] +
                       ghosts[2],
                   box[2]);
            }
          }
        }
      }
    }};

    if (write) {
      if (variable.packed) {
        copy(true);
      }
      this->backend->put(name, start, count, block, variable.type);
      return;
    }
    if (variable.points and variable.points->scattered) {
      // every process makes this call, also one without points
      std::vector<std::vector<Index_t>> starts{}, counts{};
      for (auto & run : variable.points->runs) {
        starts.push_back(start);
        counts.push_back(count);
        starts.back().back() = run[0];
        counts.back().back() = run[1];
      }
      this->backend->get_blocks(name, starts, counts, block, variable.type);
    } else {
      this->backend->get(name, start, count, block, variable.type);
    }
    if (variable.packed) {
      copy(false);
    }
    if (device) {
      copy_device_buffer(field, buffer, buffer_size, false);
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::sync() {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_open();
    if (this->open_mode != OpenMode::Read) {
      this->define();
      this->backend->sync();
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::close() {
    std::size_t token{0};
    {
      std::lock_guard<std::mutex> lock{this->mutex};
      this->close_locked();
      std::swap(token, this->teardown_token);
    }
    // Only now, and without the lock: this waits for a teardown that is
    // closing the file. A file that could not be closed stays registered,
    // so that the teardown tries again.
    Runtime::get().cancel(token);
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::close_locked() {
    if (not this->backend) {
      return;
    }
    if (this->open_mode != OpenMode::Read) {
      this->define();
      if (this->modified) {
        const auto [date, time]{now(this->comm)};
        dataset::set_attribute(this->schema.attributes, "last_modified_date",
                               date);
        dataset::set_attribute(this->schema.attributes, "last_modified_time",
                               time);
        this->backend->define(this->schema);
      }
    }
    this->backend->close();
    this->backend.reset();
  }

  /* ---------------------------------------------------------------------- */
  bool FileIONetCDF::is_open() const {
    std::lock_guard<std::mutex> lock{this->mutex};
    return static_cast<bool>(this->backend);
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::write_global_attribute(const std::string & name,
                                            AttributeValue value) {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_writable("write the attribute '" + name + "'");
    if (dataset::find_attribute(this->schema.attributes, name)) {
      throw FileIOError("The global attribute '" + name +
                        "' exists. Change it with update_global_attribute.");
    }
    this->schema.attributes.emplace_back(name, std::move(value));
    this->schema_changed = true;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::update_global_attribute(const std::string & old_name,
                                             const std::string & new_name,
                                             AttributeValue value) {
    std::lock_guard<std::mutex> lock{this->mutex};
    this->require_writable("update the attribute '" + old_name + "'");
    if (not dataset::find_attribute(this->schema.attributes, old_name)) {
      throw FileIOError("The file has no global attribute '" + old_name +
                        "'.");
    }
    if (new_name != old_name and
        dataset::find_attribute(this->schema.attributes, new_name)) {
      throw FileIOError("The global attribute '" + new_name + "' exists.");
    }
    this->define();
    this->backend->set_attribute(new_name, value, old_name);
    for (auto & [name, old] : this->schema.attributes) {
      if (name == old_name) {
        name = new_name;
        old = value;
      }
    }
    this->modified = true;
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::AttributeValue
  FileIONetCDF::read_global_attribute(const std::string & name) const {
    std::lock_guard<std::mutex> lock{this->mutex};
    auto * value{dataset::find_attribute(this->schema.attributes, name)};
    if (value == nullptr) {
      throw FileIOError("The file has no global attribute '" + name + "'.");
    }
    return *value;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string> FileIONetCDF::read_global_attribute_names() const {
    std::lock_guard<std::mutex> lock{this->mutex};
    std::vector<std::string> names{};
    for (auto & [name, unused] : this->schema.attributes) {
      names.push_back(name);
    }
    return names;
  }

  /* ---------------------------------------------------------------------- */
  dataset::Schema FileIONetCDF::get_schema() const {
    std::lock_guard<std::mutex> lock{this->mutex};
    return this->schema;
  }

  /* ---------------------------------------------------------------------- */
  std::size_t FileIONetCDF::get_staging_buffer_size() const {
    std::lock_guard<std::mutex> lock{this->mutex};
    return this->staging.size();
  }

}  // namespace muGrid
