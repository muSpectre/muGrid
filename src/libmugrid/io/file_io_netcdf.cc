/**
 * @file   file_io_netcdf.cc
 *
 * @author Richard Leute <richard.leute@imtek.uni-freiburg.de>
 *
 * @date   25 Mai 2020
 *
 * @brief  Using the FileIOBase class to implement a serial and parallel I/O
 *         interface for NetCDF files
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

#include "core/exception.hh"
#include "core/runtime.hh"
#include "core/version.hh"
#include "grid/iterators.hh"
#include "core/units.hh"
#include "util/math.hh"
#include "field/field_typed.hh"
#include "field/state_field.hh"
#include "io/type_descriptor_netcdf.hh"

#include "io/file_io_netcdf.hh"
#include "mpi/mpi_environment.hh"

#include <mutex>

#include <algorithm>
#include <cstdint>

using muGrid::operator<<;

namespace muGrid {

  namespace {
    //! Name of a NetCDF external type, for error messages.
    std::string netcdf_type_name(const nc_type & type) {
      switch (type) {
      case NC_BYTE:
        return "NC_BYTE";
      case NC_CHAR:
        return "NC_CHAR";
      case NC_SHORT:
        return "NC_SHORT";
      case NC_INT:
        return "NC_INT";
      case NC_FLOAT:
        return "NC_FLOAT";
      case NC_DOUBLE:
        return "NC_DOUBLE";
      case NC_UBYTE:
        return "NC_UBYTE";
      case NC_USHORT:
        return "NC_USHORT";
      case NC_UINT:
        return "NC_UINT";
      case NC_INT64:
        return "NC_INT64";
      case NC_UINT64:
        return "NC_UINT64";
      default:
        return "nc_type " + std::to_string(type);
      }
    }

    /**
     * Whether every value of external type `stored` is exactly representable
     * in `memory`: the same type, a wider one of the same kind, an unsigned
     * integer into a wider signed one, or an integer into a floating type
     * whose mantissa holds it (16 bits into float, 32 into double).
     */
    bool reads_losslessly(const nc_type & stored, const nc_type & memory) {
      if (stored == memory) {
        return true;
      }
      enum class Kind { Signed, Unsigned, Floating, Other };
      auto kind = [](const nc_type & type) {
        switch (type) {
        case NC_BYTE:
        case NC_SHORT:
        case NC_INT:
        case NC_INT64:
          return Kind::Signed;
        case NC_UBYTE:
        case NC_USHORT:
        case NC_UINT:
        case NC_UINT64:
          return Kind::Unsigned;
        case NC_FLOAT:
        case NC_DOUBLE:
          return Kind::Floating;
        default:
          return Kind::Other;
        }
      };
      auto bytes = [](const nc_type & type) -> int {
        switch (type) {
        case NC_BYTE:
        case NC_UBYTE:
          return 1;
        case NC_SHORT:
        case NC_USHORT:
          return 2;
        case NC_INT:
        case NC_UINT:
        case NC_FLOAT:
          return 4;
        case NC_INT64:
        case NC_UINT64:
        case NC_DOUBLE:
          return 8;
        default:
          return 0;
        }
      };
      const Kind from{kind(stored)}, to{kind(memory)};
      if (from == Kind::Other || to == Kind::Other) {
        return false;
      }
      if (to == Kind::Floating) {
        if (from == Kind::Floating) {
          return bytes(memory) >= bytes(stored);
        }
        // integers: float holds 24 mantissa bits, double 53
        return bytes(stored) <= (bytes(memory) == 4 ? 2 : 4);
      }
      if (from == Kind::Floating) {
        return false;  // a fraction into an integer
      }
      if (from == to) {
        return bytes(memory) >= bytes(stored);
      }
      // unsigned into a strictly wider signed integer; never signed into
      // unsigned
      return from == Kind::Unsigned && bytes(memory) > bytes(stored);
    }

    /**
     * Throw unless the variable `var_id`, as stored in the file, can be read
     * into the field or buffer of type `expected` without loss.
     *
     * Reads convert to the field type (PnetCDF natively, the serial backend
     * through its typed get calls). That is exact for widening -- a float
     * variable into a double field -- but a double variable read into a float
     * field came back rounded, and a float one into an integer field
     * truncated, without an error. Such reads are refused.
     */
    void check_stored_type(int netcdf_id, int var_id, const std::string & name,
                           const nc_type & expected) {
      nc_type stored{};
      const int status{ncmu_inq_vartype(netcdf_id, var_id, &stored)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      if (!reads_losslessly(stored, expected)) {
        throw FileIOError(
            "The variable '" + name + "' is stored as " +
            netcdf_type_name(stored) +
            " in the NetCDF file but registered as " +
            netcdf_type_name(expected) +
            ", which cannot hold every value of it: reading would round or "
            "truncate. Register a field of the stored type (or a wider "
            "one) to read it.");
      }
    }
  }  // namespace

  FileIONetCDF::FileIONetCDF(const std::string & file_name,
                             const FileIOBase::OpenMode & open_mode,
                             Communicator comm)
      : FileIOBase(file_name, open_mode, comm), global_attributes(),
        dimensions(), variables(), nb_sub_pts{{this->pixel, 1}},
        GFC_local_pixels(muGrid::Unknown, nb_sub_pts) {
    this->open();
  }

  /* ---------------------------------------------------------------------- */
  FileIONetCDF::~FileIONetCDF() {
    // First, and whatever the state: if teardown is closing this file on
    // another thread right now, this waits until it is through
    Runtime::get().cancel(this->teardown_token);
    this->teardown_token = 0;
    if (this->netcdf_id != -1) {
      // A parallel file is closed through MPI; once MPI has been finalised
      // that would abort, so the handle is left to the OS instead. This is
      // the exception: a file that is open when MPI is about to go is
      // closed by the Runtime's teardown (see open()), and is then no
      // longer open here.
      if (mpi_finalized()) {
        return;
      }
      // close() can throw FileIOError on NetCDF failures; a throwing
      // destructor would call std::terminate during stack unwinding, so
      // swallow the exception here (the file is being torn down anyway).
      try {
        this->close();
      } catch (...) {  // NOLINT
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_field_collection(
      muGrid::FieldCollection & fc, std::vector<std::string> field_names,
      std::vector<std::string> state_field_unique_prefixes) {
    // check if the field collection is already initialised
    if (not fc.is_initialised()) {
      throw muGrid::FileIOError(
          "A Field collection has to be initialised before you register it. ");
    }

    // By default register all fields of the field collection if field_names is
    // the default, field_names == REGISTER_ALL_FIELDS. An empty vector is
    // preserved to register no fields. This can be usefull if you e.g. only
    // want to register state fields
    if (field_names.size() == 1) {
      if (field_names[0] == std::string(REGISTER_ALL_FIELDS)) {
        field_names = fc.list_fields();
      }
    }

    // By default register all state fields of the field collection if
    // state_field_unique_prefixes is the default, state_field_unique_prefixes
    // == REGISTER_ALL_STATE_FIELDS. An empty vector is preserved to register no
    // state fields. This can be usefull if you e.g. only want to register
    // fields
    if (state_field_unique_prefixes.size() == 1) {
      if (state_field_unique_prefixes[0] ==
          std::string(REGISTER_ALL_STATE_FIELDS)) {
        state_field_unique_prefixes = fc.list_state_field_unique_prefixes();
      }
    }

    /* register all field collections */
    // Dispatch based on domain type using safer type checking
    muGrid::FieldCollection::ValidityDomain domain{fc.get_domain()};
    if (domain == muGrid::FieldCollection::ValidityDomain::Global) {
      auto & fc_global = static_cast<muGrid::GlobalFieldCollection &>(fc);
      register_field_collection_global(fc_global, field_names,
                                       state_field_unique_prefixes);
    } else if (domain == muGrid::FieldCollection::ValidityDomain::Local) {
      auto & fc_local = static_cast<muGrid::LocalFieldCollection &>(fc);
      register_field_collection_local(fc_local, field_names,
                                      state_field_unique_prefixes);
    } else {
      throw FileIOError(
          "Your field collection does not belong to a valid domain (either "
          "ValidityDomain::Local or ValidityDomain::Global is possible).");
    }

    // Bring NetCDF file in define mode if it is not, this happens if
    // register_field_collection is called several times.
    if (this->netcdf_mode != NetCDFMode::DefineMode) {
      int status{ncmu_redef(this->netcdf_id)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      this->netcdf_mode = NetCDFMode::DefineMode;
    }

    if (this->open_mode == FileIOBase::OpenMode::Write ||
        this->open_mode == FileIOBase::OpenMode::Overwrite) {
      // define dimensions, variables and attributes if in write mode
      define_netcdf_dimensions(this->dimensions);
      define_netcdf_variables(this->variables);
      define_netcdf_attributes(this->variables);

      /* end definitions: leave define mode (collective) */
      int status{ncmu_enddef(this->netcdf_id)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      this->netcdf_mode =
          NetCDFMode::DataMode;     // leave DefineMode -> enter DataMode
      this->netcdf_file_changes();  // update flag for bookkeeping

    } else if (this->open_mode == FileIOBase::OpenMode::Read or
               this->open_mode == FileIOBase::OpenMode::Append) {
      // inquire dimensions, variables and attributes if in read or append
      // mode

      // variables to store the amount of dimensions, variables, global
      // attributes and the id of the unlimited dimension if existing.
      int ndims{}, nvars{}, ngatts{}, unlimdimid{};
      int status{
          ncmu_inq(this->netcdf_id, &ndims, &nvars, &ngatts, &unlimdimid)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }

      // register dimension IDs
      register_netcdf_dimension_ids(ndims, unlimdimid);

      // register variable IDs
      register_netcdf_variable_ids(nvars);

      // register attribute names
      register_netcdf_attribute_names();  // there is no unique ID for
                                          // attributes
      // register attribute values
      register_netcdf_attribute_values();  // It is necessary to already read
                                           // in the values because they are
                                           // needed for the local fields to
                                           // find the associated pixels field
    } else {
      throw FileIOError("Unknown open mode!");
    }
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarFrameData & FileIONetCDF::register_frame_variable(
      const std::string & name, const std::vector<IOSize_t> & shape,
      const nc_type & data_type, const void * fill_value) {
    check_variable_not_registered(this->variables, name, "frame variable");

    // dimensions: {frame, <name>-0, <name>-1, ...}. The component dimensions
    // use a dedicated base name ("frame_dim") so they never trigger the
    // grid/field logic keyed on nx/ny/nz/subpt/tensor_dim/pts base names.
    std::vector<std::shared_ptr<NetCDFDim>> var_dims;
    var_dims.push_back(dimensions.find_dim("frame", NC_UNLIMITED));
    for (size_t i{0}; i < shape.size(); ++i) {
      var_dims.push_back(dimensions.add_dim(
          NetCDFDim::compute_dim_name("frame_dim",
                                      name + "-" + std::to_string(i)),
          shape[i]));
    }

    NetCDFVarFrameData & var{
        this->variables.add_frame_var(name, data_type, shape, var_dims)};
    var.consistency_check_global_var();

    if (this->open_mode == FileIOBase::OpenMode::Write ||
        this->open_mode == FileIOBase::OpenMode::Overwrite) {
      // Define the newly added dimension(s) and variable in the header.
      // Re-enter define mode if a previous register_* call already left it
      // (mirrors the multiple-registration handling in
      // register_field_collection). Must run before the first frame is written.
      if (this->netcdf_mode != NetCDFMode::DefineMode) {
        int status{ncmu_redef(this->netcdf_id)};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
        this->netcdf_mode = NetCDFMode::DefineMode;
      }
      define_netcdf_dimensions(this->dimensions);
      define_netcdf_variables(this->variables);
      define_netcdf_attributes(this->variables);
      // The missing-value marker. Written here rather than through the
      // variable's NetCDFAtt list, which cannot hold every data type a frame
      // variable may have (_FillValue must have the variable's own type).
      var.set_fill_value(fill_value);
      int status{ncmu_put_att(this->netcdf_id, var.get_id(), "_FillValue",
                              data_type, 1, var.get_fill_value())};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      status = ncmu_enddef(this->netcdf_id);
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      this->netcdf_mode = NetCDFMode::DataMode;
      this->netcdf_file_changes();
    } else if (this->open_mode == FileIOBase::OpenMode::Read ||
               this->open_mode == FileIOBase::OpenMode::Append) {
      // The variable already exists in the file: inquire the ids of the newly
      // added dimensions and of the variable so that read()/write() can address
      // it.
      for (auto & dim : var_dims) {
        if (dim->get_id() == DEFAULT_NETCDFDIM_ID) {
          int dim_id{};
          int status{
              ncmu_inq_dimid(this->netcdf_id, dim->get_name().data(), &dim_id)};
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          dim->register_id(dim_id);
        }
      }
      int var_id{};
      int status{ncmu_inq_varid(this->netcdf_id, name.c_str(), &var_id)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      check_stored_type(this->netcdf_id, var_id, name, data_type);
      var.register_id(var_id);
      // Take the fill value the file declares, if it declares one of the
      // variable's type (files written before muGrid 1.5.0 have none).
      nc_type fill_type{};
      IOSize_t fill_len{};
      status = ncmu_inq_att(this->netcdf_id, var_id, "_FillValue", &fill_type,
                            &fill_len);
      if (status == NC_NOERR && fill_type == data_type && fill_len == 1) {
        std::vector<char> fill(var.get_element_size());
        status = ncmu_get_att(this->netcdf_id, var_id, "_FillValue",
                              fill.data());
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
        var.set_fill_value(fill.data());
      }
    } else {
      throw FileIOError("Unknown open mode!");
    }

    return var;
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarFrameData &
  FileIONetCDF::get_frame_variable(const std::string & name) {
    NetCDFVarBase & var{this->variables.get_variable(name)};
    auto * frame_var{dynamic_cast<NetCDFVarFrameData *>(&var)};
    if (frame_var == nullptr) {
      throw FileIOError("The variable '" + name +
                        "' is not a per-frame variable.");
    }
    return *frame_var;
  }

  /* ---------------------------------------------------------------------- */
  void * FileIONetCDF::get_frame_variable_buffer(const std::string & name,
                                                 IOSize_t & size_in_bytes) {
    NetCDFVarFrameData & frame_var{this->get_frame_variable(name)};
    IOSize_t nb_elements{frame_var.get_bufcount_mpi_global()};
    size_in_bytes = nb_elements * frame_var.get_element_size();
    return frame_var.get_buf();
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::open() {
    int err{};
#ifdef WITH_MPI
    MPI_Info info{MPI_INFO_NULL};
    // PnetCDF needs MPI running even for a file of one rank, and a real
    // communicator: a serial muGrid communicator (MPI not started, or
    // Communicator() made before it was) is MPI_COMM_NULL, so start MPI --
    // this is one of the two things in muGrid that do, with
    // Communicator::world() -- and use MPI_COMM_SELF for the file. The
    // member communicator stays as it is: its collectives are no-ops on
    // MPI_COMM_NULL, which is what a serial file wants.
    MPI_Comm io_comm{this->comm.get_mpi_comm()};
    if (io_comm == MPI_COMM_NULL) {
      ensure_mpi_initialized();
      io_comm = MPI_COMM_SELF;
    }
#endif  // WITH_MPI

    if (this->open_mode == FileIOBase::OpenMode::Write ||
        this->open_mode == FileIOBase::OpenMode::Overwrite) {
      // write/create a new NetCDF file if it does not already exist.
      // NC_64BIT_DATA selects the CDF-5 format, the only classic-model
      // format with unsigned and 64-bit integer types (Uint, Index_t) and
      // with variables larger than 4 GiB.
      int cmode{NC_64BIT_DATA};
      if (this->open_mode == FileIOBase::OpenMode::Write) {
        cmode |= NC_NOCLOBBER;
      }
#ifdef WITH_MPI
      err = ncmu_create(io_comm, (this->file_name).c_str(), cmode, info,
                        &this->netcdf_id);
#else   // WITH_MPI
      err = ncmu_create((this->file_name).c_str(), cmode, &this->netcdf_id);
#endif  // WITH_MPI

      if (err == NC_EEXIST) {
        std::string e_message =
            "The file '" + this->file_name +
            "' already exists. Please choose an other open_mode or an other "
            "file name or delete the existing file.";
        throw FileIOError(e_message);
      }
      if (err != NC_NOERR) {
        throw FileIOError(ncmu_strerror(err));
      }

      // add "frame" as UNLIMITED dimension
      std::string dim_name{"frame"};
      IOSize_t dim_size{NC_UNLIMITED};
      this->dimensions.add_dim(dim_name, dim_size);

      // non user GLOBAL attributes, meta data stored as global attributes
      // add creation and last modified data and times
      this->global_attributes.add_date_and_time("creation");
      this->global_attributes.add_date_and_time("last_modified");
      // add muGrid version information
      this->global_attributes.add_muGrid_version_info();
    } else {  // read/append an already existing NetCDF file.
      // add "frame" as UNLIMITED dimension (This is done explicitly because the
      // dimension frame is not represented in the FieldCollections and thus has
      // to be added manually because it is not registered during registering
      // the FieldCollections)
      std::string dim_name{"frame"};
      IOSize_t dim_size{NC_UNLIMITED};
      this->dimensions.add_dim(dim_name, dim_size);

      int omode{};
      switch (this->open_mode) {
      case FileIOBase::OpenMode::Read: {
        omode = NC_NOWRITE;
        break;
      }
      case FileIOBase::OpenMode::Append: {
        omode = NC_WRITE;
        break;
      }
      default:
        omode = NC_NOWRITE;
      }
#ifdef WITH_MPI
      err = ncmu_open(io_comm, (this->file_name).c_str(), omode, info,
                      &this->netcdf_id);
#else   // WITH_MPI
      err = ncmu_open((this->file_name).c_str(), omode, &this->netcdf_id);
#endif  // WITH_MPI

      // get the frame number
      int unlimdimid{};
      int status{ncmu_inq_unlimdim(this->netcdf_id, &unlimdimid)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      IOSize_t frame_len{};
      if (unlimdimid != -1) {
        int status{ncmu_inq_dimlen(this->netcdf_id, unlimdimid, &frame_len)};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
        this->nb_frames = frame_len;
      }

      // register all global attributes
      register_netcdf_global_attribute_names();   // there is no unique ID for
                                                  // global attributes
      register_netcdf_global_attribute_values();  // It is necessary to already
                                                  // read in the values because
                                                  // they might be asked by the
                                                  // user through:
                                                  // FileIONetCDF::read_global_attributes()
                                                  // //NOLINT immediately after
                                                  // the file was open.
    }

    if (err != NC_NOERR) {
      throw FileIOError(ncmu_strerror(err));
    }

    // file is either created or opened
    this->netcdf_mode = NetCDFMode::DefineMode;

    // if you run in serial set NetCDF to _NoFill mode to be conform with the
    // PnetCDF default. We decide to use _NoFill because this is performance
    // wise better, because it prevents double writing on the same variable
#ifndef WITH_MPI
    // From:
    // https://www.unidata.ucar.edu/software/netcdf/docs/group__datasets.html#ga610e6fadb14a51f294b322a1b8ac1bec
    // //NOLINT Caution: The use of this feature may not be available (or even
    // needed) in future releases. Programmers are cautioned against heavy
    // reliance upon this feature.
    nc_set_fill(this->netcdf_id, NC_NOFILL, nullptr);
#endif  // not WITH_MPI

    // A file that is still open when MPI is finalised, or when the process
    // ends with this object alive (Python does not destroy every object at
    // exit), would lose what the NetCDF library has not written yet: the
    // header with the number of frames, and with PnetCDF buffered data. The
    // Runtime closes it then.
    this->teardown_token = Runtime::get().on_teardown(
        "NetCDF file '" + this->file_name + "'", [this]() {
#ifdef WITH_MPI
          // PnetCDF calls MPI: one caller at a time, also while another
          // thread is in a collective
          std::lock_guard<std::mutex> lock{mpi_call_mutex()};
#endif
          if (this->netcdf_id != -1) {
            this->close();
          }
        });
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::sync() {
    if (this->netcdf_id == -1) {
      throw FileIOError("Cannot sync a closed file.");
    }
    // nc_sync/ncmpi_sync require the file to be in data mode; leave define
    // mode first (a frame write already leaves it in data mode, but a sync
    // right after registration/attribute writes might not).
    if (this->netcdf_mode == NetCDFMode::DefineMode) {
      int status_enddef{ncmu_enddef(this->netcdf_id)};
      if (status_enddef != NC_NOERR && status_enddef != NC_ENOTINDEFINE) {
        throw FileIOError(ncmu_strerror(status_enddef));
      }
      this->netcdf_mode = NetCDFMode::DataMode;
    }
    int err{ncmu_sync(this->netcdf_id)};
    if (err != NC_NOERR) {
      throw FileIOError(ncmu_strerror(err));
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::close() {
    if (this->netcdf_id == -1) {
      // Closed already, by the caller or by the Runtime's teardown
      return;
    }

    // write possibly not written global attributes if 'write()' was not called
    // even once
    this->define_global_attributes_save_call();

    // update last modified if valid
    this->update_global_attribute_last_modified_save_call();

    // close NetCDF file
    int err{ncmu_close(this->netcdf_id)};
    if (err != NC_NOERR) {
      throw FileIOError(ncmu_strerror(err));
    }

    // clean up FileIONetCDF object
    this->netcdf_id = -1;  // set netcdf_id to invalid value.
    this->netcdf_mode =
        NetCDFMode::UndefinedMode;  // set netcdf_mode to invalid value.

    // Only now: a file that could not be closed stays registered, so that
    // teardown tries again before MPI goes
    Runtime::get().cancel(this->teardown_token);
    this->teardown_token = 0;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::read(const Index_t & frame,
                          const std::vector<std::string> & field_names) {
    // read all fields with name in field_names
    for (auto & f_name : field_names) {
      NetCDFVarBase & var{variables.get_variable(f_name)};
      if (var.get_validity_domain() ==
          muGrid::FieldCollection::ValidityDomain::Local) {
        // read in local_pixels field before you read the local variable
        std::string local_field_name{var.get_local_field_name()};
        if (std::find(read_local_pixel_fields.begin(),
                      read_local_pixel_fields.end(),
                      local_field_name) == read_local_pixel_fields.end()) {
          variables.get_variable(local_field_name)
              .read(this->netcdf_id, this->nb_frames, this->GFC_local_pixels,
                    0, this->comm);
          this->read_local_pixel_fields.push_back(local_field_name);
        }
      }
      // read the variable
      var.read(this->netcdf_id, this->nb_frames, this->GFC_local_pixels, frame,
               this->comm);
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::read(const Index_t & frame) {
    const std::vector<std::string> field_names{this->variables.get_names()};
    read(frame, field_names);
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::write(const Index_t & frame,
                           const std::vector<std::string> & field_names) {
    // before writing the first time data to the file all global attributes are
    // written to prevent expensive extension of the NetCDF header.
    this->define_global_attributes_save_call();

    for (auto & f_name : field_names) {
      NetCDFVarBase & var{variables.get_variable(f_name)};
      // write/read the pixels field (hidden variable) for a local variable if
      // necessary
      if (var.get_validity_domain() ==
          muGrid::FieldCollection::ValidityDomain::Local) {
        const std::string & local_field_name{var.get_local_field_name()};

        if (this->open_mode == FileIOBase::OpenMode::Write ||
            this->open_mode == FileIOBase::OpenMode::Overwrite) {
          if (std::find(written_local_pixel_fields.begin(),
                        written_local_pixel_fields.end(),
                        local_field_name) == written_local_pixel_fields.end()) {
            // write the corresponding hidden field
            variables.get_variable(local_field_name)
                .write(this->netcdf_id, this->nb_frames, this->GFC_local_pixels,
                       0, this->comm);
            this->written_local_pixel_fields.push_back(local_field_name);
          }
        } else if (this->open_mode == FileIOBase::OpenMode::Append) {
          // read in local_pixels field before you read the local variable
          if (std::find(read_local_pixel_fields.begin(),
                        read_local_pixel_fields.end(),
                        local_field_name) == read_local_pixel_fields.end()) {
            NetCDFVarBase & local_field_var{
                variables.get_variable(local_field_name)};
            local_field_var.read(this->netcdf_id, this->nb_frames,
                                 this->GFC_local_pixels, frame, this->comm);
            this->read_local_pixel_fields.push_back(local_field_name);
          }
        }
      }
      // write the variable
      var.write(this->netcdf_id, this->nb_frames, this->GFC_local_pixels,
                frame, this->comm);
    }
    this->netcdf_file_changes();  // update flag for bookkeeping
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::write(const Index_t & frame) {
    const std::vector<std::string> field_names{this->variables.get_names()};
    this->write(frame, field_names);
  }

  /* ---------------------------------------------------------------------- */
  void
  FileIONetCDF::write_no_frame(const std::vector<std::string> & field_names) {
    // check if all variables do not have the unlimited dimension "frame"
    for (auto & f_name : field_names) {
      const NetCDFVarBase & var{variables.get_variable(f_name)};
      std::vector<std::string> dim_names{var.get_netcdf_dim_names()};
      if (std::find(dim_names.begin(), dim_names.end(), "frame") !=
          dim_names.end()) {
        throw FileIOError(
            "You try to write the variable '" + var.get_name() +
            "' which has the dimension 'frame' with the function "
            "write_no_frame() which is only valid for variables which do not "
            "have the unlimited dimension 'frame'.");
      }
    }
    // set frame to an arbitrary value because it is not relevant for a variable
    // with no frame dimension, we use 0.
    Index_t frame{0};

    // write all fields with name in field_names
    for (auto & f_name : field_names) {
      NetCDFVarBase & var{variables.get_variable(f_name)};
      var.write(this->netcdf_id, this->nb_frames, this->GFC_local_pixels,
                frame, this->comm);
    }
  }

  /* ---------------------------------------------------------------------- */
  Index_t FileIONetCDF::handle_frame(Index_t frame) const {
    return this->handle_frame(frame, this->nb_frames);
  }

  /* ---------------------------------------------------------------------- */
  Index_t FileIONetCDF::handle_frame(Index_t frame, Index_t tot_nb_frames) {
    if (frame < 0) {
      frame = tot_nb_frames + frame;
    }
    if (frame >= tot_nb_frames) {
      if (tot_nb_frames == 0) {
        throw FileIOError(
            "The file seems to have no appended frames because the required "
            "frame (" +
            std::to_string(frame) +
            ") is lager than the total number of frames (" +
            std::to_string(tot_nb_frames) +
            ") of the NetCDFFileIO object. Try to append a frame by calling "
            "'FileIONetCDF::append_frame()' befor calling functions like "
            "'FileIONetCDF::write()'.");
      } else {
        throw FileIOError(
            "You inquery frame '" + std::to_string(frame) +
            "' but the NetCDFFileIO object has only the frames 0.." +
            std::to_string(tot_nb_frames - 1));
      }
    }
    return frame;
  }

  /* ---------------------------------------------------------------------- */
  const NetCDFGlobalAtt & FileIONetCDF::read_global_attribute(
      const std::string & global_att_name) const {
    return this->global_attributes.get_attribute(global_att_name);
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<std::string>
  FileIONetCDF::read_global_attribute_names() const {
    return this->global_attributes.get_global_attribute_names();
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::check_variable_not_registered(
      const NetCDFVariables & variables, const std::string & var_name,
      const std::string & var_type) {
    std::vector<std::string> var_names{variables.get_names()};
    if (std::find(var_names.begin(), var_names.end(), var_name) !=
        var_names.end()) {
      throw FileIOError("A " + var_type + " with name '" + var_name +
                        "' was already registered. Please register "
                        "each variable only ones!");
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::collect_state_field_names(
      muGrid::StateField & state_field) {
    for (const Field & field : state_field.set_fields()) {
      this->state_field_field_names.push_back(field.get_name());
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::setup_variable_metadata(NetCDFVarBase & var,
                                              const std::string & local_field_name) {
    // Add unit attribute for all variables
    var.add_attribute_unit();

    // Setup local field specific metadata if provided
    if (!local_field_name.empty()) {
      var.register_local_field_name(local_field_name);
      var.add_attribute_local_pixels_field();
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_field_collection_global(
      muGrid::GlobalFieldCollection & fc_global,
      const std::vector<std::string> & field_names,
      const std::vector<std::string> & state_field_unique_prefixes) {
    std::vector<std::string> hidden_var_names{
        this->GFC_local_pixels.list_fields()};

    // register state fields
    for (auto & unique_prefix : state_field_unique_prefixes) {
      check_variable_not_registered(variables, unique_prefix, "state field");
      StateField & state_field{fc_global.get_state_field(unique_prefix)};

      std::vector<std::shared_ptr<NetCDFDim>>
          field_dims;  // dimensions belonging to the variable representing
                       // the field "field_names"

      // register frame as first dimension
      field_dims.push_back(dimensions.find_dim("frame", NC_UNLIMITED));
      // register history_index as second dim
      field_dims.push_back(dimensions.add_dim(
          "history_index__" + std::to_string(state_field.get_nb_memory() + 1),
          static_cast<IOSize_t>(state_field.get_nb_memory() + 1)));

      // add dimensions (because all fields of the state field are equal in its
      // dimensions the dimensions of the current field are added)
      dimensions.add_field_dims_global(state_field.current(), field_dims,
                                       unique_prefix);

      // add variables
      NetCDFVarBase & var{
          variables.add_state_field_var(state_field, field_dims)};

      // add attributes and collect field names
      setup_variable_metadata(var);
      collect_state_field_names(state_field);

      // check each NetCDFVar once for consistency when it is added
      var.consistency_check_global_var();
    }

    // register fields
    for (auto & unique_name : field_names) {
      check_variable_not_registered(variables, unique_name, "field");

      if (std::find(this->state_field_field_names.begin(),
                    this->state_field_field_names.end(),
                    unique_name) != this->state_field_field_names.end()) {
        // This Field was already registered as StateField so the registration
        // as Field can be skipped.
        continue;  // go on with registration of next Field
      }

      // check if the variable should be a hidden one because the field is out
      // of the GFC_local_pixels
      bool hidden{false};
      if (std::find(hidden_var_names.begin(), hidden_var_names.end(),
                    unique_name) != hidden_var_names.end()) {
        hidden = true;
      }

      std::vector<std::shared_ptr<NetCDFDim>>
          field_dims;  // dimensions belonging to the variable representing
                       // the field "field_names"
      if (!hidden) {
        field_dims.push_back(dimensions.find_dim(
            "frame", NC_UNLIMITED));  // register frame as first dimension for
                                      // all non hidden variables!
      }

      // add dimensions
      dimensions.add_field_dims_global(fc_global.get_field(unique_name),
                                       field_dims);

      // add variables
      NetCDFVarBase & var{variables.add_field_var(
          fc_global.get_field(unique_name), field_dims, hidden)};

      // add attributes
      setup_variable_metadata(var);

      // check each NetCDFVar once for consistency when it is added
      var.consistency_check_global_var();
    }

    if (!initialised_GFC_local_pixels) {
      // if not already initialised, initialise GFC_local_pixels for the case
      // that local field collections will be registered
      initialise_gfc_local_pixels(fc_global);
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_field_collection_local(
      muGrid::LocalFieldCollection & fc_local,
      const std::vector<std::string> & field_names,
      const std::vector<std::string> & state_field_unique_prefixes) {
    // register the global field collection which manages the writing offsets
    // for the local pixels
    std::vector<std::string> field_name{
        register_lfc_to_gfc_local_pixels(fc_local)};
    register_field_collection_global(this->GFC_local_pixels, field_name,
                                     std::vector<std::string>());

    // register state fields
    for (auto & unique_prefix : state_field_unique_prefixes) {
      check_variable_not_registered(variables, unique_prefix, "state field");
      StateField & state_field{fc_local.get_state_field(unique_prefix)};

      std::vector<std::shared_ptr<NetCDFDim>>
          field_dims;  // dimensions belonging to the variable representing
                       // the field "field_names"

      // register frame as first dimension
      field_dims.push_back(dimensions.find_dim("frame", NC_UNLIMITED));
      // register history_index as second dim
      field_dims.push_back(dimensions.add_dim(
          "history_index__" + std::to_string(state_field.get_nb_memory() + 1),
          static_cast<IOSize_t>(state_field.get_nb_memory() + 1)));

      // add dimensions (because all fields of the state field are equal in its
      // dimensions the dimensions of the current field are added)
      dimensions.add_field_dims_local(state_field.current(), field_dims,
                                      this->comm, unique_prefix);

      // add variables
      NetCDFVarBase & var{
          variables.add_state_field_var(state_field, field_dims)};

      // setup metadata including local field name registration and attributes
      setup_variable_metadata(var, field_name[0]);
      collect_state_field_names(state_field);

      // check each NetCDFVar once for consistency when it is added
      var.consistency_check_local_var(
          this->GFC_local_pixels.get_field(var.get_local_field_name()));
    }

    // register fields
    for (auto & unique_name : field_names) {
      check_variable_not_registered(variables, unique_name, "field");

      if (std::find(this->state_field_field_names.begin(),
                    this->state_field_field_names.end(),
                    unique_name) != this->state_field_field_names.end()) {
        // This Field was already registered as StateField so the registration
        // as Field can be skipped.
        continue;  // go on with registration of next Field
      }

      std::vector<std::shared_ptr<NetCDFDim>>
          field_dims{};  // dimensions belonging to the variable representing
                         // the field "field_names"
      field_dims.push_back(dimensions.find_dim(
          "frame", NC_UNLIMITED));  // always register frame as first dimension!

      // add dimensions
      dimensions.add_field_dims_local(fc_local.get_field(unique_name),
                                      field_dims, this->comm);

      // add variables
      NetCDFVarBase & var{
          variables.add_field_var(fc_local.get_field(unique_name), field_dims)};

      // setup metadata including local field name registration and attributes
      setup_variable_metadata(var, field_name[0]);

      // check each NetCDFVar once for consistency when it is added
      var.consistency_check_local_var(
          this->GFC_local_pixels.get_field(var.get_local_field_name()));
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::initialise_gfc_local_pixels(
      const muGrid::GlobalFieldCollection & fc_global) {
    const DynGridIndex & nb_domain_grid_pts{fc_global.get_nb_domain_grid_pts()};
    const DynGridIndex & nb_subdomain_grid_pts{
        fc_global.get_nb_subdomain_grid_pts_without_ghosts()};
    const DynGridIndex & subdomain_locations{
        fc_global.get_subdomain_locations_without_ghosts()};

    // init global field collection "local_pixels"
    this->GFC_local_pixels.initialise(nb_domain_grid_pts, nb_subdomain_grid_pts,
                                      subdomain_locations);
    this->initialised_GFC_local_pixels = true;
  }

  /* ---------------------------------------------------------------------- */
  std::string FileIONetCDF::register_lfc_to_gfc_local_pixels(
      muGrid::LocalFieldCollection & fc_local) {
    std::string field_name{fc_local.get_name()};
    if (initialised_GFC_local_pixels) {
      const std::string pixel{"pixel"};
      muGrid::TypedFieldBase<muGrid::Index_t> & local_pixels{
          static_cast<muGrid::TypedFieldBase<muGrid::Index_t> &>(
              GFC_local_pixels.template register_field<muGrid::Index_t>(
                  field_name, 1, pixel))};
      // fill the global fc with the default value -1
      local_pixels.eigen_vec().setConstant(GFC_LOCAL_PIXELS_DEFAULT_VALUE);

      // One entry per pixel
      muGrid::Index_t * local_pixel_offsets{local_pixels.data()};

      if (this->open_mode == FileIOBase::OpenMode::Write ||
          this->open_mode == FileIOBase::OpenMode::Overwrite) {
        const std::vector<Index_t> & pixel_ids_on_proc{
            fc_local.get_pixel_ids()};
        IOSize_t num{static_cast<IOSize_t>(
            pixel_ids_on_proc.size())};  // number of local pixels
        IOSize_t processor_offset_end{comm.cumulative_sum(num)};
        IOSize_t local_offset{processor_offset_end - num};  // offset begin
        for (auto && local_pix : akantu::enumerate(pixel_ids_on_proc)) {
          auto && local_pixel_number_n{std::get<0>(local_pix)};
          auto && local_pixel_id{std::get<1>(local_pix)};
          std::uint64_t offset{local_offset + local_pixel_number_n};
          // netcdf offers only int or long long int but not long int
          muGrid::Index_t offset_lli{static_cast<muGrid::Index_t>(offset)};
          local_pixel_offsets[local_pixel_id] = offset_lli;
        }
      }
    } else {
      throw FileIOError(
          "It seems like you have not registered a global field collection "
          "before you try to register a local field collection. You always "
          "have to register at least one global field collection to define the "
          "global domain before you can register local field collections.");
    }
    return field_name;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define_netcdf_dimensions(NetCDFDimensions & dimensions) {
    /* define dimensions: from name and length (collective) */
    for (auto & netcdf_dim : dimensions.get_dim_vector()) {
      // define a dimension only if it was not already defined (thus dim_id
      // == -1)
      if (netcdf_dim->get_id() == DEFAULT_NETCDFDIM_ID) {
        auto && status{
            ncmu_def_dim(this->netcdf_id, netcdf_dim->get_name().c_str(),
                         netcdf_dim->get_size(), &netcdf_dim->set_id())};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define_netcdf_variables(NetCDFVariables & variables) {
    /* define variables: from name, type, ... (collective) */
    for (std::shared_ptr<NetCDFVarBase> netcdf_var :
         variables.set_var_vector()) {
      // define a variable only if it was not already defined (thus dim_id
      // == -1)
      if (netcdf_var->get_id() == DEFAULT_NETCDFVAR_ID) {
        int status{ncmu_def_var(
            this->netcdf_id, netcdf_var->get_name().c_str(),
            netcdf_var->get_data_type(), netcdf_var->get_ndims(),
            &(netcdf_var->get_netcdf_dim_ids()[0]), &netcdf_var->set_id())};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define_netcdf_attributes(NetCDFVariables & variables) {
    /* define attributes: from name, type, ... (collective) */
    for (const std::shared_ptr<NetCDFVarBase> & netcdf_var :
         variables.get_var_vector()) {
      for (const NetCDFAtt & att : netcdf_var->get_netcdf_attributes()) {
        int status{ncmu_put_att(this->netcdf_id, netcdf_var->get_id(),
                                att.get_name().c_str(), att.get_data_type(),
                                att.get_nelems(), att.get_value())};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_dimension_ids(std::uint64_t ndims,
                                                   Index_t unlimdimid) {
    if (ndims < this->dimensions.get_dim_vector().size()) {
      throw FileIOError(
          "It seems like your registered field collection(s) require more "
          "dimensions than I can find in the given NetCDF file.");
    }

    for (auto & dim : this->dimensions.get_dim_vector()) {
      // define a dimension only if it was not already defined (thus dim_id
      // == -1)
      if (dim->get_id() == DEFAULT_NETCDFDIM_ID) {
        int dim_id{};
        int status{
            ncmu_inq_dimid(this->netcdf_id, dim->get_name().data(), &dim_id)};
        if (status != NC_NOERR) {
          if (status == NC_EBADDIM) {
            std::cout << "Hint: Do you maybe try to read a variable or "
                         "dimension which does not exist in the file? I am "
                         "having problems with registering the dimension '"
                      << dim->get_name() << "'." << std::endl;
          }
          throw FileIOError(ncmu_strerror(status));
        }
        dim->register_id(dim_id);
        if (dim_id == unlimdimid) {
          dim->register_unlimited_dim_size();
          // set nb_frames to number of frames in file
          IOSize_t dim_len{};
          int status{ncmu_inq_dimlen(this->netcdf_id, dim->get_id(), &dim_len)};
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          this->nb_frames = dim_len;
        } else {
          // A fixed dimension must have exactly the size the registered
          // field collection expects: reads/writes address the file by
          // hyperslabs sized from the *registered* dimensions, so a
          // mismatch would not fail but silently transfer a corner of the
          // stored variable.
          IOSize_t dim_len{};
          int status_len{
              ncmu_inq_dimlen(this->netcdf_id, dim->get_id(), &dim_len)};
          if (status_len != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status_len));
          }
          if (dim_len != dim->get_size()) {
            throw FileIOError(
                "The dimension '" + dim->get_name() + "' has " +
                std::to_string(dim_len) +
                " entries in the NetCDF file but the registered field "
                "collection expects " +
                std::to_string(dim->get_size()) +
                " entries. Do you maybe try to read the file into a field "
                "collection whose grid does not match the grid stored in "
                "the file?");
          }
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_variable_ids(std::uint64_t nvars) {
    if (nvars < this->variables.get_var_vector().size()) {
      throw FileIOError(
          "It seems like your registered field collection(s) require more "
          "variables than I can find in the given NetCDF file.");
    }
    for (std::shared_ptr<NetCDFVarBase> var :
         this->variables.set_var_vector()) {
      // define a variable only if it was not already defined (thus dim_id
      // == -1)
      if (var->get_id() == DEFAULT_NETCDFVAR_ID) {
        int var_id{};
        int status{
            ncmu_inq_varid(this->netcdf_id, var->get_name().data(), &var_id)};
        if (status != NC_NOERR) {
          if (status == NC_ENOTVAR) {
            std::cout << "Hint: Do you maybe try to read a variable which does "
                         "not exist in the file?"
                      << std::endl;
          }
          throw FileIOError(ncmu_strerror(status));
        }
        check_stored_type(this->netcdf_id, var_id, var->get_name(),
                          var->get_data_type());
        var->register_id(var_id);
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_attribute_names() {
    for (std::shared_ptr<NetCDFVarBase> var :
         this->variables.set_var_vector()) {
      // inquiry attribute names until you reach the last (status == NC_ENOTATT)
      for (int att_num = 0; att_num < MAX_NB_ATTRIBUTES; att_num++) {
        // find attribute name
        char name[MAX_LEN_ATTRIBUTE_NAME];
        int status_1{ncmu_inq_attname(this->netcdf_id, var->get_id(), att_num,
                                      &name[0])};
        if (status_1 == NC_ENOTATT) {
          break;  // you reached the last attribute of the variable
        }
        if (status_1 != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status_1));
        }
        nc_type att_data_type{};
        IOSize_t att_nelems{};
        int status_2{ncmu_inq_att(this->netcdf_id, var->get_id(), &name[0],
                                  &att_data_type, &att_nelems)};
        if (status_2 != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status_2));
        }
        std::string att_name(&name[0]);
        // A per-frame variable keeps its _FillValue itself (it is read in
        // register_frame_variable); NetCDFAtt cannot hold every type it has.
        if (att_name == "_FillValue" &&
            dynamic_cast<NetCDFVarFrameData *>(var.get()) != nullptr) {
          continue;
        }
        var->register_attribute(att_name, att_data_type, att_nelems);
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_attribute_values() {
    for (std::shared_ptr<NetCDFVarBase> var :
         this->variables.set_var_vector()) {
      for (NetCDFAtt & att : var->set_netcdf_attributes()) {
        const std::string & name{att.get_name()};
        if (att.is_value_initialised()) {
          // The attribute already has a value from the registered field
          // collection (e.g. 'unit'). The file's data type and length can
          // differ from the registered ones, so they must be checked before
          // reading: sizing the read buffer from the registered length
          // would overflow it for a longer file attribute.
          nc_type file_data_type{};
          IOSize_t file_nelems{};
          int status_inq{ncmu_inq_att(this->netcdf_id, var->get_id(),
                                      name.c_str(), &file_data_type,
                                      &file_nelems)};
          if (status_inq != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status_inq));
          }
          if (file_data_type != att.get_data_type() ||
              file_nelems != att.get_nelems()) {
            throw FileIOError(
                "It seems like the registered attribute value originating "
                "from the registered field collection is not equal to the "
                "value read from the netcdf file (the data type or length "
                "differs).\nvariable name: " +
                var->get_name() + "\nattribute name: " + name +
                "\nattribute value from field collection: " +
                att.get_value_as_string());
          }
          // Read into a temporary buffer, never into the attribute's own
          // storage: reserve_value_space() would clobber the registered
          // value and make the comparison below compare the file value
          // with itself. (uint64_t elements give sufficient alignment for
          // every supported attribute type.)
          std::vector<std::uint64_t> file_value(
              (static_cast<std::size_t>(att.get_data_size()) +
               sizeof(std::uint64_t) - 1) /
              sizeof(std::uint64_t));
          int status{ncmu_get_att(this->netcdf_id, var->get_id(),
                                  name.c_str(), file_value.data())};
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          if (!att.equal_value(file_value.data())) {
            throw FileIOError(
                "It seems like the registered attribute value originating "
                "from the registered field collection is not equal to the "
                "value read from the netcdf file.\nvariable name: " +
                var->get_name() + "\nattribute name: " + name +
                "\nattribute value from field collection: " +
                att.get_value_as_string() +
                "\nattribute value from NetCDF file:      " +
                att.convert_void_value_to_string(file_value.data()));
          }
        } else {
          // Value not registered yet (attribute discovered in the file, so
          // its data type and length come from the file): adopt the file's
          // value.
          void * value{att.reserve_value_space()};
          int status{ncmu_get_att(this->netcdf_id, var->get_id(),
                                  name.c_str(), value)};
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          att.register_value(value);
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define_global_attributes() {
    // this function should be called only once before the first data is written
    // to the NetCDF file (first call of FileIONetcdf::write()) to prevent an
    // expensive expansion of the NetCDF header
    if (this->global_attributes_defined) {
      throw FileIOError(
          "The function 'FileIONetCDF::define_global_attributes()' is allowed "
          "to be called only once! This is to prevent possible time expensive "
          "extensions of the NetCDF header.");
    }

    // file has to be opened in write mode
    if (this->open_mode != FileIOBase::OpenMode::Write &&
        this->open_mode != FileIOBase::OpenMode::Overwrite) {
      throw FileIOError(
          "The definition of a global NetCDF attribute 'NetCDFGlobalAtt' is "
          "only possible for a file opened in 'FileIOBase::OpenMode::Write' or "
          "'FileIOBase::OpenMode::Overwrite' to "
          "prevent costly extensions of the file header.");
    }

    // NetCDF file has to be in define mode
    if (this->netcdf_mode != NetCDFMode::DefineMode) {
      throw FileIOError(
          "The definition of a global NetCDF attribute 'NetCDFGlobalAtt' is "
          "only possible if the FileIONetCDF object is in the netcdf_mode "
          "'NetCDFMode::DefineMode' to prevent costly extensions of the file "
          "header. Probably you are not anymore in NetCDFMode::DefineMode "
          "because you have already wrote other data than global attributes. "
          "We strongly recommend to write all global attributes directly after "
          "creating the FileIONetCDF instance.");
    }

    for (std::shared_ptr<NetCDFGlobalAtt> global_att :
         this->global_attributes.get_global_attribute_vector()) {
      if (not(global_att->is_already_written_to_file())) {
        int status{ncmu_put_att(
            this->netcdf_id, NC_GLOBAL, global_att->get_name().c_str(),
            global_att->get_data_type(), global_att->get_nelems(),
            global_att->get_value())};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
        global_att->was_written();
      }
    }

    // set the variable 'global_attributes_defined' to true to prevent a second
    // call of the function 'define_global_attributes'.
    this->global_attributes_defined = true;
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::define_global_attributes_save_call() {
    if ((this->open_mode == FileIOBase::OpenMode::Write ||
         this->open_mode == FileIOBase::OpenMode::Overwrite) &&
        not(this->global_attributes_defined)) {
      if (this->netcdf_mode == NetCDFMode::DataMode) {
        // enter NetCDFMode::DefineMode to add attributes
        int status_redef{ncmu_redef(this->netcdf_id)};
        if (status_redef != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status_redef));
        }
        this->netcdf_mode = NetCDFMode::DefineMode;

        // add global attributes
        this->define_global_attributes();

        // end define mode
        int status_enddef{ncmu_enddef(this->netcdf_id)};
        if (status_enddef != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status_enddef));
        }
        this->netcdf_mode = NetCDFMode::DataMode;
      } else if (this->netcdf_mode == NetCDFMode::DefineMode) {
        // add global attributes
        this->define_global_attributes();
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_global_attribute_names() {
    // inquiry global attribute names until you reach the last (status ==
    // NC_ENOTATT)
    for (int g_att_num = 0; g_att_num < MAX_NB_GLOBAL_ATTRIBUTES; g_att_num++) {
      // find attribute name
      char name[MAX_LEN_GLOBAL_ATTRIBUTE_NAME + 1];
      int status_1{
          ncmu_inq_attname(this->netcdf_id, NC_GLOBAL, g_att_num, &name[0])};
      if (status_1 == NC_ENOTATT) {
        break;  // you reached the last global attribute of the NetCDF file
      }
      if (status_1 != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status_1));
      }
      nc_type g_att_data_type{};
      IOSize_t g_att_nelems{};
      int status_2{ncmu_inq_att(this->netcdf_id, NC_GLOBAL, &name[0],
                                &g_att_data_type, &g_att_nelems)};
      if (status_2 != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status_2));
      }
      std::string g_att_name(&name[0]);
      global_attributes.register_attribute(g_att_name, g_att_data_type,
                                           g_att_nelems);
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::register_netcdf_global_attribute_values() {
    for (std::shared_ptr<NetCDFGlobalAtt> g_att :
         global_attributes.set_global_attribute_vector()) {
      const std::string & name{g_att->get_name()};
      // create a void * to a location with enough space to store the
      // returned value
      void * value{g_att->reserve_value_space()};
      int status{ncmu_get_att(this->netcdf_id, NC_GLOBAL, name.c_str(), value)};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
      if (g_att->is_value_initialised()) {
        // the global attribute has already a value and it is checked if it
        // fitts with the read value from the NetCDF file
        bool equal{g_att->equal_value(value)};
        if (!equal) {
          throw FileIOError(
              "It seems like the already registered global attribute value for "
              "the global attribute '" +
              name +
              "' is not equal to the value stored in the NetCDF file."
              "\nAlready registered global attribute value: " +
              g_att->get_value_as_string() +
              "\nAttribute value stored in the NetCDF file: " +
              g_att->convert_void_value_to_string(value));
        }
      } else {
        // value was up to now not registered and is registered now
        g_att->register_value(value);

        // the global attribute is fully registered and thus it was complete
        // written to the NetCDF file. Therefore the flag "is_written" is set to
        // true.
        g_att->was_written();
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::update_global_attribute_last_modified() {
    std::string att_name_date{"last_modified_date"};
    std::string att_name_time{"last_modified_time"};
    this->update_global_attribute(att_name_date, att_name_date,
                                  this->global_attributes.todays_date());
    this->update_global_attribute(att_name_time, att_name_time,
                                  this->global_attributes.time_now());
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::update_global_attribute_last_modified_save_call() {
    if (this->open_mode == FileIONetCDF::OpenMode::Write ||
        this->open_mode == FileIONetCDF::OpenMode::Overwrite ||
        this->open_mode == FileIONetCDF::OpenMode::Append) {
      if (this->netcdf_file_changed) {
        if (this->netcdf_mode == NetCDFMode::DefineMode) {
          // enter NetCDFMode::DataMode to modify an attribute, because there
          // the header cannot be extended
          bool file_was_in_define_mode{true};
          int status_enddef{ncmu_enddef(this->netcdf_id)};
          if (status_enddef != NC_NOERR) {
            if (status_enddef == NC_ENOTINDEFINE) {
              // It might happen that the FileIONetCDF object was already in
              // data mode however the flag this->netcdf_mode was set wrong.
              file_was_in_define_mode = false;
            } else {
              throw FileIOError(ncmu_strerror(status_enddef));
            }
          }
          this->netcdf_mode = NetCDFMode::DataMode;

          // update last modified
          this->update_global_attribute_last_modified();

          if (file_was_in_define_mode) {
            // enter define mode (the status of the NetCDF file before)
            int status_redef{ncmu_redef(this->netcdf_id)};
            if (status_redef != NC_NOERR) {
              throw FileIOError(ncmu_strerror(status_redef));
            }
            this->netcdf_mode = NetCDFMode::DefineMode;
          }
        } else if (this->netcdf_mode == NetCDFMode::DataMode) {
          // cross check if the file is really in data mode by trying to switch
          // into data mode
          int status_enddef{ncmu_enddef(this->netcdf_id)};
          if (status_enddef != NC_NOERR and status_enddef != NC_ENOTINDEFINE) {
            throw FileIOError(ncmu_strerror(status_enddef));
          }

          // update last modified
          this->update_global_attribute_last_modified();
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void FileIONetCDF::netcdf_file_changes() {
    if (not this->netcdf_file_changed) {
      if (this->open_mode == FileIONetCDF::OpenMode::Write ||
          this->open_mode == FileIONetCDF::OpenMode::Overwrite ||
          this->open_mode == FileIONetCDF::OpenMode::Append) {
        this->netcdf_file_changed = true;
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  std::shared_ptr<NetCDFDim>
  NetCDFDimensions::add_dim(const std::string & dim_name,
                            const IOSize_t & dim_size) {
    // check if dimension already exists if not create a new NetCDFDim.
    for (auto & netcdf_dim : this->dim_vector) {
      if (netcdf_dim->equal(dim_name, dim_size)) {
        return netcdf_dim;
      }
    }
    NetCDFDim netcdf_dim(dim_name, dim_size);
    this->dim_vector.push_back(std::make_shared<NetCDFDim>(netcdf_dim));
    return this->dim_vector.back();
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFDimensions::add_field_dims_global(
      const muGrid::Field & field,
      std::vector<std::shared_ptr<NetCDFDim>> & field_dims,
      std::string state_field_name) {
    auto & nb_grid_pts{
        dynamic_cast<const muGrid::GlobalFieldCollection &>(field.get_collection())
            .get_nb_domain_grid_pts()};                     // x, y, z
    auto & nb_subpt{field.get_nb_sub_pts()};                // s
    Shape_t component_shape{field.get_components_shape()};  // tensor dims
    auto & nb_dof_per_subpt{field.get_nb_components()};     // (n)
    std::vector<std::string> grid_names{"nx", "ny", "nz"};

    // add the field dims in the correct order as you want to have in the NetCDF
    // file (frame, tensor_dim__field-1, tensor_dim__filed-2, ... , subpt, nx,
    // ny, nz) the frame was already added before

    // for state fields the field name is corrected by using the state field
    // name
    std::string field_name{field.get_name()};
    if (state_field_name.size() != 0) {
      field_name = state_field_name;
    }
    int tensor_dim{-1};
    for (auto && tensor_dim_size : component_shape) {
      tensor_dim++;
      std::string field_name_tensor_dim =
          field_name + "-" + std::to_string(tensor_dim);
      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name("tensor_dim", field_name_tensor_dim),
          tensor_dim_size));
    }

    if (nb_subpt != 1 or nb_dof_per_subpt != 1) {
      std::string suffix{field.get_sub_division_tag() + "-" +
                         std::to_string(nb_subpt)};
      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name("subpt", suffix), nb_subpt));
    }

    int i{0};
    for (auto it = nb_grid_pts.begin(); it != nb_grid_pts.end(); ++it) {
      std::string suffix{};
      Index_t & old_n_grid{this->global_domain_grid[i]};
      if (old_n_grid == 0) {
        this->global_domain_grid[i] = *it;
      } else {
        if (old_n_grid != *it) {
          throw FileIOError(
              "You have already registered a global field_collection with " +
              std::to_string(old_n_grid) + " " + grid_names[i] +
              " points. It is only allowed to register global field "
              "collections with the same domain grid in all spatial "
              "directions.");
        }
      }

      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name(grid_names[i], suffix), *it));
      i++;
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFDimensions::add_field_dims_local(
      const muGrid::Field & field,
      std::vector<std::shared_ptr<NetCDFDim>> & field_dims,
      const Communicator & comm, std::string state_field_name) {
    IOSize_t nb_pts{static_cast<IOSize_t>(field.get_nb_pixels_without_ghosts())};  // i
    IOSize_t nb_pts_glob{comm.sum(nb_pts)};  // sum of all local nb_pts
    IOSize_t nb_subpt{static_cast<IOSize_t>(field.get_nb_sub_pts())};  // s
    Shape_t component_shape{field.get_components_shape()};  // tensor dims
    IOSize_t nb_dof_per_subpt{
        static_cast<IOSize_t>(field.get_nb_components())};  // n

    // add the field dims in the correct order as you want to have in the NetCDF
    // file (frame, tensor_dim__field-1, tensor_dim__filed-2, ... , subpt, pts)
    // the frame was already added before

    // for state fields the field name is corrected by using the state field
    // name
    std::string field_name{field.get_name()};
    if (state_field_name.size() != 0) {
      field_name = state_field_name;
    }
    int tensor_dim{-1};
    for (auto && tensor_dim_size : component_shape) {
      tensor_dim++;
      std::string field_name_tensor_dim =
          field_name + "-" + std::to_string(tensor_dim);
      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name("tensor_dim", field_name_tensor_dim),
          tensor_dim_size));
    }

    if (nb_subpt != 1 or nb_dof_per_subpt != 1) {
      std::string suffix{field.get_sub_division_tag() + "-" +
                         std::to_string(nb_subpt)};
      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name("subpt", suffix), nb_subpt));
    }
    if (nb_pts_glob != 0) {
      // for state fields the field name is corrected by using the state field
      // name
      std::string field_name{field.get_name()};
      if (state_field_name.size() != 0) {
        field_name = state_field_name;
      }
      field_dims.push_back(this->add_dim(
          NetCDFDim::compute_dim_name("pts", field_name), nb_pts_glob));
    }
  }

  /* ---------------------------------------------------------------------- */
  std::shared_ptr<NetCDFDim>
  NetCDFDimensions::find_dim(const std::string & dim_name,
                             const IOSize_t & dim_size) {
    for (auto & dim : this->dim_vector) {
      if (dim->equal(dim_name, dim_size)) {
        return dim;
      }
    }
    throw FileIOError("The dimension with name '" + dim_name + "' and size '" +
                      std::to_string(dim_size) + "' was not found.");
  }

  /* ---------------------------------------------------------------------- */
  std::shared_ptr<NetCDFDim>
  NetCDFDimensions::find_dim(const std::string & dim_name) {
    for (auto & dim : this->dim_vector) {
      if (dim->get_name() == dim_name) {
        return dim;
      }
    }
    throw FileIOError("The dimension with name '" + dim_name +
                      "' was not found.");
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<std::shared_ptr<NetCDFDim>> &
  NetCDFDimensions::get_dim_vector() const {
    return this->dim_vector;
  }

  /* ---------------------------------------------------------------------- */
  NetCDFDim::NetCDFDim(const std::string & dim_base_name,
                       const IOSize_t & dim_size)
      : size{dim_size}, name{dim_base_name}, initialised{true} {}

  /* ---------------------------------------------------------------------- */
  const int & NetCDFDim::get_id() const { return this->id; }

  /* ---------------------------------------------------------------------- */
  int & NetCDFDim::set_id() { return this->id; }

  /* ---------------------------------------------------------------------- */
  const IOSize_t & NetCDFDim::get_size() const {
    if (!this->initialised) {
      throw FileIOError(
          "The dimension size is " + std::to_string(this->size) +
          ". Probably you have not initialized the size of dimension " +
          this->name);
    }
    return this->size;
  }

  /* ---------------------------------------------------------------------- */
  const std::string & NetCDFDim::get_name() const { return this->name; }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFDim::get_base_name() const {
    return compute_base_name(this->name);
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFDim::compute_base_name(const std::string & full_name) {
    std::string::size_type start{0};
    std::string::size_type count{full_name.size()};
    // get rid of suffix
    if (full_name.rfind("__") != std::string::npos) {
      count = full_name.rfind("__");
    }
    std::string base_name{full_name.substr(start, count)};
    return base_name;
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFDim::compute_dim_name(const std::string & dim_base_name,
                                          const std::string & suffix) {
    std::string dim_name{};
    if (suffix.size() == 0) {
      dim_name = dim_base_name;
    } else {
      dim_name = dim_base_name + "__" + suffix;
    }
    return dim_name;
  }

  /* ---------------------------------------------------------------------- */
  int NetCDFDim::compute_tensor_dim_index() const {
    std::string base_name{this->compute_base_name(this->name)};
    int tensor_dim_index{-1};
    if (base_name == "tensor_dim") {
      // get the suffix after the last "-" pattern
      auto const pos{this->name.find_last_of("-")};
      tensor_dim_index = std::stoi(this->name.substr(pos + 1));
    } else {
      throw FileIOError("The function 'NetCDFDim::compute_tensor_dim_index()' "
                        "is only valid to call on NetCDFDims with base name "
                        "'tensor_dim'. You called it on the NetCDFDim '" +
                        this->name + "' with base name '" + base_name + "'.");
    }
    return tensor_dim_index;
  }

  /* ---------------------------------------------------------------------- */
  bool NetCDFDim::equal(const std::string & dim_name,
                        const IOSize_t & dim_size) const {
    bool equal{false};
    if (this->name == dim_name) {
      equal = (this->size == dim_size);
    }
    return equal;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFDim::register_id(const int dim_id) {
    if (this->id != DEFAULT_NETCDFDIM_ID) {
      throw FileIOError("The dimension id " + std::to_string(this->id) +
                        " was already set. You are only allowed to "
                        "register unregistered dimension ids.");
    } else {
      this->id = dim_id;
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFDim::register_unlimited_dim_size() {
    if (this->name == "frame") {
      this->size = NC_UNLIMITED;
    } else {
      throw FileIOError("The only allowed name for the unlimited dimension "
                        "is 'frame'. You try to register the dimension '" +
                        this->name +
                        "' as unlimited dimension which is not possible.");
    }
  }

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const std::vector<char> & value)
      : att_name{att_name}, data_type{MU_NC_CHAR},
        nelems{static_cast<IOSize_t>(value.size())}, value{value},
        name_initialised{true}, value_initialised{true} {}

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name, const std::string & value)
      : att_name{att_name}, data_type{MU_NC_CHAR},
        nelems{static_cast<IOSize_t>(value.size())},
        name_initialised{true}, value_initialised{false} {
    char * tmp_char{const_cast<char *>(value.c_str())};
    this->register_value(reinterpret_cast<void *>(tmp_char));
  }

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const std::vector<muGrid::Int> & value)
      : att_name{att_name}, data_type{MU_NC_INT},
        nelems{static_cast<IOSize_t>(value.size())}, value{value},
        name_initialised{true}, value_initialised{true} {}

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const std::vector<muGrid::Uint> & value)
      : att_name{att_name}, data_type{MU_NC_UINT},
        nelems{static_cast<IOSize_t>(value.size())}, value{value},
        name_initialised{true}, value_initialised{true} {}

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const std::vector<muGrid::Index_t> & value)
      : att_name{att_name}, data_type{MU_NC_INDEX_T},
        nelems{static_cast<IOSize_t>(value.size())}, value{value},
        name_initialised{true}, value_initialised{true} {}

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const std::vector<muGrid::Real> & value)
      : att_name{att_name}, data_type{MU_NC_REAL},
        nelems{static_cast<IOSize_t>(value.size())}, value{value},
        name_initialised{true}, value_initialised{true} {}

  /* ---------------------------------------------------------------------- */
  NetCDFAtt::NetCDFAtt(const std::string & att_name,
                       const nc_type & att_data_type,
                       const IOSize_t & att_nelems)
      : att_name{att_name}, data_type{att_data_type}, nelems{att_nelems} {
    if (att_data_type != NC_CHAR && att_data_type != NC_SHORT &&
        att_data_type != NC_INT && att_data_type != NC_FLOAT &&
        att_data_type != NC_DOUBLE && att_data_type != NC_USHORT &&
        att_data_type != NC_UINT && att_data_type != NC_INT64 &&
        att_data_type != NC_UINT64) {
      throw FileIOError(
          "The given attributes data type '" + std::to_string(att_data_type) +
          "' for the attribute with name '" + att_name + "' is not supported.");
    }
    this->name_initialised = true;
  }

  /* ---------------------------------------------------------------------- */
  const std::string & NetCDFAtt::get_name() const { return this->att_name; }

  /* ---------------------------------------------------------------------- */
  const nc_type & NetCDFAtt::get_data_type() const { return this->data_type; }

  /* ---------------------------------------------------------------------- */
  const IOSize_t & NetCDFAtt::get_nelems() const { return this->nelems; }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFAtt::get_data_size() const {
    IOSize_t data_size{0};
    std::visit(
        [&data_size](const auto & vec) {
          if (!vec.empty()) {
            data_size = sizeof(vec[0]) * vec.size();
          }
        },
        this->value);
    return data_size;
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFAtt::get_name_size() const { return this->att_name.size(); }

  /* ---------------------------------------------------------------------- */
  const void * NetCDFAtt::get_value() const {
    return std::visit([](const auto & vec) { return static_cast<const void *>(vec.data()); },
                      this->value);
  }

  /* ---------------------------------------------------------------------- */
  void * NetCDFAtt::get_value_non_const_ptr() {
    return std::visit([](auto & vec) { return static_cast<void *>(vec.data()); },
                      this->value);
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<char> & NetCDFAtt::get_typed_value_c() const {
    return this->get_typed_value<char>();
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<muGrid::Int> & NetCDFAtt::get_typed_value_i() const {
    return this->get_typed_value<muGrid::Int>();
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<muGrid::Uint> & NetCDFAtt::get_typed_value_ui() const {
    return this->get_typed_value<muGrid::Uint>();
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<muGrid::Index_t> & NetCDFAtt::get_typed_value_l() const {
    return this->get_typed_value<muGrid::Index_t>();
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<muGrid::Real> & NetCDFAtt::get_typed_value_d() const {
    return this->get_typed_value<muGrid::Real>();
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFAtt::get_value_as_string() const {
    // Uses muGrid::operator<< to convert the different data types into
    // Convert variant to string representation
    std::ostringstream val_ss{};
    std::visit([&val_ss](const auto & vec) {
      // For each element in the vector, output it to the stream
      for (size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) val_ss << " ";
        val_ss << vec[i];
      }
    }, this->value);
    return val_ss.str();
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFAtt::convert_void_value_to_string(void * value) const {
    // creates an temporary NETCDFAtt and than uses get_value_as_string(). The
    // parameters nelems and data_type have to be initialised before you can use
    // this function.
    std::string string_value{};
    if (this->name_initialised) {
      std::string tmp_att_name{"temporary_attribute_for_conversion"};
      NetCDFAtt tmp_netcdfatt(tmp_att_name, this->data_type, this->nelems);
      tmp_netcdfatt.register_value(value);
      string_value = tmp_netcdfatt.get_value_as_string();
    } else {
      throw FileIOError(
          "You have to initialise the name data type and number of elements of "
          "the NetCDFAtt object before you can use this function. This is "
          "necessary because the number of elements and the data type is used "
          "for the interpretation of the void pointer.");
    }
    return string_value;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFAtt::register_value(void * value) {
    switch (this->data_type) {
    case MU_NC_CHAR: {
      char * value_c_ptr{reinterpret_cast<char *>(value)};
      this->value = std::vector<char>(value_c_ptr, value_c_ptr + this->nelems);
      break;
    }
    case MU_NC_INT: {
      muGrid::Int * value_i_ptr{reinterpret_cast<muGrid::Int *>(value)};
      this->value = std::vector<muGrid::Int>(value_i_ptr, value_i_ptr + this->nelems);
      break;
    }
    case MU_NC_UINT: {
      unsigned int * value_ui_ptr{reinterpret_cast<muGrid::Uint *>(value)};
      this->value = std::vector<muGrid::Uint>(value_ui_ptr, value_ui_ptr + this->nelems);
      break;
    }
    case MU_NC_INDEX_T: {
      muGrid::Index_t * value_l_ptr{reinterpret_cast<muGrid::Index_t *>(value)};
      this->value = std::vector<muGrid::Index_t>(value_l_ptr, value_l_ptr + this->nelems);
      break;
    }
    case MU_NC_REAL: {
      double * value_d_ptr{reinterpret_cast<muGrid::Real *>(value)};
      this->value = std::vector<double>(value_d_ptr, value_d_ptr + this->nelems);
      break;
    }
    default:
      throw FileIOError("The registered data type of the attribute '" +
                        this->get_name() +
                        "' is unknown in NetCDFAtt::register_value()");
    }
    this->value_initialised = true;
  }

  /* ---------------------------------------------------------------------- */
  void * NetCDFAtt::reserve_value_space() {
    void * value_ptr{nullptr};
    switch (this->data_type) {
    case MU_NC_CHAR: {
      this->value = std::vector<char>(this->nelems, 0);
      value_ptr = std::get<std::vector<char>>(this->value).data();
      break;
    }
    case MU_NC_INT: {
      this->value = std::vector<muGrid::Int>(this->nelems, 0);
      value_ptr = std::get<std::vector<muGrid::Int>>(this->value).data();
      break;
    }
    case MU_NC_UINT: {
      this->value = std::vector<muGrid::Uint>(this->nelems, 0);
      value_ptr = std::get<std::vector<muGrid::Uint>>(this->value).data();
      break;
    }
    case MU_NC_INDEX_T: {
      this->value = std::vector<muGrid::Index_t>(this->nelems, 0);
      value_ptr = std::get<std::vector<muGrid::Index_t>>(this->value).data();
      break;
    }
    case MU_NC_REAL: {
      this->value = std::vector<muGrid::Real>(this->nelems, 0);
      value_ptr = std::get<std::vector<muGrid::Real>>(this->value).data();
      break;
    }
    default:
      throw FileIOError("Unknown data type of attribute value in "
                        "NetCDFAtt::reserve_value_space().");
    }
    return value_ptr;
  }

  bool NetCDFAtt::equal_value(void * value) const {
    bool equal{false};
    switch (this->data_type) {
    case MU_NC_CHAR: {
      char * comp_value{reinterpret_cast<char *>(value)};
      std::vector<char> comp_value_c(comp_value, comp_value + this->nelems);
      equal = (std::get<std::vector<char>>(this->value) == comp_value_c);
      break;
    }
    case MU_NC_INT: {
      muGrid::Int * comp_value{reinterpret_cast<muGrid::Int *>(value)};
      std::vector<muGrid::Int> comp_value_i(comp_value,
                                            comp_value + this->nelems);
      equal = (std::get<std::vector<muGrid::Int>>(this->value) == comp_value_i);
      break;
    }
    case MU_NC_UINT: {
      muGrid::Uint * comp_value{reinterpret_cast<muGrid::Uint *>(value)};
      std::vector<muGrid::Uint> comp_value_ui(comp_value,
                                              comp_value + this->nelems);
      equal = (std::get<std::vector<muGrid::Uint>>(this->value) == comp_value_ui);
      break;
    }
    case MU_NC_INDEX_T: {
      muGrid::Index_t * comp_value{reinterpret_cast<muGrid::Index_t *>(value)};
      std::vector<muGrid::Index_t> comp_value_l(comp_value,
                                                comp_value + this->nelems);
      equal = (std::get<std::vector<muGrid::Index_t>>(this->value) == comp_value_l);
      break;
    }
    case MU_NC_REAL: {
      muGrid::Real * comp_value{reinterpret_cast<muGrid::Real *>(value)};
      std::vector<muGrid::Real> comp_value_d(comp_value,
                                             comp_value + this->nelems);
      equal = (std::get<std::vector<muGrid::Real>>(this->value) == comp_value_d);
      break;
    }
    default:
      throw FileIOError("Unknown data type of the attribute.");
    }
    return equal;
  }

  /* ---------------------------------------------------------------------- */
  bool NetCDFAtt::is_name_initialised() const { return this->name_initialised; }

  /* ---------------------------------------------------------------------- */
  bool NetCDFAtt::is_value_initialised() const {
    return this->value_initialised;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFAtt::update_attribute(const std::string & new_att_name,
                                   const nc_type & new_att_data_type,
                                   const IOSize_t & new_att_nelems,
                                   void * new_att_value) {
    // check if data type is the same, this is not necessarily required but done
    // here for simplicity, if necessary the generalisation should be straight
    // forward.
    if (this->data_type != new_att_data_type) {
      throw FileIOError("It is required to keep the data_type unchanged when "
                        "updating a NetCDFAtt.");
    }

    // update the attribute name
    this->att_name = new_att_name;

    // update the attribute nelems
    this->nelems = new_att_nelems;

    // update the attribute value
    this->register_value(new_att_value);
  }

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::vector<char> & value)
      : NetCDFAtt(att_name, value), is_written{false} {}
  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::string & value)
      : NetCDFAtt(att_name, value), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::vector<muGrid::Int> & value)
      : NetCDFAtt(att_name, value), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::vector<muGrid::Uint> & value)
      : NetCDFAtt(att_name, value), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::vector<muGrid::Index_t> & value)
      : NetCDFAtt(att_name, value), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const std::vector<muGrid::Real> & value)
      : NetCDFAtt(att_name, value), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  NetCDFGlobalAtt::NetCDFGlobalAtt(const std::string & att_name,
                                   const nc_type & att_data_type,
                                   const IOSize_t & att_nelems)
      : NetCDFAtt(att_name, att_data_type, att_nelems), is_written{false} {}

  /* ---------------------------------------------------------------------- */
  const NetCDFGlobalAtt & NetCDFGlobalAttributes::get_attribute(
      const std::string & global_att_name) const {
    for (auto & g_att : this->global_att_vector) {
      if (g_att->get_name() == global_att_name) {
        return *g_att;
      }
    }
    throw FileIOError("The global attribute with name '" + global_att_name +
                      "' was not found. Maybe you forgot to register "
                      "the corresponding NetCDFGlobalAtt?");
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<std::shared_ptr<NetCDFGlobalAtt>>
  NetCDFGlobalAttributes::get_global_attribute_vector() const {
    return this->global_att_vector;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::shared_ptr<NetCDFGlobalAtt>>
  NetCDFGlobalAttributes::set_global_attribute_vector() {
    return this->global_att_vector;
  }

  /* ---------------------------------------------------------------------- */
  std::shared_ptr<NetCDFGlobalAtt> NetCDFGlobalAttributes::set_global_attribute(
      const std::string & global_att_name) {
    for (std::shared_ptr<NetCDFGlobalAtt> g_att : this->global_att_vector) {
      if (g_att->get_name() == global_att_name) {
        return g_att;
      }
    }
    throw FileIOError("The global attribute with name '" + global_att_name +
                      "' was not found. Maybe you forgot to register "
                      "the corresponding NetCDFGlobalAtt?");
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string>
  NetCDFGlobalAttributes::get_global_attribute_names() const {
    std::vector<std::string> global_att_names;
    for (std::shared_ptr<NetCDFGlobalAtt> global_att :
         this->global_att_vector) {
      std::string global_att_name{global_att->get_name()};
      global_att_names.push_back(global_att_name);
    }
    return global_att_names;
  }

  /* ---------------------------------------------------------------------- */
  void
  NetCDFGlobalAttributes::register_attribute(const std::string & g_att_name,
                                             const nc_type & g_att_data_type,
                                             const IOSize_t & g_att_nelems) {
    // register a global attribute only if it is not already registered
    std::vector<std::string> g_att_names{this->get_global_attribute_names()};
    if (std::find(g_att_names.begin(), g_att_names.end(), g_att_name) ==
        g_att_names.end()) {
      // call constructor without attribute value
      this->global_att_vector.push_back(std::make_shared<NetCDFGlobalAtt>(
          g_att_name, g_att_data_type, g_att_nelems));
    }
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFGlobalAttributes::todays_date() const {
    std::time_t t = std::time(nullptr);
    std::tm tm = *std::localtime(&t);
    std::ostringstream date_oss;
    date_oss << std::put_time(&tm, "%d-%m-%Y");
    std::string date = date_oss.str();
    std::string date_unit{" (d-m-Y)"};
    date += date_unit;

    return date;
  }

  /* ---------------------------------------------------------------------- */
  std::string NetCDFGlobalAttributes::time_now() const {
    std::time_t t = std::time(nullptr);
    std::tm tm = *std::localtime(&t);
    std::ostringstream time_oss;
    time_oss << std::put_time(&tm, "%H:%M:%S");
    std::string time = time_oss.str();
    std::string time_unit{" (H:M:S)"};
    time += time_unit;

    return time;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFGlobalAttributes::add_date_and_time(std::string name_prefix) {
    // todays date
    std::string date_name{name_prefix + "_date"};
    this->add_attribute(date_name, this->todays_date());

    // actual time
    std::string time_name{name_prefix + "_time"};
    this->add_attribute(time_name, this->time_now());
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFGlobalAttributes::add_muGrid_version_info() {
    // full muGrid version info
    std::string version_info_name{"muGrid_version_info"};
    std::string version_info_value{muGrid::version::info()};
    this->add_attribute(version_info_name, version_info_value);

    // full muGrid git hash
    std::string git_hash_name{"muGrid_git_hash"};
    std::string git_hash_value{muGrid::version::hash()};
    this->add_attribute(git_hash_name, git_hash_value);

    // muGrid description
    std::string description_name{"muGrid_description"};
    std::string description_value{muGrid::version::description()};
    this->add_attribute(description_name, description_value);

    // muGrid git branch status
    std::string git_branch_status_name{"muGrid_git_branch_is_dirty"};
    std::string git_branch_status_value{muGrid::version::is_dirty() ? "true"
                                                                    : "false"};
    this->add_attribute(git_branch_status_name, git_branch_status_value);
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFGlobalAttributes::check_global_attribute_name(
      const std::string global_att_name) {
    std::vector<std::string> global_att_names{
        this->get_global_attribute_names()};
    if (std::find(global_att_names.begin(), global_att_names.end(),
                  global_att_name) != global_att_names.end()) {
      throw FileIOError(
          "Global attribute names are required to be unique. A NetCDF "
          "GLOBAL attribute with the name '" +
          global_att_name +
          "' already exists. Either delete this global "
          "attribute or use an other name.");
    }
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase::NetCDFVarBase(
      const std::string & var_name, const nc_type & var_data_type,
      const IOSize_t & var_ndims,
      const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
      const muGrid::FieldCollection::ValidityDomain & validity_domain,
      bool hidden)
      : name{var_name}, data_type{var_data_type}, ndims{var_ndims},
        netcdf_dims{netcdf_var_dims}, initialised{true},
        validity_domain{validity_domain}, hidden{hidden} {};

  /* ---------------------------------------------------------------------- */
  const std::string & NetCDFVarBase::get_name() const { return this->name; }

  /* ---------------------------------------------------------------------- */
  const nc_type & NetCDFVarBase::get_data_type() const {
    return this->data_type;
  }

  /* ---------------------------------------------------------------------- */
  const IOSize_t & NetCDFVarBase::get_ndims() const { return this->ndims; }

  /* ---------------------------------------------------------------------- */
  const int & NetCDFVarBase::get_id() const { return this->id; }

  /* ---------------------------------------------------------------------- */
  int & NetCDFVarBase::set_id() { return this->id; }

  /* ---------------------------------------------------------------------- */
  std::vector<int> NetCDFVarBase::get_netcdf_dim_ids() const {
    std::vector<int> netcdf_dim_ids;
    for (auto & dim : this->netcdf_dims) {
      int dim_id{dim->get_id()};
      netcdf_dim_ids.push_back(dim_id);
    }
    return netcdf_dim_ids;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string> NetCDFVarBase::get_netcdf_dim_names() const {
    std::vector<std::string> netcdf_dim_names;
    for (auto & dim : this->netcdf_dims) {
      std::string dim_name{dim->get_name()};
      netcdf_dim_names.push_back(dim_name);
    }
    return netcdf_dim_names;
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<NetCDFAtt> & NetCDFVarBase::get_netcdf_attributes() const {
    return this->netcdf_atts;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<NetCDFAtt> & NetCDFVarBase::set_netcdf_attributes() {
    return this->netcdf_atts;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string> NetCDFVarBase::get_netcdf_attribute_names() const {
    std::vector<std::string> netcdf_att_names;
    for (auto & att : this->netcdf_atts) {
      std::string att_name{att.get_name()};
      netcdf_att_names.push_back(att_name);
    }
    return netcdf_att_names;
  }

  /* ---------------------------------------------------------------------- */
  const muGrid::FieldCollection::ValidityDomain &
  NetCDFVarBase::get_validity_domain() const {
    return this->validity_domain;
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFVarBase::get_nb_local_pixels() const {
    return this->get_field().get_collection().get_pixel_ids().size();
  }

  /* ---------------------------------------------------------------------- */
  namespace {
    //! Register, in `coll`, a host field matching the prototype `proto`
    //! (same name, scalar type, component shape, sub-division tag and unit).
    muGrid::Field & register_mirror_field(muGrid::FieldCollection & coll,
                                          const muGrid::Field & proto) {
      const std::string name{proto.get_name()};
      const Shape_t shape{proto.get_components_shape()};
      const std::string tag{proto.get_sub_division_tag()};
      const muGrid::Unit unit{proto.get_physical_unit()};
      switch (proto.get_type_descriptor()) {
      case muGrid::TypeDescriptor::Real:
        return coll.register_field<muGrid::Real>(name, shape, tag, unit);
      case muGrid::TypeDescriptor::Real32:
        return coll.register_field<muGrid::Real32>(name, shape, tag, unit);
      case muGrid::TypeDescriptor::Complex:
        return coll.register_field<muGrid::Complex>(name, shape, tag, unit);
      case muGrid::TypeDescriptor::Int:
        return coll.register_field<muGrid::Int>(name, shape, tag, unit);
      case muGrid::TypeDescriptor::Uint:
        return coll.register_field<muGrid::Uint>(name, shape, tag, unit);
      case muGrid::TypeDescriptor::Index:
        return coll.register_field<muGrid::Index_t>(name, shape, tag, unit);
      default:
        throw FileIOError(
            "Cannot create a host staging mirror for field '" + name +
            "': unsupported scalar type.");
      }
    }
  }  // namespace

  /* ---------------------------------------------------------------------- */
  bool NetCDFVarBase::needs_mirror() const {
    const muGrid::Field & field{this->get_field()};
    if (!field.is_on_device()) {
      return false;
    }
    if (!this->supports_device_staging()) {
      throw FileIOError(
          "Reading or writing a device-resident state field ('" +
          this->get_name() +
          "') via NetCDF is not supported. Copy the state field to a "
          "host-resident field collection before performing file I/O.");
    }
    // On a unified-memory device the field is dereferenceable by the host and
    // is written/read in place; otherwise a host staging mirror is needed.
    return !field.is_host_accessible();
  }

  /* ---------------------------------------------------------------------- */
  muGrid::Field & NetCDFVarBase::get_host_mirror() const {
    if (this->host_mirror_field == nullptr) {
      const muGrid::Field & device_field{this->get_field()};
      const muGrid::FieldCollection & device_coll{
          device_field.get_collection()};

      // Build a host-resident clone of the collection for the host I/O path
      // (buffer offset, index map, strides). The subsequent deep_copy is the
      // device->host transfer.
      if (auto * gfc = dynamic_cast<const muGrid::GlobalFieldCollection *>(
              &device_coll)) {
        this->host_mirror_collection =
            std::make_unique<muGrid::GlobalFieldCollection>(
                gfc->get_empty_clone(muGrid::Device::cpu()));
      } else if (auto * lfc =
                     dynamic_cast<const muGrid::LocalFieldCollection *>(
                         &device_coll)) {
        this->host_mirror_collection =
            std::make_unique<muGrid::LocalFieldCollection>(
                lfc->get_empty_clone(lfc->get_name(), muGrid::Device::cpu()));
      } else {
        throw FileIOError(
            "Cannot create a host staging mirror: unknown field collection "
            "type.");
      }

      this->host_mirror_field =
          &register_mirror_field(*this->host_mirror_collection, device_field);
    }
    return *this->host_mirror_field;
  }

  /* ---------------------------------------------------------------------- */
  const muGrid::Field & NetCDFVarBase::get_io_field() const {
    if (this->needs_mirror()) {
      return this->get_host_mirror();
    }
    // Host-resident or host-accessible (unified-memory) device field: operate
    // on the field directly, no staging buffer.
    return this->get_field();
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::stage_to_host() const {
    if (this->needs_mirror()) {
      this->get_host_mirror().deep_copy_from(this->get_field());
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::stage_to_device() const {
    if (this->needs_mirror()) {
      // get_field() is const, but the underlying field is mutable (it is held
      // as a non-const reference by the variable); we need write access to
      // push the data that was just read back to the device.
      const_cast<muGrid::Field &>(this->get_field())
          .deep_copy_from(this->get_host_mirror());
    }
  }

  /* ---------------------------------------------------------------------- */
  void * NetCDFVarBase::get_buf() const {
    // For a non-host-accessible device field this resolves to the host staging
    // mirror; otherwise it is the field itself (a host field, or a
    // host-accessible unified-memory device field written/read in place).
    const Field & field{this->get_io_field()};
    // Host-resident fields keep assert_host_memory=true as a safety net. A
    // host-accessible device field (unified memory) is dereferenceable from
    // the CPU, so its raw device pointer may be used directly.
    char * buf_ptr{static_cast<char *>(
        field.get_void_data_ptr(/*assert_host_memory=*/!field.is_on_device()))};

    // Linear pixel offset (in pixels) from the buffer start to the first
    // interior (non-ghost) pixel.
    auto pixel_offsets{field.get_pixels_offset_without_ghosts()};
    auto pixel_strides{field.get_collection().get_pixels_strides(1)};
    Index_t pixel_offset{0};
    for (size_t i = 0; i < pixel_offsets.size(); ++i) {
      pixel_offset += pixel_offsets[i] * pixel_strides[i];
    }
    // Convert to a scalar offset to the first interior element. Consecutive
    // pixels of a component are unit-strided, so the interior of component
    // 0 begins pixel_offset in (the index map's component stride, which
    // equals the buffer pixel count, then jumps between component planes).
    const Index_t byte_offset{
        pixel_offset *
        static_cast<Index_t>(field.get_element_size_in_bytes())};

    return buf_ptr + byte_offset;
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFVarBase::get_bufcount_mpi_global() const {
    Index_t bufcount{this->get_field().get_nb_pixels_without_ghosts() *
                     this->get_field().get_nb_sub_pts() *
                     this->get_field().get_nb_components()};
    return static_cast<IOSize_t>(bufcount);
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFVarBase::get_bufcount_mpi_local() const {
    Index_t bufcount{this->get_field().get_nb_sub_pts() *
                     this->get_field().get_nb_components()};
    return static_cast<IOSize_t>(bufcount);
  }

  /* ---------------------------------------------------------------------- */
  Datatype_t NetCDFVarBase::get_buftype() const {
#ifdef WITH_MPI
    MPI_Datatype data_type{this->nc_type_to_mpi_datatype(this->data_type)};
    return data_type;
#else   // WITH_MPI
    return this->data_type;
#endif  // WITH_MPI
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t> NetCDFVarBase::get_count_global() const {
    std::vector<IOSize_t> counts{};
    for (auto & dim : this->netcdf_dims) {
      std::string base_name{dim->get_base_name()};
      IOSize_t count{0};

      // find the correct count for each dimension from its base_name
      if (base_name == "frame") {
        count = 1;
      } else if (base_name == "history_index") {
        count = 1;
      } else if (base_name == "nx") {
        if (this->get_field().is_global()) {
          count = static_cast<IOSize_t>(
              dynamic_cast<const muGrid::GlobalFieldCollection &>(
                  this->get_field().get_collection())
                  .get_nb_subdomain_grid_pts_without_ghosts()[0]);
        } else {
          throw FileIOError("err_local");
        }
      } else if (base_name == "ny") {
        if (this->get_field().is_global()) {
          count = static_cast<IOSize_t>(
              dynamic_cast<const muGrid::GlobalFieldCollection &>(
                  this->get_field().get_collection())
                  .get_nb_subdomain_grid_pts_without_ghosts()[1]);
        } else {
          throw FileIOError("err_local");
        }
      } else if (base_name == "nz") {
        if (this->get_field().is_global()) {
          count = static_cast<IOSize_t>(
              dynamic_cast<const muGrid::GlobalFieldCollection &>(
                  this->get_field().get_collection())
                  .get_nb_subdomain_grid_pts_without_ghosts()[2]);
        } else {
          throw FileIOError("err_local");
        }
      } else if (base_name == "subpt") {
        count = static_cast<IOSize_t>(this->get_field().get_nb_sub_pts());
      } else if (base_name == "tensor_dim") {
        Shape_t component_shape{this->get_field().get_components_shape()};
        count = static_cast<IOSize_t>(
            component_shape[dim->compute_tensor_dim_index()]);
      } else {
        throw FileIOError(
            "I can not find the number of indices for the dimension '" +
            dim->get_name() + "' with base_name '" + base_name +
            "'. Probably this case is not implemented.");
      }

      counts.push_back(count);
    }
    return counts;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarBase::get_count_local(muGrid::Field & local_pixels) const {
    std::vector<IOSize_t>
        counts{};  // intermediate storage container for counts

    // One entry per pixel: its offset in the file, or the default value
    // for a pixel that is not part of the local collection
    const auto & local_pixels_typed{
        muGrid::TypedField<muGrid::Index_t>::safe_cast(local_pixels)};
    const muGrid::Index_t * local_pixel_offsets{local_pixels_typed.data()};
    const muGrid::Index_t nb_local_pixel_entries{
        local_pixels_typed.get_nb_entries()};
    for (muGrid::Index_t entry{0}; entry < nb_local_pixel_entries; ++entry) {
      const auto & offset{local_pixel_offsets[entry]};
      if (offset != GFC_LOCAL_PIXELS_DEFAULT_VALUE) {
        IOSize_t count{};
        for (auto & dim : this->netcdf_dims) {
          std::string base_name{dim->get_base_name()};
          if (base_name == "frame") {
            count = 1;
          } else if (base_name == "history_index") {
            count = 1;
          } else if (base_name == "pts") {
            count = 1;
          } else if (base_name == "subpt") {
            count = static_cast<IOSize_t>(this->get_field().get_nb_sub_pts());
          } else if (base_name == "tensor_dim") {
            Shape_t component_shape{this->get_field().get_components_shape()};
            count = static_cast<IOSize_t>(
                component_shape[dim->compute_tensor_dim_index()]);
          } else {
            throw FileIOError(
                "I can not find the number of indices for the dimension '" +
                dim->get_name() + "' with base_name '" + base_name +
                "'. Probably this case is not implemented.");
          }

          counts.push_back(count);
        }
      }
    }

    return counts;
  }

  /* ---------------------------------------------------------------------- */
#ifdef WITH_MPI
  MPI_Datatype
  NetCDFVarBase::nc_type_to_mpi_datatype(const nc_type & data_type) {
    MPI_Datatype mpi_type{MPI_DATATYPE_NULL};
    switch (data_type) {
    case NC_CHAR:  // char
      mpi_type = MPI_CHAR;
      break;
    case NC_SHORT:  // muGrid::Int16
      mpi_type = MPI_SHORT;
      break;
    case NC_INT:  // int
      mpi_type = MPI_INT;
      break;
    case NC_FLOAT:  // float
      mpi_type = MPI_FLOAT;
      break;
    case NC_DOUBLE:  // double
      mpi_type = MPI_DOUBLE;
      break;
    case NC_USHORT:  // muGrid::Uint16
      mpi_type = MPI_UNSIGNED_SHORT;
      break;
    case NC_UINT:  // unsigned int
      mpi_type = MPI_UNSIGNED;
      break;
    case NC_INT64:  // muGrid::Index_t
      mpi_type = MPI_LONG_LONG_INT;
      break;
    case NC_UINT64:  // std::uint64_t
      mpi_type = MPI_UNSIGNED_LONG_LONG;
      break;
    default:
      throw FileIOError("The given data_type '" + std::to_string(data_type) +
                        "' can not be associated with a MPI_Datatype. "
                        "Probably this case is not implemented.");
    }

    return mpi_type;
  }

#endif  // WITH_MPI

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::register_id(const int var_id) {
    if (this->id != DEFAULT_NETCDFVAR_ID) {
      throw FileIOError(
          "The variable id is " + std::to_string(this->id) +
          "and hence was already set. You are only allowed to register "
          "unregistered variable IDs.");
    } else {
      this->id = var_id;
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::register_local_field_name(
      const std::string & local_field_name) {
    if (this->validity_domain ==
        muGrid::FieldCollection::ValidityDomain::Local) {
      this->local_field_name = local_field_name;
    } else {
      std::string val{};
      std::ostream & val_os{std::cout};
      std::ostringstream val_ss{};
      val_os << this->validity_domain;
      val_ss << val_os.rdbuf();
      val = val_ss.str();
      throw FileIOError("It is only allowed to register a 'local_field_name'  "
                        "for NetCDFVarBases representing a local field. The "
                        "validity_domain of your field is '" +
                        val + "'.");
    }
  }

  /* ---------------------------------------------------------------------- */
  const std::string & NetCDFVarBase::get_local_field_name() const {
    if (this->validity_domain ==
        muGrid::FieldCollection::ValidityDomain::Local) {
      return this->local_field_name;
    } else {
      std::string val{};
      std::ostream & val_os{std::cout};
      std::ostringstream val_ss{};
      val_os << this->validity_domain;
      val_ss << val_os.rdbuf();
      val = val_ss.str();
      throw FileIOError("It is only allowed to inquire the 'local_field_name' "
                        "for NetCDFVarBases representing a local field. The "
                        "validity_domain of your field is '" +
                        val + "'.");
    }
  }

  /* ---------------------------------------------------------------------- */
  bool NetCDFVarBase::get_hidden_status() const { return this->hidden; }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::register_attribute(const std::string & att_name,
                                         const nc_type & att_data_type,
                                         const IOSize_t & att_nelems) {
    // register a attribute only if it is not already registered
    std::vector<std::string> att_names{this->get_netcdf_attribute_names()};
    if (std::find(att_names.begin(), att_names.end(), att_name) ==
        att_names.end()) {
      NetCDFAtt registered_att(
          att_name, att_data_type,
          att_nelems);  // call constructor without attribute value
      this->netcdf_atts.push_back(registered_att);
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::add_attribute_unit() {
    std::string att_name{"unit"};

    const muGrid::Unit unit{this->get_field().get_physical_unit()};
    std::ostringstream stream("");
    std::ostream & tmp(stream);
    tmp << unit;
    std::string att_val_string{stream.str()};
    std::vector<char> att_val(att_val_string.begin(), att_val_string.end());

    add_attribute(att_name, att_val);
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::add_attribute_local_pixels_field() {
    std::string att_name{"local_pixels_field"};
    std::vector<char> att_val{this->local_field_name.begin(),
                              this->local_field_name.end()};
    add_attribute(att_name, att_val);
  }

  /* ---------------------------------------------------------------------- */
  void * NetCDFVarBase::increment_buf_ptr(
      void * buf_ptr, const IOSize_t & increment_nb_elements) const {
    void * incremented_buf_ptr{nullptr};
    switch (this->data_type) {
    case MU_NC_CHAR:  // MU_NC_CHAR
      incremented_buf_ptr = reinterpret_cast<void *>(
          reinterpret_cast<char *>(buf_ptr) + increment_nb_elements);
      break;
    case MU_NC_INT:  // MU_NC_INT
      incremented_buf_ptr = reinterpret_cast<void *>(
          reinterpret_cast<muGrid::Int *>(buf_ptr) + increment_nb_elements);
      break;
    case MU_NC_UINT:  // MU_NC_UINT
      incremented_buf_ptr = reinterpret_cast<void *>(
          reinterpret_cast<muGrid::Uint *>(buf_ptr) + increment_nb_elements);
      break;
    case MU_NC_INDEX_T:  // MU_NC_INDEX_T
      incremented_buf_ptr = reinterpret_cast<void *>(
          reinterpret_cast<muGrid::Index_t *>(buf_ptr) + increment_nb_elements);
      break;
    case MU_NC_REAL:  // MU_NC_REAL
      incremented_buf_ptr = reinterpret_cast<void *>(
          reinterpret_cast<muGrid::Real *>(buf_ptr) + increment_nb_elements);
      break;
    default:
      throw FileIOError(
          "A pointer increment for the variable data_type '" +
          std::to_string(data_type) +
          "' is not implemented in NetCDFVarBase::increment_buf_ptr().");
    }
    return incremented_buf_ptr;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::consistency_check_global_var() const {
    if (this->validity_domain !=
        muGrid::FieldCollection::ValidityDomain::Global) {
      std::string val{};
      std::ostream & val_os{std::cout};
      std::ostringstream val_ss{};
      val_os << this->validity_domain;
      val_ss << val_os.rdbuf();
      val = val_ss.str();
      throw FileIOError(
          "You call the function NetCDFVarBase::consistency_check_global_var() "
          "on a NetCDFVar with validity domain '" +
          val +
          "' but this function is only valid for variables representing global "
          "fields. Try to use instead "
          "'NetCDFVarBase::consistency_check_local_var()'.");
    }
    const int frame{0};
    size_t start_size{this->get_start_global(frame).size()};
    size_t count_size{this->get_count_global().size()};
    size_t stride_size{this->get_nc_stride().size()};
    size_t imap_size{this->get_nc_imap_global().size()};

    // check the relations between the four vectors, if the relations are not
    // fulfilled there is probably something wrong and there might occure errors
    // during read and write also the code is running.
    if (not(start_size == count_size && start_size == stride_size &&
            start_size == imap_size)) {
      auto start{this->get_start_global(frame)};
      auto count{this->get_count_global()};
      auto stride{this->get_nc_stride()};
      auto imap{this->get_nc_imap_global()};
      std::string err{};
      std::ostream & err_os{std::cout};
      std::ostringstream err_ss{};
      err_os << "The initialised NetCDFVar '" << this->name
             << "' seems to have non consistent properties in "
                "NetCDFVarBase::consistency_check_global_var() with:\nstart:  "
             << start << "\ncount:  " << count << "\nstride: " << stride
             << "\nimap:   " << imap
             << "\nThis is probably a Bug so please inform the programmers.";
      err_ss << err_os.rdbuf();
      err = err_ss.str();
      throw FileIOError(err);
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::consistency_check_local_var(
      muGrid::Field & local_pixels) const {
    if (this->validity_domain !=
        muGrid::FieldCollection::ValidityDomain::Local) {
      std::string val{};
      std::ostream & val_os{std::cout};
      std::ostringstream val_ss{};
      val_os << this->validity_domain;
      val_ss << val_os.rdbuf();
      val = val_ss.str();
      throw FileIOError(
          "You call the function NetCDFVarBase::consistency_check_local_var() "
          "on a NetCDFVar with validity domain '" +
          val +
          "' but this function is only valid for variables representing local "
          "fields. Try to use instead "
          "'NetCDFVarBase::consistency_check_global_var()'.");
    }
    const int frame{0};
    size_t start_size{this->get_start_local(frame, local_pixels).size()};
    size_t count_size{this->get_count_local(local_pixels).size()};
    size_t stride_size{this->get_nc_stride().size()};
    size_t imap_size{this->get_nc_imap_local().size()};

    // A rank with no local pixels (empty in this decomposition) moves no
    // data for this variable, so the start/count vectors are empty and the
    // start/count/stride/imap relation is vacuous. Skip the check: the index
    // map of an empty field carries a spurious extra entry, which is
    // harmless (it is never used -- the I/O loop makes zero, or only
    // zero-size, requests on an empty rank) but would otherwise trip the
    // relation below and break local I/O whenever some ranks are empty.
    if (start_size == 0 && count_size == 0) {
      return;
    }

    // check the relations between the four vectors, if the relations are not
    // fulfilled there is probably something wrong and there might occure errors
    // during read and write also the code is running.
    if (not(start_size % stride_size == 0 && count_size % stride_size == 0 &&
            stride_size == imap_size && start_size == count_size)) {
      auto start{this->get_start_local(frame, local_pixels)};
      auto count{this->get_count_local(local_pixels)};
      auto stride{this->get_nc_stride()};
      auto imap{this->get_nc_imap_local()};

      std::string err{};
      std::ostream & err_os{std::cout};
      std::ostringstream err_ss{};
      err_os << "The initialised NetCDFVar '" << this->name
             << "' seems to have non consistent properties in "
                "NetCDFVarBase::consistency_check_local_var() with:\nstart:  "
             << start << "\ncount:  " << count << "\nstride: " << stride
             << "\nimap:   " << imap
             << "\nThis is probably a Bug so please inform the programmers.";
      err_ss << err_os.rdbuf();
      err = err_ss.str();
      throw FileIOError(err);
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::write(const int netcdf_id, const Index_t & tot_nb_frames,
                            GlobalFieldCollection & GFC_local_pixels,
                            const Index_t & frame_index,
                            [[maybe_unused]] const Communicator & comm) {
    // check if frame is correct and compute positive frame value
    Index_t frame{FileIONetCDF::handle_frame(frame_index, tot_nb_frames)};

    // For device-resident fields, copy the data into the host staging mirror
    // before issuing the (host-based) NetCDF write. No-op for host fields.
    this->stage_to_host();

    int status{};
    if (this->get_validity_domain() ==
        muGrid::FieldCollection::ValidityDomain::Global) {
      /**
       * Write global field with ncmu_put_varm_all
       **/
      status = ncmu_put_varm_unified(
          netcdf_id, this->get_id(), this->get_start_global(frame).data(),
          this->get_count_global().data(), this->get_nc_stride().data(),
          this->get_nc_imap_global().data(), this->get_buf(),
          this->get_bufcount_mpi_global(), this->get_buftype());
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
    } else if (this->get_validity_domain() ==
               muGrid::FieldCollection::ValidityDomain::Local) {
      /**
       * Write local field with ncmu_put_varm_all (one subarray per pixel)
       **/
      IOSize_t ndims{this->get_ndims()};  // number of dimensions
      std::vector<IOSize_t> starts_vec{this->get_start_local(
          frame, GFC_local_pixels.get_field(this->get_local_field_name()))};
      std::vector<IOSize_t> counts_vec{this->get_count_local(
          GFC_local_pixels.get_field(this->get_local_field_name()))};
      size_t num_requests{starts_vec.size() /
                          ndims};  // one subarray request per local pixel

      void * buf_ptr{this->get_buf()};
      std::vector<IODiff_t> stride{this->get_nc_stride()};
      std::vector<IODiff_t> imap{this->get_nc_imap_local()};
      const IOSize_t buf_count{this->get_bufcount_mpi_local()};
      const Datatype_t buf_type{this->get_buftype()};

      // Collective I/O that preserves the field's in-memory layout. Each local
      // pixel is a separate subarray (scattered in the global pixel index
      // space) sharing the same per-pixel buffer count and index map. The index
      // map reconciles the (component, sub-point, pixel) memory layout with the
      // NetCDF variable's dimension order -- it must be applied, which varm_all
      // does but the (single-call, index-map-free) varn_all cannot.
      //
      // Under MPI the transfer is collective, so every rank must issue the same
      // number of calls: each issues the global-maximum pixel count, and ranks
      // with fewer pixels (including empty ones) pad with zero-size requests. In
      // serial comm.max is the identity, so the loop reduces to exactly one
      // (non-collective) call per local pixel and the padding branch is never
      // taken. NB: one collective call per global-maximum pixel count is
      // adequate for the typically small local field collections; a manual pack
      // to NetCDF dimension order plus a single varn_all would scale better at
      // the cost of re-implementing the index map.
      const size_t nb_requests{
          static_cast<size_t>(comm.max(static_cast<Index_t>(num_requests)))};
      const std::vector<IOSize_t> empty_start(ndims, 0);
      const std::vector<IOSize_t> empty_count(ndims, 0);
      for (size_t i = 0; i < nb_requests; i++) {
        if (i < num_requests) {
          std::vector<IOSize_t> starts(starts_vec.begin() + i * ndims,
                                       starts_vec.begin() + (i + 1) * ndims);
          std::vector<IOSize_t> counts(counts_vec.begin() + i * ndims,
                                       counts_vec.begin() + (i + 1) * ndims);
          status = ncmu_put_varm_unified(
              netcdf_id, this->get_id(), starts.data(), counts.data(),
              stride.data(), imap.data(), buf_ptr, buf_count, buf_type);
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          // The values of a pixel are a whole block of pixels apart
          // (structure of arrays), which the index map says; the next
          // pixel is the next value of each block
          buf_ptr = this->increment_buf_ptr(buf_ptr, 1);
        } else {
          // zero-size request: participate in the collective, write nothing
          status = ncmu_put_varm_unified(
              netcdf_id, this->get_id(), empty_start.data(), empty_count.data(),
              stride.data(), imap.data(), buf_ptr, IOSize_t{0}, buf_type);
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
        }
      }
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarBase::read(const int netcdf_id, const Index_t & tot_nb_frames,
                           GlobalFieldCollection & GFC_local_pixels,
                           const Index_t & frame_index,
                           [[maybe_unused]] const Communicator & comm) {
    // check if frame is correct and compute positive frame value
    Index_t frame{FileIONetCDF::handle_frame(frame_index, tot_nb_frames)};

    int status{};
    if (this->get_validity_domain() ==
        muGrid::FieldCollection::ValidityDomain::Global) {
      /**
       * Read global field with ncmu_get_varm_all
       **/
      status = ncmu_get_varm_unified(
          netcdf_id, this->get_id(), this->get_start_global(frame).data(),
          this->get_count_global().data(), this->get_nc_stride().data(),
          this->get_nc_imap_global().data(), this->get_buf(),
          this->get_bufcount_mpi_global(), this->get_buftype());

      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }
    } else if (this->get_validity_domain() ==
               muGrid::FieldCollection::ValidityDomain::Local) {
      /**
       * Read local field with ncmu_get_varm_all (one subarray per pixel)
       **/
      IOSize_t ndims{this->get_ndims()};  // number of dimensions
      std::vector<IOSize_t> starts_vec{this->get_start_local(
          frame, GFC_local_pixels.get_field(this->get_local_field_name()))};
      std::vector<IOSize_t> counts_vec{this->get_count_local(
          GFC_local_pixels.get_field(this->get_local_field_name()))};
      size_t num_requests{starts_vec.size() /
                          ndims};  // one subarray request per local pixel

      void * buf_ptr{this->get_buf()};
      std::vector<IODiff_t> stride{this->get_nc_stride()};
      std::vector<IODiff_t> imap{this->get_nc_imap_local()};
      const IOSize_t buf_count{this->get_bufcount_mpi_local()};
      const Datatype_t buf_type{this->get_buftype()};

      // Collective read mirroring the write path: one varm_all per pixel
      // (applies the index map), with every rank issuing the global-maximum
      // number of calls and shorter/empty ranks padding with zero-size
      // requests. In serial comm.max is the identity, so this reduces to one
      // (non-collective) call per local pixel. See NetCDFVarBase::write() for
      // the full rationale.
      const size_t nb_requests{
          static_cast<size_t>(comm.max(static_cast<Index_t>(num_requests)))};
      const std::vector<IOSize_t> empty_start(ndims, 0);
      const std::vector<IOSize_t> empty_count(ndims, 0);
      for (size_t i = 0; i < nb_requests; i++) {
        if (i < num_requests) {
          std::vector<IOSize_t> starts(starts_vec.begin() + i * ndims,
                                       starts_vec.begin() + (i + 1) * ndims);
          std::vector<IOSize_t> counts(counts_vec.begin() + i * ndims,
                                       counts_vec.begin() + (i + 1) * ndims);
          status = ncmu_get_varm_unified(
              netcdf_id, this->get_id(), starts.data(), counts.data(),
              stride.data(), imap.data(), buf_ptr, buf_count, buf_type);
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
          // The values of a pixel are a whole block of pixels apart
          // (structure of arrays), which the index map says; the next
          // pixel is the next value of each block
          buf_ptr = this->increment_buf_ptr(buf_ptr, 1);
        } else {
          // zero-size request: participate in the collective, read nothing
          status = ncmu_get_varm_unified(
              netcdf_id, this->get_id(), empty_start.data(), empty_count.data(),
              stride.data(), imap.data(), buf_ptr, IOSize_t{0}, buf_type);
          if (status != NC_NOERR) {
            throw FileIOError(ncmu_strerror(status));
          }
        }
      }
    }

    // For device-resident fields, the data was read into the host staging
    // mirror; copy it back to the device. No-op for host fields.
    this->stage_to_device();
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase::DimensionStartValue
  NetCDFVarBase::get_dimension_start_value(const std::string & base_name,
                                           const Index_t & frame) const {
    DimensionStartValue result;

    if (base_name == "frame") {
      result.value = static_cast<IOSize_t>(frame);
      result.found = true;
    } else if (base_name == "nx") {
      if (this->get_field().is_global()) {
        result.value = static_cast<IOSize_t>(
            dynamic_cast<const muGrid::GlobalFieldCollection &>(
                this->get_field().get_collection())
                .get_subdomain_locations_without_ghosts()[0]);
        result.found = true;
      }
    } else if (base_name == "ny") {
      if (this->get_field().is_global()) {
        result.value = static_cast<IOSize_t>(
            dynamic_cast<const muGrid::GlobalFieldCollection &>(
                this->get_field().get_collection())
                .get_subdomain_locations_without_ghosts()[1]);
        result.found = true;
      }
    } else if (base_name == "nz") {
      if (this->get_field().is_global()) {
        result.value = static_cast<IOSize_t>(
            dynamic_cast<const muGrid::GlobalFieldCollection &>(
                this->get_field().get_collection())
                .get_subdomain_locations_without_ghosts()[2]);
        result.found = true;
      }
    } else if (base_name == "subpt" || base_name == "tensor_dim") {
      result.value = 0;
      result.found = true;
    }

    return result;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarBase::compute_start_vector_global(const Index_t & frame) const {
    if (frame < 0) {
      throw FileIOError(
          "Only positive frame values are allowed in "
          "'NetCDFVarBase::compute_start_vector_global()'. You gave in the "
          "value frame = " +
          std::to_string(frame));
    }

    std::vector<IOSize_t> starts{};

    const std::string err_local{
        "A local grid should not have a grid dimensions in x-, y-, and "
        "z-direction, it should be a flattend array. Therefore no dimension "
        "should be named 'n*_grid'."};

    for (auto & dim : this->netcdf_dims) {
      std::string base_name{dim->get_base_name()};

      DimensionStartValue dim_start{get_dimension_start_value(base_name, frame)};

      if (dim_start.found) {
        starts.push_back(dim_start.value);
      } else if (base_name.find("_grid") != std::string::npos) {
        // Dimension names ending with "_grid" are spatial dimensions
        throw FileIOError(err_local);
      } else {
        throw FileIOError("I can not find a start offset for the dimension '" +
                          dim->get_name() + "' with base_name '" + base_name +
                          "'. Probably this case is not implemented.");
      }
    }

    return starts;
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarField::NetCDFVarField(
      const std::string & var_name, const nc_type & var_data_type,
      const IOSize_t & var_ndims,
      const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
      muGrid::Field & var_field, bool hidden)
      : NetCDFVarBase(var_name, var_data_type, var_ndims, netcdf_var_dims,
                      var_field.get_collection().get_domain(), hidden),
        field{var_field} {}

  /* ---------------------------------------------------------------------- */
  const muGrid::Field & NetCDFVarField::get_field() const {
    return this->field;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarField::get_start_global(const Index_t & frame) const {
    return this->compute_start_vector_global(frame);
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarField::get_start_local(const Index_t & frame,
                                  muGrid::Field & local_pixels) const {
    if (frame < 0) {
      throw FileIOError(
          "Only positive frame values are allowed in "
          "'NetCDFVarBase::get_start_local()'. You gave in the value frame = " +
          std::to_string(frame));
    }

    std::vector<IOSize_t>
        starts{};  // intermediate storage container for starts
    // One entry per pixel: its offset in the file, or the default value
    // for a pixel that is not part of the local collection
    const auto & local_pixels_typed{
        muGrid::TypedField<muGrid::Index_t>::safe_cast(local_pixels)};
    const muGrid::Index_t * local_pixel_offsets{local_pixels_typed.data()};
    const muGrid::Index_t nb_local_pixel_entries{
        local_pixels_typed.get_nb_entries()};
    for (muGrid::Index_t entry{0}; entry < nb_local_pixel_entries; ++entry) {
      const auto & offset{local_pixel_offsets[entry]};
      if (offset != GFC_LOCAL_PIXELS_DEFAULT_VALUE) {
        IOSize_t start{};
        for (auto & dim : this->netcdf_dims) {
          std::string base_name{dim->get_base_name()};
          if (base_name == "frame") {
            start = static_cast<IOSize_t>(frame);
          } else if (base_name == "pts") {
            start = offset;
          } else if (base_name == "subpt") {
            start = 0;
          } else if (base_name == "tensor_dim") {
            start = 0;
          } else {
            throw FileIOError(
                "I can not find a start offset for the dimension '" +
                dim->get_name() + "' with base_name '" + base_name +
                "'. Probably this case is not implemented.");
          }

          starts.push_back(start);
        }
      }
    }
    return starts;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarField::get_nc_stride() const {
    std::vector<IODiff_t> strides{};
    std::vector<Index_t> s{this->get_field().get_pixels_shape()};
    for (auto & dim : this->netcdf_dims) {
      std::string base_name{dim->get_base_name()};
      IODiff_t stride{0};

      // find the correct stride for each dimension from its base_name
      if (base_name == "frame") {
        stride = 1;
      } else if (base_name == "nx") {
        stride = 1;
      } else if (base_name == "ny") {
        stride = 1;
      } else if (base_name == "nz") {
        stride = 1;
      } else if (base_name == "pts") {
        stride = 1;
      } else if (base_name == "subpt") {
        stride = 1;
      } else if (base_name == "tensor_dim") {
        stride = 1;
      } else {
        throw FileIOError(
            "I can not find the correct stride for the dimension '" +
            dim->get_name() + "' with base_name '" + base_name +
            "'. Probably this case is not implemented.");
      }

      strides.push_back(stride);
    }
    return strides;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarField::get_nc_imap_global() const {
    // construct imap from field strides. The strides describe the in-memory
    // layout and must therefore be taken from the field that actually backs
    // the I/O buffer (the host staging mirror for device-resident fields).
    const muGrid::Field & field{this->get_io_field()};
    IterUnit iter_type{muGrid::IterUnit::SubPt};
    if (field.get_nb_components() == 1) {
      iter_type = muGrid::IterUnit::Pixel;
    }
    std::vector<IODiff_t> imap_strides{
        field.get_nb_pixels_without_ghosts() *
        field.get_nb_dof_per_pixel()};  // imap of frame (nb_dofs)
    auto strides_wrong_type{field.get_strides(iter_type)};
    std::vector<IODiff_t> strides(strides_wrong_type.begin(),
                                  strides_wrong_type.end());
    imap_strides.insert(imap_strides.end(), strides.begin(), strides.end());

    // if frame is not a dimension of the variable I have to cut off the
    // redundant parts
    std::vector<std::string> names{get_netcdf_dim_names()};
    if (std::find(names.begin(), names.end(), "frame") == names.end()) {
      // erase the first N entries
      int N = imap_strides.size() - get_ndims();
      std::vector<decltype(imap_strides)::value_type>(imap_strides.begin() + N,
                                                      imap_strides.end())
          .swap(imap_strides);
    }
    return imap_strides;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarField::get_nc_imap_local() const {
    // construc imap from field strides. The strides describe the in-memory
    // layout and must therefore be taken from the field that actually backs
    // the I/O buffer (the host staging mirror for device-resident fields).
    const muGrid::Field & field{this->get_io_field()};
    IterUnit iter_type{muGrid::IterUnit::SubPt};
    if (field.get_nb_components() == 1) {
      iter_type = muGrid::IterUnit::Pixel;
    }
    std::vector<IODiff_t> imap_strides{
        field.get_nb_pixels_without_ghosts() *
        field.get_nb_dof_per_pixel()};  // imap of frame (nb_pix*nb_dofs)
    auto strides_wrong_type{field.get_strides(iter_type)};
    std::vector<IODiff_t> strides{strides_wrong_type.begin(),
                                  strides_wrong_type.end()};
    imap_strides.insert(imap_strides.end(), strides.begin(), strides.end());

    // if frame is not a dimension of the variable I have to cut off the
    // redundant parts
    std::vector<std::string> names{get_netcdf_dim_names()};
    if (std::find(names.begin(), names.end(), "frame") == names.end()) {
      // erase the first N entries
      size_t N{imap_strides.size() - get_ndims()};
      std::vector<decltype(imap_strides)::value_type>{imap_strides.begin() + N,
                                                      imap_strides.end()}
          .swap(imap_strides);
    }
    return imap_strides;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarField::write(const int netcdf_id, const Index_t & tot_nb_frames,
                             GlobalFieldCollection & GFC_local_pixels,
                             const Index_t & frame_index,
                             const Communicator & comm) {
    NetCDFVarBase::write(netcdf_id, tot_nb_frames, GFC_local_pixels,
                         frame_index, comm);
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarField::read(const int netcdf_id, const Index_t & tot_nb_frames,
                            GlobalFieldCollection & GFC_local_pixels,
                            const Index_t & frame_index,
                            const Communicator & comm) {
    NetCDFVarBase::read(netcdf_id, tot_nb_frames, GFC_local_pixels,
                        frame_index, comm);
  }

  /* ---------------------------------------------------------------------- */
  namespace {
    //! size in bytes of one element of a NetCDF external data type
    IOSize_t nc_type_element_size(const nc_type & data_type) {
      switch (data_type) {
      case NC_CHAR:
      case NC_BYTE:
        return 1;
      case NC_SHORT:
      case NC_USHORT:
        return 2;
      case NC_INT:
      case NC_UINT:
      case NC_FLOAT:
        return 4;
      case NC_DOUBLE:
      case NC_INT64:
      case NC_UINT64:
        return 8;
      default:
        throw FileIOError("Unsupported NetCDF data type '" +
                          std::to_string(data_type) +
                          "' for a per-frame variable.");
      }
    }

    //! one element holding `value`, as raw bytes
    template <typename T>
    std::vector<char> element_bytes(const T & value) {
      const char * ptr{reinterpret_cast<const char *>(&value)};
      return std::vector<char>(ptr, ptr + sizeof(T));
    }

    //! NetCDF's default fill value for a data type, as raw bytes
    std::vector<char> default_fill_value(const nc_type & data_type) {
      switch (data_type) {
      case NC_CHAR:
        return element_bytes(static_cast<char>(NC_FILL_CHAR));
      case NC_BYTE:
        return element_bytes(static_cast<signed char>(NC_FILL_BYTE));
      case NC_SHORT:
        return element_bytes(static_cast<std::int16_t>(NC_FILL_SHORT));
      case NC_USHORT:
        return element_bytes(static_cast<std::uint16_t>(NC_FILL_USHORT));
      case NC_INT:
        return element_bytes(static_cast<std::int32_t>(NC_FILL_INT));
      case NC_UINT:
        return element_bytes(static_cast<std::uint32_t>(NC_FILL_UINT));
      case NC_FLOAT:
        return element_bytes(static_cast<float>(NC_FILL_FLOAT));
      case NC_DOUBLE:
        return element_bytes(static_cast<double>(NC_FILL_DOUBLE));
      case NC_INT64:
        return element_bytes(static_cast<std::int64_t>(NC_FILL_INT64));
      case NC_UINT64:
        return element_bytes(static_cast<std::uint64_t>(NC_FILL_UINT64));
      default:
        throw FileIOError("Unsupported NetCDF data type '" +
                          std::to_string(data_type) +
                          "' for a per-frame variable.");
      }
    }
  }  // namespace

  /* ---------------------------------------------------------------------- */
  NetCDFVarFrameData::NetCDFVarFrameData(
      const std::string & var_name, const nc_type & var_data_type,
      const IOSize_t & var_ndims,
      const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
      const std::vector<IOSize_t> & component_shape)
      : NetCDFVarBase(var_name, var_data_type, var_ndims, netcdf_var_dims,
                      muGrid::FieldCollection::ValidityDomain::Global,
                      /*hidden=*/false),
        component_shape{component_shape},
        element_size{nc_type_element_size(var_data_type)} {
    // netcdf_var_dims must be {frame, component_shape...}
    if (netcdf_var_dims.size() != component_shape.size() + 1) {
      throw FileIOError(
          "A per-frame variable must have exactly one more dimension (the "
          "frame dimension) than its component shape.");
    }
    IOSize_t nb_elements{1};
    for (auto & n : component_shape) {
      nb_elements *= n;
    }
    this->buffer.assign(static_cast<size_t>(nb_elements) * this->element_size,
                        char{0});
  }

  /* ---------------------------------------------------------------------- */
  const muGrid::Field & NetCDFVarFrameData::get_field() const {
    throw FileIOError(
        "The per-frame variable '" + this->name +
        "' is not backed by a muGrid::Field; get_field() must not be called.");
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarFrameData::get_start_global(const Index_t & frame) const {
    if (frame < 0) {
      throw FileIOError(
          "Only positive frame values are allowed in "
          "'NetCDFVarFrameData::get_start_global()'. You gave frame = " +
          std::to_string(frame));
    }
    std::vector<IOSize_t> start(this->get_ndims(), IOSize_t{0});
    start[0] = static_cast<IOSize_t>(frame);  // frame is the first dimension
    return start;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t> NetCDFVarFrameData::get_start_local(
      const Index_t & /*frame*/, muGrid::Field & /*local_pixels*/) const {
    throw FileIOError("A per-frame variable is not a local (decomposed) "
                      "variable; get_start_local() must not be called.");
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t> NetCDFVarFrameData::get_count_global() const {
    std::vector<IOSize_t> count{};
    count.reserve(this->get_ndims());
    count.push_back(1);  // one frame
    for (auto & n : this->component_shape) {
      count.push_back(n);
    }
    return count;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarFrameData::get_nc_stride() const {
    return std::vector<IODiff_t>(this->get_ndims(), IODiff_t{1});
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarFrameData::get_nc_imap_global() const {
    // Row-major in-memory strides of the contiguous buffer, one entry per
    // NetCDF dimension {frame, component_shape...}. The frame stride is the
    // total number of elements per frame (irrelevant since count[frame]==1).
    const size_t ndim{this->component_shape.size()};
    std::vector<IODiff_t> imap(ndim + 1, IODiff_t{1});
    IODiff_t stride{1};
    for (size_t i{ndim}; i-- > 0;) {
      imap[i + 1] = stride;
      stride *= static_cast<IODiff_t>(this->component_shape[i]);
    }
    imap[0] = stride;  // elements per frame
    return imap;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarFrameData::get_nc_imap_local() const {
    throw FileIOError("A per-frame variable is not a local (decomposed) "
                      "variable; get_nc_imap_local() must not be called.");
  }

  /* ---------------------------------------------------------------------- */
  void * NetCDFVarFrameData::get_buf() const {
    return static_cast<void *>(this->buffer.data());
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFVarFrameData::get_bufcount_mpi_global() const {
    IOSize_t nb_elements{1};
    for (auto & n : this->component_shape) {
      nb_elements *= n;
    }
    return nb_elements;
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<IOSize_t> & NetCDFVarFrameData::get_component_shape() const {
    return this->component_shape;
  }

  /* ---------------------------------------------------------------------- */
  IOSize_t NetCDFVarFrameData::get_element_size() const {
    return this->element_size;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarFrameData::set_fill_value(const void * value) {
    if (value == nullptr) {
      this->fill_value = default_fill_value(this->get_data_type());
    } else {
      const char * ptr{static_cast<const char *>(value)};
      this->fill_value.assign(ptr, ptr + this->element_size);
    }
  }

  /* ---------------------------------------------------------------------- */
  bool NetCDFVarFrameData::has_fill_value() const {
    return !this->fill_value.empty();
  }

  /* ---------------------------------------------------------------------- */
  const void * NetCDFVarFrameData::get_fill_value() const {
    return this->has_fill_value() ? this->fill_value.data() : nullptr;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarFrameData::fill_buffer() {
    if (!this->has_fill_value()) {
      throw FileIOError("The per-frame variable '" + this->name +
                        "' has no fill value, so it cannot be marked missing.");
    }
    for (size_t i{0}; i < this->buffer.size(); i += this->element_size) {
      std::copy(this->fill_value.begin(), this->fill_value.end(),
                this->buffer.begin() + i);
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarFrameData::write(const int netcdf_id,
                                 const Index_t & tot_nb_frames,
                                 GlobalFieldCollection & /*GFC_local_pixels*/,
                                 const Index_t & frame_index,
                                 const Communicator & comm) {
    Index_t frame{FileIONetCDF::handle_frame(frame_index, tot_nb_frames)};

    // The value is replicated on every rank. To avoid several ranks writing
    // the same region collectively (overlapping writes), only rank 0 writes
    // the data; the other ranks issue a zero-size request so that they still
    // participate in the collective call. In serial there is a single rank 0,
    // so the full block is written.
    std::vector<IOSize_t> start{this->get_start_global(frame)};
    std::vector<IOSize_t> count{this->get_count_global()};
    IOSize_t bufcount{this->get_bufcount_mpi_global()};
    if (comm.rank() != 0) {
      std::fill(count.begin(), count.end(), IOSize_t{0});
      bufcount = 0;
    }

    int status{ncmu_put_varm_unified(
        netcdf_id, this->get_id(), start.data(), count.data(),
        this->get_nc_stride().data(), this->get_nc_imap_global().data(),
        this->get_buf(), bufcount, this->get_buftype())};
    if (status != NC_NOERR) {
      throw FileIOError(ncmu_strerror(status));
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarFrameData::read(const int netcdf_id,
                                const Index_t & tot_nb_frames,
                                GlobalFieldCollection & /*GFC_local_pixels*/,
                                const Index_t & frame_index,
                                const Communicator & /*comm*/) {
    Index_t frame{FileIONetCDF::handle_frame(frame_index, tot_nb_frames)};

    // The quantity is replicated, so every rank reads the full block.
    int status{ncmu_get_varm_unified(
        netcdf_id, this->get_id(), this->get_start_global(frame).data(),
        this->get_count_global().data(), this->get_nc_stride().data(),
        this->get_nc_imap_global().data(), this->get_buf(),
        this->get_bufcount_mpi_global(), this->get_buftype())};
    if (status != NC_NOERR) {
      throw FileIOError(ncmu_strerror(status));
    }
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarStateField::NetCDFVarStateField(
      const std::string & var_name, const nc_type & var_data_type,
      const IOSize_t & var_ndims,
      const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
      muGrid::StateField & var_state_field)
      : NetCDFVarBase(var_name, var_data_type, var_ndims, netcdf_var_dims,
                      var_state_field.get_collection().get_domain(), false),
        state_field{var_state_field} {}

  /* ---------------------------------------------------------------------- */
  const muGrid::Field & NetCDFVarStateField::get_field() const {
    if (this->state_field_index == 0) {
      return this->state_field.current();
    } else {
      return this->state_field.old(this->state_field_index);
    }
  }

  /* ---------------------------------------------------------------------- */
  size_t NetCDFVarStateField::get_nb_fields() const {
    return static_cast<size_t>(this->state_field.get_nb_memory() + 1);
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase::DimensionStartValue
  NetCDFVarStateField::get_dimension_start_value(const std::string & base_name,
                                                 const Index_t & frame) const {
    // First check for state-field-specific dimensions
    if (base_name == "history_index") {
      return {true, static_cast<IOSize_t>(this->state_field_index)};
    }

    // Fall back to base implementation for all other dimensions
    return NetCDFVarBase::get_dimension_start_value(base_name, frame);
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarStateField::get_start_global(const Index_t & frame) const {
    return this->compute_start_vector_global(frame);
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IOSize_t>
  NetCDFVarStateField::get_start_local(const Index_t & frame,
                                       muGrid::Field & local_pixels) const {
    if (frame < 0) {
      throw FileIOError("Only positive frame values are allowed in "
                        "'NetCDFVarStateField::get_start_local()'. You gave in "
                        "the value frame = " +
                        std::to_string(frame));
    }

    std::vector<IOSize_t>
        starts{};  // intermediate storage container for starts
    // One entry per pixel: its offset in the file, or the default value
    // for a pixel that is not part of the local collection
    const auto & local_pixels_typed{
        muGrid::TypedField<muGrid::Index_t>::safe_cast(local_pixels)};
    const muGrid::Index_t * local_pixel_offsets{local_pixels_typed.data()};
    const muGrid::Index_t nb_local_pixel_entries{
        local_pixels_typed.get_nb_entries()};
    for (muGrid::Index_t entry{0}; entry < nb_local_pixel_entries; ++entry) {
      const auto & offset{local_pixel_offsets[entry]};
      if (offset != GFC_LOCAL_PIXELS_DEFAULT_VALUE) {
        IOSize_t start{};
        for (auto & dim : this->netcdf_dims) {
          std::string base_name{dim->get_base_name()};
          if (base_name == "frame") {
            start = static_cast<IOSize_t>(frame);
          } else if (base_name == "history_index") {
            start = static_cast<IOSize_t>(this->state_field_index);
          } else if (base_name == "pts") {
            start = offset;
          } else if (base_name == "subpt") {
            start = 0;
          } else if (base_name == "tensor_dim") {
            start = 0;
          } else {
            throw FileIOError(
                "I can not find a start offset for the dimension '" +
                dim->get_name() + "' with base_name '" + base_name +
                "'. Probably this case is not implemented in "
                "'NetCDFVarStateField::get_start_local()'.");
          }

          starts.push_back(start);
        }
      }
    }
    return starts;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarStateField::get_nc_stride() const {
    std::vector<IODiff_t> strides{};
    std::vector<Index_t> s{this->get_field().get_pixels_shape()};
    for (auto & dim : this->netcdf_dims) {
      std::string base_name{dim->get_base_name()};
      IODiff_t stride{0};

      // find the correct stride for each dimension from its base_name
      if (base_name == "frame") {
        stride = 1;
      } else if (base_name == "history_index") {
        stride = static_cast<IODiff_t>(state_field.get_nb_memory() + 1);
      } else if (base_name == "nx") {
        stride = 1;
      } else if (base_name == "ny") {
        stride = 1;
      } else if (base_name == "nz") {
        stride = 1;
      } else if (base_name == "pts") {
        stride = 1;
      } else if (base_name == "subpt") {
        stride = 1;
      } else if (base_name == "tensor_dim") {
        stride = 1;
      } else {
        throw FileIOError(
            "I can not find the correct stride for the dimension '" +
            dim->get_name() + "' with base_name '" + base_name +
            "'. Probably this case is not implemented in "
            "'NetCDFVarStateField::get_nc_stride()'.");
      }

      strides.push_back(stride);
    }
    return strides;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarStateField::get_nc_imap_global() const {
    // construc imap from field strides
    IterUnit iter_type{muGrid::IterUnit::SubPt};
    if (this->get_field().get_nb_components() == 1) {
      iter_type = muGrid::IterUnit::Pixel;
    }

    IODiff_t nb_history{
        static_cast<IODiff_t>(this->state_field.get_nb_memory() + 1)};
    std::vector<IODiff_t> imap_strides{
        this->get_field().get_nb_pixels_without_ghosts() *
        this->get_field().get_nb_dof_per_pixel() *
        nb_history};  // imap of frame (nb_dofs * (nb_memory +1))
    imap_strides.push_back(imap_strides[0] /
                           nb_history);  // imap of history (nb_dofs)
    auto strides_wrong_type{this->get_field().get_strides(iter_type)};
    std::vector<IODiff_t> strides(strides_wrong_type.begin(),
                                  strides_wrong_type.end());
    imap_strides.insert(imap_strides.end(), strides.begin(), strides.end());

    // if frame is not a dimension of the variable I have to cut off the
    // redundant parts
    std::vector<std::string> names{get_netcdf_dim_names()};
    if (std::find(names.begin(), names.end(), "frame") == names.end()) {
      // erase the first N entries
      int N = imap_strides.size() - get_ndims();
      std::vector<decltype(imap_strides)::value_type>(imap_strides.begin() + N,
                                                      imap_strides.end())
          .swap(imap_strides);
    }
    return imap_strides;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<IODiff_t> NetCDFVarStateField::get_nc_imap_local() const {
    // construc imap from field strides
    IterUnit iter_type{muGrid::IterUnit::SubPt};
    if (this->get_field().get_nb_components() == 1) {
      iter_type = muGrid::IterUnit::Pixel;
    }

    IODiff_t nb_history{
        static_cast<IODiff_t>(this->state_field.get_nb_memory() + 1)};
    std::vector<IODiff_t> imap_strides{
        this->get_field().get_nb_pixels_without_ghosts() *
        this->get_field()
            .get_nb_dof_per_pixel()};  // imap of frame
                                       // (nb_pix*nb_dofs*nb_history)
    imap_strides.push_back(imap_strides[0] /
                           nb_history);  // imap of history (nb_pix*nb_dofs)
    auto strides_wrong_type{this->get_field().get_strides(iter_type)};
    std::vector<IODiff_t> strides{strides_wrong_type.begin(),
                                  strides_wrong_type.end()};
    imap_strides.insert(imap_strides.end(), strides.begin(), strides.end());

    // if frame is not a dimension of the variable I have to cut off the
    // redundant parts
    std::vector<std::string> names{get_netcdf_dim_names()};
    if (std::find(names.begin(), names.end(), "frame") == names.end()) {
      // erase the first N entries
      size_t N{imap_strides.size() - get_ndims()};
      std::vector<decltype(imap_strides)::value_type>{imap_strides.begin() + N,
                                                      imap_strides.end()}
          .swap(imap_strides);
    }
    return imap_strides;
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarStateField::write(const int netcdf_id,
                                  const Index_t & tot_nb_frames,
                                  GlobalFieldCollection & GFC_local_pixels,
                                  const Index_t & frame_index,
                                  const Communicator & comm) {
    for (size_t new_state_field_index = 0;
         new_state_field_index < this->get_nb_fields();
         new_state_field_index++) {
      // bring the state_field into the right state (set the state_field_index)
      this->state_field_index = new_state_field_index;
      NetCDFVarBase::write(netcdf_id, tot_nb_frames, GFC_local_pixels,
                           frame_index, comm);
    }
  }

  /* ---------------------------------------------------------------------- */
  void NetCDFVarStateField::read(const int netcdf_id,
                                 const Index_t & tot_nb_frames,
                                 GlobalFieldCollection & GFC_local_pixels,
                                 const Index_t & frame_index,
                                 const Communicator & comm) {
    for (size_t new_state_field_index = 0;
         new_state_field_index < this->get_nb_fields();
         new_state_field_index++) {
      // bring the state_field into the right state (set the state_field_index)
      this->state_field_index = new_state_field_index;
      NetCDFVarBase::read(netcdf_id, tot_nb_frames, GFC_local_pixels,
                          frame_index, comm);
    }
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVariables &
  NetCDFVariables::operator+=(std::shared_ptr<NetCDFVarBase> & rhs) {
    this->var_vector.push_back(rhs);
    return *this;
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase & NetCDFVariables::add_field_var(
      muGrid::Field & var_field,
      const std::vector<std::shared_ptr<NetCDFDim>> & var_dims, bool hidden) {
    std::string var_name{var_field.get_name()};
    nc_type var_data_type{descriptor_to_nc_type(var_field.get_type_descriptor())};
    IOSize_t var_ndims{static_cast<IOSize_t>(var_dims.size())};

    this->var_vector.push_back(std::make_shared<NetCDFVarField>(
        var_name, var_data_type, var_ndims, var_dims, var_field, hidden));

    return *this->var_vector.back();
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase & NetCDFVariables::add_state_field_var(
      muGrid::StateField & var_state_field,
      const std::vector<std::shared_ptr<NetCDFDim>> & var_dims) {
    std::string var_name{var_state_field.get_unique_prefix()};
    nc_type var_data_type{descriptor_to_nc_type(var_state_field.get_type_descriptor())};
    IOSize_t var_ndims{static_cast<IOSize_t>(var_dims.size())};

    this->var_vector.push_back(std::make_shared<NetCDFVarStateField>(
        var_name, var_data_type, var_ndims, var_dims, var_state_field));

    return *this->var_vector.back();
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarFrameData & NetCDFVariables::add_frame_var(
      const std::string & var_name, const nc_type & var_data_type,
      const std::vector<IOSize_t> & component_shape,
      const std::vector<std::shared_ptr<NetCDFDim>> & var_dims) {
    IOSize_t var_ndims{static_cast<IOSize_t>(var_dims.size())};

    auto var{std::make_shared<NetCDFVarFrameData>(
        var_name, var_data_type, var_ndims, var_dims, component_shape)};
    this->var_vector.push_back(var);

    return *var;
  }

  /* ---------------------------------------------------------------------- */
  const std::vector<std::shared_ptr<NetCDFVarBase>> &
  NetCDFVariables::get_var_vector() const {
    return this->var_vector;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::shared_ptr<NetCDFVarBase>> &
  NetCDFVariables::set_var_vector() {
    return this->var_vector;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string> NetCDFVariables::get_names() const {
    std::vector<std::string> names;
    for (auto & var : this->var_vector) {
      if (!var->get_hidden_status()) {
        names.push_back(var->get_name());
      }
    }
    return names;
  }

  /* ---------------------------------------------------------------------- */
  std::vector<std::string> NetCDFVariables::get_hidden_names() const {
    std::vector<std::string> names;
    for (auto & var : this->var_vector) {
      if (var->get_hidden_status()) {
        names.push_back(var->get_name());
      }
    }
    return names;
  }

  /* ---------------------------------------------------------------------- */
  const NetCDFVarBase &
  NetCDFVariables::get_variable(const std::string & var_name) const {
    for (auto & var : this->var_vector) {
      if (var->get_name() == var_name) {
        return *var;
      }
    }
    throw FileIOError("The variable with name '" + var_name +
                      "' was not found. Maybe you forgot to register "
                      "the corresponding FieldCollection?");
  }

  /* ---------------------------------------------------------------------- */
  NetCDFVarBase & NetCDFVariables::get_variable(const std::string & var_name) {
    for (auto & var : this->var_vector) {
      if (var->get_name() == var_name) {
        return *var;
      }
    }
    throw FileIOError("The variable with name '" + var_name +
                      "' was not found. Maybe you forgot to register "
                      "the corresponding FieldCollection?");
  }

}  // namespace muGrid
