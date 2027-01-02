/**
 * @file   dataset_netcdf.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   01 Jan 2027
 *
 * @brief  Dataset in a NetCDF file, through PnetCDF or serial NetCDF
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
#include "mpi/mpi_environment.hh"

#ifdef WITH_MPI
#include <pnetcdf.h>
#define NCMU(function) ncmpi_##function
#else
#include <netcdf.h>
#define NCMU(function) nc_##function
#endif

#include <cstring>
#include <map>
#include <numeric>

namespace muGrid {
  namespace dataset {
    namespace {

#ifdef WITH_MPI
      using Size_t = MPI_Offset;
#else
      using Size_t = size_t;
#endif

      //! Raise the error that a library call reported, if any
      void check(int status, const std::string & what) {
        if (status != NC_NOERR) {
          throw FileIOError(what + ": " + NCMU(strerror)(status));
        }
      }

      nc_type nc_type_of(DataType type) {
        static const nc_type types[]{NC_UBYTE, NC_SHORT,  NC_USHORT,
                                     NC_INT,   NC_UINT,   NC_INT64,
                                     NC_UINT64, NC_FLOAT, NC_DOUBLE};
        return types[static_cast<int>(type)];
      }

      DataType data_type_of(nc_type type, const std::string & name) {
        for (auto candidate :
             {DataType::Uint8, DataType::Int16, DataType::Uint16,
              DataType::Int32, DataType::Uint32, DataType::Int64,
              DataType::Uint64, DataType::Float32, DataType::Float64}) {
          if (nc_type_of(candidate) == type) {
            return candidate;
          }
        }
        throw FileIOError("Variable '" + name +
                          "' has a type that µGrid does not read (NetCDF "
                          "type " + std::to_string(type) + ").");
      }

#ifdef WITH_MPI
      MPI_Datatype mpi_type_of(DataType type) {
        static const MPI_Datatype types[]{
            MPI_UNSIGNED_CHAR, MPI_SHORT,     MPI_UNSIGNED_SHORT,
            MPI_INT,           MPI_UNSIGNED,  MPI_LONG_LONG,
            MPI_UNSIGNED_LONG_LONG, MPI_FLOAT, MPI_DOUBLE};
        return types[static_cast<int>(type)];
      }
#else
      //! Serial NetCDF converts between the type in memory and the one in
      //! the file only through the call named after the type in memory
      template <bool Put, class Pointer>
      int vara(int ncid, int varid, const Size_t * start, const Size_t * count,
               Pointer data, DataType type) {
#define MUGRID_VARA(nc_name, c_type)                                         \
  return Put ? nc_put_vara_##nc_name(ncid, varid, start, count,              \
                                     static_cast<const c_type *>(data))      \
             : nc_get_vara_##nc_name(                                        \
                   ncid, varid, start, count,                                \
                   const_cast<c_type *>(static_cast<const c_type *>(data)));
        switch (type) {
        case DataType::Uint8:
          MUGRID_VARA(uchar, unsigned char)
        case DataType::Int16:
          MUGRID_VARA(short, short)  // NOLINT
        case DataType::Uint16:
          MUGRID_VARA(ushort, unsigned short)  // NOLINT
        case DataType::Int32:
          MUGRID_VARA(int, int)
        case DataType::Uint32:
          MUGRID_VARA(uint, unsigned int)
        case DataType::Int64:
          MUGRID_VARA(longlong, long long)  // NOLINT
        case DataType::Uint64:
          MUGRID_VARA(ulonglong, unsigned long long)  // NOLINT
        case DataType::Float32:
          MUGRID_VARA(float, float)
        default:
          MUGRID_VARA(double, double)
        }
#undef MUGRID_VARA
      }
#endif

      /* ------------------------------------------------------------------ */
      class NetCDFBackend final : public Backend {
       public:
        NetCDFBackend(const std::string & file_name, OpenMode open_mode,
                      [[maybe_unused]] const Communicator & comm)
            : file_name{file_name} {
          const bool create{open_mode == OpenMode::Write or
                            open_mode == OpenMode::Overwrite};
          // CDF-5 is the only format of the classic data model with 64 bit
          // integers and variables beyond 4 GB that both libraries write
          const int mode{create ? NC_64BIT_DATA |
                                      (open_mode == OpenMode::Write
                                           ? NC_NOCLOBBER
                                           : NC_CLOBBER)
                                : (open_mode == OpenMode::Append ? NC_WRITE
                                                                 : NC_NOWRITE)};
          int status{};
#ifdef WITH_MPI
          // PnetCDF needs MPI running and a communicator, also for a file
          // of one process. A serial µGrid communicator is neither: start
          // MPI and open the file for this process alone.
          MPI_Comm mpi_comm{comm.get_mpi_comm()};
          if (mpi_comm == MPI_COMM_NULL) {
            ensure_mpi_initialized();
            mpi_comm = MPI_COMM_SELF;
          }
          status = create ? ncmpi_create(mpi_comm, file_name.c_str(), mode,
                                         MPI_INFO_NULL, &this->ncid)
                          : ncmpi_open(mpi_comm, file_name.c_str(), mode,
                                       MPI_INFO_NULL, &this->ncid);
#else
          status = create ? nc_create(file_name.c_str(), mode, &this->ncid)
                          : nc_open(file_name.c_str(), mode, &this->ncid);
#endif
          check(status, (create ? "Cannot create '" : "Cannot open '") +
                            file_name + "'");
          this->define_mode = create;
#ifndef WITH_MPI
          if (open_mode != OpenMode::Read) {
            // as PnetCDF does: do not write every variable twice
            nc_set_fill(this->ncid, NC_NOFILL, nullptr);
          }
#endif
        }

        ~NetCDFBackend() override {
          if (this->ncid != -1) {
            NCMU(close)(this->ncid);
          }
        }

        /* ---------------------------------------------------------------- */
        Schema inquire() override {
          Schema schema{};
          int nb_dimensions{}, nb_variables{}, nb_attributes{}, unlimited{};
          this->call(NCMU(inq)(this->ncid, &nb_dimensions, &nb_variables,
                               &nb_attributes, &unlimited));
          char name[NC_MAX_NAME + 1];
          for (int id{0}; id < nb_dimensions; ++id) {
            Size_t size{};
            this->call(NCMU(inq_dim)(this->ncid, id, name, &size));
            schema.dimensions.push_back(Dimension{
                name, static_cast<Index_t>(size), id == unlimited});
            this->dimension_ids[name] = id;
          }
          for (int id{0}; id < nb_variables; ++id) {
            nc_type type{};
            int nb_dims{}, nb_atts{};
            this->call(NCMU(inq_varndims)(this->ncid, id, &nb_dims));
            std::vector<int> ids(nb_dims);
            this->call(NCMU(inq_var)(this->ncid, id, name, &type, &nb_dims,
                                     ids.data(), &nb_atts));
            Variable variable{name, data_type_of(type, name), {}};
            for (auto dimension_id : ids) {
              variable.dimensions.push_back(
                  schema.dimensions[dimension_id].name);
            }
            variable.attributes = this->get_attributes(id, nb_atts);
            if (NCMU(inq_att)(this->ncid, id, "_FillValue", nullptr,
                              nullptr) == NC_NOERR) {
              variable.fill_value.resize(size_of(variable.type));
              this->call(NCMU(get_att)(this->ncid, id, "_FillValue",
                                       variable.fill_value.data()));
            }
            this->variable_ids[name] = id;
            schema.variables.push_back(std::move(variable));
          }
          schema.attributes = this->get_attributes(NC_GLOBAL, nb_attributes);
          return schema;
        }

        /* ---------------------------------------------------------------- */
        void define(const Schema & schema) override {
          // leaving the define mode moves the data of a file that has some,
          // so enter it only with something to define
          bool complete{true};
          for (auto & dimension : schema.dimensions) {
            complete &= this->dimension_ids.count(dimension.name) > 0;
          }
          for (auto & variable : schema.variables) {
            complete &= this->variable_ids.count(variable.name) > 0;
          }
          for (auto & [name, value] : schema.attributes) {
            auto * present{find_attribute(this->attributes, name)};
            complete &= present and *present == value;
          }
          if (not complete) {
            this->set_define_mode(true);
            for (auto & dimension : schema.dimensions) {
              if (this->dimension_ids.count(dimension.name) == 0) {
                int id{};
                this->call(NCMU(def_dim)(
                    this->ncid, dimension.name.c_str(),
                    dimension.unlimited
                        ? NC_UNLIMITED
                        : static_cast<Size_t>(dimension.size),
                    &id));
                this->dimension_ids[dimension.name] = id;
              }
            }
            for (auto & variable : schema.variables) {
              if (this->variable_ids.count(variable.name) == 0) {
                this->define_variable(variable);
              }
            }
            for (auto & [name, value] : schema.attributes) {
              this->put_attribute(NC_GLOBAL, name, value);
              dataset::set_attribute(this->attributes, name, value);
            }
          }
          this->set_define_mode(false);
        }

        /* ---------------------------------------------------------------- */
        void put(const std::string & variable,
                 const std::vector<Index_t> & start,
                 const std::vector<Index_t> & count, const void * data,
                 DataType type) override {
          const std::vector<Size_t> first(start.begin(), start.end());
          const std::vector<Size_t> extent(count.begin(), count.end());
#ifdef WITH_MPI
          this->call(ncmpi_put_vara_all(this->ncid, this->id_of(variable),
                                        first.data(), extent.data(), data,
                                        nb_elements(count), mpi_type_of(type)),
                     variable);
#else
          this->call(vara<true>(this->ncid, this->id_of(variable), first.data(),
                                extent.data(), data, type),
                     variable);
#endif
        }

        /* ---------------------------------------------------------------- */
        void get(const std::string & variable,
                 const std::vector<Index_t> & start,
                 const std::vector<Index_t> & count, void * data,
                 DataType type) override {
          const std::vector<Size_t> first(start.begin(), start.end());
          const std::vector<Size_t> extent(count.begin(), count.end());
#ifdef WITH_MPI
          this->call(ncmpi_get_vara_all(this->ncid, this->id_of(variable),
                                        first.data(), extent.data(), data,
                                        nb_elements(count), mpi_type_of(type)),
                     variable);
#else
          this->call(vara<false>(this->ncid, this->id_of(variable),
                                 first.data(), extent.data(),
                                 static_cast<const void *>(data), type),
                     variable);
#endif
        }

        /* ---------------------------------------------------------------- */
        void get_blocks(const std::string & variable,
                 const std::vector<std::vector<Index_t>> & starts,
                 const std::vector<std::vector<Index_t>> & counts, void * data,
                 DataType type) override {
#ifdef WITH_MPI
          // one collective call whatever the number of blocks, which differs
          // between the processes
          std::vector<std::vector<Size_t>> first{}, extent{};
          std::vector<Size_t *> first_ptrs{}, extent_ptrs{};
          Size_t total{0};
          for (size_t block{0}; block < starts.size(); ++block) {
            first.emplace_back(starts[block].begin(), starts[block].end());
            extent.emplace_back(counts[block].begin(), counts[block].end());
            total += nb_elements(counts[block]);
          }
          for (size_t block{0}; block < starts.size(); ++block) {
            first_ptrs.push_back(first[block].data());
            extent_ptrs.push_back(extent[block].data());
          }
          this->call(ncmpi_get_varn_all(this->ncid, this->id_of(variable),
                                        static_cast<int>(starts.size()),
                                        first_ptrs.data(), extent_ptrs.data(),
                                        data, total, mpi_type_of(type)),
                     variable);
#else
          char * target{static_cast<char *>(data)};
          for (size_t block{0}; block < starts.size(); ++block) {
            this->get(variable, starts[block], counts[block], target, type);
            target += nb_elements(counts[block]) * size_of(type);
          }
#endif
        }

        /* ---------------------------------------------------------------- */
        void set_attribute(const std::string & name,
                           const AttributeValue & value,
                           const std::string & old_name) override {
          this->set_define_mode(true);
          if (not old_name.empty() and old_name != name) {
            this->call(NCMU(rename_att)(this->ncid, NC_GLOBAL,
                                        old_name.c_str(), name.c_str()),
                       old_name);
            for (auto & [key, old] : this->attributes) {
              if (key == old_name) {
                key = name;
              }
            }
          }
          this->put_attribute(NC_GLOBAL, name, value);
          dataset::set_attribute(this->attributes, name, value);
          this->set_define_mode(false);
        }

        /* ---------------------------------------------------------------- */
        void sync() override {
          this->set_define_mode(false);
          this->call(NCMU(sync)(this->ncid));
        }

        /* ---------------------------------------------------------------- */
        void close() override {
          if (this->ncid != -1) {
            const int status{NCMU(close)(this->ncid)};
            this->ncid = -1;
            this->call(status);
          }
        }

       protected:
        static Size_t nb_elements(const std::vector<Index_t> & count) {
          return std::accumulate(count.begin(), count.end(), Size_t{1},
                                 std::multiplies<Size_t>());
        }

        void call(int status, const std::string & what = "") const {
          check(status, "NetCDF file '" + this->file_name + "'" +
                            (what.empty() ? "" : ", '" + what + "'"));
        }

        int id_of(const std::string & variable) const {
          auto location{this->variable_ids.find(variable)};
          if (location == this->variable_ids.end()) {
            throw FileIOError("NetCDF file '" + this->file_name +
                              "' has no variable '" + variable + "'.");
          }
          return location->second;
        }

        void set_define_mode(bool define) {
          if (define != this->define_mode) {
            this->call(define ? NCMU(redef)(this->ncid)
                              : NCMU(enddef)(this->ncid));
            this->define_mode = define;
          }
        }

        void define_variable(const Variable & variable) {
          std::vector<int> ids{};
          for (auto & name : variable.dimensions) {
            ids.push_back(this->dimension_ids.at(name));
          }
          int id{};
          this->call(NCMU(def_var)(this->ncid, variable.name.c_str(),
                                   nc_type_of(variable.type),
                                   static_cast<int>(ids.size()), ids.data(),
                                   &id),
                     variable.name);
          this->variable_ids[variable.name] = id;
          for (auto & [name, value] : variable.attributes) {
            this->put_attribute(id, name, value);
          }
          if (not variable.fill_value.empty()) {
            this->call(NCMU(put_att)(this->ncid, id, "_FillValue",
                                     nc_type_of(variable.type), 1,
                                     variable.fill_value.data()),
                       variable.name);
          }
        }

        void put_attribute(int id, const std::string & name,
                           const AttributeValue & value) {
          int status{};
          if (auto * text{std::get_if<std::string>(&value)}) {
            status = NCMU(put_att_text)(this->ncid, id, name.c_str(),
                                        text->size(), text->data());
          } else {
            auto put{[&](nc_type type, const auto & values) {
              return NCMU(put_att)(this->ncid, id, name.c_str(), type,
                                   values.size(), values.data());
            }};
            status = std::visit(
                [&](const auto & values) -> int {
                  using T = std::decay_t<decltype(values)>;
                  if constexpr (std::is_same_v<T, std::vector<Int>>) {
                    return put(NC_INT, values);
                  } else if constexpr (std::is_same_v<T, std::vector<Uint>>) {
                    return put(NC_UINT, values);
                  } else if constexpr (std::is_same_v<T,
                                                      std::vector<Index_t>>) {
                    return put(NC_INT64, values);
                  } else if constexpr (std::is_same_v<T, std::vector<Real>>) {
                    return put(NC_DOUBLE, values);
                  } else {
                    return NC_NOERR;
                  }
                },
                value);
          }
          this->call(status, name);
        }

        //! The attributes of a variable or of the file, but for _FillValue
        Attributes get_attributes(int id, int nb_attributes) {
          Attributes result{};
          char name[NC_MAX_NAME + 1];
          for (int number{0}; number < nb_attributes; ++number) {
            nc_type type{};
            Size_t size{};
            this->call(NCMU(inq_attname)(this->ncid, id, number, name));
            this->call(NCMU(inq_att)(this->ncid, id, name, &type, &size));
            if (std::string{name} == "_FillValue") {
              continue;
            }
            auto read{[&](auto values, auto function) {
              this->call(function(this->ncid, id, name, values.data()), name);
              return AttributeValue{std::move(values)};
            }};
            switch (type) {
            case NC_CHAR:
              result.emplace_back(
                  name, read(std::string(size, ' '), NCMU(get_att_text)));
              break;
            case NC_FLOAT:
            case NC_DOUBLE:
              result.emplace_back(name, read(std::vector<double>(size),
                                             NCMU(get_att_double)));
              break;
            case NC_UINT:
              result.emplace_back(name, read(std::vector<unsigned int>(size),
                                             NCMU(get_att_uint)));
              break;
            case NC_INT64:
            case NC_UINT64: {
              std::vector<long long> values(size);  // NOLINT
              this->call(NCMU(get_att_longlong)(this->ncid, id, name,
                                                values.data()),
                         name);
              result.emplace_back(
                  name, std::vector<Index_t>(values.begin(), values.end()));
              break;
            }
            default:
              result.emplace_back(
                  name, read(std::vector<int>(size), NCMU(get_att_int)));
            }
          }
          if (id == NC_GLOBAL) {
            this->attributes = result;
          }
          return result;
        }

        std::string file_name;
        int ncid{-1};
        bool define_mode{false};
        std::map<std::string, int> dimension_ids{};
        std::map<std::string, int> variable_ids{};
        Attributes attributes{};  //!< the global ones, as in the file
      };

    }  // namespace

    /* -------------------------------------------------------------------- */
    std::vector<char> default_fill_value(DataType type) {
      std::vector<char> bytes(size_of(type));
      auto set{[&bytes](auto value) {
        std::memcpy(bytes.data(), &value, sizeof(value));
      }};
      switch (type) {
      case DataType::Uint8:
        set(static_cast<unsigned char>(NC_FILL_UBYTE));
        break;
      case DataType::Int16:
        set(static_cast<short>(NC_FILL_SHORT));  // NOLINT
        break;
      case DataType::Uint16:
        set(static_cast<unsigned short>(NC_FILL_USHORT));  // NOLINT
        break;
      case DataType::Int32:
        set(static_cast<int>(NC_FILL_INT));
        break;
      case DataType::Uint32:
        set(static_cast<unsigned int>(NC_FILL_UINT));
        break;
      case DataType::Int64:
        set(static_cast<long long>(NC_FILL_INT64));  // NOLINT
        break;
      case DataType::Uint64:
        set(static_cast<unsigned long long>(NC_FILL_UINT64));  // NOLINT
        break;
      case DataType::Float32:
        set(static_cast<float>(NC_FILL_FLOAT));
        break;
      case DataType::Float64:
        set(static_cast<double>(NC_FILL_DOUBLE));
        break;
      }
      return bytes;
    }

    /* -------------------------------------------------------------------- */
    std::pair<std::string, std::string> netcdf_library() {
#ifdef WITH_MPI
      return {"PnetCDF", ncmpi_inq_libvers()};
#else
      return {"NetCDF", nc_inq_libvers()};
#endif
    }

    /* -------------------------------------------------------------------- */
    std::unique_ptr<Backend> open_netcdf(const std::string & file_name,
                                         OpenMode open_mode,
                                         const Communicator & comm) {
      return std::make_unique<NetCDFBackend>(file_name, open_mode, comm);
    }

  }  // namespace dataset
}  // namespace muGrid
