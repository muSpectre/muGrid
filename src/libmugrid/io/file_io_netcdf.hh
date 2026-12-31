/**
 * @file   file_io_netcdf.hh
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

#ifndef SRC_LIBMUGRID_FILE_IO_NETCDF_HH_
#define SRC_LIBMUGRID_FILE_IO_NETCDF_HH_

#include <string>
#include <memory>
#include <typeinfo>
#include <type_traits>
#include <iomanip>
#include <variant>

#include "collection/field_collection.hh"
#include "core/types.hh"
#include "field/field_map_static.hh"
#include "io/file_io_base.hh"
#include "mpi/communicator.hh"

// Backend selection. With MPI, I/O goes through PnetCDF: all ranks open one
// shared file and each writes/reads the hyperslab of its own subdomain in
// collective (*_all) calls over MPI-IO, so no rank has to gather the global
// field. Without MPI, the serial NetCDF C library is used. The ncmu_* aliases
// give both backends the same call names; serial NetCDF has no varn or
// collective variants, so those aliases map to the plain vara/varm calls.
// TODO: rationale for PnetCDF rather than parallel netCDF-4/HDF5?
#ifdef WITH_MPI
#include <pnetcdf.h>
const auto ncmu_create = ncmpi_create;
const auto ncmu_open = ncmpi_open;
const auto ncmu_enddef = ncmpi_enddef;
const auto ncmu_redef = ncmpi_redef;
const auto ncmu_begin_indep_data = ncmpi_begin_indep_data;
const auto ncmu_end_indep_data = ncmpi_end_indep_data;
const auto ncmu_sync = ncmpi_sync;
const auto ncmu_close = ncmpi_close;
const auto ncmu_strerror = ncmpi_strerrno;
const auto ncmu_def_dim = ncmpi_def_dim;
const auto ncmu_def_var = ncmpi_def_var;
const auto ncmu_inq = ncmpi_inq;
const auto ncmu_inq_varid = ncmpi_inq_varid;
const auto ncmu_inq_vartype = ncmpi_inq_vartype;
const auto ncmu_inq_dimlen = ncmpi_inq_dimlen;
const auto ncmu_inq_dimid = ncmpi_inq_dimid;
const auto ncmu_inq_unlimdim = ncmpi_inq_unlimdim;
const auto ncmu_inq_attname = ncmpi_inq_attname;
const auto ncmu_inq_att = ncmpi_inq_att;
const auto ncmu_get_vara_all = ncmpi_get_vara_all;
const auto ncmu_get_varm_all = ncmpi_get_varm_all;
const auto ncmu_get_varn_all = ncmpi_get_varn_all;
const auto ncmu_get_att = ncmpi_get_att;
const auto ncmu_put_vara_all = ncmpi_put_vara_all;
const auto ncmu_put_varm_all = ncmpi_put_varm_all;
const auto ncmu_put_varn_all = ncmpi_put_varn_all;
const auto ncmu_put_att_text = ncmpi_put_att_text;
const auto ncmu_put_att = ncmpi_put_att;
const auto ncmu_rename_att = ncmpi_rename_att;
using Datatype_t = MPI_Datatype;
using IOSize_t = MPI_Offset;
using IODiff_t = MPI_Offset;
#else  // WITH_MPI
#include <netcdf.h>
const auto ncmu_create = nc_create;
const auto ncmu_open = nc_open;
const auto ncmu_enddef = nc_enddef;
const auto ncmu_redef = nc_redef;
const auto ncmu_sync = nc_sync;
const auto ncmu_close = nc_close;
const auto ncmu_strerror = nc_strerror;
const auto ncmu_def_dim = nc_def_dim;
const auto ncmu_def_var = nc_def_var;
const auto ncmu_inq = nc_inq;
const auto ncmu_inq_varid = nc_inq_varid;
const auto ncmu_inq_vartype = nc_inq_vartype;
const auto ncmu_inq_dimlen = nc_inq_dimlen;
const auto ncmu_inq_dimid = nc_inq_dimid;
const auto ncmu_inq_unlimdim = nc_inq_unlimdim;
const auto ncmu_inq_attname = nc_inq_attname;
const auto ncmu_inq_att = nc_inq_att;
const auto ncmu_get_vara_all = nc_get_vara;
const auto ncmu_get_varm_all = nc_get_varm;
const auto ncmu_get_varn_all = nc_get_vara;
const auto ncmu_get_att = nc_get_att;
const auto ncmu_put_vara_all = nc_put_vara;
const auto ncmu_put_varm_all = nc_put_varm;
const auto ncmu_put_varn_all = nc_put_vara;
const auto ncmu_put_att_text = nc_put_att_text;
const auto ncmu_put_att = nc_put_att;
const auto ncmu_rename_att = nc_rename_att;
using Datatype_t = nc_type;
using IOSize_t = size_t;
using IODiff_t = ptrdiff_t;
#endif  // WITH_MPI

// Uniform varm wrappers. They confine the only behavioural difference between
// the serial and the MPI/PnetCDF backends -- whether the transfer is
// collective and carries an MPI buffer count and datatype -- to this single
// location, so the read/write paths in file_io_netcdf.cc carry no #ifdef. The
// `bufcount`/`buftype` arguments describe the *memory* buffer; both backends
// convert between it and the variable's external (file) type: PnetCDF's
// flexible `*_varm_all` API converts natively, and the serial branch
// dispatches on `buftype` to the *typed* `nc_{get,put}_varm_<type>` calls to
// match. (The untyped `nc_{get,put}_varm` must not be used here: it performs
// no conversion and reinterprets the buffer as the file's external type, so a
// float variable read into a double field silently produced garbage.)
inline int ncmu_put_varm_unified(int ncid, int varid, const IOSize_t * start,
                                 const IOSize_t * count, const IODiff_t * stride,
                                 const IODiff_t * imap, const void * buf,
                                 [[maybe_unused]] IOSize_t bufcount,
                                 Datatype_t buftype) {
#ifdef WITH_MPI
  return ncmu_put_varm_all(ncid, varid, start, count, stride, imap, buf,
                           bufcount, buftype);
#else   // WITH_MPI
  switch (buftype) {
  case NC_CHAR:
    return nc_put_varm_text(ncid, varid, start, count, stride, imap,
                            static_cast<const char *>(buf));
  case NC_BYTE:
    return nc_put_varm_schar(ncid, varid, start, count, stride, imap,
                             static_cast<const signed char *>(buf));
  case NC_UBYTE:
    return nc_put_varm_uchar(ncid, varid, start, count, stride, imap,
                             static_cast<const unsigned char *>(buf));
  case NC_SHORT:
    return nc_put_varm_short(ncid, varid, start, count, stride, imap,
                             static_cast<const short *>(buf));
  case NC_USHORT:
    return nc_put_varm_ushort(ncid, varid, start, count, stride, imap,
                              static_cast<const unsigned short *>(buf));
  case NC_INT:
    return nc_put_varm_int(ncid, varid, start, count, stride, imap,
                           static_cast<const int *>(buf));
  case NC_UINT:
    return nc_put_varm_uint(ncid, varid, start, count, stride, imap,
                            static_cast<const unsigned int *>(buf));
  case NC_INT64:
    return nc_put_varm_longlong(ncid, varid, start, count, stride, imap,
                                static_cast<const long long *>(buf));
  case NC_UINT64:
    return nc_put_varm_ulonglong(ncid, varid, start, count, stride, imap,
                                 static_cast<const unsigned long long *>(buf));
  case NC_FLOAT:
    return nc_put_varm_float(ncid, varid, start, count, stride, imap,
                             static_cast<const float *>(buf));
  case NC_DOUBLE:
    return nc_put_varm_double(ncid, varid, start, count, stride, imap,
                              static_cast<const double *>(buf));
  default:
    return NC_EBADTYPE;
  }
#endif  // WITH_MPI
}

inline int ncmu_get_varm_unified(int ncid, int varid, const IOSize_t * start,
                                 const IOSize_t * count, const IODiff_t * stride,
                                 const IODiff_t * imap, void * buf,
                                 [[maybe_unused]] IOSize_t bufcount,
                                 Datatype_t buftype) {
#ifdef WITH_MPI
  return ncmu_get_varm_all(ncid, varid, start, count, stride, imap, buf,
                           bufcount, buftype);
#else   // WITH_MPI
  switch (buftype) {
  case NC_CHAR:
    return nc_get_varm_text(ncid, varid, start, count, stride, imap,
                            static_cast<char *>(buf));
  case NC_BYTE:
    return nc_get_varm_schar(ncid, varid, start, count, stride, imap,
                             static_cast<signed char *>(buf));
  case NC_UBYTE:
    return nc_get_varm_uchar(ncid, varid, start, count, stride, imap,
                             static_cast<unsigned char *>(buf));
  case NC_SHORT:
    return nc_get_varm_short(ncid, varid, start, count, stride, imap,
                             static_cast<short *>(buf));
  case NC_USHORT:
    return nc_get_varm_ushort(ncid, varid, start, count, stride, imap,
                              static_cast<unsigned short *>(buf));
  case NC_INT:
    return nc_get_varm_int(ncid, varid, start, count, stride, imap,
                           static_cast<int *>(buf));
  case NC_UINT:
    return nc_get_varm_uint(ncid, varid, start, count, stride, imap,
                            static_cast<unsigned int *>(buf));
  case NC_INT64:
    return nc_get_varm_longlong(ncid, varid, start, count, stride, imap,
                                static_cast<long long *>(buf));
  case NC_UINT64:
    return nc_get_varm_ulonglong(ncid, varid, start, count, stride, imap,
                                 static_cast<unsigned long long *>(buf));
  case NC_FLOAT:
    return nc_get_varm_float(ncid, varid, start, count, stride, imap,
                             static_cast<float *>(buf));
  case NC_DOUBLE:
    return nc_get_varm_double(ncid, varid, start, count, stride, imap,
                              static_cast<double *>(buf));
  default:
    return NC_EBADTYPE;
  }
#endif  // WITH_MPI
}

namespace muGrid {

  // We cannot rely on a simple mapping between C++ types and NetCDF type
  // identifier, e.g. int does not necessarily map to NC_INT. We need to deduce
  // the NetCDF type identifier from the storage size of the respective data
  // type, since the actual type depends on the 64-bit data model (LP64, ILP64,
  // LLP64, etc...) that depends on the hardware architecture and operating
  // system (Linux, macOS, Windows use different 64-bit data models).

  template <int size>
  constexpr nc_type netcdf_signed_type() {
    static_assert(size == 1 || size == 2 || size == 4 || size == 8,
                  "Unsupported integer storage size");
    return NC_INT64;
  }
  template <>
  constexpr nc_type netcdf_signed_type<1>() {
    return NC_BYTE;
  }
  template <>
  constexpr nc_type netcdf_signed_type<2>() {
    return NC_SHORT;
  }
  template <>
  constexpr nc_type netcdf_signed_type<4>() {
    return NC_INT;
  }
  template <>
  constexpr nc_type netcdf_signed_type<8>() {
    return NC_INT64;
  }

  template <int size>
  constexpr nc_type netcdf_unsigned_type() {
    static_assert(size == 1 || size == 2 || size == 4 || size == 8,
                  "Unsupported unsigned integer storage size");
    return NC_UINT64;
  }
  template <>
  constexpr nc_type netcdf_unsigned_type<1>() {
    return NC_UBYTE;
  }
  template <>
  constexpr nc_type netcdf_unsigned_type<2>() {
    return NC_USHORT;
  }
  template <>
  constexpr nc_type netcdf_unsigned_type<4>() {
    return NC_UINT;
  }
  template <>
  constexpr nc_type netcdf_unsigned_type<8>() {
    return NC_UINT64;
  }

  template <typename T>
  constexpr nc_type netcdf_type() {
    if (std::is_signed<T>()) {
      return netcdf_signed_type<sizeof(T)>();
    } else {
      return netcdf_unsigned_type<sizeof(T)>();
    }
  }
  template <>
  constexpr nc_type netcdf_type<char>() {
    return NC_CHAR;
  }
  template <>
  constexpr nc_type netcdf_type<float>() {
    return NC_FLOAT;
  }
  template <>
  constexpr nc_type netcdf_type<double>() {
    return NC_DOUBLE;
  }

  // These are the equivalents of NC_CHAR, NC_INT, NC_DOUBLE etc., but
  // determined from the sizes of the basic muGrid types Int, Uint, Real, ...
  // rather than assumed

  constexpr nc_type MU_NC_CHAR = netcdf_type<char>();
  constexpr nc_type MU_NC_INT = netcdf_type<muGrid::Int>();
  constexpr nc_type MU_NC_UINT = netcdf_type<muGrid::Uint>();
  constexpr nc_type MU_NC_INDEX_T = netcdf_type<muGrid::Index_t>();
  constexpr nc_type MU_NC_REAL = netcdf_type<muGrid::Real>();

  constexpr static std::int64_t GFC_LOCAL_PIXELS_DEFAULT_VALUE{
      -1};  // default value to fill the global field collection which stores
            // the offsets of the pixels from a local field collection. As the
            // offsets are larger or equal than zero a negative value is used
            // as default. Arbitrary we choose -1.
  constexpr static int DEFAULT_NETCDFDIM_ID{
      -1};  // default id value for uninitalised NetCDFDim objects. Valid ids
            // starting from zero.
  constexpr static int DEFAULT_NETCDFVAR_ID{
      -1};  // default id value for uninitalised NetCDFVar objects. Valid ids
            // starting from zero.

  /**
   * Class to store the properties of a single NetCDF dimension
   * (name, id, size, initialised)
   **/
  class NetCDFDim {
   public:
    //! Default constructor
    NetCDFDim() = delete;

    /**
     * Constructor with the dimension name and size
     */
    NetCDFDim(const std::string & dim_base_name, const IOSize_t & dim_size);

    //! Copy constructor
    NetCDFDim(const NetCDFDim & other) = default;

    //! Move constructor
    NetCDFDim(NetCDFDim && other) = delete;

    //! Destructor
    virtual ~NetCDFDim() = default;

    //! Copy assignment operator
    NetCDFDim & operator=(const NetCDFDim & other) = delete;

    //! Move assignment operator
    NetCDFDim & operator=(NetCDFDim && other) = delete;

    //! get_dimension id
    const int & get_id() const;

    //! set_dimension id
    int & set_id();

    //! get_dimension size
    const IOSize_t & get_size() const;

    //! get_dimension name
    const std::string & get_name() const;

    //! get the base name of the dimension
    std::string get_base_name() const;

    //! compute the base name of a given name.
    static std::string compute_base_name(const std::string & full_name);

    static std::string compute_dim_name(const std::string & dim_base_name,
                                        const std::string & suffix);

    // compute the tensor index of a tensor_dim, this is only possible for a
    // NetCDFDim with base name "tensor_dim". For NetCDFDims with an other base
    // name -1 is returned, which in normal cases never should be returned.
    int compute_tensor_dim_index() const;

    //! compare the dimension is equal to the given dim_name and size
    bool equal(const std::string & dim_name, const IOSize_t & dim_size) const;

    //! register dimension id, only possible if the id was not already
    //! registered (initialised == false).
    void register_id(const int dim_id);

    //! register unlimited dimension size to NC_UNLIMITED this is only possible
    //! for the dimension with name "frame".
    void register_unlimited_dim_size();

   protected:
    int id{DEFAULT_NETCDFDIM_ID};  //!< location to store the returned dimension
                                   //!< ID.
    IOSize_t
        size{};  //!< Length of dimension; that is, number of values for this
                 //!< dimension as an index to variables that use it. 0 is
                 //!< reserved for the unlimited dimension, NC_UNLIMITED.
    std::string name;  //!< Dimension name. Must be a legal netCDF identifier.
    bool initialised{
        false};  //!< bool to check the initialisation status of a dimension
                 //!< only true if size was correct initialised.
  };

  /**
   * Class to store the attributes belonging to a NetCDFVar variable
   * (att_name, data_type, nelems, value, name_initialised, value_initialised)
   **/
  class NetCDFAtt {
    friend class NetCDFGlobalAtt;

   public:
    //! Default constructor
    NetCDFAtt() = delete;

    /**
     * Constructor with the attribute name and its value (char, muGrid::Int,
     * muGrid::Uint, muGrid::real) the values are represented by std::vector<T>
     * of the corresponding type 'T'. The type char has an additional
     * convenience constructor which can take also std::string as input.
     */
    // char value
    NetCDFAtt(const std::string & att_name, const std::vector<char> & value);

    // char value, convenience constructor which can take a std::string value
    NetCDFAtt(const std::string & att_name, const std::string & value);

    // muGrid::Int value
    NetCDFAtt(const std::string & att_name,
              const std::vector<muGrid::Int> & value);

    // muGrid::Uint value
    NetCDFAtt(const std::string & att_name,
              const std::vector<muGrid::Uint> & value);

    // muGrid::Index_t value
    NetCDFAtt(const std::string & att_name,
              const std::vector<muGrid::Index_t> & value);

    // muGrid::Real value
    NetCDFAtt(const std::string & att_name,
              const std::vector<muGrid::Real> & value);

    /**
     * Constructor with the attribute name, data_type and nelems
     */
    NetCDFAtt(const std::string & att_name, const nc_type & att_data_type,
              const IOSize_t & att_nelems);

    //! Copy constructor
    NetCDFAtt(const NetCDFAtt & other) = default;

    //! Move constructor
    NetCDFAtt(NetCDFAtt && other) = default;

    //! Destructor
    virtual ~NetCDFAtt() = default;

    //! Copy assignment operator
    NetCDFAtt & operator=(const NetCDFAtt & other) = delete;

    //! Move assignment operator
    NetCDFAtt & operator=(NetCDFAtt && other) = delete;

    //! return attribute name
    const std::string & get_name() const;

    //! return nc_type data type of attribute value
    const nc_type & get_data_type() const;

    //! return 'nelems' number of values stored in the attribute value
    const IOSize_t & get_nelems() const;

    //! return the size of the attributes raw data in bytes
    IOSize_t get_data_size() const;

    //! return the size of the attributes name in bytes
    IOSize_t get_name_size() const;

    //! return a const pointer on the attribute value
    const void * get_value() const;

    //! return the attribute values in its 'real type'. It is only
    //! allowed to call the function with a type that matches the attribute's
    //! data_type. If you call it with a mismatched type, a FileIOError
    //! will be thrown.
    //! Supported types: char, muGrid::Int, muGrid::Uint, muGrid::Index_t,
    //! muGrid::Real
    template <typename T>
    const std::vector<T> & get_typed_value() const;

    // Convenience overloads for backward compatibility
    const std::vector<char> & get_typed_value_c() const;
    const std::vector<muGrid::Int> & get_typed_value_i() const;
    const std::vector<muGrid::Uint> & get_typed_value_ui() const;
    const std::vector<muGrid::Index_t> & get_typed_value_l() const;
    const std::vector<muGrid::Real> & get_typed_value_d() const;

    //! return the attribute value as std::string
    std::string get_value_as_string() const;

    //! converts an input void * value into an std::string under the assumption
    //! that its data type is equal to the attributes data type and also its
    //! number of elements corresponds to the attributes number of elements.
    //! Internal the function get_value_as_string() is used.
    std::string convert_void_value_to_string(void * value) const;

    //! register the attribute value from a void * on the value it is assumed
    //! that the value type is the already registered data_type.
    void register_value(void * value);

    //! reserve enoug space for the value returned from the NetCDF file and
    //! return a pointer on it
    void * reserve_value_space();

    //! compares the input void * value with the stored attributes value and
    //! returns true if they have the same value(s) and otherwise false. The
    //! function compares the actual stored value(s) and not the pointers.
    bool equal_value(void * value) const;

    //! return initialisation status of name, data_type and nelems
    bool is_name_initialised() const;

    //! return initialisation status of the value
    bool is_value_initialised() const;

   private:
    //! update the name and value of the NetCDFAtt while keeping the data_type.
    //! The user of this function is responsible to take care of possible
    //! resulting time consuming extensions of the NetCDF header.
    void update_attribute(const std::string & new_att_name,
                          const nc_type & new_att_data_type,
                          const IOSize_t & new_att_nelems,
                          void * new_att_value);

    //! return a non const pointer on the attribute value
    void * get_value_non_const_ptr();

    // Variant type for attribute values
    // Supports: char, short, int, float, double, unsigned short, unsigned int,
    // std::int64_t and std::uint64_t
    using AttributeValue = std::variant<
        std::vector<char>,
        std::vector<muGrid::Int>,
        std::vector<muGrid::Uint>,
        std::vector<muGrid::Index_t>,
        std::vector<muGrid::Real>>;

    std::string att_name;
    nc_type data_type{NC_NAT};
    IOSize_t nelems{0};
    AttributeValue value{std::vector<char>()};  // default to empty char vector

    // flags to see whether the attribute was already initialised or not
    bool name_initialised{
        false};  // true if name, data_type and nelems was set, else false
    bool value_initialised{false};  // true if value was set, else false
  };

  // Template implementation for get_typed_value
  template <typename T>
  const std::vector<T> & NetCDFAtt::get_typed_value() const {
    try {
      return std::get<std::vector<T>>(this->value);
    } catch (const std::bad_variant_access &) {
      std::string type_name = typeid(T).name();
      throw FileIOError(
          "Attempted to get NetCDFAtt value as type '" + type_name +
          "' but the actual data type is '" + std::to_string(this->data_type) +
          "'");
    }
  }

  /**
   * Class to represent GLOBAL NetCDF attributes which do not belong to a
   * NetCDFVar
   **/
  class NetCDFGlobalAtt : public NetCDFAtt {
   public:
    //! Default constructor
    NetCDFGlobalAtt() = delete;

    /**
     * Constructor from parent with the attribute name and its value (char,
     * muGrid::Int, muGrid::Uint, muGrid::real) the values are represented by
     * std::vector<T> of the corresponding type 'T'. The type char has an
     * additional convenience constructor which can take also std::string as
     * input.
     */
    // char value
    NetCDFGlobalAtt(const std::string & att_name,
                    const std::vector<char> & value);

    // char value, convenience constructor which can take a std::string value
    NetCDFGlobalAtt(const std::string & att_name, const std::string & value);

    // muGrid::Int value
    NetCDFGlobalAtt(const std::string & att_name,
                    const std::vector<muGrid::Int> & value);

    // muGrid::Uint value
    NetCDFGlobalAtt(const std::string & att_name,
                    const std::vector<muGrid::Uint> & value);

    // muGrid::Index_t value
    NetCDFGlobalAtt(const std::string & att_name,
                    const std::vector<muGrid::Index_t> & value);

    // muGrid::Real value
    NetCDFGlobalAtt(const std::string & att_name,
                    const std::vector<muGrid::Real> & value);

    /**
     * Constructor from parent with the attribute name, data_type and nelems
     */
    NetCDFGlobalAtt(const std::string & att_name, const nc_type & att_data_type,
                    const IOSize_t & att_nelems);

    //! Copy constructor
    NetCDFGlobalAtt(const NetCDFGlobalAtt & other) = default;

    //! Move constructor
    NetCDFGlobalAtt(NetCDFGlobalAtt && other) = delete;

    //! Destructor
    virtual ~NetCDFGlobalAtt() = default;

    //! Copy assignment operator
    NetCDFGlobalAtt & operator=(const NetCDFGlobalAtt & other) = delete;

    //! Move assignment operator
    NetCDFGlobalAtt & operator=(NetCDFGlobalAtt && other) = delete;

    //! check if the global attribute was already written to the file;
    //! true  -- the attribute was already written to the file
    //! false -- the attribute has not yet been written to the file
    bool is_already_written_to_file() { return this->is_written; }

    //! call this function after the NetCDFGlobalAtt was written to the NetCDF
    //! file to set is_written to true.
    void was_written() { this->is_written = true; }

    //! changes the global attributes value to new_value if the type of the
    //! new_value matches the old value and the size of the new_value does not
    //! exceed the size of the old value. Here with old value the current value
    //! of the global attribute is meant.
    template <class T>
    void update_global_attribute(const std::string & new_att_name,
                                 T new_att_value) {
      // construct a temp NetCDFAtt
      NetCDFAtt tmp_netdcdf_att(new_att_name, new_att_value);

      // check data type
      if (this->get_data_type() != tmp_netdcdf_att.get_data_type()) {
        throw FileIOError(
            "The data types of the new (" +
            std::to_string(this->get_data_type()) + ") and the old (" +
            std::to_string(tmp_netdcdf_att.get_data_type()) +
            ") NetCDFGlobalAtt are not equal which is not allowed!");
      }

      // check name size
      if (this->get_name_size() < tmp_netdcdf_att.get_name_size()) {
        throw FileIOError("The new global attribute name exceeds the old name "
                          "size which is not allowed!");
      }

      // check data size
      if (this->get_data_size() < tmp_netdcdf_att.get_data_size()) {
        throw FileIOError("The new global attribute value data exceeds the old "
                          "value data size which is not allowed!");
      }

      // update value and name
      this->update_attribute(tmp_netdcdf_att.get_name(),
                             tmp_netdcdf_att.get_data_type(),
                             tmp_netdcdf_att.get_nelems(),
                             tmp_netdcdf_att.get_value_non_const_ptr());
    }

   protected:
    bool is_written;  //! true  -- the attribute was already written to the file
                      //! false -- the attribute is yet not written to the file
  };

  /**
   * Base class to store the properties of a single NetCDF variable
   * (name, data_type, ndims, id, netcdf_dims, field, netcdf_atts, initialised,
   *  validity_domain, local_field_name, hidden)
   **/
  class NetCDFVarBase {
   public:
    //! Default constructor
    NetCDFVarBase() = delete;

    /**
     * Constructor with the variable name, data type, variable dimensions and a
     * vector of shared pointers to its associated NetCDFDims.
     */
    NetCDFVarBase(
        const std::string & var_name, const nc_type & var_data_type,
        const IOSize_t & var_ndims,
        const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
        const muGrid::FieldCollection::ValidityDomain & validity_domain,
        bool hidden = false);

    //! Copy constructor (deleted: the host staging mirror is held by a
    //! unique_ptr, and instances are always managed through shared_ptr)
    NetCDFVarBase(const NetCDFVarBase & other) = delete;

    //! Move constructor
    NetCDFVarBase(NetCDFVarBase && other) = delete;

    //! Destructor
    virtual ~NetCDFVarBase() = default;

    //! Copy assignment operator
    NetCDFVarBase & operator=(const NetCDFVarBase & other) = delete;

    //! Move assignment operator
    NetCDFVarBase & operator=(NetCDFVarBase && other) = delete;

    //! get the name of the NetCDF variable
    const std::string & get_name() const;

    //! get the data type of the NetCDF variable
    const nc_type & get_data_type() const;

    //! get the number of dimensions of the NetCDF variable
    const IOSize_t & get_ndims() const;

    //! get the unique id of the NetCDF variable
    const int & get_id() const;

    //! get a non const reference to the unique id of the NetCDF variable to set
    //! its value
    int & set_id();

    //! get a vector of all dimension ids of the NetCDF variable
    std::vector<int> get_netcdf_dim_ids() const;

    //! get a vector of all dimension names of the NetCDF variable
    std::vector<std::string> get_netcdf_dim_names() const;

    //! get a reference to the field represented by the NetCDF variable
    virtual const muGrid::Field & get_field() const = 0;

    //! get a const std::vector<NetCDFAtt> & of all attributes belonging to the
    //! NetCDFVarBase
    const std::vector<NetCDFAtt> & get_netcdf_attributes() const;

    //! get a non const std::vector<NetCDFAtt> & of all attributes belonging to
    //! the NetCDFVarBase to set the actual values of the attributes
    std::vector<NetCDFAtt> & set_netcdf_attributes();

    //! get a std::vector<std::string> with the names of all attributes
    std::vector<std::string> get_netcdf_attribute_names() const;

    //! get the FieldCollection::ValidityDomain & of the NetCDFVarBase
    const muGrid::FieldCollection::ValidityDomain & get_validity_domain() const;

    //! get the number of pixels of the local field collection living on the
    //! current processor
    IOSize_t get_nb_local_pixels() const;

    //! get a pointer to the raw data for the NetCDF variable
    virtual void * get_buf() const;

    //! An integer indicates the number of MPI derived data type elements in the
    //! global variable buffer to be written to a file.
    virtual IOSize_t get_bufcount_mpi_global() const;

    //! An integer indicates the number of MPI derived data type elements in the
    //! local variable buffer to be written to a file. (this is the buf count
    //! for a single pixel)
    IOSize_t get_bufcount_mpi_local() const;

    //! A data type that describes the memory layout of the variable buffer
    Datatype_t get_buftype() const;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for contiguous global fields written with ncmu_put_varm_all
    virtual std::vector<IOSize_t>
    get_start_global(const Index_t & frame) const = 0;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for distributed local fields written with ncmu_put_varn_all
    virtual std::vector<IOSize_t>
    get_start_local(const Index_t & frame,
                    muGrid::Field & local_pixels) const = 0;

    //! A vector of IOSize_t values specifying the edge lengths along each
    //! dimension of the block of data values to be written. This function gives
    //! the count for contiguous global fields written with ncmu_put_varm_all
    virtual std::vector<IOSize_t> get_count_global() const;

    //! A vector of IOSize_t values specifying the edge lengths along each
    //! dimension of the block of data values to be written. This function gives
    //! the count for distributed local fields written with ncmu_put_varn_all
    std::vector<IOSize_t> get_count_local(muGrid::Field & local_pixels) const;

    // A vector of Size_t integers that specifies the sampling interval
    // along each dimension of the netCDF variable.
    virtual std::vector<IODiff_t> get_nc_stride() const = 0;

    // A vector of IOSize_t integers that the mapping between the dimensions of
    // a NetCDF variable and the in-memory structure of the internal data array.
    virtual std::vector<IODiff_t> get_nc_imap_global() const = 0;

    virtual std::vector<IODiff_t> get_nc_imap_local() const = 0;

    //! Helper method to get start value for a dimension base name
    //! Subclasses may override to add support for additional dimension types
    //! Returns {found, value} where found indicates if the dimension was handled
    struct DimensionStartValue {
      bool found{false};
      IOSize_t value{0};
    };

    //! Get the start value for a specific dimension type
    //! This method is called by compute_start_vector to get individual dimension values
    virtual DimensionStartValue get_dimension_start_value(
        const std::string & base_name, const Index_t & frame) const;

    //! Common implementation to compute start vector for both global and state fields
    //! Subclasses call this to avoid code duplication
    std::vector<IOSize_t> compute_start_vector_global(
        const Index_t & frame) const;

    //! Compile-time type to nc_type mapping for supported types
    //! This uses the pre-computed netcdf_type<T>() values
    template <typename T>
    static constexpr nc_type type_to_nc_type() {
      return netcdf_type<T>();
    }

#ifdef WITH_MPI
    //! convert a nc_type data_type into a MPI_Datatype
    static MPI_Datatype nc_type_to_mpi_datatype(const nc_type & data_type);
#endif  // WITH_MPI

    //! register variable id, only possible if the id was not already
    //! registered (id=-1).
    void register_id(const int var_id);

    //! register local_field_name, only possible if the variable belongs to a
    //! local field collection
    void register_local_field_name(const std::string & local_field_name);

    //! get the local_field_name, only possible if the variable belongs to a
    //! local field collection
    const std::string & get_local_field_name() const;

    //! return the status of the variable whether it is a hidden=true netCDFVar
    //! which is only used for book keeping of local fields or a normal
    //! NetCDFVarBase hidden=false
    bool get_hidden_status() const;

    //! add an attribute to the variable by its name and value
    //! the following types are supported:
    //! T                                    nc_type    data_type in NetCDf file
    //! ------------------------------------------------------------------------
    //! std::vector<char>                    NC_CHAR    char *
    //! std::vector<muGrid::Int16>           NC_SHORT   short int *
    //! std::vector<int>                     NC_INT     int *
    //! std::vector<float>                   NC_FLOAT   float *
    //! std::vector<double>                  NC_DOUBLE  double *
    //! std::vector<muGrid::Uint16>          NC_USHORT  unsigned short int *
    //! std::vector<std::int64_t>           NC_INT64   long long int *
    //! std::vector<std::uint64_t>          NC_UINT64  unsigned long long int *
    template <typename T>
    void add_attribute(const std::string & att_name, const T & value) {
      NetCDFAtt attribute(att_name, value);
      this->netcdf_atts.push_back(attribute);
    }

    //! register an attribute by its name (att_name), data type (att_data_type)
    //! and number of elements (att_nelems), afterwards you can read in a value
    //! of type 'void *' from a NetCDF file by e.g. ncmu_get_att()
    void register_attribute(const std::string & att_name,
                            const nc_type & att_data_type,
                            const IOSize_t & att_nelems);

    //! add the unit of the field as attribute to the variable
    void add_attribute_unit();

    //! add the name of the associated local pixels field as attribute to the
    //! variable
    void add_attribute_local_pixels_field();

    //! increments the input buf pointer "buf_ptr" by n elements
    //! "increment_nb_elements" and returns the incremented void pointer to the
    //! new buffer position. This function is made to increment the pointer of
    //! the variables field. Therefore the variables data_type is assumed to be
    //! the data type of the input void * buf_ptr. If your input does not have
    //! the same type the increment will give you wrong results
    void * increment_buf_ptr(void * buf_ptr,
                             const IOSize_t & increment_nb_elements) const;

    //! cross check the properties (start, count, stride and imap, which are
    //! crucial for reading and writing) of the initialised NetCDFVarBase for
    //! consistency.
    void consistency_check_global_var() const;

    void consistency_check_local_var(muGrid::Field & local_pixels) const;

    //! actual call of NetCDF functions to write a single NetCDFVar into the
    //! NetCDF file
    virtual void write(const int netcdf_id, const Index_t & tot_nb_frames,
                       GlobalFieldCollection & GFC_local_pixels,
                       const Index_t & frame_index,
                       const Communicator & comm);

    //! actual call of NetCDF functions to read in the data of a single
    //! NetCDFVar from a NetCDF file
    virtual void read(const int netcdf_id, const Index_t & tot_nb_frames,
                      GlobalFieldCollection & GFC_local_pixels,
                      const Index_t & frame_index,
                      const Communicator & comm);

    //! The field that the actual NetCDF read/write calls operate on. For
    //! host-resident fields this is simply `get_field()`. For device-resident
    //! (GPU) fields it is a lazily-created host-resident (AoS) staging mirror
    //! with identical topology, so that the host-based NetCDF code path can be
    //! reused unchanged. Buffer pointer, index map and strides must all be
    //! taken from this field.
    const muGrid::Field & get_io_field() const;

    //! whether a host staging mirror (and host<->device copy) is required for
    //! this variable: true only for a device-resident field that is *not*
    //! directly host-accessible. A device-resident field on a unified-memory
    //! device is written/read in place (zero-copy), and host-resident fields
    //! never need a mirror. Throws for unsupported device variables (state
    //! fields, whose contiguous multi-history buffer cannot be reproduced).
    //! Buffer-backed variables (which own no field) override this to return
    //! false so the host-based I/O path operates on their buffer directly.
    virtual bool needs_mirror() const;

    //! lazily build (if necessary) and return the host staging mirror for a
    //! device-resident field. Must not be called for host-resident fields.
    muGrid::Field & get_host_mirror() const;

    //! whether this variable supports host staging of a device-resident field.
    //! State-field variables write all history sub-fields through a single
    //! contiguous buffer, which the (single-field) staging mirror cannot
    //! reproduce, so they override this to return false and fail loudly.
    virtual bool supports_device_staging() const { return true; }

    //! copy device field data into the host staging mirror (before writing).
    //! No-op for host-resident fields.
    void stage_to_host() const;

    //! copy host staging mirror data back to the device field (after reading).
    //! No-op for host-resident fields.
    void stage_to_device() const;

   protected:
    //! host staging mirror collection, owning the mirror field. Created lazily
    //! on first I/O of a device-resident field; null for host fields.
    mutable std::unique_ptr<muGrid::FieldCollection> host_mirror_collection{};
    //! the host staging mirror field, owned by host_mirror_collection.
    mutable muGrid::Field * host_mirror_field{nullptr};

    std::string name;  // Variable name. Must be a legal netCDF identifier.
    nc_type data_type{NC_NAT};     // One of the predefined netCDF external data
                                   // types. NAT = Not A Type.
    IOSize_t ndims{};              // Number of dimensions of the variable.
    int id{DEFAULT_NETCDFVAR_ID};  // location to store the returned NetCDF
                                   // variable ID. Variable IDs starting at 0.
    std::vector<std::shared_ptr<NetCDFDim>> netcdf_dims{
        nullptr};  // list of NetCDFDims belonging to the variable.
    std::vector<NetCDFAtt> netcdf_atts{};  // vector of all variable attributes
    bool initialised{
        false};  //!< bool to check the initialisation status of a variable
                 //!< only true if ndims was correct initialised.
    const muGrid::FieldCollection::ValidityDomain
        validity_domain{};  // stores whether a variable belongs to a global or
                            // local field.
    std::string local_field_name{};  // name of the field that is storing the
                                     // local pixels
    bool hidden{false};  // internal book keeping variables for the local fields
                         // are hidden (hidden=true) all other variables are
                         // treated normal (hidden=false)
  };

  /**
   * Class to store the properties of a single NetCDF variable representing a
   * Field
   **/
  class NetCDFVarField final : public NetCDFVarBase {
   public:
    //! Default constructor
    NetCDFVarField() = delete;

    /**
     * Constructor with the variable name, data type, variable dimensions and a
     * vector of shared pointers to its associated NetCDFDims.
     */
    NetCDFVarField(
        const std::string & var_name, const nc_type & var_data_type,
        const IOSize_t & var_ndims,
        const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
        muGrid::Field & var_field, bool hidden = false);

    //! Copy constructor (deleted: see NetCDFVarBase)
    NetCDFVarField(const NetCDFVarField & other) = delete;

    //! Move constructor
    NetCDFVarField(NetCDFVarField && other) = delete;

    //! Destructor
    ~NetCDFVarField() override = default;

    //! Copy assignment operator
    NetCDFVarField & operator=(const NetCDFVarField & other) = delete;

    //! Move assignment operator
    NetCDFVarField & operator=(NetCDFVarField && other) = delete;

    //! get a reference to the field represented by the NetCDF variable
    const muGrid::Field & get_field() const override;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for contiguous global fields written with ncmu_put_varm_all
    std::vector<IOSize_t> get_start_global(const Index_t & frame) const override;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for distributed local fields written with ncmu_put_varn_all
    std::vector<IOSize_t> get_start_local(const Index_t & frame,
                                          muGrid::Field & local_pixels) const override;

    // A vector of Size_t integers that specifies the sampling interval
    // along each dimension of the netCDF variable.
    std::vector<IODiff_t> get_nc_stride() const override;

    // A vector of IOSize_t integers that the mapping between the dimensions of
    // a NetCDF variable and the in-memory structure of the internal data array.
    std::vector<IODiff_t> get_nc_imap_global() const override;

    std::vector<IODiff_t> get_nc_imap_local() const override;

    //! actual call of NetCDF functions to write a single NetCDFVar into the
    //! NetCDF file
    void write(const int netcdf_id, const Index_t & tot_nb_frames,
               GlobalFieldCollection & GFC_local_pixels,
               const Index_t & frame_index,
               const Communicator & comm) override;

    //! actual call of NetCDF functions to read in the data of a single
    //! NetCDFVar from a NetCDF file
    void read(const int netcdf_id, const Index_t & tot_nb_frames,
              GlobalFieldCollection & GFC_local_pixels,
              const Index_t & frame_index,
              const Communicator & comm) override;

   protected:
    muGrid::Field &
        field;  // Reference to the field in which the variable data is stored
  };

  /**
   * Class to store the properties of a single NetCDF variable representing a
   * StateField. The class behaves like it represents a single Field of the
   * StateField. The state_filed_index decides which Field is represented. The
   * Fields are always ordered such that state_field_index=0 represents the
   * current Field of the StateField and state_field_index=nb_memory represents
   * the oldest Field of the StateField.
   **/
  class NetCDFVarStateField final : public NetCDFVarBase {
    constexpr static size_t DEFAULT_STATE_FIELD_INDEX{
        0};  // represents the default state of the NetCDFVarStateField, i.e.
             // the current Field
   public:
    //! Default constructor
    NetCDFVarStateField() = delete;

    /**
     * Constructor with the variable name, data type, variable dimensions and a
     * vector of shared pointers to its associated NetCDFDims.
     */
    NetCDFVarStateField(
        const std::string & var_name, const nc_type & var_data_type,
        const IOSize_t & var_ndims,
        const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
        muGrid::StateField & var_state_field);

    //! Copy constructor (deleted: see NetCDFVarBase)
    NetCDFVarStateField(const NetCDFVarStateField & other) = delete;

    //! Move constructor
    NetCDFVarStateField(NetCDFVarStateField && other) = delete;

    //! Destructor
    ~NetCDFVarStateField() override = default;

    //! Copy assignment operator
    NetCDFVarStateField & operator=(const NetCDFVarStateField & other) = delete;

    //! Move assignment operator
    NetCDFVarStateField & operator=(NetCDFVarStateField && other) = delete;

    //! get a reference to the field represented by the NetCDF variable
    const muGrid::Field & get_field() const override;

    //! State fields stream all history sub-fields through one contiguous
    //! buffer, which the single-field host staging mirror cannot reproduce;
    //! hence device-resident state fields are not supported (fail loudly).
    bool supports_device_staging() const override { return false; }

    //! return the number of fields belonging to the state field (nb_memory + 1)
    size_t get_nb_fields() const;

    //! Override to handle history_index dimension
    DimensionStartValue get_dimension_start_value(
        const std::string & base_name, const Index_t & frame) const override;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for contiguous global fields written with ncmu_put_varm_all
    std::vector<IOSize_t> get_start_global(const Index_t & frame) const override;

    //! A vector of IOSize_t values specifying the index in the variable
    //! where the first of the data values will be written. This function gives
    //! the start for distributed local fields written with ncmu_put_varn_all
    std::vector<IOSize_t> get_start_local(const Index_t & frame,
                                          muGrid::Field & local_pixels) const override;

    // A vector of Size_t integers that specifies the sampling interval
    // along each dimension of the netCDF variable.
    std::vector<IODiff_t> get_nc_stride() const override;

    // A vector of IOSize_t integers that the mapping between the dimensions of
    // a NetCDF variable and the in-memory structure of the internal data array.
    std::vector<IODiff_t> get_nc_imap_global() const override;

    std::vector<IODiff_t> get_nc_imap_local() const override;

    //! actual call of NetCDF functions to write a single NetCDFVar into the
    //! NetCDF file
    void write(const int netcdf_id, const Index_t & tot_nb_frames,
               GlobalFieldCollection & GFC_local_pixels,
               const Index_t & frame_index,
               const Communicator & comm) override;

    //! actual call of NetCDF functions to read in the data of a single
    //! NetCDFVar from a NetCDF file
    void read(const int netcdf_id, const Index_t & tot_nb_frames,
              GlobalFieldCollection & GFC_local_pixels,
              const Index_t & frame_index,
              const Communicator & comm) override;

   protected:
    muGrid::StateField &
        state_field;  // Reference to the state field in which the single
                      // fields, holding the data, are managed.
    size_t state_field_index{
        DEFAULT_STATE_FIELD_INDEX};  // keeps the state of the StateField;
                                     // default: DEFAULT_STATE_FIELD_INDEX, i.e.
                                     // the current Field of the StateField
  };

  /**
   * Class to store a single per-frame, grid-less NetCDF variable: a small
   * quantity that is replicated (identical on every MPI rank) and carries only
   * the unlimited `frame` dimension plus fixed component dimensions. Unlike
   * NetCDFVarField it owns its own contiguous host buffer instead of delegating
   * to a muGrid::Field, so it can represent quantities that are not defined on
   * the grid -- e.g. an applied deformation gradient that is one tensor for the
   * whole domain at each frame. The resulting variable has dimension order
   * (frame, component_shape...).
   **/
  class NetCDFVarFrameData final : public NetCDFVarBase {
   public:
    //! Default constructor
    NetCDFVarFrameData() = delete;

    /**
     * Constructor. `component_shape` is the shape of a single frame's value
     * (e.g. {dim, dim}); `netcdf_var_dims` must be {frame, component_shape...}
     * in that order and hence `var_ndims == component_shape.size() + 1`.
     */
    NetCDFVarFrameData(
        const std::string & var_name, const nc_type & var_data_type,
        const IOSize_t & var_ndims,
        const std::vector<std::shared_ptr<NetCDFDim>> & netcdf_var_dims,
        const std::vector<IOSize_t> & component_shape);

    //! Copy constructor (deleted: see NetCDFVarBase)
    NetCDFVarFrameData(const NetCDFVarFrameData & other) = delete;

    //! Move constructor
    NetCDFVarFrameData(NetCDFVarFrameData && other) = delete;

    //! Destructor
    ~NetCDFVarFrameData() override = default;

    //! Copy assignment operator
    NetCDFVarFrameData & operator=(const NetCDFVarFrameData & other) = delete;

    //! Move assignment operator
    NetCDFVarFrameData & operator=(NetCDFVarFrameData && other) = delete;

    //! this variable owns no field; calling this is a programming error
    const muGrid::Field & get_field() const override;

    //! host-resident buffer: never needs a device staging mirror
    bool needs_mirror() const override { return false; }

    //! start = {frame, 0, 0, ...}
    std::vector<IOSize_t> get_start_global(const Index_t & frame) const override;

    //! not a local (decomposed) variable
    std::vector<IOSize_t>
    get_start_local(const Index_t & frame,
                    muGrid::Field & local_pixels) const override;

    //! count = {1, component_shape...}
    std::vector<IOSize_t> get_count_global() const override;

    //! stride = {1, 1, ...}
    std::vector<IODiff_t> get_nc_stride() const override;

    //! row-major index map over the contiguous buffer
    std::vector<IODiff_t> get_nc_imap_global() const override;
    std::vector<IODiff_t> get_nc_imap_local() const override;

    //! pointer to the owned buffer
    void * get_buf() const override;

    //! number of elements per frame (product of component_shape)
    IOSize_t get_bufcount_mpi_global() const override;

    //! Collective write: only rank 0 writes the (replicated) value, other ranks
    //! issue a zero-size request so they still participate in the collective
    //! call -- this avoids overlapping writes of the same region.
    void write(const int netcdf_id, const Index_t & tot_nb_frames,
               GlobalFieldCollection & GFC_local_pixels,
               const Index_t & frame_index,
               const Communicator & comm) override;

    //! Collective read: every rank reads the full (replicated) value.
    void read(const int netcdf_id, const Index_t & tot_nb_frames,
              GlobalFieldCollection & GFC_local_pixels,
              const Index_t & frame_index,
              const Communicator & comm) override;

    //! shape of a single frame's value (without the leading frame dimension)
    const std::vector<IOSize_t> & get_component_shape() const;

    //! size in bytes of one buffer element (derived from the data type)
    IOSize_t get_element_size() const;

    //! Set the fill value: one element in this variable's data type, which
    //! marks a missing value and is stored as its `_FillValue` attribute.
    //! nullptr selects NetCDF's default fill value for the data type.
    void set_fill_value(const void * value);

    //! true if the variable has a fill value (always when it was registered
    //! for writing; when opened from a file, if the file declares one)
    bool has_fill_value() const;

    //! pointer to the fill value (one element), nullptr if there is none
    const void * get_fill_value() const;

    //! set every element of the buffer to the fill value, i.e. mark the
    //! current frame's value as missing
    void fill_buffer();

   protected:
    std::vector<IOSize_t> component_shape{};  // shape excluding the frame dim
    IOSize_t element_size{0};                 // bytes per element
    mutable std::vector<char> buffer{};       // owned contiguous host buffer
    std::vector<char> fill_value{};           // one element, empty if none
  };

  /**
   * Class to store the NetCDF dimensions
   * (dim_vector, global_domain_grid)
   **/
  class NetCDFDimensions {
   public:
    NetCDFDimensions() = default;

    //! Copy constructor
    NetCDFDimensions(const NetCDFDimensions & other) = delete;

    //! Move constructor
    NetCDFDimensions(NetCDFDimensions && other) = delete;

    //! Destructor
    virtual ~NetCDFDimensions() = default;

    //! Copy assignment operator
    NetCDFDimensions & operator=(const NetCDFDimensions & other) = delete;

    //! Move assignment operator
    NetCDFDimensions & operator=(NetCDFDimensions && other) = delete;

    //! Add a Dimension given its base name and size
    //! returns a std::shared_ptr<NetCDFDim> to the added NetCDFDim object
    std::shared_ptr<NetCDFDim> add_dim(const std::string & dim_name,
                                       const IOSize_t & dim_size);

    //! Add all dimensions of a global Field (f, (h,) s, n, x, y, z)
    //! f: frame
    //! h: history index for state fields
    //! x: number of points in x direction
    //! y: number of points in y direction
    //! z: number of points in z direction
    //! s: number of sub points per point (pixel)
    //! n: number of DOFs per sub point
    void
    add_field_dims_global(const muGrid::Field & field,
                          std::vector<std::shared_ptr<NetCDFDim>> & field_dims,
                          std::string state_field_name = std::string{});

    //! Add all dimensions of a local Field (f, (h,) s, n, i)
    //! f: frame
    //! h: history index for state fields
    //! s: number of sub points per point (pixel)
    //! n: number of DOFs per sub point
    //! i: total number of points (pixels) in the local field
    void
    add_field_dims_local(const muGrid::Field & field,
                         std::vector<std::shared_ptr<NetCDFDim>> & field_dims,
                         const Communicator & comm,
                         std::string state_field_name = std::string{});

    //! find dimension by unique dim_name and size
    //! returns a std::shared_ptr<NetCDFDim> to the found dimension, if the
    //! dimension is not found it returns the end of the dim_vector of the
    //! NetCDFDimensions object and throws a muGrid::FielIOError.
    std::shared_ptr<NetCDFDim> find_dim(const std::string & dim_name,
                                        const IOSize_t & dim_size);

    //! find dimension only by the unique dim_name
    //! returns a std::shared_ptr<NetCDFDim> to the found dimension, if the
    //! dimension is not found it returns the end of the dim_vector of the
    //! NetCDFDimensions object and throws a muGrid::FielIOError.
    std::shared_ptr<NetCDFDim> find_dim(const std::string & dim_name);

    //! return a std::vector<std::shared_ptr<NetCDFDim>> & of all NetCDFDims
    //! belonging to the NetCDFDimensions
    const std::vector<std::shared_ptr<NetCDFDim>> & get_dim_vector() const;

   protected:
    std::vector<std::shared_ptr<NetCDFDim>> dim_vector{};
    std::vector<Index_t> global_domain_grid{0, 0, 0};
  };

  /**
   * Class to store the GLOBAL NetCDF attributes
   **/
  class NetCDFGlobalAttributes {
   public:
    NetCDFGlobalAttributes() = default;

    //! Copy constructor
    NetCDFGlobalAttributes(const NetCDFGlobalAttributes & other) = delete;

    //! Move constructor
    NetCDFGlobalAttributes(NetCDFGlobalAttributes && other) = delete;

    //! Destructor
    virtual ~NetCDFGlobalAttributes() = default;

    //! Copy assignment operator
    NetCDFGlobalAttributes &
    operator=(const NetCDFGlobalAttributes & other) = delete;

    //! Move assignment operator
    NetCDFGlobalAttributes &
    operator=(NetCDFGlobalAttributes && other) = delete;

    //! add a global attribute in all available value type versions
    template <class T>
    NetCDFGlobalAtt & add_attribute(const std::string & global_att_name,
                                    const T & value) {
      this->check_global_attribute_name(global_att_name);
      this->global_att_vector.push_back(
          std::make_shared<NetCDFGlobalAtt>(global_att_name, value));

      return *this->global_att_vector.back();
    }

    //! get a global attribute from the global_att_vector by its name
    const NetCDFGlobalAtt &
    get_attribute(const std::string & global_att_name) const;

    //! get a const std::vector<std::shared_ptr<NetCDFGlobalAtt>> of all
    //! NetCDFGlobalAtts belonging to the NetCDFGlobalAttributes object, i.e. a
    //! const view on the global_att_vector.
    const std::vector<std::shared_ptr<NetCDFGlobalAtt>>
    get_global_attribute_vector() const;

    //! get a std::vector<std::shared_ptr<NetCDFGlobalAtt>> of all
    //! NetCDFGlobalAtts belonging to the NetCDFGlobalAttributes object, i.e. a
    //! non const view on the global_att_vector.
    std::vector<std::shared_ptr<NetCDFGlobalAtt>> set_global_attribute_vector();

    //! get a std::shared_ptr<NetCDFGlobalAtt> of the NetCDFGlobalAtt with name
    //! 'global_att_name' from the global_att_vector.
    std::shared_ptr<NetCDFGlobalAtt>
    set_global_attribute(const std::string & global_att_name);

    //! get a std::vector<std::string> of all global attribute names
    std::vector<std::string> get_global_attribute_names() const;

    //! register a global attribute by its name (g_att_name), data type
    //! (g_att_data_type) and number of elements (g_att_nelems), afterwards you
    //! can read in a value of type 'void *' from a NetCDF file by e.g.
    //! ncmu_get_att()
    void register_attribute(const std::string & g_att_name,
                            const nc_type & g_att_data_type,
                            const IOSize_t & g_att_nelems);

    //! std::string todays date
    std::string todays_date() const;

    //! std::string time now
    std::string time_now() const;

    //! add the actual date and time to the global_att_vector as creation_date
    //! and creation_time
    void add_date_and_time(std::string name_prefix = "creation");

    //! add muGrid version information
    void add_muGrid_version_info();

   protected:
    //! check if the global_att_name is valid/already in use
    //! no Error -- if global_att_name is valid and was not used before
    //! Error -- if global_att_name is in use and can not be used twice
    void check_global_attribute_name(const std::string global_att_name);

    std::vector<std::shared_ptr<NetCDFGlobalAtt>> global_att_vector{};
  };

  /**
   * Class to store the NetCDF variables
   **/
  class NetCDFVariables {
   public:
    NetCDFVariables() = default;

    //! Copy constructor
    NetCDFVariables(const NetCDFVariables & other) = delete;

    //! Move constructor
    NetCDFVariables(NetCDFVariables && other) = delete;

    //! Destructor
    virtual ~NetCDFVariables() = default;

    //! Copy assignment operator
    NetCDFVariables & operator=(const NetCDFVariables & other) = delete;

    //! Move assignment operator
    NetCDFVariables & operator=(NetCDFVariables && other) = delete;

    //! Add operator for a single NetCDFVarBase
    NetCDFVariables & operator+=(std::shared_ptr<NetCDFVarBase> & rhs);

    //! Add a local or global field as variable and attach the dimensions to it.
    NetCDFVarBase &
    add_field_var(muGrid::Field & var_field,
                  const std::vector<std::shared_ptr<NetCDFDim>> & var_dims,
                  bool hidden = false);

    //! Add a local or global state field as variable and attach the dimensions
    //! to it.
    NetCDFVarBase & add_state_field_var(
        muGrid::StateField & var_state_field,
        const std::vector<std::shared_ptr<NetCDFDim>> & var_dims);

    //! Add a per-frame, grid-less variable (a NetCDFVarFrameData owning its own
    //! host buffer) and attach the dimensions to it. `component_shape` is the
    //! shape of a single frame's value; `var_dims` must be
    //! {frame, component_shape...}.
    NetCDFVarFrameData &
    add_frame_var(const std::string & var_name, const nc_type & var_data_type,
                  const std::vector<IOSize_t> & component_shape,
                  const std::vector<std::shared_ptr<NetCDFDim>> & var_dims);

    //! return a const reference on the var_vector which stores all variables
    const std::vector<std::shared_ptr<NetCDFVarBase>> & get_var_vector() const;

    //! return a non const reference on the var_vector which stores all
    //! variables to modify the NetCDFVarBase objects
    std::vector<std::shared_ptr<NetCDFVarBase>> & set_var_vector();

    //! vector of all variable names (i.e. all field names stored in variables)
    //! with exception of the book keeping variables for the local fields which
    //! can be given by get_hidden_names()
    std::vector<std::string> get_names() const;

    //! vector of all book keeping variables for the registered local fields
    std::vector<std::string> get_hidden_names() const;

    //! get a NetCDFVarBase variable from the var_vector by its unique name
    const NetCDFVarBase & get_variable(const std::string & var_name) const;

    //! get a NetCDFVarBase variable from the var_vector by its unique name
    NetCDFVarBase & get_variable(const std::string & var_name);

   protected:
    std::vector<std::shared_ptr<NetCDFVarBase>> var_vector{};
  };

  /**
   * @class FileIONetCDF
   * @brief A class for handling NetCDF files in the µGrid codebase.
   *
   * This class inherits from the FileIOBase class and provides specific
   * functionality for handling NetCDF files. NetCDF (Network Common Data
   * Format) is a self-describing, machine-independent data format that support
   * the creation, access, and sharing of array-oriented scientific data.
   *
   * @extends FileIOBase
   */
  class FileIONetCDF : public FileIOBase {
   public:
    constexpr static int MAX_NB_ATTRIBUTES{
        10};  // maximum number of allowed attributes per variable
    constexpr static int MAX_LEN_ATTRIBUTE_NAME{
        NC_MAX_NAME};  // maximum length of an attribute name
    constexpr static int MAX_NB_GLOBAL_ATTRIBUTES{
        30};  // maximum number of allowed global attributes per FileIONetCDF
              // object
    constexpr static int MAX_LEN_GLOBAL_ATTRIBUTE_NAME{
        NC_MAX_NAME};  // maximum length of an global attribute name

    enum class NetCDFMode { UndefinedMode, DefineMode, DataMode };
    //! Default constructor
    FileIONetCDF() = delete;

    /**
     * @brief Constructs a new FileIONetCDF object.
     *
     * This constructor creates a new FileIONetCDF object with the specified
     * file name, open mode, and communicator. The FileIONetCDF class is used
     * for handling NetCDF files in the µGrid codebase.
     *
     * @param file_name The name of the file to be handled. This should be a
     * valid file path.
     * @param open_mode The mode in which the file should be opened. This should
     * be a valid mode from the FileIOBase::OpenMode enumeration.
     * @param comm The communicator to be used for parallel I/O operations. If
     * not provided, a default Communicator object is used.
     */
    FileIONetCDF(const std::string & file_name,
                 const FileIOBase::OpenMode & open_mode,
                 Communicator comm = Communicator());

    /**
     * @brief Copy constructor (deleted)
     *
     * This copy constructor is deleted to prevent copying of FileIONetCDF
     * objects.
     *
     * @param other The other FileIONetCDF object to be copied.
     */
    FileIONetCDF(const FileIONetCDF & other) = delete;

    /**
     * @brief Move constructor (deleted)
     *
     * This move constructor is deleted to prevent moving of FileIONetCDF
     * objects.
     *
     * @param other The other FileIONetCDF object to be moved.
     */
    FileIONetCDF(FileIONetCDF && other) = delete;

    /**
     * @brief Destructor
     *
     * This is the destructor for the FileIONetCDF class. It is responsible for
     * freeing any resources that the object may have acquired during its
     * lifetime.
     */
    virtual ~FileIONetCDF();

    /**
     * @brief Copy assignment operator (deleted)
     *
     * This copy assignment operator is deleted to prevent copying of
     * FileIONetCDF objects.
     *
     * @param other The other FileIONetCDF object to be copied.
     * @return A reference to the current object.
     */
    FileIONetCDF & operator=(const FileIONetCDF & other) = delete;

    /**
     * @brief Move assignment operator (deleted)
     *
     * This move assignment operator is deleted to prevent moving of
     * FileIONetCDF objects.
     *
     * @param other The other FileIONetCDF object to be moved.
     * @return A reference to the current object.
     */
    FileIONetCDF & operator=(FileIONetCDF && other) = delete;

    /**
     * @brief Registers the field collections that should be written to the
     * file.
     *
     * This function should be called before the file is opened. It allows the
     * user to specify which fields from the field collection should be saved in
     * the NetCDF file.
     *
     * @param fc The field collection to be registered.
     * @param field_names A vector of names of fields from the field collection
     * that should be saved in the NetCDF file. This parameter should be used if
     * not all fields from the field collection will be written to the file
     * (default case).
     * @param state_field_unique_prefixes A vector of unique prefixes for state
     * fields.
     */
    void register_field_collection(
        muGrid::FieldCollection & fc,
        std::vector<std::string> field_names = {REGISTER_ALL_FIELDS},
        std::vector<std::string> state_field_unique_prefixes = {
            REGISTER_ALL_STATE_FIELDS}) final;

    /**
     * @brief Registers a per-frame, grid-less quantity to be written to the
     * file.
     *
     * The quantity is a small tensor (scalar/vector/tensor of shape `shape`)
     * that is replicated across all MPI ranks and stored once per frame,
     * carrying the unlimited `frame` dimension plus fixed component dimensions.
     * Unlike a field it is not tied to the grid. Must be called (like
     * register_field_collection) before the first frame is written. The value
     * for the current frame is set by writing into the buffer returned by
     * `get_frame_variable_buffer` and then calling `write`/`append_frame`.
     *
     * When the file is written, the variable gets a `_FillValue` attribute
     * (`fill_value`, or NetCDF's default fill value for `data_type` if it is
     * nullptr), the conventional NetCDF marker of a missing value. When the
     * file is read or appended to, the fill value is the one the file
     * declares, if any.
     *
     * @param name Unique variable name.
     * @param shape Shape of a single frame's value (e.g. {dim, dim}).
     * @param data_type NetCDF data type of the elements (e.g. NC_DOUBLE).
     * @param fill_value One element of type `data_type`, or nullptr.
     * @return Reference to the created variable (owns the host buffer).
     */
    NetCDFVarFrameData &
    register_frame_variable(const std::string & name,
                            const std::vector<IOSize_t> & shape,
                            const nc_type & data_type,
                            const void * fill_value = nullptr);

    /**
     * @brief Returns the registered per-frame variable `name`. Throws if there
     * is no variable of that name or if it is a field rather than a per-frame
     * variable.
     */
    NetCDFVarFrameData & get_frame_variable(const std::string & name);

    /**
     * @brief Returns the raw host buffer (and its byte size) of a registered
     * frame variable, so a caller (e.g. the Python bindings) can view/set the
     * current frame's value in place.
     */
    void * get_frame_variable_buffer(const std::string & name,
                                     IOSize_t & size_in_bytes);

    /**
     * @brief Flushes buffered data to disk.
     *
     * Forces all data written so far to be committed to the file on disk
     * (``nc_sync`` / ``ncmpi_sync``), so a reader opening the file while the
     * simulation is still running sees the frames written up to now. Without
     * it the classic/NetCDF-4 backend may buffer frames until :func:`close`;
     * the PnetCDF backend already commits collective writes. Call it after
     * :func:`append_frame` to checkpoint incrementally.
     */
    void sync();

    /**
     * @brief Closes the file.
     *
     * This function is used to close the NetCDF file after all operations are
     * done.
     */
    void close() final;

    //! Whether the file is open: not after close(), and not after the
    //! Runtime's teardown, which closes the files that are open then
    bool is_open() const { return this->netcdf_id != -1; }

    /**
     * @brief Reads the specified fields from the file.
     *
     * This function reads the fields identified by `field_names` from the
     * specified frame in the file.
     *
     * @param frame The frame from which to read the fields.
     * @param field_names A vector of names of fields to be read from the file.
     */
    void read(const Index_t & frame,
              const std::vector<std::string> & field_names) final;

    /**
     * @brief Reads all fields from the specified frame in the file.
     *
     * This function reads all fields from the specified frame in the file.
     *
     * @param frame The frame from which to read the fields.
     */
    void read(const Index_t & frame) final;

    /**
     * @brief Writes the specified fields to the file.
     *
     * This function writes the contents of all fields within the field
     * collection with the name in `field_names` to the specified frame in the
     * file.
     *
     * @param frame The frame to which to write the fields.
     * @param field_names A vector of names of fields to be written to the file.
     */
    void write(const Index_t & frame,
               const std::vector<std::string> & field_names) final;

    /**
     * @brief Writes all fields to the file.
     *
     * This function writes the contents of all fields within the field
     * collection to the specified frame in the file.
     *
     * @param frame The frame to which to write the fields.
     */
    void write(const Index_t & frame) final;

    /**
     * @brief Checks if the frame is valid and computes the corresponding
     * positive frame value for a negative frame value.
     *
     * This function checks if the frame is valid and computes the corresponding
     * positive frame value for a negative frame value. For example, if the
     * total number of frames is 5:
     * - If the input frame is -3, the output frame is 2.
     * - If the input frame is 3, the output frame is 3.
     * - If the input frame is 7 or -6, an error is thrown.
     *
     * @param frame The frame to be checked and converted. This can be a
     * positive or negative integer.
     * @return The corresponding positive frame value for the input frame.
     * @throws FileIOError If the input frame is not valid (i.e., it is greater
     * than the total number of frames or less than the negative of the total
     * number of frames).
     */
    Index_t handle_frame(Index_t frame) const;

    /**
     * @brief Checks if the frame is valid and computes the corresponding
     * positive frame value for a negative frame value (static version).
     *
     * This is a static version of the handle_frame function. It performs the
     * same operation but takes an additional parameter for the total number of
     * frames.
     *
     * @param frame The frame to be checked and converted. This can be a
     * positive or negative integer.
     * @param tot_nb_frames The total number of frames.
     * @return The corresponding positive frame value for the input frame.
     * @throws FileIOError If the input frame is not valid (i.e., it is greater
     * than the total number of frames or less than the negative of the total
     * number of frames).
     */
    static Index_t handle_frame(Index_t frame, Index_t tot_nb_frames);

    /**
     * @brief Registers a global attribute to the NetCDF file.
     *
     * This function can only be used in open_mode = FileIOBase::OpenMode::Write
     * or FileIOBase::OpenMode::Overwrite and before write() was called the
     * first time. Otherwise, there is the danger of having time expensive
     * NetCDF header expansions, which is the reason why this is prevented.
     *
     * @tparam T The type of the value to be written as a global attribute.
     * @param att_name The name of the attribute.
     * @param value The value of the attribute.
     * @throws FileIOError If the global attributes are already defined or if
     * the open mode is not Write.
     */
    template <class T>
    void write_global_attribute(const std::string & att_name, T value) {
      if (this->global_attributes_defined) {
        throw FileIOError(
            "It is forbidden to write gloabal attributes after you have called "
            "'FileIONetCDF::write()' the first time. This is to prevent "
            "probably time expensive expansions of the NetCDF header after "
            "there was data written to the NetCDF file. Therefore, please "
            "write all global attributes before you write data to your file.");
      }
      if (this->open_mode != FileIOBase::OpenMode::Write &&
          this->open_mode != FileIOBase::OpenMode::Overwrite) {
        throw FileIOError(
            "It is only possible to write global attributes when the "
            "FileIONetCDF object was open with 'FileIOBase::OpenMode::Write' "
            "or 'FileIOBase::OpenMode::Overwrite.");
      }
      this->global_attributes.add_attribute(att_name, value);
    }

    /**
     * @brief Retrieves a global attribute from the NetCDF file by its name.
     *
     * This function is used to fetch a global attribute from the NetCDF file.
     * The attribute is identified by its name.
     *
     * @param att_name The name of the attribute.
     * @return A constant reference to the NetCDFGlobalAtt object representing
     * the global attribute.
     */
    const NetCDFGlobalAtt &
    read_global_attribute(const std::string & att_name) const;

    /**
     * @brief Retrieves the names of all current global attributes in the NetCDF
     * file.
     *
     * This function is used to fetch the names of all global attributes present
     * in the NetCDF file.
     *
     * @return A constant vector of strings containing the names of all current
     * global attributes.
     */
    const std::vector<std::string> read_global_attribute_names() const;

    /**
     * @brief Updates the value or name of an existing global attribute in the
     * NetCDF file.
     *
     * This function can only be used in open_mode =
     * FileIOBase::OpenMode::Write, FileIOBase::OpenMode::Overwrite or
     * FileIOBase::OpenMode::Append. The changes are only allowed if they do not
     * lead to an increase in the size of the global attribute and the data_type
     * of the attribute is not changed.
     *
     * @tparam T The type of the new value for the global attribute.
     * @param old_att_name The current name of the attribute.
     * @param new_att_name The new name for the attribute.
     * @param new_att_value The new value for the attribute.
     * @throws FileIOError If the function is called in a mode other than Write
     * or Append, or if the attribute was not previously written to the NetCDF
     * file.
     */
    template <class T>
    void update_global_attribute(const std::string & old_att_name,
                                 const std::string & new_att_name,
                                 T new_att_value) {
      // calling this function is only allowed in write or append mode
      if (this->open_mode != FileIOBase::OpenMode::Write &&
          this->open_mode != FileIOBase::OpenMode::Overwrite &&
          this->open_mode != FileIOBase::OpenMode::Append) {
        throw FileIOError(
            "It is only possible to update global attributes when the "
            "FileIONetCDF object was open in 'FileIOBase::OpenMode::Write', "
            "'FileIOBase::OpenMode::Overwrite' or "
            "'FileIOBase::OpenMode::Append'.");
      }

      // find the old NetCDFGlobalAtt
      std::shared_ptr<NetCDFGlobalAtt> old_netcdf_global_attribute{
          this->global_attributes.set_global_attribute(old_att_name)};

      // check if the old NetCDFGlobalAtt was already written
      if (not old_netcdf_global_attribute->is_already_written_to_file()) {
        if (this->open_mode == FileIOBase::OpenMode::Write ||
            this->open_mode == FileIOBase::OpenMode::Overwrite) {
          throw FileIOError(
              "You can only update a global attribute if it was already "
              "written to the NetCDF file. It seems like the the global "
              "attribute '" +
              old_att_name +
              "' was not written to the NetCDF file up to now. In "
              "FileIOBase::OpenMode::Write and FileIOBase::OpenMode::Overwrite "
              "the global attributes are written "
              "during the first call of 'FileIONetCDF::write()' or when you "
              "close the file with 'FileIONetCDF::close()'.");
        } else if (this->open_mode == FileIOBase::OpenMode::Append) {
          throw FileIOError(
              "You can only update a global attribute if it was already "
              "written to the NetCDF file. It seems like the the global "
              "attribute '" +
              old_att_name +
              "' was not written to the NetCDF file. In "
              "'FileIOBase::OpenMode::Append' this is an unexpected "
              "behaviour and you should inform the programmers.");
        } else {
          throw FileIOError("Unexpected behaviour in "
                            "'FileIONetCDF::update_global_attribute()' pleas "
                            "inform the programmers.");
        }
      }

      // update the old global attribute value by the new one
      old_netcdf_global_attribute->update_global_attribute(new_att_name,
                                                           new_att_value);

      // PnetCDF requires define mode for ncmpi_put_att. We need to detect the
      // actual file state (which may differ from netcdf_mode tracking variable
      // when a file is opened vs created). Try to switch to define mode - if
      // already in define mode, ncmu_redef returns NC_EINDEFINE.
      bool was_in_data_mode{false};
      int status_redef{ncmu_redef(this->netcdf_id)};
      if (status_redef == NC_NOERR) {
        // Successfully switched to define mode - was in data mode before
        was_in_data_mode = true;
        this->netcdf_mode = NetCDFMode::DefineMode;
      } else if (status_redef != NC_EINDEFINE) {
        // Unexpected error
        throw FileIOError(ncmu_strerror(status_redef));
      }
      // If NC_EINDEFINE, we're already in define mode - nothing to do

      // rename the global attribute if the name has changed
      if (old_att_name != new_att_name) {
        int status{ncmu_rename_att(this->netcdf_id, NC_GLOBAL,
                                   old_att_name.c_str(), new_att_name.c_str())};
        if (status != NC_NOERR) {
          throw FileIOError(ncmu_strerror(status));
        }
      }
      // write the global attribute again to the NetCDF file
      int status{ncmu_put_att(this->netcdf_id, NC_GLOBAL,
                              old_netcdf_global_attribute->get_name().c_str(),
                              old_netcdf_global_attribute->get_data_type(),
                              old_netcdf_global_attribute->get_nelems(),
                              old_netcdf_global_attribute->get_value())};
      if (status != NC_NOERR) {
        throw FileIOError(ncmu_strerror(status));
      }

      // Return to data mode if we were in data mode before
      if (was_in_data_mode) {
        int status_enddef{ncmu_enddef(this->netcdf_id)};
        if (status_enddef != NC_NOERR && status_enddef != NC_ENOTINDEFINE) {
          throw FileIOError(ncmu_strerror(status_enddef));
        }
        this->netcdf_mode = NetCDFMode::DataMode;
      }

      this->netcdf_file_changes();
    }

   protected:
    //! open file for read/write
    //! This function is called by the constructor at instantiation.
    void open() final;

    //! register global field collection
    void register_field_collection_global(
        muGrid::GlobalFieldCollection & fc_global,
        const std::vector<std::string> & field_names,
        const std::vector<std::string> & state_field_unique_prefixes) final;

    //! register local field collection
    void register_field_collection_local(
        muGrid::LocalFieldCollection & fc_local,
        const std::vector<std::string> & field_names,
        const std::vector<std::string> & state_field_unique_prefixes) final;

    //! when registering the first global field collection, I initialise the
    //! global field collection local_pixels.
    void initialise_gfc_local_pixels(
        const muGrid::GlobalFieldCollection & fc_global);

    //! add the global pixels field associated with a local field collection to
    //! the global field collection which stores the position of the local
    //! pixels and the offsets to read the data of a local variable in a proper
    //! way.
    std::string
    register_lfc_to_gfc_local_pixels(muGrid::LocalFieldCollection & fc_local);

    //! Helper method to check if a variable with given name is already registered
    //! Throws FileIOError if duplicate is found
    void check_variable_not_registered(const NetCDFVariables & variables,
                                       const std::string & var_name,
                                       const std::string & var_type);

    //! Helper method to collect field names from state field and add to tracking
    void collect_state_field_names(muGrid::StateField & state_field);

    //! Helper method to setup variable attributes and local field info
    //! Used for both global and local field registration
    void setup_variable_metadata(NetCDFVarBase & var,
                                 const std::string & local_field_name = "");

    //! write contents of all fields within the field collection with the name
    //! in field_names that have no frame dimension.
    void write_no_frame(const std::vector<std::string> & field_names);

    //! actual call of NetCDF functions to read in the data of a single
    //! NetCDFVarBase
    // void read_netcdfvar(const Index_t & frame, const NetCDFVarBase & var);

    //! define the dimensions in the NetCDF file (to write a file)
    void define_netcdf_dimensions(NetCDFDimensions & dimensions);

    //! define the variables in the NetCDF file (to write a file)
    void define_netcdf_variables(NetCDFVariables & variables);

    //! define the variables attributes in the NetCDF file (to write a file)
    void define_netcdf_attributes(NetCDFVariables & variables);

    //! inquiry and register the dimension ids of the NetCDF file (to read or
    //! append a file)
    //! @ ndims      : number of dimensions that have to be registered, i.e.
    //!                computed by ncmu_inq().
    //! @ unlimdimid : the NetCDF dimension ID of the unlimited dimension, i.e.
    //!                computed by ncmu_inq().
    void register_netcdf_dimension_ids(std::uint64_t ndims, Index_t unlimdimid);

    //! inquiry and register the variable ids of the NetCDF file (to read or
    //! append a file)
    //! @ ndims : number of variables that have to be registered, i.e. computed
    //!           by ncmu_inq().
    void register_netcdf_variable_ids(std::uint64_t nvars);

    //! inquiry and register the attribute names of variables from the NetCDF
    //! file. Here the names are registered because attributes have no unique
    //! IDs, their numbers can change. (to read or append a file)
    void register_netcdf_attribute_names();

    //! register the values of all attributes with registered names
    void register_netcdf_attribute_values();

    //! write NetCDFGlobalAtts from global_attributes (which are not already
    //! written) this function is only called if the file was open in
    //! FileIOBase::OpenMode::Write or FileIOBase::OpenMode::Overwrite. Then it
    //! is only called twice, once in FileIONetCDF::open() and once in
    //! FileIONetCDF::write() or FileIONetCDF::close() if write() was not called
    //! before close.
    void define_global_attributes();

    //! call define global attributes and check all requiremnts and bring the
    //! NetCDF file in the correct status if necessary. If no save call is
    //! possible the function exits without doing anything
    void define_global_attributes_save_call();

    //! inquiry and register the global attribute names of variables from the
    //! NetCDF file. Here the names are registered because global attributes
    //! have no unique IDs, their numbers can change. (to read or append a file)
    void register_netcdf_global_attribute_names();

    //! register the values of all global attributes with registered names
    void register_netcdf_global_attribute_values();

    //! update the last modified flag by the current date and time
    void update_global_attribute_last_modified();

    //! save call of update_global_attribute_last_modified which checks all
    //! necessary conditions and otherwise do not call the function.
    void update_global_attribute_last_modified_save_call();

    //! stes the flag netcdf_file_changed to true if it is not already true
    void netcdf_file_changes();

    int netcdf_id{-1};  // the netcdf ID, -1 is an invalid value
    //! Registration with the Runtime, which closes the file at teardown
    //! if it is still open then (0: not registered)
    std::size_t teardown_token{0};
    NetCDFMode netcdf_mode{
        NetCDFMode::UndefinedMode};   // save the modus of the NetCDF file e.g.
                                      // after ncmu_create it is in define_mode,
                                      // thus netcdf_mode = DefineMode.
    bool netcdf_file_changed{false};  // is set to true if FileIONetCDF changes
                                      // something in the NetCDF file
    bool global_attributes_defined{
        false};  // satisfy that global attributes are only written once.
                 // "false" means they have not been written yet.

    NetCDFGlobalAttributes global_attributes;
    NetCDFDimensions dimensions;
    NetCDFVariables variables;

    // for book keeping of local field collections
    const std::string pixel{"pixel"};
    const muGrid::FieldCollection::SubPtMap_t nb_sub_pts;
    muGrid::GlobalFieldCollection GFC_local_pixels;
    bool initialised_GFC_local_pixels{false};
    std::vector<std::string> written_local_pixel_fields{};
    std::vector<std::string> read_local_pixel_fields{};

    // for book keeping of state field fields
    std::vector<std::string>
        state_field_field_names{};  // stores field names of fields which are
                                    // already registered in state fields
  };

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_FILE_IO_NETCDF_HH_
