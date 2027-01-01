#include "bind_py_declarations.hh"

#include "mpi/decomposition.hh"
#include "mpi/cartesian_decomposition.hh"
#include "field/field.hh"
#include "collection/field_collection.hh"
#include "memory/device.hh"
#include "util/python_helpers.hh"

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

using muGrid::Decomposition;
using muGrid::CartesianDecomposition;
using muGrid::Communicator;
using muGrid::Device;
using muGrid::Int;
using muGrid::Index_t;
using muGrid::DynGridIndex;
using muGrid::Real;
using muGrid::Field;
using muGrid::py_coords;
using muGrid::to_tuple;
using Pixels_t = muGrid::CcoordOps::Pixels;
using pybind11::literals::operator""_a;

namespace py = pybind11;

// A helper class that bounces calls to virtual methods back to Python
class PyDecomposition : public Decomposition {
   public:
    // Inherit the constructors
    using Decomposition::Decomposition;

    // Trampoline (one for each virtual function)

    void communicate_ghosts(const Field & field) const override {
        PYBIND11_OVERRIDE_PURE(void, Decomposition, communicate_ghosts, field);
    }

    void communicate_ghosts(const std::string & field_name) const override {
        PYBIND11_OVERRIDE_PURE(void, Decomposition, communicate_ghosts,
                               field_name);
    }

    void reduce_ghosts(const Field & field) const override {
        PYBIND11_OVERRIDE_PURE(void, Decomposition, reduce_ghosts, field);
    }

    void reduce_ghosts(const std::string & field_name) const override {
        PYBIND11_OVERRIDE_PURE(void, Decomposition, reduce_ghosts, field_name);
    }
};

// Bind abstract class Decomposition
void add_decomposition(py::module & mod) {
    py::class_<Decomposition, PyDecomposition>(mod, "Decomposition",
        R"pbdoc(
        Abstract base class for domain decomposition strategies.

        A Decomposition handles the distribution of grid points across MPI ranks
        and the communication of ghost (halo) values between neighboring ranks.

        This is an abstract class - use ``CartesianDecomposition`` for the
        concrete implementation.

        See Also
        --------
        CartesianDecomposition : Cartesian domain decomposition with ghost handling
        )pbdoc")
        .def(py::init<>())
        .def(
            "communicate_ghosts",
            [](const Decomposition & self, const Field & field) {
                self.communicate_ghosts(field);
            },
            "field"_a,
            R"pbdoc(
            Fill ghost buffers with values from neighboring subdomains.

            This copies boundary values from neighboring ranks into the local
            ghost regions, enabling stencil operations that access neighbor values.

            Parameters
            ----------
            field : Field
                The field whose ghost values should be updated
            )pbdoc")
        .def(
            "communicate_ghosts",
            [](const Decomposition & self, std::string field_name) {
                self.communicate_ghosts(field_name);
            },
            "field_name"_a,
            "Fill ghost buffers by field name.")
        .def(
            "reduce_ghosts",
            [](const Decomposition & self, const Field & field) {
                self.reduce_ghosts(field);
            },
            "field"_a,
            R"pbdoc(
            Accumulate ghost buffer contributions back to interior domain.

            This is the adjoint (transpose) of ``communicate_ghosts()``. It sums
            contributions from ghost regions back into the interior domain values
            and zeroes the ghosts. Use it for code that scatters into ghost
            buffers. muGrid's operator
            transposes (e.g. the FEM divergence) do not: they gather from the
            communicated input ghosts and write only owned points, so their
            results must not be reduced.

            Parameters
            ----------
            field : Field
                The field whose ghost contributions should be accumulated
            )pbdoc")
        .def(
            "reduce_ghosts",
            [](const Decomposition & self, std::string field_name) {
                self.reduce_ghosts(field_name);
            },
            "field_name"_a,
            "Accumulate ghost contributions by field name.");
}

// Bind class Cartesian Decomposition
void add_cartesian_decomposition(py::module & mod) {
    py::class_<CartesianDecomposition, Decomposition>(mod,
                                                      "CartesianDecomposition",
        R"pbdoc(
        Cartesian domain decomposition with ghost layer handling.

        CartesianDecomposition partitions a global grid into subdomains for
        parallel processing with MPI. Each rank owns a rectangular subdomain
        and can have ghost (halo) layers for accessing neighboring values.

        This class owns a GlobalFieldCollection and provides methods to register
        fields and communicate ghost values between MPI ranks.

        Parameters
        ----------
        comm : Communicator
            MPI communicator
        nb_domain_grid_pts : tuple of int
            Global grid dimensions (Nx, Ny) or (Nx, Ny, Nz)
        nb_subdivisions : tuple of int
            Number of subdivisions in each direction for domain decomposition
        nb_ghosts_left : tuple of int
            Ghost layers on low-index side of each dimension
        nb_ghosts_right : tuple of int
            Ghost layers on high-index side of each dimension
        sub_pts : dict, optional
            Mapping of sub-point names to counts (e.g., {"quad": 4})
        device : Device, optional
            Where to allocate field memory (default: Device.cpu())

        Attributes
        ----------
        collection : GlobalFieldCollection
            The underlying field collection
        coords : ndarray
            Fractional coordinates (global index / N per axis) of each pixel,
            shape (dim, *nb_subdomain_grid_pts), excluding ghosts
        coordsg : ndarray
            Fractional coordinates including ghost pixels
        icoords : ndarray
            Global integer indices of each pixel, shape
            (dim, *nb_subdomain_grid_pts), excluding ghosts
        icoordsg : ndarray
            Global integer indices including ghost pixels
        nb_domain_grid_pts : tuple of int
            Global grid dimensions
        nb_subdomain_grid_pts : tuple of int
            Local subdomain dimensions (excluding ghosts)
        subdomain_locations : tuple of int
            Starting indices of local subdomain in global grid

        Examples
        --------
        >>> from muGrid import Communicator, CartesianDecomposition
        >>> comm = Communicator()
        >>> decomp = CartesianDecomposition(
        ...     comm, (64, 64, 64), (1, 1, 1), (1, 1, 1), (1, 1, 1)
        ... )
        >>> field = decomp.collection.real_field("temperature")
        >>> decomp.communicate_ghosts(field)
        )pbdoc")
        .def(py::init<const Communicator &, const DynGridIndex &,
                      const DynGridIndex &, const DynGridIndex &,
                      const DynGridIndex &,
                      const muGrid::FieldCollection::SubPtMap_t &,
                      Device, muGrid::StorageOrder>(),
             "comm"_a, "nb_domain_grid_pts"_a, "nb_subdivisions"_a,
             "nb_ghosts_left"_a, "nb_ghosts_right"_a,
             "sub_pts"_a = muGrid::FieldCollection::SubPtMap_t{},
             "device"_a = Device::cpu(),
             "storage_order"_a = muGrid::StorageOrder::ArrayOfStructures)
        .def_property_readonly(
            "collection",
            py::overload_cast<>(&CartesianDecomposition::get_collection,
                                py::const_),
            "Get the underlying GlobalFieldCollection.")
        .def("begin_communicate_ghosts",
             &CartesianDecomposition::begin_communicate_ghosts, "field"_a,
             R"pbdoc(
             Start ``communicate_ghosts(field)`` without waiting for the last
             axis.

             The ghosts along every axis but the last are filled on return; the
             exchange along the last axis -- the one a slab decomposition
             distributes -- is left in flight, so work that reads none of its
             ghosts can overlap it. ``end_communicate_ghosts(field)`` completes
             it. Where there is nothing to overlap this is
             ``communicate_ghosts`` and the end is a no-op (see
             ``overlaps_ghost_communication``). Collective.
             )pbdoc")
        .def("end_communicate_ghosts",
             &CartesianDecomposition::end_communicate_ghosts, "field"_a,
             "Complete begin_communicate_ghosts(field). Collective.")
        .def_property_readonly(
            "overlaps_ghost_communication",
            &CartesianDecomposition::overlaps_ghost_communication,
            "Whether begin_communicate_ghosts leaves the last axis's exchange "
            "in flight (False: it does the whole exchange itself).")
        .def_property_readonly("nb_subdivisions",
                               [](const CartesianDecomposition & self) {
                                   return muGrid::to_tuple(self.get_nb_subdivisions());
                               },
                               "Number of subdivisions in each direction.")
        .def_property_readonly("nb_domain_grid_pts",
                               [](const CartesianDecomposition & self) {
                                   return muGrid::to_tuple(self.get_nb_domain_grid_pts());
                               },
                               "Global grid dimensions.")
        .def_property_readonly(
            "nb_subdomain_grid_pts",
            [](const CartesianDecomposition & self) {
                return muGrid::to_tuple(
                    self.get_nb_subdomain_grid_pts_without_ghosts());
            },
            "Local subdomain dimensions (excluding ghosts).")
        .def_property_readonly(
            "subdomain_locations",
            [](const CartesianDecomposition & self) {
                return muGrid::to_tuple(
                    self.get_subdomain_locations_without_ghosts());
            },
            "Starting indices of local subdomain in global grid.")
        .def_property_readonly(
            "nb_subdomain_grid_pts_with_ghosts",
            [](const CartesianDecomposition & self) {
                return muGrid::to_tuple(
                    self.get_nb_subdomain_grid_pts_with_ghosts());
            },
            "Local subdomain dimensions (including ghosts).")
        .def_property_readonly(
            "subdomain_locations_with_ghosts",
            [](const CartesianDecomposition & self) {
                return muGrid::to_tuple(
                    self.get_subdomain_locations_with_ghosts());
            },
            "Starting indices including ghost offset.")
        .def_property_readonly("coords",
                               [](const CartesianDecomposition & self) {
                                   return py_coords<Real, false>(self);
                               },
                               "Fractional coordinates, global index / N "
                               "(excluding ghosts).")
        .def_property_readonly("icoords",
                               [](const CartesianDecomposition & self) {
                                   return py_coords<Int, false>(self);
                               },
                               "Integer indices (excluding ghosts).")
        .def_property_readonly("coordsg",
                               [](const CartesianDecomposition & self) {
                                   return py_coords<Real, true>(self);
                               },
                               "Fractional coordinates, global index / N "
                               "(including ghosts).")
        .def_property_readonly("icoordsg",
                               [](const CartesianDecomposition & self) {
                                   return py_coords<Int, true>(self);
                               },
                               "Integer indices (including ghosts).")
        .def_property_readonly("is_on_device",
                               &CartesianDecomposition::is_on_device,
                               "True if field data is on GPU device.")
        .def_property_readonly("device",
                               &CartesianDecomposition::get_device,
                               "Device where field data is allocated.");
}

// Combined binding function
void add_decomposition_classes(py::module & mod) {
    add_decomposition(mod);
    add_cartesian_decomposition(mod);
}
