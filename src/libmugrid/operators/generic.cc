/**
 * @file   generic.cc
 *
 * @author Till Junge <till.junge@altermail.ch>
 * @author Martin Ladecký <m.ladecky@gmail.com>
 *
 * @date   23 Jun 2020
 *
 * @brief  Implementation of member functions of GenericLinearOperator
 *
 * Copyright © 2020 Till Junge, Martin Ladecký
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

#include "operators/generic.hh"
#include "core/types.hh"
#include "collection/field_collection_global.hh"
#include "grid/index_ops.hh"
#include "grid/pixels.hh"
#include "util/math.hh"
#include "grid/iterators.hh"
#include "core/exception.hh"

#include <sstream>
#include <cmath>

namespace muGrid {

    namespace {
        /**
         * The kernels address the nodal field with nb_pixel_input_components
         * sub-points per pixel and the quadrature field with nb_quad_pts
         * sub-points per pixel. A field with a different number of sub-points
         * would be read and written with the wrong strides (and, with fewer
         * sub-points, past its end), so reject it.
         */
        void check_nb_sub_pts(const Field & nodal_field, const Field & quad_field,
                              const Index_t nb_pixel_input_components,
                              const Index_t nb_quad_pts) {
            if (nodal_field.get_nb_sub_pts() != nb_pixel_input_components) {
                std::stringstream err_msg{};
                err_msg << "Sub-point mismatch: the operator reads "
                        << nb_pixel_input_components
                        << " nodal sub-point(s) per pixel, but nodal_field '"
                        << nodal_field.get_name() << "' has "
                        << nodal_field.get_nb_sub_pts() << " sub-point(s) per pixel.";
                throw RuntimeError{err_msg.str()};
            }
            if (quad_field.get_nb_sub_pts() != nb_quad_pts) {
                std::stringstream err_msg{};
                err_msg << "Sub-point mismatch: the operator writes "
                        << nb_quad_pts
                        << " quadrature point(s) per pixel, but quadrature_point_field '"
                        << quad_field.get_name() << "' has "
                        << quad_field.get_nb_sub_pts() << " sub-point(s) per pixel.";
                throw RuntimeError{err_msg.str()};
            }
        }
    }  // namespace

    /* ---------------------------------------------------------------------- */
    GenericLinearOperator::GenericLinearOperator(
        const Shape_t & offset, std::span<const Real> coefficients,
        const Shape_t & stencil_shape, const Index_t & nb_pixel_input_components,
        const Index_t & nb_quad_pts, const Index_t & nb_output_components)
        : Parent{}, offset_{offset}, coefficients_{coefficients.begin(), coefficients.end()},
          stencil_shape_{stencil_shape}, nb_pixel_input_components_{nb_pixel_input_components},
          nb_quad_pts_{nb_quad_pts}, nb_output_components_{nb_output_components},
          spatial_dim_{static_cast<Dim_t>(stencil_shape.size())},
          nb_stencil_pts_{get_nb_from_shape(stencil_shape)} {
        // Check the dimension of the coefficients array
        if (coefficients.size() != this->nb_output_components_ * this->nb_quad_pts_ * this->nb_pixel_input_components_ * this->nb_stencil_pts_) {
            std::stringstream err_msg{};
            err_msg << "Size mismatch: Expected the operator has "
                    << this->nb_output_components_ * this->nb_quad_pts_ * this->nb_pixel_input_components_ * this->nb_stencil_pts_
                    << " entries. but received an operator with "
                    << coefficients.size() << " entries";
            throw RuntimeError{err_msg.str()};
        }
    }

    /* ---------------------------------------------------------------------- */
    const GlobalFieldCollection& GenericLinearOperator::validate_fields(
        const TypedFieldBase<Real> &nodal_field,
        const TypedFieldBase<Real> &quad_field,
        bool is_transpose) const {
        // Both fields must be from the same field collection to ensure
        // compatible internal structure for pixel mapping
        if (&nodal_field.get_collection() != &quad_field.get_collection()) {
            throw RuntimeError{
                "Field collection mismatch: nodal_field and "
                "quadrature_point_field must be from the same FieldCollection"};
        }

        // Get the collection object
        const auto & collection{dynamic_cast<const GlobalFieldCollection &>(
            quad_field.get_collection())};

        // Check that fields are global
        if (collection.get_domain() !=
            FieldCollection::ValidityDomain::Global) {
            throw RuntimeError{
                "Field type error: nodal_field and quadrature_point_field "
                "must be a global field (registered in a global FieldCollection)"};
        }

        // Check that fields have the same spatial dimensions as operator
        if (collection.get_spatial_dim() != this->spatial_dim_) {
            std::stringstream err_msg{};
            err_msg << "Spatial dimension mismatch: nodal_field and "
                       "quadrature_point_field are defined in "
                    << collection.get_spatial_dim()
                    << "D space, but this convolution operator is defined in "
                    << this->spatial_dim_ << "D space";
            throw RuntimeError{err_msg.str()};
        }

        // Ghost requirements depend on operation direction:
        // - Apply reads at (p + s), needs ghosts based on positive stencil offsets
        // - Transpose reads at (p - s), needs ghosts based on negative stencil offsets
        // The check uses the same requirement the operator reports via
        // get_apply_ghost_requirement() / get_transpose_ghost_requirement().
        this->check_ghost_requirement(collection, is_transpose,
                                      "GenericLinearOperator");

        // number of sub-points per pixel must be those of the operator
        check_nb_sub_pts(nodal_field, quad_field,
                         this->nb_pixel_input_components_, this->nb_quad_pts_);

        // number of components in the fields
        Index_t nb_nodal_components{nodal_field.get_nb_components()};
        Index_t nb_quad_components{quad_field.get_nb_components()};

        // check if they match
        if (nb_quad_components != this->nb_output_components_ * nb_nodal_components) {
            std::stringstream err_msg{};
            err_msg
                << "Size mismatch: Expected a quadrature field with "
                << this->nb_output_components_ * nb_nodal_components << " components ("
                << this->nb_output_components_ << " operators × " << nb_nodal_components
                << " components in the nodal field) but received a field with "
                << nb_quad_components << " components.";
            throw RuntimeError{err_msg.str()};
        }

        return collection;
    }

    /* ---------------------------------------------------------------------- */
    const GlobalFieldCollection& GenericLinearOperator::validate_fields_generic(
        const Field &nodal_field,
        const Field &quad_field,
        bool is_transpose) const {
        // Both fields must be from the same field collection to ensure
        // compatible internal structure for pixel mapping
        if (&nodal_field.get_collection() != &quad_field.get_collection()) {
            throw RuntimeError{
                "Field collection mismatch: nodal_field and "
                "quadrature_point_field must be from the same FieldCollection"};
        }

        // Get the collection object
        const auto & collection{dynamic_cast<const GlobalFieldCollection &>(
            quad_field.get_collection())};

        // Check that fields are global
        if (collection.get_domain() !=
            FieldCollection::ValidityDomain::Global) {
            throw RuntimeError{
                "Field type error: nodal_field and quadrature_point_field "
                "must be a global field (registered in a global FieldCollection)"};
        }

        // Check that fields have the same spatial dimensions as operator
        if (collection.get_spatial_dim() != this->spatial_dim_) {
            std::stringstream err_msg{};
            err_msg << "Spatial dimension mismatch: nodal_field and "
                       "quadrature_point_field are defined in "
                    << collection.get_spatial_dim()
                    << "D space, but this convolution operator is defined in "
                    << this->spatial_dim_ << "D space";
            throw RuntimeError{err_msg.str()};
        }

        // Ghost requirements depend on operation direction
        const auto & nb_ghosts_left{collection.get_nb_ghosts_left()};
        const auto & nb_ghosts_right{collection.get_nb_ghosts_right()};

        // Base requirements for apply operation
        const auto apply_min_left{DynGridIndex(this->spatial_dim_, 0) -
                                  DynGridIndex(this->offset_)};
        const auto apply_min_right{DynGridIndex(this->stencil_shape_) -
                                   DynGridIndex(this->spatial_dim_, 1) +
                                   DynGridIndex(this->offset_)};

        // For transpose, swap left/right requirements
        const auto min_ghosts_left{is_transpose ? apply_min_right : apply_min_left};
        const auto min_ghosts_right{is_transpose ? apply_min_left : apply_min_right};

        for (Dim_t direction{0}; direction < collection.get_spatial_dim();
             ++direction) {
            if (nb_ghosts_left[direction] < min_ghosts_left[direction]) {
                std::stringstream err_msg{};
                err_msg
                    << "Ambiguous field shape: on axis " << direction
                    << ", the " << (is_transpose ? "transpose" : "apply")
                    << " operation expects a minimum of "
                    << min_ghosts_left[direction]
                    << " cells on the left, but the provided fields have only "
                    << nb_ghosts_left[direction] << " ghosts on the left.";
                throw RuntimeError{err_msg.str()};
            }
        }

        for (Dim_t direction{0}; direction < collection.get_spatial_dim();
             ++direction) {
            if (nb_ghosts_right[direction] < min_ghosts_right[direction]) {
                std::stringstream err_msg{};
                err_msg
                    << "Ambiguous field shape: on axis " << direction
                    << ", the " << (is_transpose ? "transpose" : "apply")
                    << " operation expects a minimum of "
                    << min_ghosts_right[direction]
                    << " cells on the right, but the provided fields have only "
                    << nb_ghosts_right[direction] << " ghosts on the right.";
                throw RuntimeError{err_msg.str()};
            }
        }

        // number of sub-points per pixel must be those of the operator
        check_nb_sub_pts(nodal_field, quad_field,
                         this->nb_pixel_input_components_, this->nb_quad_pts_);

        // number of components in the fields
        Index_t nb_nodal_components{nodal_field.get_nb_components()};
        Index_t nb_quad_components{quad_field.get_nb_components()};

        // check if they match
        if (nb_quad_components != this->nb_output_components_ * nb_nodal_components) {
            std::stringstream err_msg{};
            err_msg
                << "Size mismatch: Expected a quadrature field with "
                << this->nb_output_components_ * nb_nodal_components << " components ("
                << this->nb_output_components_ << " operators × " << nb_nodal_components
                << " components in the nodal field) but received a field with "
                << nb_quad_components << " components.";
            throw RuntimeError{err_msg.str()};
        }

        return collection;
    }

    /* ---------------------------------------------------------------------- */
    template<StorageOrder storage_order>
    GridTraversalParams GenericLinearOperator::compute_traversal_params(
        const GlobalFieldCollection& collection,
        Index_t nb_nodal_components,
        Index_t nb_quad_components,
        bool is_transpose) const {
        // The traversal hard-codes dense column-major pixel addressing and
        // the dof interleaving selected by the storage_order template
        // parameter; reject collections laid out differently.
        this->check_pixel_storage_order(collection, "GenericLinearOperator");
        this->check_dof_storage_order(
            collection, storage_order,
            std::max(nb_nodal_components * this->nb_pixel_input_components_,
                     nb_quad_components * this->nb_quad_pts_),
            "GenericLinearOperator");

        GridTraversalParams params;

        // Get shape of the full grid including ghosts (pad to 3D)
        auto nb_pixels_with_ghosts = pad_shape_to_3d(
            collection.get_nb_subdomain_grid_pts_with_ghosts());

        // Compute stencil requirements for the operation direction
        // Apply: reads at (p + s), needs ghosts based on positive stencil offsets
        // Transpose: reads at (p - s), needs ghosts based on negative stencil offsets
        const auto apply_min_left{DynGridIndex(this->spatial_dim_, 0) -
                                  DynGridIndex(this->offset_)};
        const auto apply_min_right{DynGridIndex(this->stencil_shape_) -
                                   DynGridIndex(this->spatial_dim_, 1) +
                                   DynGridIndex(this->offset_)};

        // For transpose, swap left/right requirements
        const auto min_left{is_transpose ? apply_min_right : apply_min_left};
        const auto min_right{is_transpose ? apply_min_left : apply_min_right};

        // Pad stencil requirements to 3D
        auto stencil_left = pad_shape_to_3d(min_left, 0);
        auto stencil_right = pad_shape_to_3d(min_right, 0);

        // Computable region: total with ghosts minus stencil requirements
        params.nx = nb_pixels_with_ghosts[0] - stencil_left[0] - stencil_right[0];
        params.ny = nb_pixels_with_ghosts[1] - stencil_left[1] - stencil_right[1];
        params.nz = nb_pixels_with_ghosts[2] - stencil_left[2] - stencil_right[2];
        params.total_pixels = params.nx * params.ny * params.nz;

        // Elements per pixel - used for base offset calculation in kernel
        // For AoS: all components/subpts are interleaved per pixel
        // For SoA: each plane has separate pixels, so elems_per_pixel = 1
        if constexpr (storage_order == StorageOrder::ArrayOfStructures) {
            params.nodal_elems_per_pixel = nb_nodal_components *
                                           this->nb_pixel_input_components_;
            params.quad_elems_per_pixel = nb_quad_components * this->nb_quad_pts_;
        } else {
            // SoA: base offset is just the pixel index
            params.nodal_elems_per_pixel = 1;
            params.quad_elems_per_pixel = 1;
        }

        // Starting pixel index based on stencil requirements (not ghost size)
        // This points to the first computable pixel
        params.start_pixel_index = stencil_left[0];
        if (nb_pixels_with_ghosts[1] > 1) {
            params.start_pixel_index += stencil_left[1] * nb_pixels_with_ghosts[0];
        }
        if (nb_pixels_with_ghosts[2] > 1) {
            params.start_pixel_index += stencil_left[2] * nb_pixels_with_ghosts[0] *
                                        nb_pixels_with_ghosts[1];
        }

        // Ghost counts (pad to 3D)
        auto ghosts_count = pad_shape_to_3d(
            collection.get_nb_ghosts_left() + collection.get_nb_ghosts_right(),
            0);

        // Row width including ghosts (full buffer width)
        params.row_width = nb_pixels_with_ghosts[0];

        // Total buffer pixels (including ghosts)
        Index_t buffer_nx = nb_pixels_with_ghosts[0];
        Index_t buffer_ny = nb_pixels_with_ghosts[1];
        Index_t buffer_nz = nb_pixels_with_ghosts[2];
        Index_t total_buffer_pixels = buffer_nx * buffer_ny * buffer_nz;

        // Total elements in buffers (for SoA indexing)
        params.total_nodal_elements = total_buffer_pixels *
                                      this->nb_pixel_input_components_;
        params.total_quad_elements = total_buffer_pixels *
                                     this->nb_quad_pts_ * this->nb_output_components_;

        // Strides depend on storage order
        if constexpr (storage_order == StorageOrder::ArrayOfStructures) {
            // AoS: components are consecutive within each pixel
            // offset = pixel_index * elems_per_pixel + elem_within_pixel
            params.nodal_stride_x = params.nodal_elems_per_pixel;
            params.nodal_stride_y = buffer_nx * params.nodal_elems_per_pixel;
            params.nodal_stride_z = params.nodal_stride_y * buffer_ny;

            params.quad_stride_x = params.quad_elems_per_pixel;
            params.quad_stride_y = buffer_nx * params.quad_elems_per_pixel;
            params.quad_stride_z = params.quad_stride_y * buffer_ny;
        } else {
            // SoA: pixels are consecutive within each component/subpoint plane
            // offset = comp * (total_pixels * subpts) + subpt * total_pixels + pixel_index
            // The strides are just pixel strides (1, buffer_nx, buffer_nx*buffer_ny)
            // because component/subpoint offsets are encoded in the sparse operator indices
            params.nodal_stride_x = 1;
            params.nodal_stride_y = buffer_nx;
            params.nodal_stride_z = buffer_nx * buffer_ny;

            params.quad_stride_x = 1;
            params.quad_stride_y = buffer_nx;
            params.quad_stride_z = buffer_nx * buffer_ny;
        }

        return params;
    }

    // Explicit template instantiations
    template GridTraversalParams GenericLinearOperator::compute_traversal_params<
        StorageOrder::ArrayOfStructures>(
        const GlobalFieldCollection&, Index_t, Index_t, bool) const;
    template GridTraversalParams GenericLinearOperator::compute_traversal_params<
        StorageOrder::StructureOfArrays>(
        const GlobalFieldCollection&, Index_t, Index_t, bool) const;

    /* ---------------------------------------------------------------------- */
    const SparseOperatorSoA<HostSpace>&
    GenericLinearOperator::get_apply_operator(
        const DynGridIndex & nb_grid_pts,
        const Index_t nb_nodal_components,
        const StorageOrder storage_order) const {
        // Check if we have a cached operator with matching parameters
        SparseOperatorCacheKey key{nb_grid_pts, nb_nodal_components,
                                   storage_order};
        if (this->cached_apply_op_.has_value() &&
            this->cached_key_.has_value() &&
            this->cached_key_.value() == key) {
            return this->cached_apply_op_.value();
        }

        // Cache invalidated - clear both operators and rebuild
        // The indices follow the layout of the host fields
        this->cached_apply_op_ =
            storage_order == StorageOrder::StructureOfArrays
                ? this->create_apply_operator<StorageOrder::StructureOfArrays>(
                      nb_grid_pts, nb_nodal_components)
                : this->create_apply_operator<StorageOrder::ArrayOfStructures>(
                      nb_grid_pts, nb_nodal_components);
        this->cached_transpose_op_.reset();
        this->cached_key_ = key;
        return this->cached_apply_op_.value();
    }

    /* ---------------------------------------------------------------------- */
    const SparseOperatorSoA<HostSpace>&
    GenericLinearOperator::get_transpose_operator(
        const DynGridIndex & nb_grid_pts,
        const Index_t nb_nodal_components,
        const StorageOrder storage_order) const {
        // Check if we have a cached operator with matching parameters
        SparseOperatorCacheKey key{nb_grid_pts, nb_nodal_components,
                                   storage_order};
        if (this->cached_transpose_op_.has_value() &&
            this->cached_key_.has_value() &&
            this->cached_key_.value() == key) {
            return this->cached_transpose_op_.value();
        }

        // Cache invalidated - clear both operators and rebuild
        // The indices follow the layout of the host fields
        this->cached_transpose_op_ =
            storage_order == StorageOrder::StructureOfArrays
                ? this->create_transpose_operator<StorageOrder::StructureOfArrays>(
                      nb_grid_pts, nb_nodal_components)
                : this->create_transpose_operator<StorageOrder::ArrayOfStructures>(
                      nb_grid_pts, nb_nodal_components);
        this->cached_apply_op_.reset();
        this->cached_key_ = key;
        return this->cached_transpose_op_.value();
    }

    /* ---------------------------------------------------------------------- */
    template<StorageOrder storage_order>
    SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_apply_operator(
        const DynGridIndex & nb_grid_pts,
        const Index_t nb_nodal_components) const {
        // Helpers for conversion between col-major index and coordinate
        const CcoordOps::Pixels kernel_pixels{DynGridIndex(this->stencil_shape_),
                                              DynGridIndex(this->offset_)};
        const CcoordOps::Pixels grid_pixels{nb_grid_pts};

        // For SoA storage order, the pixel axis is the contiguous one
        Index_t total_pixels = 1;
        for (auto dim : nb_grid_pts) {
            total_pixels *= dim;
        }

        // First pass: count non-zero entries
        const Real zero_threshold{this->zero_threshold()};
        Index_t nnz = 0;
        for (const Real& value: this->coefficients_) {
            if (std::abs(value) > zero_threshold) {
                nnz += nb_nodal_components;
            }
        }

        // Allocate SoA structure
        SparseOperatorSoA<HostSpace> sparse_op;
        sparse_op.size = nnz;
        sparse_op.quad_indices.resize(nnz);
        sparse_op.nodal_indices.resize(nnz);
        sparse_op.values.resize(nnz);
        sparse_op.quad_pt_indices.resize(nnz);

        // Second pass: fill the arrays
        // Row-major order groups entries by quad index, providing write
        // locality for apply_increment (scatter to quad_data on GPU).
        Index_t entry_idx = 0;
        // The indices on quadrature field (to write) come first
        for (Index_t i_quad=0; i_quad < this->nb_quad_pts_; ++i_quad) {
            for (Index_t i_operator=0; i_operator < this->nb_output_components_; ++i_operator) {
                // The indices on nodal field (to read)
                for (Index_t i_stencil=0; i_stencil < this->nb_stencil_pts_; ++i_stencil) {
                    for (Index_t i_node=0; i_node < this->nb_pixel_input_components_; ++i_node) {
                        // Get the entry via col-major index
                        const auto op_index{((i_stencil * this->nb_pixel_input_components_ + i_node) * this->nb_quad_pts_ + i_quad)
                                             * this->nb_output_components_ + i_operator};
                        const auto op_value{this->coefficients_[op_index]};
                        // If this is non-zero
                        if(std::abs(op_value) > zero_threshold) {
                            // For each component
                            for (Index_t i_component=0; i_component < nb_nodal_components; ++i_component) {
                                // Convert from stencil index to pixel (coordinate) offset
                                const auto stencil_offset{kernel_pixels.get_coord(i_stencil)};
                                // Then to pixel count on the field
                                const auto pixel_count{grid_pixels.get_index(stencil_offset)};

                                Index_t index_diff_nodal, index_diff_quad;
                                if constexpr (storage_order == StorageOrder::ArrayOfStructures) {
                                    // axes:  [pixel_count, i_node,                     i_component]
                                    // sizes: [nb pixels,   nb_pixel_input_components_, nb_nodal_components]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_nodal = (pixel_count * this->nb_pixel_input_components_ + i_node)
                                                       * nb_nodal_components + i_component;
                                    // axes:  [pixel (added by the kernel), i_quad,       i_operator,            i_component]
                                    // sizes: [nb pixels,                   nb_quad_pts_, nb_output_components_, nb_nodal_components]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_quad = (i_quad * this->nb_output_components_ + i_operator)
                                                      * nb_nodal_components + i_component;
                                } else {
                                    // axes:  [i_component,         i_node,                     pixel_count]
                                    // sizes: [nb_nodal_components, nb_pixel_input_components_, total_pixels]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_nodal = (i_component * this->nb_pixel_input_components_ + i_node)
                                                       * total_pixels + pixel_count;
                                    // axes:  [i_component,         i_operator,            i_quad,       pixel (added by the kernel)]
                                    // sizes: [nb_nodal_components, nb_output_components_, nb_quad_pts_, total_pixels]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_quad = ((i_component * this->nb_output_components_ + i_operator)
                                                       * this->nb_quad_pts_ + i_quad) * total_pixels;
                                }

                                // Add the entry (use [] for Array access). entry_idx only
                                // counts the non-zeros: the quadrature point is already part
                                // of the offset index_diff_quad. quad_pt_indices is not read
                                // by the apply kernels; it is kept so that apply and transpose
                                // operators have the same layout (the transpose kernels use it
                                // to look up the per-quadrature-point weights).
                                sparse_op.quad_indices[entry_idx] = index_diff_quad;
                                sparse_op.nodal_indices[entry_idx] = index_diff_nodal;
                                sparse_op.values[entry_idx] = op_value;
                                sparse_op.quad_pt_indices[entry_idx] = i_quad;
                                ++entry_idx;
                            }
                        }
                    }
                }
            }
        }
        return sparse_op;
    }

    // Explicit template instantiations for create_apply_operator
    template SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_apply_operator<StorageOrder::ArrayOfStructures>(
        const DynGridIndex&, Index_t) const;
    template SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_apply_operator<StorageOrder::StructureOfArrays>(
        const DynGridIndex&, Index_t) const;

    /* ---------------------------------------------------------------------- */
    template<StorageOrder storage_order>
    SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_transpose_operator(
        const DynGridIndex & nb_grid_pts,
        const Index_t nb_nodal_components) const {
        // Helpers for conversion between index and coordinates
        const CcoordOps::Pixels kernel_pixels{DynGridIndex(this->stencil_shape_),
                                              DynGridIndex(this->offset_)};
        const CcoordOps::Pixels grid_pixels{nb_grid_pts};

        // For SoA storage order, the pixel axis is the contiguous one
        Index_t total_pixels = 1;
        for (auto dim : nb_grid_pts) {
            total_pixels *= dim;
        }

        // First pass: count non-zero entries
        const Real zero_threshold{this->zero_threshold()};
        Index_t nnz = 0;
        for (const Real& value: this->coefficients_) {
            if (std::abs(value) > zero_threshold) {
                nnz += nb_nodal_components;
            }
        }

        // Allocate SoA structure
        SparseOperatorSoA<HostSpace> sparse_op;
        sparse_op.size = nnz;
        sparse_op.quad_indices.resize(nnz);
        sparse_op.nodal_indices.resize(nnz);
        sparse_op.values.resize(nnz);
        sparse_op.quad_pt_indices.resize(nnz);

        // Second pass: fill the arrays
        // Column-major order groups entries by nodal index, providing write
        // locality for transpose_increment (scatter to nodal_data on GPU).
        Index_t entry_idx = 0;
        // The indices on nodal field (to write) come first
        for (Index_t i_node=0; i_node < this->nb_pixel_input_components_; ++i_node) {
            // The indices on quadrature field (to read)
            for (Index_t i_stencil=0; i_stencil < this->nb_stencil_pts_; ++i_stencil) {
                for (Index_t i_quad=0; i_quad < this->nb_quad_pts_; ++i_quad) {
                    for (Index_t i_operator=0; i_operator < this->nb_output_components_; ++i_operator) {
                        // Get the entry via col-major index
                        const auto op_index{((i_stencil * this->nb_pixel_input_components_ + i_node) * this->nb_quad_pts_ + i_quad)
                                             * this->nb_output_components_ + i_operator};
                        const auto op_value{this->coefficients_[op_index]};
                        // If this is non-zero
                        if(std::abs(op_value) > zero_threshold) {
                            // For each component
                            for (Index_t i_component=0; i_component < nb_nodal_components; ++i_component) {
                                // Convert from stencil index to coordinate offset
                                const auto stencil_offset{kernel_pixels.get_coord(i_stencil)};
                                // Then to pixel count on the field
                                const auto pixel_count{grid_pixels.get_index(stencil_offset)};

                                Index_t index_diff_nodal, index_diff_quad;
                                // NOTE: pixel_count is negated for the transpose (it reads from p - s)
                                if constexpr (storage_order == StorageOrder::ArrayOfStructures) {
                                    // axes:  [-pixel_count, i_quad,       i_operator,            i_component]
                                    // sizes: [nb pixels,    nb_quad_pts_, nb_output_components_, nb_nodal_components]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_quad = ((-pixel_count * this->nb_quad_pts_ + i_quad)
                                                       * this->nb_output_components_ + i_operator)
                                                      * nb_nodal_components + i_component;
                                    // axes:  [pixel (added by the kernel), i_node,                     i_component]
                                    // sizes: [nb pixels,                   nb_pixel_input_components_, nb_nodal_components]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_nodal = i_node * nb_nodal_components + i_component;
                                } else {
                                    // axes:  [i_component,         i_operator,            i_quad,       -pixel_count]
                                    // sizes: [nb_nodal_components, nb_output_components_, nb_quad_pts_, total_pixels]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_quad = ((i_component * this->nb_output_components_ + i_operator)
                                                       * this->nb_quad_pts_ + i_quad) * total_pixels - pixel_count;
                                    // axes:  [i_component,         i_node,                     pixel (added by the kernel)]
                                    // sizes: [nb_nodal_components, nb_pixel_input_components_, total_pixels]
                                    // combined from the left: the last axis is contiguous
                                    index_diff_nodal = (i_component * this->nb_pixel_input_components_ + i_node)
                                                       * total_pixels;
                                }

                                // Add the entry (use [] for Array access)
                                sparse_op.quad_indices[entry_idx] = index_diff_quad;
                                sparse_op.nodal_indices[entry_idx] = index_diff_nodal;
                                sparse_op.values[entry_idx] = op_value;
                                sparse_op.quad_pt_indices[entry_idx] = i_quad;
                                ++entry_idx;
                            }
                        }
                    }
                }
            }
        }
        return sparse_op;
    }

    // Explicit template instantiations for create_transpose_operator
    template SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_transpose_operator<StorageOrder::ArrayOfStructures>(
        const DynGridIndex&, Index_t) const;
    template SparseOperatorSoA<HostSpace>
    GenericLinearOperator::create_transpose_operator<StorageOrder::StructureOfArrays>(
        const DynGridIndex&, Index_t) const;

    /* ---------------------------------------------------------------------- */
    void GenericLinearOperator::clear_cache() const {
        this->cached_apply_op_.reset();
        this->cached_transpose_op_.reset();
        this->cached_key_.reset();
        this->cached_device_apply_op_.reset();
        this->cached_device_transpose_op_.reset();
        this->cached_device_key_.reset();
    }

    /* ---------------------------------------------------------------------- */
    Complex GenericLinearOperator::fourier(const Eigen::VectorXd & phase) const {
        // Validate phase vector dimension
        if (phase.size() != this->spatial_dim_) {
            std::stringstream err_msg{};
            err_msg << "Phase dimension mismatch: expected phase vector of size "
                    << this->spatial_dim_ << " but received size " << phase.size();
            throw RuntimeError{err_msg.str()};
        }

        // The symbol of an operator with several outputs, quadrature points
        // or inputs is a matrix; summing its entries into one number would
        // mix unrelated components -- the x- and y-derivatives of a gradient
        // cancel. Only the scalar case has a scalar symbol.
        if (this->nb_output_components_ * this->nb_quad_pts_ *
                this->nb_pixel_input_components_ !=
            1) {
            std::stringstream err_msg{};
            err_msg << "fourier() is only defined for scalar operators (one "
                       "output component, quadrature point and input "
                       "component); this one has "
                    << this->nb_output_components_ << " x "
                    << this->nb_quad_pts_ << " x "
                    << this->nb_pixel_input_components_;
            throw RuntimeError{err_msg.str()};
        }

        // Initialize accumulator
        Complex s{0.0, 0.0};

        // Helper for conversion between index and coordinates
        const CcoordOps::Pixels kernel_pixels{DynGridIndex(this->stencil_shape_),
                                              DynGridIndex(this->offset_)};

        // Loop through all stencil points
        for (Index_t i_stencil = 0; i_stencil < this->nb_stencil_pts_; ++i_stencil) {
            // Get the coordinate of this stencil point
            const auto stencil_coord{kernel_pixels.get_coord(i_stencil)};

            // Compute the dot product: phase · coordinate
            Real arg{0.0};
            for (Index_t i = 0; i < this->spatial_dim_; ++i) {
                arg += phase(i) * static_cast<Real>(stencil_coord[i]);
            }

            // Sum all operator values for this stencil point
            Real operator_sum{0.0};
            for (Index_t i_node = 0; i_node < this->nb_pixel_input_components_; ++i_node) {
                for (Index_t i_quad = 0; i_quad < this->nb_quad_pts_; ++i_quad) {
                    for (Index_t i_operator = 0; i_operator < this->nb_output_components_; ++i_operator) {
                        // Get the entry via col-major index
                        const auto op_index{((i_stencil * this->nb_pixel_input_components_ + i_node) *
                                             this->nb_quad_pts_ + i_quad) *
                                             this->nb_output_components_ + i_operator};
                        operator_sum += this->coefficients_[op_index];
                    }
                }
            }

            // Accumulate: operator_sum * exp(2πi * arg), i.e. the symbol
            // sum_s c_s exp(2πi q·s) of the correlation (B u)_p =
            // sum_s c_s u_{p+s}
            s += operator_sum * std::exp(Complex(0.0, 2.0 * pi * arg));
        }

        return s;
    }

    /* ---------------------------------------------------------------------- */
    void GenericLinearOperator::apply(
        const TypedFieldBase<Real> & nodal_field,
        TypedFieldBase<Real> & quadrature_point_field) const {
        quadrature_point_field.set_zero();
        this->apply_increment(nodal_field, 1., quadrature_point_field);
    }
    void GenericLinearOperator::apply(
        const TypedFieldBase<Real32> & nodal_field,
        TypedFieldBase<Real32> & quadrature_point_field) const {
        quadrature_point_field.set_zero();
        this->apply_increment(nodal_field, 1.f, quadrature_point_field);
    }

    /* ---------------------------------------------------------------------- */
    template <typename T>
    void GenericLinearOperator::apply_increment_impl(
        const TypedFieldBase<T> & nodal_field, T alpha,
        TypedFieldBase<T> & quadrature_point_field) const {
        // Validate fields and get collection (generic version works for any
        // field scalar type)
        const auto & collection = this->validate_fields_generic(
            nodal_field, quadrature_point_field);

        // Get component counts
        const Index_t nb_nodal_components = nodal_field.get_nb_components();
        const Index_t nb_quad_components = quadrature_point_field.get_nb_components();

        // Compute traversal parameters for the layout of the fields
        // is_transpose=false for apply operation
        const auto storage_order{collection.get_storage_order()};
        const auto params =
            storage_order == StorageOrder::StructureOfArrays
                ? this->compute_traversal_params<
                      StorageOrder::StructureOfArrays>(
                      collection, nb_nodal_components, nb_quad_components,
                      false)
                : this->compute_traversal_params<
                      StorageOrder::ArrayOfStructures>(
                      collection, nb_nodal_components, nb_quad_components,
                      false);

        // Get cached sparse operator (row-major for write locality to quad_data)
        const auto & sparse_op = this->get_apply_operator(
            collection.get_nb_subdomain_grid_pts_with_ghosts(),
            nb_nodal_components, storage_order);

        // Get raw data pointers
        const T* nodal_data = nodal_field.data();
        T* quad_data = quadrature_point_field.data();

        // Use KernelDispatcher for backend-agnostic kernel execution
        KernelDispatcher<HostSpace>::template apply_convolution<T>(
            nodal_data, quad_data, alpha, params, sparse_op);
    }

    void GenericLinearOperator::apply_increment(
        const TypedFieldBase<Real> & nodal_field, const Real & alpha,
        TypedFieldBase<Real> & quadrature_point_field) const {
        this->apply_increment_impl<Real>(nodal_field, alpha,
                                         quadrature_point_field);
    }
    void GenericLinearOperator::apply_increment(
        const TypedFieldBase<Real32> & nodal_field, const Real32 & alpha,
        TypedFieldBase<Real32> & quadrature_point_field) const {
        this->apply_increment_impl<Real32>(nodal_field, alpha,
                                           quadrature_point_field);
    }

    /* ---------------------------------------------------------------------- */
    void GenericLinearOperator::transpose(
        const TypedFieldBase<Real> & quadrature_point_field,
        TypedFieldBase<Real> & nodal_field,
        const std::vector<Real> & weights) const {
        this->check_transpose_weights(weights, "GenericLinearOperator");
        nodal_field.set_zero();
        this->transpose_increment(quadrature_point_field, 1., nodal_field,
                                  weights);
    }
    void GenericLinearOperator::transpose(
        const TypedFieldBase<Real32> & quadrature_point_field,
        TypedFieldBase<Real32> & nodal_field,
        const std::vector<Real> & weights) const {
        this->check_transpose_weights(weights, "GenericLinearOperator");
        nodal_field.set_zero();
        this->transpose_increment(quadrature_point_field, 1.f, nodal_field,
                                  weights);
    }

    /* ---------------------------------------------------------------------- */
    template <typename T>
    void GenericLinearOperator::transpose_increment_impl(
        const TypedFieldBase<T> & quadrature_point_field, T alpha,
        TypedFieldBase<T> & nodal_field,
        const std::vector<Real> & weights) const {
        this->check_transpose_weights(weights, "GenericLinearOperator");
        // Validate fields and get collection (is_transpose=true for correct
        // ghost check; generic version works for any field scalar type)
        const auto & collection = this->validate_fields_generic(
            nodal_field, quadrature_point_field, true);

        // Get component counts
        const Index_t nb_nodal_components = nodal_field.get_nb_components();
        const Index_t nb_quad_components = quadrature_point_field.get_nb_components();

        // Compute traversal parameters for the layout of the fields
        // is_transpose=true for transpose operation
        const auto storage_order{collection.get_storage_order()};
        const auto params =
            storage_order == StorageOrder::StructureOfArrays
                ? this->compute_traversal_params<
                      StorageOrder::StructureOfArrays>(
                      collection, nb_nodal_components, nb_quad_components,
                      true)
                : this->compute_traversal_params<
                      StorageOrder::ArrayOfStructures>(
                      collection, nb_nodal_components, nb_quad_components,
                      true);

        // Get cached sparse operator (col-major for write locality to nodal_data)
        const auto & sparse_op = this->get_transpose_operator(
            collection.get_nb_subdomain_grid_pts_with_ghosts(),
            nb_nodal_components, storage_order);

        // Get raw data pointers
        T* nodal_data = nodal_field.data();
        const T* quad_data = quadrature_point_field.data();

        // Use KernelDispatcher for backend-agnostic kernel execution
        KernelDispatcher<HostSpace>::template transpose_convolution<T>(
            quad_data, nodal_data, alpha, params, sparse_op,
            weights.empty() ? nullptr : weights.data());
    }

    void GenericLinearOperator::transpose_increment(
        const TypedFieldBase<Real> & quadrature_point_field, const Real & alpha,
        TypedFieldBase<Real> & nodal_field,
        const std::vector<Real> & weights) const {
        this->transpose_increment_impl<Real>(quadrature_point_field, alpha,
                                             nodal_field, weights);
    }
    void GenericLinearOperator::transpose_increment(
        const TypedFieldBase<Real32> & quadrature_point_field,
        const Real32 & alpha, TypedFieldBase<Real32> & nodal_field,
        const std::vector<Real> & weights) const {
        this->transpose_increment_impl<Real32>(quadrature_point_field, alpha,
                                               nodal_field, weights);
    }

    /* ---------------------------------------------------------------------- */
    const std::vector<Real> & GenericLinearOperator::get_coefficients() const {
        return this->coefficients_;
    }

    /* ---------------------------------------------------------------------- */
    Shape_t GenericLinearOperator::get_offset() const {
        return this->offset_;
    }

    /* ---------------------------------------------------------------------- */
    Shape_t GenericLinearOperator::get_stencil_shape() const {
        return this->stencil_shape_;
    }

    /* ---------------------------------------------------------------------- */
    Index_t GenericLinearOperator::get_nb_quad_pts() const {
        return this->nb_quad_pts_;
    }

    /* ---------------------------------------------------------------------- */
    Index_t GenericLinearOperator::get_nb_output_components() const {
        return this->nb_output_components_;
    }

    /* ---------------------------------------------------------------------- */
    Index_t GenericLinearOperator::get_nb_input_components() const {
        return this->nb_pixel_input_components_;
    }

    /* ---------------------------------------------------------------------- */
    Dim_t GenericLinearOperator::get_spatial_dim() const {
        return this->spatial_dim_;
    }

}  // namespace muGrid
