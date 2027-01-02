/**
 * @file   generic_gpu.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   19 Dec 2025
 *
 * @brief  GPU implementations of GenericLinearOperator methods for device memory
 *
 * This file is compiled with the CUDA or HIP compiler depending on which
 * GPU backend is enabled. The implementation uses DefaultDeviceSpace which
 * resolves to CUDASpace or ROCmSpace at compile time.
 *
 * Copyright © 2024 Lars Pastewka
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

// Include cassert first as some headers use assert
#include <cassert>
#include <map>

#include "operators/generic.hh"
#include "collection/field_collection_global.hh"
#include "memory/array.hh"
#include "memory/device_alloc.hh"
#include "memory/gpu_runtime.hh"

namespace muGrid {

    namespace {
        /**
         * Device buffer for the quadrature weights of a transpose, one per
         * thread and device: threads that shared one would compute with the
         * weights of each other. Kept between calls, so that only the first
         * one of a thread (or one with more weights) asks the memory plan for
         * it; never freed, like the other device scratch buffers.
         */
        Real * weights_scratch(std::size_t nb_weights) {
            struct Scratch {
                Real * ptr{nullptr};
                std::size_t size{0};
            };
            thread_local std::map<int, Scratch> per_device;
            Scratch & scratch{per_device[gpu_get_device()]};
            if (nb_weights > scratch.size) {
                if (scratch.ptr != nullptr) {
                    device_deallocate(scratch.ptr);
                    scratch.ptr = nullptr;
                    scratch.size = 0;
                }
                scratch.ptr = static_cast<Real *>(device_allocate(
                    nb_weights * sizeof(Real), "transpose-weights-scratch"));
                scratch.size = nb_weights;
            }
            return scratch.ptr;
        }
    }  // namespace

    /* ---------------------------------------------------------------------- */
    void GenericLinearOperator::apply(
        const TypedFieldBase<Real, DefaultDeviceSpace> & nodal_field,
        TypedFieldBase<Real, DefaultDeviceSpace> & quadrature_point_field) const {
        quadrature_point_field.set_zero();
        this->apply_increment(nodal_field, 1., quadrature_point_field);
    }
    void GenericLinearOperator::apply(
        const TypedFieldBase<Real32, DefaultDeviceSpace> & nodal_field,
        TypedFieldBase<Real32, DefaultDeviceSpace> & quadrature_point_field)
        const {
        quadrature_point_field.set_zero();
        this->apply_increment(nodal_field, 1.f, quadrature_point_field);
    }

    /* ---------------------------------------------------------------------- */
    template <typename T>
    void GenericLinearOperator::apply_increment_device_impl(
        const TypedFieldBase<T, DefaultDeviceSpace> & nodal_field, T alpha,
        TypedFieldBase<T, DefaultDeviceSpace> & quadrature_point_field) const {
        DeviceGuard device_guard{nodal_field.get_device_id()};
        // Validate fields using generic version that works with base Field
        const auto & collection = this->validate_fields_generic(nodal_field,
                                                                quadrature_point_field);

        // Get component counts
        const Index_t nb_nodal_components = nodal_field.get_nb_components();
        const Index_t nb_quad_components = quadrature_point_field.get_nb_components();

        // Compute traversal parameters (use device storage order)
        // is_transpose=false for apply operation
        const auto params = this->compute_traversal_params(
            collection, nb_nodal_components, nb_quad_components, false);

        // Ensure the device sparse operator is cached (built on the host with
        // device storage-order indices and copied over on a cache miss)
        this->get_device_apply_operator<DefaultDeviceSpace>(
            collection.get_nb_subdomain_grid_pts_with_ghosts(),
            nb_nodal_components);

        // Get raw data pointers from device fields
        const T* nodal_data = nodal_field.view().data();
        T* quad_data = quadrature_point_field.view().data();

        // Use device kernel
        this->apply_on_device<DefaultDeviceSpace, T>(
            nodal_data, quad_data, alpha, params);
    }

    void GenericLinearOperator::apply_increment(
        const TypedFieldBase<Real, DefaultDeviceSpace> & nodal_field,
        const Real & alpha,
        TypedFieldBase<Real, DefaultDeviceSpace> & quadrature_point_field) const {
        this->apply_increment_device_impl<Real>(nodal_field, alpha,
                                                quadrature_point_field);
    }
    void GenericLinearOperator::apply_increment(
        const TypedFieldBase<Real32, DefaultDeviceSpace> & nodal_field,
        const Real32 & alpha,
        TypedFieldBase<Real32, DefaultDeviceSpace> & quadrature_point_field)
        const {
        this->apply_increment_device_impl<Real32>(nodal_field, alpha,
                                                  quadrature_point_field);
    }

    /* ---------------------------------------------------------------------- */
    void GenericLinearOperator::transpose(
        const TypedFieldBase<Real, DefaultDeviceSpace> & quadrature_point_field,
        TypedFieldBase<Real, DefaultDeviceSpace> & nodal_field,
        const std::vector<Real> & weights) const {
        this->check_transpose_weights(weights, "GenericLinearOperator");
        nodal_field.set_zero();
        this->transpose_increment(quadrature_point_field, 1., nodal_field, weights);
    }
    void GenericLinearOperator::transpose(
        const TypedFieldBase<Real32, DefaultDeviceSpace> & quadrature_point_field,
        TypedFieldBase<Real32, DefaultDeviceSpace> & nodal_field,
        const std::vector<Real> & weights) const {
        this->check_transpose_weights(weights, "GenericLinearOperator");
        nodal_field.set_zero();
        this->transpose_increment(quadrature_point_field, 1.f, nodal_field,
                                  weights);
    }

    /* ---------------------------------------------------------------------- */
    template <typename T>
    void GenericLinearOperator::transpose_increment_device_impl(
        const TypedFieldBase<T, DefaultDeviceSpace> & quadrature_point_field,
        T alpha, TypedFieldBase<T, DefaultDeviceSpace> & nodal_field,
        const std::vector<Real> & weights) const {
        DeviceGuard device_guard{quadrature_point_field.get_device_id()};
        this->check_transpose_weights(weights, "GenericLinearOperator");
        // Validate fields using generic version
        const auto & collection = this->validate_fields_generic(nodal_field,
                                                                quadrature_point_field,
                                                                true);

        // Get component counts
        const Index_t nb_nodal_components = nodal_field.get_nb_components();
        const Index_t nb_quad_components = quadrature_point_field.get_nb_components();

        // Compute traversal parameters (use device storage order)
        // is_transpose=true for transpose operation
        const auto params = this->compute_traversal_params(
            collection, nb_nodal_components, nb_quad_components, true);

        // Ensure the device sparse operator is cached (built on the host with
        // device storage-order indices and copied over on a cache miss)
        this->get_device_transpose_operator<DefaultDeviceSpace>(
            collection.get_nb_subdomain_grid_pts_with_ghosts(),
            nb_nodal_components);

        // Get raw data pointers from device fields
        T* nodal_data = nodal_field.view().data();
        const T* quad_data = quadrature_point_field.view().data();

        // Copy weights to device if provided, then run kernel. Weights stay in
        // double on the device; the kernel casts them to T.
        if (weights.empty()) {
            this->transpose_on_device<DefaultDeviceSpace, T>(
                quad_data, nodal_data, alpha, params, nullptr);
        } else {
            Real * d_weights{weights_scratch(weights.size())};
            deep_copy<Real, DefaultDeviceSpace, HostSpace>(
                d_weights, weights.data(), weights.size());
            this->transpose_on_device<DefaultDeviceSpace, T>(
                quad_data, nodal_data, alpha, params, d_weights);
            // The kernel launch is asynchronous, and the next call
            // overwrites or replaces the buffer
            GPU_STREAM_SYNCHRONIZE_DEFAULT();
        }
    }

    void GenericLinearOperator::transpose_increment(
        const TypedFieldBase<Real, DefaultDeviceSpace> & quadrature_point_field,
        const Real & alpha,
        TypedFieldBase<Real, DefaultDeviceSpace> & nodal_field,
        const std::vector<Real> & weights) const {
        this->transpose_increment_device_impl<Real>(quadrature_point_field,
                                                    alpha, nodal_field, weights);
    }
    void GenericLinearOperator::transpose_increment(
        const TypedFieldBase<Real32, DefaultDeviceSpace> & quadrature_point_field,
        const Real32 & alpha,
        TypedFieldBase<Real32, DefaultDeviceSpace> & nodal_field,
        const std::vector<Real> & weights) const {
        this->transpose_increment_device_impl<Real32>(
            quadrature_point_field, alpha, nodal_field, weights);
    }

}  // namespace muGrid
