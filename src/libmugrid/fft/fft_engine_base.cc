/**
 * @file   fft/fft_engine_base.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   21 Dec 2025
 *
 * @brief  Non-templated base class for distributed FFT engine
 *
 * Copyright (c) 2024 Lars Pastewka
 *
 * muGrid is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3, or (at
 * your option) any later version.
 *
 * muGrid is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with muGrid; see the file COPYING. If not, write to the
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

#include "fft_engine_base.hh"
#include "core/exception.hh"
#include "mpi/mpi_environment.hh"

#ifdef WITH_MPI
#include <mpi.h>
#endif

namespace muGrid {

FFTEngineBase::~FFTEngineBase() {
#ifdef WITH_MPI
  // Free the MPI_Comm_split-created subcommunicators (unless MPI has
  // already been shut down, in which case the handles are gone anyway).
  if (mpi_usable()) {
    for (MPI_Comm * handle :
         {&this->row_mpi_comm_handle, &this->col_mpi_comm_handle}) {
      if (*handle != MPI_COMM_NULL) {
        MPI_Comm_free(handle);
      }
    }
  }
#endif
}

FFTEngineBase::FFTEngineBase(const DynGridIndex & nb_domain_grid_pts,
                             const Communicator & comm,
                             const DynGridIndex & nb_ghosts_left,
                             const DynGridIndex & nb_ghosts_right,
                             const SubPtMap_t & nb_sub_pts,
                             Device device,
                             const std::string & decomposition)
    : Parent_t{comm, nb_domain_grid_pts.get_dim(), nb_sub_pts, device},
      spatial_dim{nb_domain_grid_pts.get_dim()} {
  // Validate dimensions
  if (spatial_dim < 1 || spatial_dim > 3) {
    throw RuntimeError("FFTEngine supports 1D, 2D, and 3D grids");
  }

  // The engine works in a frame (X, Y, Z) of its own, in which X is the
  // contiguous axis of the buffers and carries the real<->complex
  // transform. Pixels are stored with the last grid axis fastest, so
  // (X, Y, Z) are the grid axes in reverse order: X is the last grid axis.
  // Everything named *_xyz, and all of the transform code, is in that
  // frame; what the engine takes and hands out is in grid axes.
  const DynGridIndex nb_domain_xyz{xyz_frame(nb_domain_grid_pts)};

  // Set up the process grid (auto / pencil / slab)
  int num_ranks{comm.size()};
  select_process_grid(num_ranks, nb_domain_xyz, this->proc_grid_p1,
                      this->proc_grid_p2, decomposition);

  // Compute this rank's position in the process grid
  // The CartesianDecomposition uses subdivisions [P1, P2, 1] in grid axes
  // ([P2, 1] in 2D), in which the last axis varies fastest in the rank
  // ordering: rank = Z_idx * P2 + Y_idx
  int rank{comm.rank()};
  this->proc_coord_p1 = rank / this->proc_grid_p2;  // Z index
  this->proc_coord_p2 = rank % this->proc_grid_p2;  // Y index (varies fastest)

#ifdef WITH_MPI
  // Create row and column subcommunicators
  MPI_Comm mpi_comm = comm.get_mpi_comm();
  if (mpi_comm != MPI_COMM_NULL && num_ranks > 1) {
    // Row communicator: ranks with same p1 (carries the X<->Y transpose)
    MPI_Comm_split(mpi_comm, this->proc_coord_p1, this->proc_coord_p2,
                   &this->row_mpi_comm_handle);
    this->row_comm = Communicator(this->row_mpi_comm_handle);

    // Column communicator: ranks with same p2 (for Y<->Z transpose)
    MPI_Comm_split(mpi_comm, this->proc_coord_p2, this->proc_coord_p1,
                   &this->col_mpi_comm_handle);
    this->col_comm = Communicator(this->col_mpi_comm_handle);
  }
#endif

  // Compute the real-space subdomain distribution
  // For 1D: X is not distributed
  // For 2D: Y is distributed across P2 ranks
  // For 3D: Y is distributed across P2, Z across P1
  DynGridIndex nb_subdivisions(spatial_dim);
  nb_subdivisions[0] = 1;  // X is not distributed in real space
  if (spatial_dim >= 2) {
    nb_subdivisions[1] = this->proc_grid_p2;
    if (spatial_dim == 3) {
      nb_subdivisions[2] = this->proc_grid_p1;
    }
  }

  // Initialize the parent CartesianDecomposition
  // This sets up the real-space field collection with ghosts
  DynGridIndex effective_ghosts_left = nb_ghosts_left;
  DynGridIndex effective_ghosts_right = nb_ghosts_right;
  if (effective_ghosts_left.get_dim() == 0) {
    effective_ghosts_left = DynGridIndex(spatial_dim, 0);
  }
  if (effective_ghosts_right.get_dim() == 0) {
    effective_ghosts_right = DynGridIndex(spatial_dim, 0);
  }
  // In the frame of the engine from here on
  effective_ghosts_left = xyz_frame(effective_ghosts_left);
  effective_ghosts_right = xyz_frame(effective_ghosts_right);

  // GPU FFT backends (cuFFT) require the real array of a real<->complex
  // transform to be aligned like a complex array (16 bytes). The base
  // pointers the transform loops compute are offset from the (aligned)
  // allocation by ghost_offset + iz * Sx * Sy doubles, so they stay
  // aligned iff the left ghost count and the storage row width Sx in x
  // are both even. Pad the ghost buffers of the real-space collection
  // accordingly; the extra layer holds valid (communicated) ghost data
  // and is invisible to the interior. fft()/ifft() only accept fields of
  // this collection, so the invariant covers every transform. Host
  // engines are padded identically so that real-space fields of host and
  // device engines with the same parameters keep identical buffer
  // layouts (e.g. for deep_copy). X is never subdivided, so the padding
  // is identical on all ranks.
  effective_ghosts_left[0] += effective_ghosts_left[0] % 2;
  effective_ghosts_right[0] += (nb_domain_xyz[0] +
                                effective_ghosts_left[0] +
                                effective_ghosts_right[0]) %
                               2;

  Parent_t::initialise(nb_domain_grid_pts, xyz_frame(nb_subdivisions),
                       xyz_frame(effective_ghosts_left),
                       xyz_frame(effective_ghosts_right));

  // Compute Fourier-space dimensions and distribution
  // Fourier space has X as the half-complex dimension (Nx/2+1)
  // and is distributed as X-pencils: X across P2, Y across P1 (3D)
  this->nb_fourier_grid_pts_xyz = get_hermitian_grid_pts(nb_domain_xyz, 0);

  // Compute local Fourier subdomain
  Index_t local_fx{0}, offset_fx{0};
  Index_t local_fy{1}, offset_fy{0};
  Index_t local_fz{1}, offset_fz{0};

  if (spatial_dim == 1) {
    // 1D: X is the only dimension, no distribution
    local_fx = this->nb_fourier_grid_pts_xyz[0];
    offset_fx = 0;
  } else if (spatial_dim == 2) {
    // 2D: After transpose, X is distributed across P2, Y is full
    distribute_dimension(this->nb_fourier_grid_pts_xyz[0], this->proc_grid_p2,
                         this->proc_coord_p2, local_fx, offset_fx);
    local_fy = nb_domain_xyz[1];  // Full Y
    offset_fy = 0;
  } else {
    // 3D: The X<->Y transpose (row communicator) scatters X across P2, and
    // the Y<->Z transpose (column communicator) scatters Y across P1. The
    // final Fourier layout is therefore [Fx/P2, Ny/P1, Nz] (X-pencils).
    distribute_dimension(this->nb_fourier_grid_pts_xyz[0], this->proc_grid_p2,
                         this->proc_coord_p2, local_fx, offset_fx);
    distribute_dimension(nb_domain_xyz[1], this->proc_grid_p1,
                         this->proc_coord_p1, local_fy, offset_fy);
    // Z is fully local in Fourier space (X-pencils)
    local_fz = nb_domain_xyz[2];
    offset_fz = 0;
  }

  this->nb_fourier_subdomain_grid_pts_xyz = DynGridIndex(spatial_dim);
  this->nb_fourier_subdomain_grid_pts_xyz[0] = local_fx;
  if (spatial_dim >= 2) {
    this->nb_fourier_subdomain_grid_pts_xyz[1] = local_fy;
    if (spatial_dim == 3) {
      this->nb_fourier_subdomain_grid_pts_xyz[2] = local_fz;
    }
  }

  this->fourier_subdomain_locations_xyz = DynGridIndex(spatial_dim);
  this->fourier_subdomain_locations_xyz[0] = offset_fx;
  if (spatial_dim >= 2) {
    this->fourier_subdomain_locations_xyz[1] = offset_fy;
    if (spatial_dim == 3) {
      this->fourier_subdomain_locations_xyz[2] = offset_fz;
    }
  }

  // Initialize the Fourier collection (no ghosts in Fourier space)
  DynGridIndex fourier_no_ghosts(spatial_dim, 0);
  // In grid axes, for the collection and for the callers
  this->nb_fourier_grid_pts = xyz_frame(this->nb_fourier_grid_pts_xyz);
  this->nb_fourier_subdomain_grid_pts =
      xyz_frame(this->nb_fourier_subdomain_grid_pts_xyz);
  this->fourier_subdomain_locations =
      xyz_frame(this->fourier_subdomain_locations_xyz);
  this->fourier_collection = std::make_unique<GlobalFieldCollection>(
      this->nb_fourier_grid_pts, this->nb_fourier_subdomain_grid_pts,
      this->fourier_subdomain_locations, nb_sub_pts, fourier_no_ghosts,
      fourier_no_ghosts, device);

  // Compute normalization factor
  this->norm_factor = fft_normalization(nb_domain_xyz);

  // Initialize FFT infrastructure (work buffer collections and transposes)
  this->initialise_fft_base();
}

void FFTEngineBase::initialise_fft_base() {
  // For 1D: no work buffers or transposes needed
  if (this->spatial_dim == 1) {
    return;
  }

  // All geometry in this function is in the frame of the engine (X, Y, Z),
  // the grid axes in reverse order; the collections are made in grid axes
  const DynGridIndex nb_grid_pts{xyz_frame(this->get_nb_domain_grid_pts())};
  auto device = this->get_device();

  // Get local real-space dimensions (without ghosts)
  DynGridIndex local_real{
      xyz_frame(this->get_nb_subdomain_grid_pts_without_ghosts())};
  const DynGridIndex real_loc{
      xyz_frame(this->get_subdomain_locations_without_ghosts())};

  // Work buffer 1: After first FFT (r2c along X), Z-pencil layout
  // Shape: [Nx/2+1, Ny/P2, Nz/P1] - same Y,Z distribution as real space
  DynGridIndex zpencil_shape(this->spatial_dim);
  zpencil_shape[0] = nb_grid_pts[0] / 2 + 1;
  zpencil_shape[1] = local_real[1];
  if (this->spatial_dim == 3) {
    zpencil_shape[2] = local_real[2];
  }

  DynGridIndex zpencil_loc(this->spatial_dim);
  zpencil_loc[0] = 0;
  zpencil_loc[1] = real_loc[1];
  if (this->spatial_dim == 3) {
    zpencil_loc[2] = real_loc[2];
  }

  DynGridIndex no_ghosts(this->spatial_dim, 0);
  this->work_zpencil = std::make_unique<GlobalFieldCollection>(
      xyz_frame(get_hermitian_grid_pts(nb_grid_pts, 0)),
      xyz_frame(zpencil_shape), xyz_frame(zpencil_loc), SubPtMap_t{},
      no_ghosts, no_ghosts, device);

  if (this->spatial_dim == 3) {
    // For 3D, we need an additional work buffer for the Y-FFT step

    // After the X<->Y transpose (within the row communicator): the X
    // dimension is scattered across P2 and Y is gathered, giving Y-pencils
    // [Fx/P2, Ny, Nz/P1]. Z stays distributed across P1 because all ranks
    // in a row hold the same Z portion.
    DynGridIndex ypencil_global(3);
    ypencil_global[0] = nb_grid_pts[0] / 2 + 1;
    ypencil_global[1] = nb_grid_pts[1];
    ypencil_global[2] = nb_grid_pts[2];

    DynGridIndex ypencil_shape(3);
    ypencil_shape[0] = this->nb_fourier_subdomain_grid_pts_xyz[0];  // Fx/P2
    ypencil_shape[1] = nb_grid_pts[1];                          // Full Y
    ypencil_shape[2] = local_real[2];                           // Nz/P1

    DynGridIndex ypencil_loc(3);
    ypencil_loc[0] = this->fourier_subdomain_locations_xyz[0];
    ypencil_loc[1] = 0;  // Full Y starts at 0
    ypencil_loc[2] = zpencil_loc[2];  // Same Z offset as Z-pencil

    this->work_ypencil = std::make_unique<GlobalFieldCollection>(
        xyz_frame(ypencil_global), xyz_frame(ypencil_shape),
        xyz_frame(ypencil_loc), SubPtMap_t{}, no_ghosts, no_ghosts, device);

#ifdef WITH_MPI
    // X<->Y transpose (within row communicator): gather Y (distributed in
    // the Z-pencil), scatter X across the P2 ranks of the row. This is a
    // genuine pencil transpose; per-rank memory stays O(N^3 / P).
    if (this->row_comm.size() > 1) {
      this->need_transpose_xy = true;
      this->transpose_xy_config = {
          zpencil_shape, ypencil_shape,
          nb_grid_pts[1], this->nb_fourier_grid_pts_xyz[0], 1, 0,
          true  // use row_comm
      };
    }

    // Y<->Z transpose (within column communicator): gather Z (distributed
    // in the Y-pencil), scatter Y across the P1 ranks of the column. The
    // result is the final Fourier X-pencil layout [Fx/P2, Ny/P1, Nz].
    if (this->col_comm.size() > 1) {
      this->need_transpose_yz = true;
      this->transpose_yz_config = {
          ypencil_shape, this->nb_fourier_subdomain_grid_pts_xyz,
          nb_grid_pts[2], nb_grid_pts[1], 2, 1,
          false  // use col_comm
      };
    }
#endif
  } else {
    // 2D case: simpler, just one transpose (gather Y, scatter X)
#ifdef WITH_MPI
    if (this->row_comm.size() > 1) {
      this->need_transpose_xy = true;
      this->transpose_xy_config = {
          zpencil_shape, this->nb_fourier_subdomain_grid_pts_xyz,
          nb_grid_pts[1], this->nb_fourier_grid_pts_xyz[0], 1, 0,
          true  // use row_comm
      };
    }
#endif
  }

}

#ifdef WITH_MPI
Transpose * FFTEngineBase::get_transpose_xy(Index_t nb_components,
                                            bool single_precision) {
  if (!this->need_transpose_xy) {
    return nullptr;
  }

  TransposeKey key{nb_components, single_precision};
  auto it = this->transpose_xy_cache.find(key);
  if (it != this->transpose_xy_cache.end()) {
    return it->second.get();
  }

  const auto & cfg = this->transpose_xy_config;
  const Communicator & comm =
      cfg.use_row_comm ? this->row_comm : this->col_comm;

  auto transpose = std::make_unique<Transpose>(
      comm, cfg.local_in, cfg.local_out, cfg.global_in, cfg.global_out,
      cfg.axis_in, cfg.axis_out, nb_components,
      this->get_device().is_device(), single_precision);

  auto * ptr = transpose.get();
  this->transpose_xy_cache[key] = std::move(transpose);
  return ptr;
}

Transpose * FFTEngineBase::get_transpose_yz(Index_t nb_components,
                                            bool single_precision) {
  if (!this->need_transpose_yz) {
    return nullptr;
  }

  TransposeKey key{nb_components, single_precision};
  auto it = this->transpose_yz_cache.find(key);
  if (it != this->transpose_yz_cache.end()) {
    return it->second.get();
  }

  const auto & cfg = this->transpose_yz_config;
  const Communicator & comm =
      cfg.use_row_comm ? this->row_comm : this->col_comm;

  auto transpose = std::make_unique<Transpose>(
      comm, cfg.local_in, cfg.local_out, cfg.global_in, cfg.global_out,
      cfg.axis_in, cfg.axis_out, nb_components,
      this->get_device().is_device(), single_precision);

  auto * ptr = transpose.get();
  this->transpose_yz_cache[key] = std::move(transpose);
  return ptr;
}
#else
// Non-MPI stubs
Transpose * FFTEngineBase::get_transpose_xy(Index_t, bool) {
  return nullptr;
}
Transpose * FFTEngineBase::get_transpose_yz(Index_t, bool) {
  return nullptr;
}
#endif

Field & FFTEngineBase::register_real_space_field(const std::string & name,
                                                 Index_t nb_components) {
  return this->get_collection().register_real_field(name, nb_components);
}

Field & FFTEngineBase::register_real_space_field(const std::string & name,
                                                 const Shape_t & components) {
  return this->get_collection().register_real_field(name, components);
}

Field & FFTEngineBase::register_fourier_space_field(const std::string & name,
                                                    Index_t nb_components) {
  return this->fourier_collection->register_complex_field(name, nb_components);
}

Field & FFTEngineBase::register_fourier_space_field(const std::string & name,
                                                    const Shape_t & components) {
  return this->fourier_collection->register_complex_field(name, components);
}

Field & FFTEngineBase::real_space_field(const std::string & name,
                                        Index_t nb_components) {
  return this->get_collection().real_field(name, nb_components);
}

Field & FFTEngineBase::real_space_field(const std::string & name,
                                        const Shape_t & components) {
  return this->get_collection().real_field(name, components);
}

Field & FFTEngineBase::fourier_space_field(const std::string & name,
                                           Index_t nb_components) {
  return this->fourier_collection->complex_field(name, nb_components);
}

Field & FFTEngineBase::fourier_space_field(const std::string & name,
                                           const Shape_t & components) {
  return this->fourier_collection->complex_field(name, components);
}

GlobalFieldCollection & FFTEngineBase::get_real_space_collection() {
  return this->get_collection();
}

const GlobalFieldCollection & FFTEngineBase::get_real_space_collection() const {
  return this->get_collection();
}

GlobalFieldCollection & FFTEngineBase::get_fourier_space_collection() {
  return *this->fourier_collection;
}

const GlobalFieldCollection &
FFTEngineBase::get_fourier_space_collection() const {
  return *this->fourier_collection;
}

}  // namespace muGrid
