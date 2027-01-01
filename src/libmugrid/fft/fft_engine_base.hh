/**
 * @file   fft/fft_engine_base.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   21 Dec 2024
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

#ifndef SRC_LIBMUGRID_FFT_FFT_ENGINE_BASE_HH_
#define SRC_LIBMUGRID_FFT_FFT_ENGINE_BASE_HH_

#include "mpi/cartesian_decomposition.hh"
#include "collection/field_collection_global.hh"
#include "mpi/communicator.hh"
#include "fft_backend.hh"
#include "transpose.hh"
#include "fft_utils.hh"

#include <memory>
#include <array>
#include <string>
#include <map>
#include <utility>

namespace muGrid {

/**
 * Non-templated base class for FFTEngine.
 *
 * This class contains all the domain decomposition logic, MPI setup,
 * transpose configurations, and field collection management. It is
 * inherited by the templated FFTEngine<MemorySpace> which adds the
 * memory-space-specific FFT execution logic.
 *
 * Decomposition (P = P1 * P2 ranks, see select_process_grid):
 * - Real space: X local, Y split across P2, Z split across P1 (3D), i.e.
 *   local blocks [Nx, Ny/P2, Nz/P1] ("Z-pencils" in the pencil case, or
 *   Z-slabs [Nx, Ny, Nz/P1] when P2 = 1). The real-space collection carries
 *   the user's ghost layers and doubles as the domain decomposition.
 * - Fourier space: half-complex X of length Fx = Nx/2 + 1 split across P2,
 *   Y split across P1, Z local: [Fx/P2, Ny/P1, Nz] ("X-pencils"); in 2D
 *   [Fx/P2, Ny]. No ghosts.
 * The forward transform is r2c along X, X<->Y transpose (row communicator,
 * skipped if it has one rank), c2c along Y, Y<->Z transpose (column
 * communicator, 3D), c2c along Z; the inverse runs the adjoint sequence with
 * c2r last. Every 1D transform pass costs O(N log N_alpha) for
 * N = prod_alpha N_alpha points, every transpose moves O(N / P) data per
 * rank.
 */
class FFTEngineBase : public CartesianDecomposition {
 public:
  using Parent_t = CartesianDecomposition;
  using SubPtMap_t = FieldCollection::SubPtMap_t;

  /**
   * Construct an FFT engine base and its slab or pencil decomposition.
   *
   * @param nb_domain_grid_pts  Global grid dimensions [Nx, Ny] or [Nx, Ny, Nz]
   * @param comm                MPI communicator (default: serial)
   * @param nb_ghosts_left      Ghost cells on low-index side of each dimension
   * @param nb_ghosts_right     Ghost cells on high-index side of each dimension
   * @param nb_sub_pts          Number of sub-points per pixel (optional)
   * @param device              Where to allocate field memory
   * @param decomposition       "auto" (default), "pencil" or "slab"; see
   *                            select_process_grid()
   *
   * The left ghost count and the storage width along X are padded to even
   * numbers (see the constructor implementation), so the real-space
   * collection may carry one more ghost layer along X than requested.
   */
  FFTEngineBase(const DynGridIndex & nb_domain_grid_pts,
                const Communicator & comm = Communicator(),
                const DynGridIndex & nb_ghosts_left = DynGridIndex{},
                const DynGridIndex & nb_ghosts_right = DynGridIndex{},
                const SubPtMap_t & nb_sub_pts = {},
                Device device = Device::cpu(),
                const std::string & decomposition = "auto");

  FFTEngineBase() = delete;
  FFTEngineBase(const FFTEngineBase &) = delete;
  FFTEngineBase(FFTEngineBase &&) = delete;
  //! frees the row/column subcommunicators created in the constructor
  ~FFTEngineBase() override;

  FFTEngineBase & operator=(const FFTEngineBase &) = delete;
  FFTEngineBase & operator=(FFTEngineBase &&) = delete;

  // === Transform operations (virtual, implemented by derived class) ===

  /**
   * Forward FFT: real space -> Fourier space (unnormalised),
   * F(k) = sum_x f(x) exp(-2 pi i sum_alpha k_alpha x_alpha / N_alpha),
   * stored on the half-complex grid 0 <= k_0 <= Nx/2.
   */
  virtual void fft(const Field & input, Field & output) = 0;

  /**
   * Inverse FFT: Fourier space -> real space (unnormalised),
   * f(x) = sum_k F(k) exp(+2 pi i sum_alpha k_alpha x_alpha / N_alpha), so
   * ifft(fft(f)) = N f; multiply by normalisation() = 1/N to recover f.
   */
  virtual void ifft(const Field & input, Field & output) = 0;

  // === Field registration ===

  /**
   * Register a new real-space field. Throws if field already exists.
   */
  Field & register_real_space_field(const std::string & name,
                                    Index_t nb_components = 1);

  Field & register_real_space_field(const std::string & name,
                                    const Shape_t & components);

  /**
   * Register a new Fourier-space field. Throws if field already exists.
   */
  Field & register_fourier_space_field(const std::string & name,
                                       Index_t nb_components = 1);

  Field & register_fourier_space_field(const std::string & name,
                                       const Shape_t & components);

  /**
   * Get or create a real-space field. Returns existing field if present.
   */
  Field & real_space_field(const std::string & name,
                           Index_t nb_components = 1);

  Field & real_space_field(const std::string & name,
                           const Shape_t & components);

  /**
   * Get or create a Fourier-space field. Returns existing field if present.
   */
  Field & fourier_space_field(const std::string & name,
                              Index_t nb_components = 1);

  Field & fourier_space_field(const std::string & name,
                              const Shape_t & components);

  // === Collection access ===

  GlobalFieldCollection & get_real_space_collection();
  const GlobalFieldCollection & get_real_space_collection() const;

  GlobalFieldCollection & get_fourier_space_collection();
  const GlobalFieldCollection & get_fourier_space_collection() const;

  /**
   * A per-axis quantity in the frame of the engine, or back in grid axes.
   *
   * The engine transforms in a frame (X, Y, Z) of its own, in which X is
   * the contiguous axis of the buffers and carries the real<->complex
   * transform, and Y and Z are the axes real space is distributed along.
   * Pixels are stored with the last grid axis fastest, so (X, Y, Z) are the
   * grid axes in reverse order, and this reverses the entries. The
   * transform code and everything named *_xyz is in the frame of the
   * engine; what the engine takes and hands out is in grid axes.
   */
  static DynGridIndex xyz_frame(const DynGridIndex & coord) {
    DynGridIndex reversed(coord.get_dim());
    for (Dim_t d{0}; d < coord.get_dim(); ++d) {
      reversed[d] = coord[coord.get_dim() - 1 - d];
    }
    return reversed;
  }

  // === Geometry queries ===

  //! Normalisation factor 1 / prod_alpha N_alpha of an fft/ifft round trip
  Real normalisation() const { return this->norm_factor; }

  const DynGridIndex & get_nb_fourier_grid_pts() const {
    return this->nb_fourier_grid_pts;
  }

  const DynGridIndex & get_nb_fourier_subdomain_grid_pts() const {
    return this->nb_fourier_subdomain_grid_pts;
  }

  const DynGridIndex & get_fourier_subdomain_locations() const {
    return this->fourier_subdomain_locations;
  }

  //! Process grid {P1, P2}, in the frame of the engine (see xyz_frame):
  //! P1 splits Z (real) / Y (Fourier), P2 splits Y (real) / half-complex
  //! X (Fourier). In grid axes of a 3-D grid: P1 splits the first axis in
  //! real and the second in Fourier space, P2 the second in real and the
  //! last, half-complex one in Fourier space.
  std::array<int, 2> get_process_grid() const {
    return {this->proc_grid_p1, this->proc_grid_p2};
  }

  //! This rank's coordinates {p1, p2} in the process grid
  //! (rank = p1 * P2 + p2)
  std::array<int, 2> get_process_coords() const {
    return {this->proc_coord_p1, this->proc_coord_p2};
  }

  /**
   * Get the name of the FFT backend being used.
   */
  virtual const char * get_backend_name() const = 0;

 protected:
  /**
   * Initialize the FFT infrastructure after construction.
   * Sets up work buffer collections and transpose configurations.
   */
  void initialise_fft_base();

  /**
   * Configuration for creating transposes with different nb_components.
   */
  struct TransposeConfig {
    DynGridIndex local_in;
    DynGridIndex local_out;
    Index_t global_in;
    Index_t global_out;
    Index_t axis_in;
    Index_t axis_out;
    bool use_row_comm;  //!< true = row_comm, false = col_comm
  };

  /**
   * Get or create a transpose for the given nb_components.
   *
   * get_transpose_xy: scatter X / gather Y within the row communicator.
   *   2D: the only transpose; 3D: Z-pencil [Fx, Ny/P2, Nz/P1] ->
   *   Y-pencil [Fx/P2, Ny, Nz/P1].
   * get_transpose_yz: scatter Y / gather Z within the column communicator
   *   (3D only). Y-pencil [Fx/P2, Ny, Nz/P1] -> X-pencil [Fx/P2, Ny/P1, Nz].
   */
  Transpose * get_transpose_xy(Index_t nb_components,
                               bool single_precision = false);
  Transpose * get_transpose_yz(Index_t nb_components,
                               bool single_precision = false);

  // === Process grid ===
  int proc_grid_p1{1};   //!< First dimension of process grid
  int proc_grid_p2{1};   //!< Second dimension of process grid
  int proc_coord_p1{0};  //!< This rank's p1 coordinate
  int proc_coord_p2{0};  //!< This rank's p2 coordinate

  // === Subcommunicators ===
#ifdef WITH_MPI
  //! Communicator for ranks with the same p1 (size P2); carries the X<->Y
  //! transpose in 2D and 3D
  Communicator row_comm;
  //! Communicator for ranks with the same p2 (size P1); carries the Y<->Z
  //! transpose (3D)
  Communicator col_comm;
  //! Handles of the MPI_Comm_split-created subcommunicators above. The
  //! engine owns them and frees them in the destructor (the Communicator
  //! wrapper does not own its handle); MPI context IDs are a finite
  //! resource, so leaking two per engine would eventually abort
  //! applications that construct many engines.
  MPI_Comm row_mpi_comm_handle{MPI_COMM_NULL};
  MPI_Comm col_mpi_comm_handle{MPI_COMM_NULL};
#endif

  // === Transpose operations ===
  // (nb_components, single_precision): fp32 and fp64 transposes carry
  // different MPI datatypes, so they are cached under distinct keys.
  using TransposeKey = std::tuple<Index_t, bool>;

  TransposeConfig transpose_xy_config;
  TransposeConfig transpose_yz_config;

  std::map<TransposeKey, std::unique_ptr<Transpose>> transpose_xy_cache;
  std::map<TransposeKey, std::unique_ptr<Transpose>> transpose_yz_cache;

  bool need_transpose_xy{false};
  bool need_transpose_yz{false};

  // === Work buffer collections ===
  //! Fourier-space field collection (final X-pencil layout)
  std::unique_ptr<GlobalFieldCollection> fourier_collection;

  //! Work buffer collection for Z-pencils: the r2c output along X,
  //! [Fx, Ny/P2, Nz/P1]
  std::unique_ptr<GlobalFieldCollection> work_zpencil;

  //! Work buffer collection for Y-pencils (3D only), [Fx/P2, Ny, Nz/P1]
  std::unique_ptr<GlobalFieldCollection> work_ypencil;

  // === Geometry ===
  //! In grid axes: the half-complex axis is the last one
  DynGridIndex nb_fourier_grid_pts;
  DynGridIndex nb_fourier_subdomain_grid_pts;
  DynGridIndex fourier_subdomain_locations;
  //! The same in the frame of the engine (see xyz_frame): the half-complex
  //! axis X first
  DynGridIndex nb_fourier_grid_pts_xyz;
  DynGridIndex nb_fourier_subdomain_grid_pts_xyz;
  DynGridIndex fourier_subdomain_locations_xyz;
  Real norm_factor;
  Dim_t spatial_dim;
};

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_FFT_FFT_ENGINE_BASE_HH_
