/**
 * @file   fft/fft_engine.hh
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   18 Dec 2024
 *
 * @brief  Distributed FFT engine with slab or pencil decomposition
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

#ifndef SRC_LIBMUGRID_FFT_FFT_ENGINE_HH_
#define SRC_LIBMUGRID_FFT_FFT_ENGINE_HH_

#include <array>
#include <optional>
#include <type_traits>
#include <sstream>

#include "fft_engine_base.hh"
#include "fft_backend_traits.hh"
#include "memory/array.hh"
#include "field/field_typed.hh"
#include "core/exception.hh"

#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
#include "memory/gpu_runtime.hh"
#endif

namespace muGrid {

/**
 * Distributed FFT engine using slab or pencil decomposition.
 *
 * This class provides distributed FFT operations on structured grids with
 * MPI parallelization. In 3D it uses a slab decomposition (Z split across
 * P ranks, one transpose) when P <= Nz and a pencil decomposition (Y and Z
 * split across P2 x P1 ranks, two transposes) otherwise; pencils keep every
 * rank busy up to P = min(Nz, Ny) * min(Ny, Nx/2+1) instead of P = Nz. See
 * FFTEngineBase for the layouts.
 *
 * The forward transform is the unnormalised real-to-complex DFT
 * F(k) = sum_x f(x) exp(-2 pi i sum_alpha k_alpha x_alpha / N_alpha); only
 * the half-complex range 0 <= k_0 <= Nx/2 is stored, since
 * F(-k) = conj(F(k)) for real f. It is computed as a sequence of 1D passes,
 * r2c along X, then c2c along Y and Z, interleaved with MPI transposes that
 * make the next axis local. The inverse runs the adjoint sequence and ends
 * with c2r along X; ifft(fft(f)) = N f with N = prod_alpha N_alpha, see
 * normalisation(). When the transformed axes are all local (serial engine,
 * or the X-Y plane of a slab) a backend with N-D support performs them in one
 * planned call instead.
 *
 * Key features:
 * - Supports 1D (serial only), 2D and 3D grids
 * - Handles arbitrary ghost buffer configurations in real space
 * - No ghosts in Fourier space (hard assumption)
 * - Compile-time memory space selection (Host, CUDA, HIP)
 * - Unnormalized transforms (like FFTW)
 * - Batched over all per-pixel degrees of freedom (components x sub-points)
 *
 * The engine owns field collections for both real and Fourier space, and
 * work buffers for intermediate results during the distributed FFT.
 *
 * @tparam MemorySpace The memory space for work buffers (HostSpace, CUDASpace,
 * ROCmSpace)
 */
template <typename MemorySpace>
class FFTEngine : public FFTEngineBase {
 public:
  using Parent_t = FFTEngineBase;
  using WorkBuffer = Array<Complex, MemorySpace>;

  /**
   * Construct an FFT engine with slab or pencil decomposition.
   *
   * @param nb_domain_grid_pts  Global grid dimensions [Nx, Ny] or [Nx, Ny, Nz]
   * @param comm                MPI communicator (default: serial)
   * @param nb_ghosts_left      Ghost cells on low-index side of each dimension
   * @param nb_ghosts_right     Ghost cells on high-index side of each dimension
   * @param nb_sub_pts          Number of sub-points per pixel (optional)
   * @param device              Device for field memory allocation (optional,
   *                            default uses memory space's default device)
   * @param decomposition       "auto" (default), "pencil" or "slab"; see
   *                            select_process_grid()
   */
  FFTEngine(const DynGridIndex & nb_domain_grid_pts,
            const Communicator & comm = Communicator(),
            const DynGridIndex & nb_ghosts_left = DynGridIndex{},
            const DynGridIndex & nb_ghosts_right = DynGridIndex{},
            const SubPtMap_t & nb_sub_pts = {},
            Device device = memory_space_to_device<MemorySpace>(),
            const std::string & decomposition = "auto",
            StorageOrder storage_order = StorageOrder::ArrayOfStructures)
      : Parent_t{nb_domain_grid_pts, comm, nb_ghosts_left, nb_ghosts_right,
                 nb_sub_pts, device, decomposition, storage_order},
        backend{create_fft_backend<MemorySpace>()} {
    // Only a decomposed engine hands transform output to MPI, which is not
    // ordered against the FFT stream; see FFT1DBackend::set_nd_host_sync.
    this->backend->set_nd_host_sync(comm.size() > 1);
  }

  FFTEngine() = delete;
  FFTEngine(const FFTEngine &) = delete;
  FFTEngine(FFTEngine &&) = delete;
  ~FFTEngine() override = default;

  FFTEngine & operator=(const FFTEngine &) = delete;
  FFTEngine & operator=(FFTEngine &&) = delete;

  // === Transform operations ===

  /**
   * Throws unless the (real-space, Fourier-space) field pair is
   * (Real, Complex) or (Real32, Complex32). The transform paths cast the
   * raw data pointers to the element type implied by this pairing, so any
   * other combination would read or write out of bounds.
   */
  static void check_transform_dtypes(const Field & real_field,
                                     const Field & fourier_field,
                                     const char * name) {
    const auto real_td{real_field.get_type_descriptor()};
    const auto fourier_td{fourier_field.get_type_descriptor()};
    const bool valid_pair{(real_td == TypeDescriptor::Real &&
                           fourier_td == TypeDescriptor::Complex) ||
                          (real_td == TypeDescriptor::Real32 &&
                           fourier_td == TypeDescriptor::Complex32)};
    if (!valid_pair) {
      std::stringstream error{};
      error << name << ": unsupported field type combination; the "
            << "real-space field has element type "
            << type_descriptor_name(real_td)
            << " and the Fourier-space field has element type "
            << type_descriptor_name(fourier_td)
            << ", but only the pairs (Real, Complex) and "
               "(Real32, Complex32) are supported";
      throw RuntimeError(error.str());
    }
  }

  /**
   * Transforms batch over all per-pixel degrees of freedom: the component
   * and sub-point axes are both pure batch axes, so a field with several
   * sub-points is transformed as nb_components * nb_sub_pts independent
   * scalar fields (batching over the component count alone would mix the
   * sub-points of neighbouring pixels). Input and output must agree in both counts
   * strictly -- not just in their product -- so field shapes keep their
   * meaning across the transform. Returns the batch size
   * nb_dof_per_pixel = nb_components * nb_sub_pts.
   */
  static Index_t check_nb_dof(const Field & input, const Field & output) {
    if (input.get_nb_components() != output.get_nb_components() ||
        input.get_nb_sub_pts() != output.get_nb_sub_pts()) {
      std::stringstream error{};
      error << "Input and output fields must have the same number of "
               "components and sub-points; the input field has "
            << input.get_nb_components() << " component(s) on "
            << input.get_nb_sub_pts() << " sub-point(s), the output field "
            << output.get_nb_components() << " component(s) on "
            << output.get_nb_sub_pts() << " sub-point(s)";
      throw RuntimeError(error.str());
    }
    return input.get_nb_dof_per_pixel();
  }

  void fft(const Field & input, Field & output) override {
    check_transform_dtypes(input, output, "fft");
    // Verify fields belong to correct collections
    if (&input.get_collection() != &this->get_collection()) {
      throw RuntimeError(
          "Input field must belong to the real-space collection");
    }
    if (&output.get_collection() != &this->get_fourier_space_collection()) {
      throw RuntimeError(
          "Output field must belong to the Fourier-space collection");
    }

    // Verify field is in correct memory space
    bool input_on_device{input.is_on_device()};
    bool output_on_device{output.is_on_device()};
    if (input_on_device != output_on_device) {
      throw RuntimeError("Input and output must be in the same memory space");
    }
    if constexpr (is_device_space_v<MemorySpace>) {
      if (!input_on_device) {
        throw RuntimeError(
            "FFTEngine<DeviceSpace> requires fields on device memory");
      }
    } else {
      if (input_on_device) {
        throw RuntimeError(
            "FFTEngine<HostSpace> requires fields on host memory");
      }
    }
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    // Plans, work buffers and kernels belong to the device that is current;
    // make it the fields' (see DeviceGuard).
    std::optional<DeviceGuard> device_guard;
    if constexpr (is_device_space_v<MemorySpace>) {
      device_guard.emplace(input.get_device_id());
    }
#endif

    // Single-precision path (real input is Real32). The serial (non-decomposed)
    // layout uses the backend N-D transform when it has one (no work
    // buffers/transpose); otherwise -- a backend without N-D support, e.g.
    // under MUGRID_FFT_NO_ND=1 -- and on the MPI-decomposed layout it uses
    // the templated per-axis path.
    if (input.get_type_descriptor() == TypeDescriptor::Real32) {
      if (this->try_serial_nd<Real32, Complex32>(input, output, true)) {
      } else if (this->spatial_dim == 1) {
        this->template fft_1d<Real32, Complex32>(input, output);
      } else if (this->spatial_dim == 2) {
        this->template fft_2d<Real32, Complex32>(input, output);
      } else {
        this->template fft_3d<Real32, Complex32>(input, output);
      }
      return;
    }

    // Serial 1D/2D: one planned N-D transform when the backend has one, as
    // for float32 and 3D. The per-axis 2D path issues a transform (and on the
    // GPU a synchronisation) per component and axis plus a work-buffer copy.
    if (this->spatial_dim < 3 &&
        this->try_serial_nd<Real, Complex>(input, output, true)) {
    } else if (this->spatial_dim == 1) {
      this->template fft_1d<Real, Complex>(input, output);
    } else if (this->spatial_dim == 2) {
      this->template fft_2d<Real, Complex>(input, output);
    } else {
      this->template fft_3d<Real, Complex>(input, output);
    }
  }

  void ifft(const Field & input, Field & output) override {
    check_transform_dtypes(output, input, "ifft");
    // Verify fields belong to correct collections
    if (&input.get_collection() != &this->get_fourier_space_collection()) {
      throw RuntimeError(
          "Input field must belong to the Fourier-space collection");
    }
    if (&output.get_collection() != &this->get_collection()) {
      throw RuntimeError(
          "Output field must belong to the real-space collection");
    }

    // Verify field is in correct memory space
    bool input_on_device{input.is_on_device()};
    bool output_on_device{output.is_on_device()};
    if (input_on_device != output_on_device) {
      throw RuntimeError("Input and output must be in the same memory space");
    }
    if constexpr (is_device_space_v<MemorySpace>) {
      if (!input_on_device) {
        throw RuntimeError(
            "FFTEngine<DeviceSpace> requires fields on device memory");
      }
    } else {
      if (input_on_device) {
        throw RuntimeError(
            "FFTEngine<HostSpace> requires fields on host memory");
      }
    }
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    // Plans, work buffers and kernels belong to the device that is current;
    // make it the fields' (see DeviceGuard).
    std::optional<DeviceGuard> device_guard;
    if constexpr (is_device_space_v<MemorySpace>) {
      device_guard.emplace(input.get_device_id());
    }
#endif

    // Single-precision path (real output is Real32); see fft().
    if (output.get_type_descriptor() == TypeDescriptor::Real32) {
      if (this->try_serial_nd<Real32, Complex32>(input, output, false)) {
      } else if (this->spatial_dim == 1) {
        this->template ifft_1d<Real32, Complex32>(input, output);
      } else if (this->spatial_dim == 2) {
        this->template ifft_2d<Real32, Complex32>(input, output);
      } else {
        this->template ifft_3d<Real32, Complex32>(input, output);
      }
      return;
    }

    if (this->spatial_dim < 3 &&
        this->try_serial_nd<Real, Complex>(input, output, false)) {
    } else if (this->spatial_dim == 1) {
      this->template ifft_1d<Real, Complex>(input, output);
    } else if (this->spatial_dim == 2) {
      this->template ifft_2d<Real, Complex>(input, output);
    } else {
      this->template ifft_3d<Real, Complex>(input, output);
    }
  }

  const char * get_backend_name() const override {
    // The live backend, not the compile-time selector: MUGRID_FFT_NO_ND=1
    // swaps in a variant whose name reveals the mode.
    return this->backend->name();
  }

 protected:
  /**
   * Run transform_serial_nd if the layout allows it and the backend can plan
   * it; return false to send the caller to the per-axis path. Some backends
   * cannot plan certain ghost-padded strided layouts (rocFFT, e.g. a 32 x 32
   * grid with one ghost layer); plan creation then fails with
   * FFTPlanUnsupported before anything is written, and the outcome is
   * remembered per precision so later transforms skip the attempt. Any other
   * failure propagates.
   */
  template <typename RT, typename CT>
  bool try_serial_nd(const Field & input, Field & output, bool forward) {
    signed char & ok{this->serial_nd_ok[std::is_same_v<RT, Real32> ? 1 : 0]};
    if (this->need_transpose_xy || this->need_transpose_yz ||
        !this->backend->supports_nd() || ok == 0) {
      return false;
    }
    try {
      this->transform_serial_nd<RT, CT>(input, output, forward);
    } catch (const FFTPlanUnsupported &) {
      ok = 0;
      return false;
    }
    ok = 1;
    return true;
  }

  /**
   * Transform via the backend's N-dimensional entry point.
   *
   * Handles the serial (non-MPI-decomposed) layout only: the whole grid is
   * local, so the transform is one planned backend call with no work buffers
   * or pencil transposes. Used for float32 in every dimension and for float64
   * in 1D/2D (3D float64 has its own N-D path in fft_3d). @p forward selects
   * r2c (real @p input → complex @p output) vs c2r.
   */
  template <typename RT, typename CT>
  void transform_serial_nd(const Field & input, Field & output, bool forward) {
    if (!backend->supports_nd()) {
      throw RuntimeError(
          "transform_serial_nd requires a backend with N-dimensional "
          "support; callers fall back to the per-axis path otherwise");
    }
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    const DynGridIndex local_real =
        this->get_nb_subdomain_grid_pts_without_ghosts();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const Dim_t dim = this->spatial_dim;

    // Serial only: this rank must hold the entire domain.
    for (Dim_t d{0}; d < dim; ++d) {
      if (local_real[d] != nb_grid_pts[d]) {
        throw RuntimeError(
            "single-precision FFT currently supports only the serial "
            "(non-MPI-decomposed) layout");
      }
    }

    const Index_t nb_dof{check_nb_dof(input, output)};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const Field & real_field{forward ? input : output};
    const Field & cplx_field{forward ? output : input};

    const Index_t Nx{nb_grid_pts[0]};
    const Index_t Fx{Nx / 2 + 1};
    const Index_t Ny{dim > 1 ? nb_grid_pts[1] : Index_t{1}};
    const Index_t Nz{dim > 2 ? nb_grid_pts[2] : Index_t{1}};
    const Index_t lwx{local_with_ghosts[0]};
    const Index_t lwy{dim > 1 ? local_with_ghosts[1] : Index_t{1}};

    const Index_t nb_buf_pixels{lwx * lwy *
                                (dim > 2 ? local_with_ghosts[2] : Index_t{1})};
    const Index_t gl0{ghosts_left[0]};
    const Index_t gl1{dim > 1 ? ghosts_left[1] : Index_t{0}};
    const Index_t gl2{dim > 2 ? ghosts_left[2] : Index_t{0}};
    const Index_t ghost_pixel_offset{gl0 + gl1 * lwx + gl2 * lwx * lwy};
    const Index_t nb_fourier_pixels{Fx * (dim > 1 ? Ny : 1) *
                                    (dim > 2 ? Nz : 1)};

    // Per-axis element strides folded from the ghost layout and AoS/SoA
    // component layout, mirroring the double serial-nd fast path.
    const bool r_soa{real_field.get_storage_order() ==
                     StorageOrder::StructureOfArrays};
    const Index_t r_comp{r_soa ? nb_buf_pixels : Index_t{1}};
    const Index_t r_x{r_soa ? Index_t{1} : nb_dof};
    const Index_t r_y{r_soa ? lwx : nb_dof * lwx};
    const Index_t r_z{r_soa ? lwx * lwy : nb_dof * lwx * lwy};
    const Index_t r_base{r_soa ? ghost_pixel_offset
                               : ghost_pixel_offset * nb_dof};

    const bool f_soa{cplx_field.get_storage_order() ==
                     StorageOrder::StructureOfArrays};
    const Index_t f_comp{f_soa ? nb_fourier_pixels : Index_t{1}};
    const Index_t f_x{f_soa ? Index_t{1} : nb_dof};
    const Index_t f_y{f_soa ? Fx : nb_dof * Fx};
    const Index_t f_z{f_soa ? Fx * Ny : nb_dof * Fx * Ny};

    // shape/axes in row-major order: {component, [Nz,] [Ny,] Nx}; the
    // half-complex (x) axis is last, the component axis (0) is a batch axis.
    std::vector<Index_t> shape, axes, r_strides, f_strides;
    shape.push_back(nb_dof);
    r_strides.push_back(r_comp);
    f_strides.push_back(f_comp);
    if (dim > 2) {
      shape.push_back(Nz);
      r_strides.push_back(r_z);
      f_strides.push_back(f_z);
    }
    if (dim > 1) {
      shape.push_back(Ny);
      r_strides.push_back(r_y);
      f_strides.push_back(f_y);
    }
    shape.push_back(Nx);
    r_strides.push_back(r_x);
    f_strides.push_back(f_x);
    for (Dim_t a{1}; a <= dim; ++a) {
      axes.push_back(a);
    }

    RT * real_ptr{static_cast<RT *>(
        const_cast<Field &>(real_field).get_void_data_ptr(!is_device))};
    CT * cplx_ptr{static_cast<CT *>(
        const_cast<Field &>(cplx_field).get_void_data_ptr(!is_device))};

    if (forward) {
      backend->r2c_nd(shape, axes, static_cast<const RT *>(real_ptr) + r_base,
                      r_strides, cplx_ptr, f_strides);
    } else {
      backend->c2r_nd(shape, axes, static_cast<const CT *>(cplx_ptr),
                      f_strides, real_ptr + r_base, r_strides);
    }
  }

  template <typename RT, typename CT>
  void fft_1d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const RT * input_ptr =
        static_cast<const RT *>(input.get_void_data_ptr(!is_device));
    CT * output_ptr =
        static_cast<CT *>(output.get_void_data_ptr(!is_device));

    Index_t Nx{nb_grid_pts[0]};
    Index_t Fx{Nx / 2 + 1};

    StorageOrder storage_order{input.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Index_t nb_buffer_pixels{local_with_ghosts[0]};
    Index_t ghost_offset{ghosts_left[0]};

    if (is_soa) {
      // SoA: DOFs in separate blocks
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        backend->r2c(Nx, 1,
                     input_ptr + ghost_offset + comp * nb_buffer_pixels,
                     1, Nx,
                     output_ptr + comp * Fx,
                     1, Fx);
      }
    } else {
      // AoS: DOFs interleaved
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        backend->r2c(Nx, 1,
                     input_ptr + ghost_offset * nb_dof + comp,
                     nb_dof, Nx * nb_dof,
                     output_ptr + comp,
                     nb_dof, Fx * nb_dof);
      }
    }
  }

  template <typename RT, typename CT>
  void ifft_1d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const CT * input_ptr =
        static_cast<const CT *>(input.get_void_data_ptr(!is_device));
    RT * output_ptr =
        static_cast<RT *>(output.get_void_data_ptr(!is_device));

    Index_t Nx{nb_grid_pts[0]};
    Index_t Fx{Nx / 2 + 1};

    StorageOrder storage_order{output.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Index_t nb_buffer_pixels{local_with_ghosts[0]};
    Index_t ghost_offset{ghosts_left[0]};

    if (is_soa) {
      // SoA: DOFs in separate blocks
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        backend->c2r(Nx, 1,
                     input_ptr + comp * Fx,
                     1, Fx,
                     output_ptr + ghost_offset + comp * nb_buffer_pixels,
                     1, Nx);
      }
    } else {
      // AoS: DOFs interleaved
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        backend->c2r(Nx, 1,
                     input_ptr + comp,
                     nb_dof, Fx * nb_dof,
                     output_ptr + ghost_offset * nb_dof + comp,
                     nb_dof, Nx * nb_dof);
      }
    }
  }

  template <typename RT, typename CT>
  void fft_2d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    DynGridIndex local_real = this->get_nb_subdomain_grid_pts_without_ghosts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const RT * input_ptr =
        static_cast<const RT *>(input.get_void_data_ptr(!is_device));
    CT * output_ptr =
        static_cast<CT *>(output.get_void_data_ptr(!is_device));

    Index_t Nx{nb_grid_pts[0]};
    Index_t Fx{Nx / 2 + 1};
    Index_t Ny{nb_grid_pts[1]};

    // Storage order: SoA on GPU, AoS on CPU
    // For SoA: components are in separate blocks, stride between X elements = 1
    // For AoS: components are interleaved, stride between X elements = nb_dof
    StorageOrder storage_order{input.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Index_t nb_buffer_pixels{local_with_ghosts[0] * local_with_ghosts[1]};
    Index_t ghost_pixel_offset{
        ghosts_left[0] + ghosts_left[1] * local_with_ghosts[0]};

    Index_t nb_work_pixels{Fx * local_real[1]};
    Index_t nb_fourier_pixels{Fx * local_real[1]};

    // Compute strides based on storage order
    // For SoA: consecutive X elements have stride 1, component offset = comp * nb_pixels
    // For AoS: consecutive X elements have stride nb_dof, component offset = comp
    auto get_soa_strides = [&](Index_t nb_pixels, Index_t row_width) {
      // Returns: {comp_offset_factor, x_stride, row_dist}
      // comp_offset = comp * comp_offset_factor
      // For SoA: x_stride=1, row_dist=row_width
      return std::make_tuple(nb_pixels, Index_t{1}, row_width);
    };
    auto get_aos_strides = [&](Index_t /*nb_pixels*/, Index_t row_width) {
      // For AoS: x_stride=nb_dof, row_dist=row_width*nb_dof
      return std::make_tuple(Index_t{1}, nb_dof, row_width * nb_dof);
    };

    // Input field strides
    auto [in_comp_factor, in_x_stride, in_row_dist] =
        is_soa ? get_soa_strides(nb_buffer_pixels, local_with_ghosts[0])
               : get_aos_strides(nb_buffer_pixels, local_with_ghosts[0]);
    Index_t in_base_offset{is_soa ? ghost_pixel_offset : ghost_pixel_offset * nb_dof};

    // Work buffer strides (same storage order as input/output)
    auto [work_comp_factor, work_x_stride, work_row_dist] =
        is_soa ? get_soa_strides(nb_work_pixels, Fx)
               : get_aos_strides(nb_work_pixels, Fx);

    Index_t work_size{nb_work_pixels * nb_dof};
    CT * work_ptr{this->template get_work_buffer<CT>(0, work_size)};

    // Step 1: r2c FFT along X for each DOF
    for (Index_t comp{0}; comp < nb_dof; ++comp) {
      Index_t in_comp_offset{comp * in_comp_factor};
      Index_t work_comp_offset{comp * work_comp_factor};
      backend->r2c(Nx, local_real[1],
                   input_ptr + in_base_offset + in_comp_offset,
                   in_x_stride, in_row_dist,
                   work_ptr + work_comp_offset,
                   work_x_stride, work_row_dist);
    }

    // Check output storage order (should match work buffer storage order)
    StorageOrder out_storage_order{output.get_storage_order()};
    bool out_is_soa{(out_storage_order == StorageOrder::StructureOfArrays)};

    // Output field strides
    auto [out_comp_factor, out_x_stride, out_row_dist] =
        out_is_soa ? get_soa_strides(nb_fourier_pixels, Fx)
                   : get_aos_strides(nb_fourier_pixels, Fx);

    // Step 2 & 3: Transpose/copy and c2c FFT along Y
    Transpose * transpose = this->get_transpose_xy(nb_dof, storage_order, std::is_same_v<CT, Complex32>);
    if (transpose != nullptr) {
      // MPI path: transpose to output, then c2c on output
      transpose->forward(work_ptr, output_ptr);

      Index_t local_fx{this->nb_fourier_subdomain_grid_pts[0]};
      Index_t local_fourier_pixels{local_fx * Ny};

      // Recalculate output strides for MPI path (different shape)
      auto [mpi_out_comp_factor, mpi_out_x_stride, mpi_out_row_dist] =
          out_is_soa ? get_soa_strides(local_fourier_pixels, local_fx)
                     : get_aos_strides(local_fourier_pixels, local_fx);

      // For c2c along Y: stride is between Y elements (row distance)
      // batch dimension is X
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t comp_offset{comp * mpi_out_comp_factor};
        backend->c2c_forward(Ny, local_fx,
                             output_ptr + comp_offset, mpi_out_row_dist, mpi_out_x_stride,
                             output_ptr + comp_offset, mpi_out_row_dist, mpi_out_x_stride);
      }
    } else {
      // Serial path: c2c on work buffer, then copy to output
      Index_t local_fy{local_real[1]};

      // Step 2: c2c FFT along Y on work buffer
      // For c2c along Y: stride is between Y elements, batch is X
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t work_comp_offset{comp * work_comp_factor};
        backend->c2c_forward(local_fy, Fx,
                             work_ptr + work_comp_offset, work_row_dist, work_x_stride,
                             work_ptr + work_comp_offset, work_row_dist, work_x_stride);
      }

      // Step 3: Copy from work to output (same storage order, direct copy)
      deep_copy<CT, MemorySpace>(output_ptr, work_ptr, work_size);
    }
  }

  template <typename RT, typename CT>
  void fft_3d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    DynGridIndex local_real = this->get_nb_subdomain_grid_pts_without_ghosts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    Index_t Nx{nb_grid_pts[0]};
    Index_t Ny{nb_grid_pts[1]};
    Index_t Nz{nb_grid_pts[2]};
    Index_t Fx{Nx / 2 + 1};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const RT * input_ptr =
        static_cast<const RT *>(input.get_void_data_ptr(!is_device));
    CT * output_ptr =
        static_cast<CT *>(output.get_void_data_ptr(!is_device));

    // Storage order: SoA on GPU, AoS on CPU
    StorageOrder storage_order{input.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Transpose * transpose_xy =
        this->get_transpose_xy(nb_dof, storage_order, std::is_same_v<CT, Complex32>);
    Transpose * transpose_yz =
        this->get_transpose_yz(nb_dof, storage_order, std::is_same_v<CT, Complex32>);

    bool need_mpi_path{(transpose_xy != nullptr || transpose_yz != nullptr)};

    Index_t nb_buffer_pixels{
        local_with_ghosts[0] * local_with_ghosts[1] * local_with_ghosts[2]};
    Index_t ghost_pixel_offset{
        ghosts_left[0] + ghosts_left[1] * local_with_ghosts[0] +
        ghosts_left[2] * local_with_ghosts[0] * local_with_ghosts[1]};

    // Stride helper functions for 3D
    // Returns: {comp_offset_factor, x_stride, y_dist, z_dist}
    auto get_soa_strides_3d = [&](Index_t nb_pixels, Index_t row_x, Index_t rows_y) {
      // SoA: x_stride=1, y_dist=row_x, z_dist=row_x*rows_y
      return std::make_tuple(nb_pixels, Index_t{1}, row_x, row_x * rows_y);
    };
    auto get_aos_strides_3d = [&](Index_t /*nb_pixels*/, Index_t row_x, Index_t rows_y) {
      // AoS: x_stride=nb_comp, y_dist=row_x*nb_comp, z_dist=row_x*rows_y*nb_comp
      return std::make_tuple(Index_t{1}, nb_dof, row_x * nb_dof,
                             row_x * rows_y * nb_dof);
    };

    // Input field strides
    auto [in_comp_factor, in_x_stride, in_y_dist, in_z_dist] =
        is_soa ? get_soa_strides_3d(nb_buffer_pixels, local_with_ghosts[0],
                                    local_with_ghosts[1])
               : get_aos_strides_3d(nb_buffer_pixels, local_with_ghosts[0],
                                    local_with_ghosts[1]);
    Index_t in_base_offset{is_soa ? ghost_pixel_offset : ghost_pixel_offset * nb_dof};

    if (need_mpi_path) {
      // MPI path with transposes. Set up the Y-pencil layout [Fx/P2, Ny, Nz/P1]
      // and its work buffer (target of the X<->Y stage) first, so the slab fast
      // path can write straight into it.
      const DynGridIndex & ypencil_shape =
          this->work_ypencil->get_nb_subdomain_grid_pts_with_ghosts();
      Index_t local_yfx{ypencil_shape[0]};
      Index_t nb_ypencil_pixels{local_yfx * Ny * ypencil_shape[2]};
      Index_t ypencil_size{nb_ypencil_pixels * nb_dof};

      auto [work_y_comp_factor, work_y_x_stride, work_y_y_dist, work_y_z_dist] =
          is_soa ? get_soa_strides_3d(nb_ypencil_pixels, local_yfx, Ny)
                 : get_aos_strides_3d(nb_ypencil_pixels, local_yfx, Ny);

      CT * work_y_ptr{this->template get_work_buffer<CT>(1, ypencil_size)};

      bool slab_done{false};
      if (transpose_xy == nullptr && backend->supports_nd() &&
          this->slab_nd_ok != 0) {
        // Slab fast path (P2 == 1: X and Y are both local). Transform the two
        // local axes (Y, and the half-complex X last) in a single planned
        // rank-2 r2c per component, batched over the local Z planes, written
        // straight into the Y-pencil layout. Compared with the pencil path
        // below this saves the per-Z-plane r2c-X loop, the X<->Y copy and the
        // per-Z-plane c2c-Y loop: one native cuFFT/rocFFT/pocketFFT N-D
        // transform per component.
        std::vector<Index_t> shape{local_real[2], Ny, Nx};
        std::vector<Index_t> axes{1, 2};
        std::vector<Index_t> in_strides{in_z_dist, in_y_dist, in_x_stride};
        std::vector<Index_t> out_strides{work_y_z_dist, work_y_y_dist,
                                         work_y_x_stride};
        try {
          for (Index_t comp{0}; comp < nb_dof; ++comp) {
            backend->r2c_nd(
                shape, axes,
                input_ptr + in_base_offset + comp * in_comp_factor, in_strides,
                work_y_ptr + comp * work_y_comp_factor, out_strides);
          }
          this->slab_nd_ok = 1;
          slab_done = true;
        } catch (const FFTPlanUnsupported &) {
          // Only an unsupported layout falls back (and is remembered); a
          // transient failure such as running out of memory propagates.
          // The backend cannot plan this batched, strided, ghost-padded N-D
          // real transform for the current size (observed with rocFFT). Plan
          // creation fails before any output is written, so the Y-pencil buffer
          // is intact for the pencil path below; remember the outcome so later
          // transforms skip the (throwing) probe.
          this->slab_nd_ok = 0;
        }
      }
      if (!slab_done) {
        // General pencil path: r2c along X into a Z-pencil, redistribute X<->Y,
        // then c2c along Y, axis-by-axis.
        Index_t nb_zpencil_pixels{Fx * local_real[1] * local_real[2]};
        Index_t zpencil_size{nb_zpencil_pixels * nb_dof};
        auto [work_z_comp_factor, work_z_x_stride, work_z_y_dist,
              work_z_z_dist] =
            is_soa ? get_soa_strides_3d(nb_zpencil_pixels, Fx, local_real[1])
                   : get_aos_strides_3d(nb_zpencil_pixels, Fx, local_real[1]);
        CT * work_z_ptr{this->template get_work_buffer<CT>(0, zpencil_size)};

        // Step 1: r2c FFT along X for each DOF
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t in_comp_offset{comp * in_comp_factor};
          Index_t work_comp_offset{comp * work_z_comp_factor};
          for (Index_t iz{0}; iz < local_real[2]; ++iz) {
            Index_t in_idx{in_base_offset + in_comp_offset + iz * in_z_dist};
            Index_t out_idx{work_comp_offset + iz * work_z_z_dist};
            backend->r2c(Nx, local_real[1], input_ptr + in_idx,
                         in_x_stride, in_y_dist,
                         work_z_ptr + out_idx,
                         work_z_x_stride, work_z_y_dist);
          }
        }

        // Step 2a: Transpose X<->Y (scatter X across P2, gather Y)
        if (transpose_xy != nullptr) {
          transpose_xy->forward(work_z_ptr, work_y_ptr);
        } else {
          // No X<->Y redistribution (P2 == 1): same shape, copy through.
          deep_copy<CT, MemorySpace>(work_y_ptr, work_z_ptr, ypencil_size);
        }

        // Step 2b: c2c FFT along Y for each DOF
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * work_y_comp_factor};
          for (Index_t iz{0}; iz < ypencil_shape[2]; ++iz) {
            Index_t idx{comp_offset + iz * work_y_z_dist};
            backend->c2c_forward(Ny, local_yfx, work_y_ptr + idx,
                                 work_y_y_dist, work_y_x_stride,
                                 work_y_ptr + idx,
                                 work_y_y_dist, work_y_x_stride);
          }
        }
      }

      // Step 3: Transpose Y<->Z (scatter Y across P1, gather Z) into the
      // final Fourier X-pencil layout [Fx/P2, Ny/P1, Nz]
      const DynGridIndex & fourier_local = this->nb_fourier_subdomain_grid_pts;
      Index_t nb_fourier_pixels{fourier_local[0] * fourier_local[1] * fourier_local[2]};
      Index_t fourier_size{nb_fourier_pixels * nb_dof};

      // Output field strides
      StorageOrder out_storage_order{output.get_storage_order()};
      bool out_is_soa{(out_storage_order == StorageOrder::StructureOfArrays)};
      auto [out_comp_factor, out_x_stride, out_y_dist, out_z_dist] =
          out_is_soa ? get_soa_strides_3d(nb_fourier_pixels, fourier_local[0],
                                          fourier_local[1])
                     : get_aos_strides_3d(nb_fourier_pixels, fourier_local[0],
                                          fourier_local[1]);

      if (transpose_yz != nullptr) {
        transpose_yz->forward(work_y_ptr, output_ptr);
      } else {
        // No Y<->Z redistribution needed (P1 == 1): Z is already local and
        // the Fourier layout has the same shape as the Y-pencil.
        deep_copy<CT, MemorySpace>(output_ptr, work_y_ptr, fourier_size);
      }

      // Step 4: c2c FFT along Z for each DOF
      // For SoA: Batch all local_fx * local_fy transforms together
      // For AoS: Batch local_fx transforms per Y row
      if (out_is_soa) {
        Index_t batch_z{fourier_local[0] * fourier_local[1]};
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * out_comp_factor};
          backend->c2c_forward(Nz, batch_z, output_ptr + comp_offset,
                               out_z_dist, Index_t{1},
                               output_ptr + comp_offset,
                               out_z_dist, Index_t{1});
        }
      } else {
        // AoS: X elements are separated by out_x_stride
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * out_comp_factor};
          for (Index_t iy{0}; iy < fourier_local[1]; ++iy) {
            Index_t idx{comp_offset + iy * out_y_dist};
            backend->c2c_forward(Nz, fourier_local[0], output_ptr + idx,
                                 out_z_dist, out_x_stride,
                                 output_ptr + idx,
                                 out_z_dist, out_x_stride);
          }
        }
      }
    } else {
      // Serial path: all dimensions are local
      Index_t nb_fourier_pixels{Fx * Ny * Nz};
      Index_t work_size{nb_fourier_pixels * nb_dof};

      // Output (Fourier) field strides
      StorageOrder out_storage_order{output.get_storage_order()};
      bool out_is_soa{(out_storage_order == StorageOrder::StructureOfArrays)};
      auto [out_comp_factor, out_x_stride, out_y_dist, out_z_dist] =
          out_is_soa ? get_soa_strides_3d(nb_fourier_pixels, Fx, Ny)
                     : get_aos_strides_3d(nb_fourier_pixels, Fx, Ny);

      if (backend->supports_nd()) {
        // Fast path: one planned transform over all three axes plus the
        // component batch, written straight into the output. No work buffer,
        // no intermediate copy, no axis-by-axis re-dispatch. The half-complex
        // (x) axis must be last in `axes`; the component axis (0) is a
        // non-transformed batch axis. Strides fold in the input ghost layout
        // and the AoS/SoA component layout, so no repacking is needed.
        std::vector<Index_t> shape{nb_dof, Nz, Ny, Nx};
        std::vector<Index_t> axes{1, 2, 3};
        std::vector<Index_t> in_strides{in_comp_factor, in_z_dist, in_y_dist,
                                        in_x_stride};
        std::vector<Index_t> out_strides{out_comp_factor, out_z_dist, out_y_dist,
                                         out_x_stride};
        backend->r2c_nd(shape, axes, input_ptr + in_base_offset, in_strides,
                        output_ptr, out_strides);
        return;
      }

      // Work/output buffer strides (same storage order as input)
      auto [work_comp_factor, work_x_stride, work_y_dist, work_z_dist] =
          is_soa ? get_soa_strides_3d(nb_fourier_pixels, Fx, Ny)
                 : get_aos_strides_3d(nb_fourier_pixels, Fx, Ny);

      CT * work_ptr{this->template get_work_buffer<CT>(0, work_size)};

      // Step 1: r2c FFT along X for each DOF
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t in_comp_offset{comp * in_comp_factor};
        Index_t work_comp_offset{comp * work_comp_factor};

        for (Index_t iz{0}; iz < Nz; ++iz) {
          Index_t in_idx{in_base_offset + in_comp_offset + iz * in_z_dist};
          Index_t work_idx{work_comp_offset + iz * work_z_dist};
          backend->r2c(Nx, Ny, input_ptr + in_idx,
                       in_x_stride, in_y_dist,
                       work_ptr + work_idx,
                       work_x_stride, work_y_dist);
        }
      }

      // Step 2: c2c FFT along Y for each DOF
      // Batch Fx transforms for each Z plane
      // n=Ny, batch=Fx, stride=work_y_dist (between Y elements), dist=work_x_stride (between X batches)
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t comp_offset{comp * work_comp_factor};
        for (Index_t iz{0}; iz < Nz; ++iz) {
          Index_t idx{comp_offset + iz * work_z_dist};
          backend->c2c_forward(Ny, Fx, work_ptr + idx, work_y_dist, work_x_stride,
                               work_ptr + idx, work_y_dist, work_x_stride);
        }
      }

      // Step 3: c2c FFT along Z for each DOF
      // For SoA: Batch all Fx*Ny transforms together with dist=1
      // For AoS: Batch Fx transforms per Y row with dist=work_x_stride
      if (is_soa) {
        // SoA: consecutive XY elements are separated by 1
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * work_comp_factor};
          backend->c2c_forward(Nz, Fx * Ny, work_ptr + comp_offset,
                               work_z_dist, Index_t{1},
                               work_ptr + comp_offset,
                               work_z_dist, Index_t{1});
        }
      } else {
        // AoS: X elements are separated by work_x_stride (nb_dof)
        // Batch Fx transforms per Y row
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * work_comp_factor};
          for (Index_t iy{0}; iy < Ny; ++iy) {
            Index_t idx{comp_offset + iy * work_y_dist};
            backend->c2c_forward(Nz, Fx, work_ptr + idx,
                                 work_z_dist, work_x_stride,
                                 work_ptr + idx,
                                 work_z_dist, work_x_stride);
          }
        }
      }

      // Copy from work to output (same storage order)
      deep_copy<CT, MemorySpace>(output_ptr, work_ptr, work_size);
    }
  }

  template <typename RT, typename CT>
  void ifft_2d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    DynGridIndex local_real = this->get_nb_subdomain_grid_pts_without_ghosts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const CT * input_ptr =
        static_cast<const CT *>(input.get_void_data_ptr(!is_device));
    RT * output_ptr =
        static_cast<RT *>(output.get_void_data_ptr(!is_device));

    Index_t Nx{nb_grid_pts[0]};
    Index_t Fx{Nx / 2 + 1};
    Index_t Ny{nb_grid_pts[1]};

    // Storage order: SoA on GPU, AoS on CPU
    StorageOrder storage_order{output.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Index_t nb_buffer_pixels{local_with_ghosts[0] * local_with_ghosts[1]};
    Index_t ghost_pixel_offset{
        ghosts_left[0] + ghosts_left[1] * local_with_ghosts[0]};

    // Stride helper functions
    auto get_soa_strides = [&](Index_t nb_pixels, Index_t row_width) {
      return std::make_tuple(nb_pixels, Index_t{1}, row_width);
    };
    auto get_aos_strides = [&](Index_t /*nb_pixels*/, Index_t row_width) {
      return std::make_tuple(Index_t{1}, nb_dof, row_width * nb_dof);
    };

    // Output field strides
    auto [out_comp_factor, out_x_stride, out_row_dist] =
        is_soa ? get_soa_strides(nb_buffer_pixels, local_with_ghosts[0])
               : get_aos_strides(nb_buffer_pixels, local_with_ghosts[0]);
    Index_t out_base_offset{is_soa ? ghost_pixel_offset : ghost_pixel_offset * nb_dof};

    // Input (Fourier) field storage order should match
    StorageOrder in_storage_order{input.get_storage_order()};
    bool in_is_soa{(in_storage_order == StorageOrder::StructureOfArrays)};

    Transpose * transpose = this->get_transpose_xy(nb_dof, storage_order, std::is_same_v<CT, Complex32>);
    if (transpose != nullptr) {
      Index_t local_fx{this->nb_fourier_subdomain_grid_pts[0]};
      Index_t local_fourier_pixels{local_fx * Ny};
      Index_t local_fourier_size{local_fourier_pixels * nb_dof};

      // Input strides for MPI path
      auto [in_comp_factor, in_x_stride, in_row_dist] =
          in_is_soa ? get_soa_strides(local_fourier_pixels, local_fx)
                    : get_aos_strides(local_fourier_pixels, local_fx);

      CT * temp_ptr{this->template get_work_buffer<CT>(0, local_fourier_size)};
      deep_copy<CT, MemorySpace>(temp_ptr, input_ptr, local_fourier_size);

      // Step 1: c2c IFFT along Y for each component
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t comp_offset{comp * in_comp_factor};
        backend->c2c_backward(Ny, local_fx,
                              temp_ptr + comp_offset, in_row_dist, in_x_stride,
                              temp_ptr + comp_offset, in_row_dist, in_x_stride);
      }

      // Step 2: Transpose X<->Y backward
      Index_t nb_work_pixels{Fx * local_real[1]};
      Index_t work_size{nb_work_pixels * nb_dof};
      CT * work_buffer_ptr{this->template get_work_buffer<CT>(1, work_size)};

      transpose->backward(temp_ptr, work_buffer_ptr);

      // Work buffer strides (same storage order)
      auto [work_comp_factor, work_x_stride, work_row_dist] =
          is_soa ? get_soa_strides(nb_work_pixels, Fx)
                 : get_aos_strides(nb_work_pixels, Fx);

      // Step 3: c2r IFFT along X for each component
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t work_comp_offset{comp * work_comp_factor};
        Index_t out_comp_offset{comp * out_comp_factor};
        backend->c2r(Nx, local_real[1],
                     work_buffer_ptr + work_comp_offset,
                     work_x_stride, work_row_dist,
                     output_ptr + out_base_offset + out_comp_offset,
                     out_x_stride, out_row_dist);
      }
    } else {
      // Serial path
      Index_t local_fy{local_real[1]};
      Index_t nb_fourier_pixels{Fx * local_fy};
      Index_t fourier_size{nb_fourier_pixels * nb_dof};

      // Input strides
      auto [in_comp_factor, in_x_stride, in_row_dist] =
          in_is_soa ? get_soa_strides(nb_fourier_pixels, Fx)
                    : get_aos_strides(nb_fourier_pixels, Fx);

      // Work buffer uses same storage order
      CT * temp_ptr{this->template get_work_buffer<CT>(0, fourier_size)};
      deep_copy<CT, MemorySpace>(temp_ptr, input_ptr, fourier_size);

      // Step 1: c2c IFFT along Y for each component
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t comp_offset{comp * in_comp_factor};
        backend->c2c_backward(local_fy, Fx,
                              temp_ptr + comp_offset, in_row_dist, in_x_stride,
                              temp_ptr + comp_offset, in_row_dist, in_x_stride);
      }

      // Step 2: c2r IFFT along X for each component
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t in_comp_offset{comp * in_comp_factor};
        Index_t out_comp_offset{comp * out_comp_factor};
        backend->c2r(Nx, local_fy,
                     temp_ptr + in_comp_offset,
                     in_x_stride, in_row_dist,
                     output_ptr + out_base_offset + out_comp_offset,
                     out_x_stride, out_row_dist);
      }
    }
  }

  template <typename RT, typename CT>
  void ifft_3d(const Field & input, Field & output) {
    const DynGridIndex & nb_grid_pts = this->get_nb_domain_grid_pts();
    DynGridIndex local_real = this->get_nb_subdomain_grid_pts_without_ghosts();
    const DynGridIndex & ghosts_left = this->get_nb_ghosts_left();
    const DynGridIndex & local_with_ghosts =
        this->get_nb_subdomain_grid_pts_with_ghosts();

    Index_t nb_dof{check_nb_dof(input, output)};

    Index_t Nx{nb_grid_pts[0]};
    Index_t Ny{nb_grid_pts[1]};
    Index_t Nz{nb_grid_pts[2]};
    Index_t Fx{Nx / 2 + 1};

    constexpr bool is_device = is_device_space_v<MemorySpace>;
    const CT * input_ptr =
        static_cast<const CT *>(input.get_void_data_ptr(!is_device));
    RT * output_ptr =
        static_cast<RT *>(output.get_void_data_ptr(!is_device));

    // Storage order: SoA on GPU, AoS on CPU
    StorageOrder storage_order{output.get_storage_order()};
    bool is_soa{(storage_order == StorageOrder::StructureOfArrays)};

    Index_t nb_buffer_pixels{
        local_with_ghosts[0] * local_with_ghosts[1] * local_with_ghosts[2]};
    Index_t ghost_pixel_offset{
        ghosts_left[0] + ghosts_left[1] * local_with_ghosts[0] +
        ghosts_left[2] * local_with_ghosts[0] * local_with_ghosts[1]};

    // Stride helper functions for 3D
    auto get_soa_strides_3d = [&](Index_t nb_pixels, Index_t row_x, Index_t rows_y) {
      return std::make_tuple(nb_pixels, Index_t{1}, row_x, row_x * rows_y);
    };
    auto get_aos_strides_3d = [&](Index_t /*nb_pixels*/, Index_t row_x, Index_t rows_y) {
      return std::make_tuple(Index_t{1}, nb_dof, row_x * nb_dof,
                             row_x * rows_y * nb_dof);
    };

    // Output field strides
    auto [out_comp_factor, out_x_stride, out_y_dist, out_z_dist] =
        is_soa ? get_soa_strides_3d(nb_buffer_pixels, local_with_ghosts[0],
                                    local_with_ghosts[1])
               : get_aos_strides_3d(nb_buffer_pixels, local_with_ghosts[0],
                                    local_with_ghosts[1]);
    Index_t out_base_offset{is_soa ? ghost_pixel_offset : ghost_pixel_offset * nb_dof};

    // Input (Fourier) field storage order should match
    StorageOrder in_storage_order{input.get_storage_order()};
    bool in_is_soa{(in_storage_order == StorageOrder::StructureOfArrays)};

    Transpose * transpose_xy =
        this->get_transpose_xy(nb_dof, storage_order, std::is_same_v<CT, Complex32>);
    Transpose * transpose_yz =
        this->get_transpose_yz(nb_dof, storage_order, std::is_same_v<CT, Complex32>);

    bool need_mpi_path{(transpose_xy != nullptr || transpose_yz != nullptr)};

    if (need_mpi_path) {
      // MPI path with transposes
      const DynGridIndex & fourier_local = this->nb_fourier_subdomain_grid_pts;
      Index_t nb_fourier_pixels{fourier_local[0] * fourier_local[1] *
                                fourier_local[2]};
      Index_t fourier_size{nb_fourier_pixels * nb_dof};

      // Input field strides
      auto [in_comp_factor, in_x_stride, in_y_dist, in_z_dist] =
          in_is_soa ? get_soa_strides_3d(nb_fourier_pixels, fourier_local[0],
                                         fourier_local[1])
                    : get_aos_strides_3d(nb_fourier_pixels, fourier_local[0],
                                         fourier_local[1]);

      CT * temp_ptr{this->template get_work_buffer<CT>(0, fourier_size)};
      deep_copy<CT, MemorySpace>(temp_ptr, input_ptr, fourier_size);

      // Step 1: c2c IFFT along Z for each component
      // For SoA: Batch all local_fx * local_fy transforms together
      // For AoS: Batch local_fx transforms per Y row
      if (in_is_soa) {
        Index_t batch_z{fourier_local[0] * fourier_local[1]};
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * in_comp_factor};
          backend->c2c_backward(Nz, batch_z, temp_ptr + comp_offset,
                                in_z_dist, Index_t{1},
                                temp_ptr + comp_offset,
                                in_z_dist, Index_t{1});
        }
      } else {
        // AoS: X elements are separated by in_x_stride
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * in_comp_factor};
          for (Index_t iy{0}; iy < fourier_local[1]; ++iy) {
            Index_t idx{comp_offset + iy * in_y_dist};
            backend->c2c_backward(Nz, fourier_local[0], temp_ptr + idx,
                                  in_z_dist, in_x_stride,
                                  temp_ptr + idx,
                                  in_z_dist, in_x_stride);
          }
        }
      }

      // Y-pencil work buffer [Fx/P2, Ny, Nz/P1]
      const DynGridIndex & ypencil_shape =
          this->work_ypencil->get_nb_subdomain_grid_pts_with_ghosts();
      Index_t local_yfx{ypencil_shape[0]};
      Index_t nb_ypencil_pixels{local_yfx * Ny * ypencil_shape[2]};
      Index_t ypencil_size{nb_ypencil_pixels * nb_dof};

      // Y-pencil strides
      auto [work_y_comp_factor, work_y_x_stride, work_y_y_dist, work_y_z_dist] =
          is_soa ? get_soa_strides_3d(nb_ypencil_pixels, local_yfx, Ny)
                 : get_aos_strides_3d(nb_ypencil_pixels, local_yfx, Ny);

      CT * work_y_ptr{this->template get_work_buffer<CT>(1, ypencil_size)};

      // Step 2: Transpose Y<->Z backward (gather Y, scatter Z across P1)
      if (transpose_yz != nullptr) {
        transpose_yz->backward(temp_ptr, work_y_ptr);
      } else {
        // No Y<->Z redistribution needed (P1 == 1): the Fourier layout has
        // the same shape as the Y-pencil; copy the data through so the
        // Y-IFFT below does not run on an uninitialised work_y.
        deep_copy<CT, MemorySpace>(work_y_ptr, temp_ptr, ypencil_size);
      }

      bool slab_done{false};
      if (transpose_xy == nullptr && backend->supports_nd() &&
          this->slab_nd_ok != 0) {
        // Slab fast path (P2 == 1: X and Y both local). Fuse the inverse Y
        // (c2c) and X (c2r, half-complex) transforms into one planned rank-2
        // c2r per component, batched over the local Z planes, reading the
        // Y-pencil and writing the real output directly, in place of the c2c-Y
        // loop, the X<->Y copy and the c2r-X loop (mirrors the forward path).
        std::vector<Index_t> shape{local_real[2], Ny, Nx};
        std::vector<Index_t> axes{1, 2};
        std::vector<Index_t> in_strides{work_y_z_dist, work_y_y_dist,
                                        work_y_x_stride};
        std::vector<Index_t> out_strides{out_z_dist, out_y_dist, out_x_stride};
        try {
          for (Index_t comp{0}; comp < nb_dof; ++comp) {
            backend->c2r_nd(
                shape, axes,
                work_y_ptr + comp * work_y_comp_factor, in_strides,
                output_ptr + out_base_offset + comp * out_comp_factor,
                out_strides);
          }
          this->slab_nd_ok = 1;
          slab_done = true;
        } catch (const FFTPlanUnsupported &) {
          // Only an unsupported layout falls back (and is remembered); a
          // transient failure such as running out of memory propagates.
          // The backend cannot plan this batched, strided, ghost-padded N-D
          // real transform for the current size (observed with rocFFT). Plan
          // creation fails before any output is written and c2r_nd only reads
          // the Y-pencil (staged through scratch), so both are intact for the
          // pencil path below; remember so later transforms skip the probe.
          this->slab_nd_ok = 0;
        }
      }
      if (!slab_done) {
        // Step 3: c2c IFFT along Y for each component
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * work_y_comp_factor};
          for (Index_t iz{0}; iz < ypencil_shape[2]; ++iz) {
            Index_t idx{comp_offset + iz * work_y_z_dist};
            backend->c2c_backward(Ny, local_yfx, work_y_ptr + idx,
                                  work_y_y_dist, work_y_x_stride,
                                  work_y_ptr + idx,
                                  work_y_y_dist, work_y_x_stride);
          }
        }

        // Z-pencil work buffer [Fx, Ny/P2, Nz/P1]
        Index_t nb_zpencil_pixels{Fx * local_real[1] * local_real[2]};
        Index_t zpencil_size{nb_zpencil_pixels * nb_dof};
        auto [work_z_comp_factor, work_z_x_stride, work_z_y_dist,
              work_z_z_dist] =
            is_soa ? get_soa_strides_3d(nb_zpencil_pixels, Fx, local_real[1])
                   : get_aos_strides_3d(nb_zpencil_pixels, Fx, local_real[1]);
        CT * work_z_ptr{this->template get_work_buffer<CT>(2, zpencil_size)};

        // Step 4a: Transpose X<->Y backward (gather X, scatter Y across P2)
        if (transpose_xy != nullptr) {
          transpose_xy->backward(work_y_ptr, work_z_ptr);
        } else {
          deep_copy<CT, MemorySpace>(work_z_ptr, work_y_ptr, zpencil_size);
        }

        // Step 4b: c2r IFFT along X for each component
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t work_comp_offset{comp * work_z_comp_factor};
          Index_t out_comp_offset{comp * out_comp_factor};
          for (Index_t iz{0}; iz < local_real[2]; ++iz) {
            Index_t in_idx{work_comp_offset + iz * work_z_z_dist};
            Index_t out_idx{out_base_offset + out_comp_offset +
                            iz * out_z_dist};
            backend->c2r(Nx, local_real[1], work_z_ptr + in_idx,
                         work_z_x_stride, work_z_y_dist,
                         output_ptr + out_idx, out_x_stride, out_y_dist);
          }
        }
      }
    } else {
      // Serial path: all dimensions are local
      Index_t nb_fourier_pixels{Fx * Ny * Nz};
      Index_t work_size{nb_fourier_pixels * nb_dof};

      // Input strides
      auto [in_comp_factor, in_x_stride, in_y_dist, in_z_dist] =
          in_is_soa ? get_soa_strides_3d(nb_fourier_pixels, Fx, Ny)
                    : get_aos_strides_3d(nb_fourier_pixels, Fx, Ny);

      if (backend->supports_nd()) {
        // Fast path: single planned inverse transform over all three axes plus
        // the component batch (mirrors the forward fast path). `shape` is the
        // real-space (output) extent; the c2r (x) axis is last. The backends'
        // c2r_nd leave the const Fourier input unmodified (pocketfft's
        // multi-axis c2r stages the non-real axes into its own temporary, the
        // GPU backends stage through a scratch buffer), so no work-buffer
        // copy is needed. Output strides fold in the destination ghost layout.
        std::vector<Index_t> shape{nb_dof, Nz, Ny, Nx};
        std::vector<Index_t> axes{1, 2, 3};
        std::vector<Index_t> in_strides{in_comp_factor, in_z_dist, in_y_dist,
                                        in_x_stride};
        std::vector<Index_t> out_strides{out_comp_factor, out_z_dist, out_y_dist,
                                         out_x_stride};
        backend->c2r_nd(shape, axes, input_ptr, in_strides,
                        output_ptr + out_base_offset, out_strides);
        return;
      }

      // Work buffer with same storage order
      CT * work_ptr{this->template get_work_buffer<CT>(0, work_size)};
      deep_copy<CT, MemorySpace>(work_ptr, input_ptr, work_size);

      // Step 1: c2c IFFT along Z for each component
      // For SoA: Batch all Fx*Ny transforms together with dist=1
      // For AoS: Batch Fx transforms per Y row with dist=in_x_stride
      if (in_is_soa) {
        // SoA: consecutive XY elements are separated by 1
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * in_comp_factor};
          backend->c2c_backward(Nz, Fx * Ny, work_ptr + comp_offset,
                                in_z_dist, Index_t{1},
                                work_ptr + comp_offset,
                                in_z_dist, Index_t{1});
        }
      } else {
        // AoS: X elements are separated by in_x_stride (nb_dof)
        // Batch Fx transforms per Y row
        for (Index_t comp{0}; comp < nb_dof; ++comp) {
          Index_t comp_offset{comp * in_comp_factor};
          for (Index_t iy{0}; iy < Ny; ++iy) {
            Index_t idx{comp_offset + iy * in_y_dist};
            backend->c2c_backward(Nz, Fx, work_ptr + idx,
                                  in_z_dist, in_x_stride,
                                  work_ptr + idx,
                                  in_z_dist, in_x_stride);
          }
        }
      }

      // Step 2: c2c IFFT along Y for each component
      // Batch Fx transforms for each Z plane
      // n=Ny, batch=Fx, stride=in_y_dist (between Y elements), dist=in_x_stride (between X batches)
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t comp_offset{comp * in_comp_factor};
        for (Index_t iz{0}; iz < Nz; ++iz) {
          Index_t idx{comp_offset + iz * in_z_dist};
          backend->c2c_backward(Ny, Fx, work_ptr + idx, in_y_dist, in_x_stride,
                                work_ptr + idx, in_y_dist, in_x_stride);
        }
      }

      // Step 3: c2r IFFT along X for each component
      for (Index_t comp{0}; comp < nb_dof; ++comp) {
        Index_t in_comp_offset{comp * in_comp_factor};
        Index_t out_comp_offset{comp * out_comp_factor};

        for (Index_t iz{0}; iz < Nz; ++iz) {
          Index_t in_idx{in_comp_offset + iz * in_z_dist};
          Index_t out_idx{out_base_offset + out_comp_offset + iz * out_z_dist};
          backend->c2r(Nx, Ny, work_ptr + in_idx,
                       in_x_stride, in_y_dist,
                       output_ptr + out_idx, out_x_stride, out_y_dist);
        }
      }
    }
  }

  //! Return scratch space of at least `size` complex values for `slot`.
  //! The buffers grow on demand and are reused across transforms: a fresh
  //! device allocation per fft/ifft call is expensive and can fail when
  //! the device is near capacity (e.g. when a cupy memory pool holds the
  //! remaining free memory).
  template <typename CT = Complex>
  CT * get_work_buffer(std::size_t slot, Index_t size) {
    if constexpr (std::is_same_v<CT, Complex>) {
      WorkBuffer & buf{this->work_buffers.at(slot)};
      if (buf.size() < static_cast<std::size_t>(size)) {
        buf.resize(static_cast<std::size_t>(size));
      }
      return buf.data();
    } else {
      auto & buf{this->work_buffers32.at(slot)};
      if (buf.size() < static_cast<std::size_t>(size)) {
        buf.resize(static_cast<std::size_t>(size));
      }
      return buf.data();
    }
  }

  //! FFT backend for this memory space
  std::unique_ptr<FFT1DBackend> backend;

  //! Scratch buffers reused across transforms; at most three are alive at
  //! once (3D MPI inverse transform)
  std::array<WorkBuffer, 3> work_buffers{};
  //! Single-precision scratch buffers (parallel to work_buffers).
  std::array<Array<Complex32, MemorySpace>, 3> work_buffers32{};

  //! Whether the backend can plan the batched, strided, ghost-padded N-D real
  //! transform of the MPI slab fast path for THIS grid/decomposition. Some
  //! backends (rocFFT) transform a whole local grid natively yet fail plan
  //! creation for that layout at certain sizes (e.g. power-of-two 2D slabs).
  //! Probed once, on the first slab transform: -1 unknown, 0 unsupported (use
  //! the axis-by-axis pencil path), 1 supported (use the fast path). Grid size
  //! and decomposition are fixed per engine, so one probe settles it; caching it
  //! avoids paying the (throwing) failed plan creation on every iteration.
  mutable signed char slab_nd_ok{-1};
  //! Whether the backend can plan the serial N-D transform of this engine's
  //! layout, per precision ([0] double, [1] single); -1 unknown, 0 no, 1 yes.
  //! See try_serial_nd.
  mutable signed char serial_nd_ok[2]{-1, -1};
};

// Explicit template instantiation declarations for common memory spaces
extern template class FFTEngine<HostSpace>;
#if defined(MUGRID_ENABLE_CUDA)
extern template class FFTEngine<CUDASpace>;
#endif
#if defined(MUGRID_ENABLE_HIP)
extern template class FFTEngine<ROCmSpace>;
#endif

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_FFT_FFT_ENGINE_HH_
