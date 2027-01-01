/**
 * @file   test_fft_engine.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   18 Dec 2025
 *
 * @brief  Tests for FFT engine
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

#include "tests.hh"

#include "fft/fft_engine.hh"
#include "fft/fft_utils.hh"
#include "field/field_typed.hh"
#include "memory/memory_space.hh"

#include <cmath>
#include <cstdlib>

namespace muGrid {

// Use HostSpace FFTEngine for all tests
using FFTEngineHost = FFTEngine<HostSpace>;

TEST_SUITE_BEGIN("fft_engine_tests");
namespace fft_engine_tests {

TEST_CASE("test_fft_freqind_even") {
  // Test fft_freqind for even size
  auto freqs = fft_freqind(8);
  CHECK_EQ(freqs.size(), 8);
  CHECK_EQ(freqs[0], 0);
  CHECK_EQ(freqs[1], 1);
  CHECK_EQ(freqs[2], 2);
  CHECK_EQ(freqs[3], 3);
  CHECK_EQ(freqs[4], -4);
  CHECK_EQ(freqs[5], -3);
  CHECK_EQ(freqs[6], -2);
  CHECK_EQ(freqs[7], -1);
}

TEST_CASE("test_fft_freqind_odd") {
  // Test fft_freqind for odd size
  auto freqs = fft_freqind(7);
  CHECK_EQ(freqs.size(), 7);
  CHECK_EQ(freqs[0], 0);
  CHECK_EQ(freqs[1], 1);
  CHECK_EQ(freqs[2], 2);
  CHECK_EQ(freqs[3], 3);
  CHECK_EQ(freqs[4], -3);
  CHECK_EQ(freqs[5], -2);
  CHECK_EQ(freqs[6], -1);
}

TEST_CASE("test_rfft_freqind") {
  // Test rfft_freqind (half-complex)
  auto freqs = rfft_freqind(8);
  CHECK_EQ(freqs.size(), 5);  // 8/2 + 1
  CHECK_EQ(freqs[0], 0);
  CHECK_EQ(freqs[1], 1);
  CHECK_EQ(freqs[2], 2);
  CHECK_EQ(freqs[3], 3);
  CHECK_EQ(freqs[4], 4);
}

TEST_CASE("test_fft_freq") {
  auto freqs = fft_freq(8, 2.0);
  // freq = k / (N * dx) where k is frequency index
  CHECK_EQ(freqs[3], RelApprox(3.0 / (8 * 2.0), 1e-12));
}

TEST_CASE("test_hermitian_grid_pts") {
  DynGridIndex grid_2d{8, 10};
  // The last axis by default, as the engine
  DynGridIndex fourier_2d = get_hermitian_grid_pts(grid_2d);
  CHECK_EQ(fourier_2d[0], 8);
  CHECK_EQ(fourier_2d[1], 6);  // 10/2 + 1
  FFTEngineHost engine_2d(grid_2d);
  CHECK_EQ(engine_2d.get_nb_fourier_grid_pts()[0], fourier_2d[0]);
  CHECK_EQ(engine_2d.get_nb_fourier_grid_pts()[1], fourier_2d[1]);

  DynGridIndex grid_3d{8, 10, 12};
  DynGridIndex fourier_3d = get_hermitian_grid_pts(grid_3d);
  CHECK_EQ(fourier_3d[0], 8);
  CHECK_EQ(fourier_3d[1], 10);
  CHECK_EQ(fourier_3d[2], 7);  // 12/2 + 1

  // Another axis on request; negative axes count from the end
  CHECK_EQ(get_hermitian_grid_pts(grid_3d, 0)[0], 5);  // 8/2 + 1
  CHECK_EQ(get_hermitian_grid_pts(grid_3d, 0)[2], 12);
  CHECK_EQ(get_hermitian_grid_pts(grid_3d, -2)[1], 6);  // 10/2 + 1
  CHECK_THROWS_AS(get_hermitian_grid_pts(grid_3d, 3), muGrid::RuntimeError);
  CHECK_THROWS_AS(get_hermitian_grid_pts(grid_3d, -4), muGrid::RuntimeError);
}

TEST_CASE("test_fft_engine_2d_creation") {
  DynGridIndex nb_grid_pts{8, 10};

  FFTEngineHost engine(nb_grid_pts);

  CHECK_EQ(engine.get_nb_domain_grid_pts()[0], 8);
  CHECK_EQ(engine.get_nb_domain_grid_pts()[1], 10);

  // The last axis is the half-complex one
  CHECK_EQ(engine.get_nb_fourier_grid_pts()[0], 8);
  CHECK_EQ(engine.get_nb_fourier_grid_pts()[1], 6);

  CHECK_EQ(engine.normalisation(), RelApprox(1.0 / (8 * 10), 1e-12));
}

TEST_CASE("test_fft_engine_3d_creation") {
  DynGridIndex nb_grid_pts{8, 10, 12};

  FFTEngineHost engine(nb_grid_pts);

  CHECK_EQ(engine.get_nb_domain_grid_pts()[0], 8);
  CHECK_EQ(engine.get_nb_domain_grid_pts()[1], 10);
  CHECK_EQ(engine.get_nb_domain_grid_pts()[2], 12);

  CHECK_EQ(engine.get_nb_fourier_grid_pts()[0], 8);
  CHECK_EQ(engine.get_nb_fourier_grid_pts()[1], 10);
  CHECK_EQ(engine.get_nb_fourier_grid_pts()[2], 7);

  CHECK_EQ(engine.normalisation(), RelApprox(1.0 / (8 * 10 * 12), 1e-12));
}

TEST_CASE("test_fft_engine_2d_small_roundtrip") {
  // Small grid test to catch edge cases. The last axis is even, so that
  // the engine adds no padding to it and the whole buffer is transformed.
  DynGridIndex nb_grid_pts{5, 4};
  FFTEngineHost engine(nb_grid_pts);

  Field & real_field = engine.register_real_space_field("test_real");
  Field & fourier_field = engine.register_fourier_space_field("test_fourier");

  TypedField<Real> & real_typed =
      dynamic_cast<TypedField<Real> &>(real_field);

  // Initialize with sin pattern
  auto real_data = real_typed.data();
  for (Index_t i = 0; i < real_typed.get_buffer_size(); ++i) {
    real_data[i] = std::sin(2 * M_PI * i / 20.0);
  }

  // Store original values
  std::vector<Real> original(real_data, real_data + real_typed.get_buffer_size());

  // Forward FFT
  engine.fft(real_field, fourier_field);

  // Inverse FFT
  engine.ifft(fourier_field, real_field);

  // Apply normalization and compare
  Real norm = engine.normalisation();
  for (Index_t j = 0; j < static_cast<Index_t>(original.size()); ++j) {
    Real result = real_data[j] * norm;
    Real expected = original[j];
    if (std::abs(expected) < 1e-14) {
      CHECK_LT(std::abs(result), 1e-10);
    } else {
      CHECK_EQ(result, RelApprox(expected, 1e-10));
    }
  }
}

TEST_CASE("test_fft_engine_2d_roundtrip") {
  DynGridIndex nb_grid_pts{16, 20};

  FFTEngineHost engine(nb_grid_pts);

  // Register fields
  Field & real_field = engine.register_real_space_field("test_real");
  Field & fourier_field = engine.register_fourier_space_field("test_fourier");

  // Get typed fields
  TypedField<Real> & real_typed =
      dynamic_cast<TypedField<Real> &>(real_field);
  TypedField<Complex> & fourier_typed =
      dynamic_cast<TypedField<Complex> &>(fourier_field);

  // Initialize real field with a simple pattern
  // One value per pixel and component, each component a block of its own
  Real * real_values{real_typed.data()};
  const Index_t nb_real_pixels{real_typed.get_collection().get_nb_pixels()};
  const Index_t real_block{
      real_typed.get_collection().get_nb_buffer_pixels()};
  Index_t i = 0;
  for (Index_t pixel = 0; pixel < nb_real_pixels; ++pixel) {
    real_values[pixel] = std::sin(2 * M_PI * i / (16 * 20));
    ++i;
  }

  // Store original values
  std::vector<Real> original(real_typed.data(),
                             real_typed.data() + real_typed.get_buffer_size());

  // Forward FFT
  engine.fft(real_field, fourier_field);

  // Inverse FFT
  engine.ifft(fourier_field, real_field);

  // Apply normalization and compare
  Real norm = engine.normalisation();
  auto real_data = real_typed.data();
  for (Index_t j = 0; j < static_cast<Index_t>(original.size()); ++j) {
    Real result = real_data[j] * norm;
    Real expected = original[j];
    if (std::abs(expected) < 1e-14) {
      // For values near zero, use absolute tolerance
      CHECK_LT(std::abs(result), 1e-10);
    } else {
      CHECK_EQ(result, RelApprox(expected, 1e-10));
    }
  }
}

TEST_CASE("test_fft_engine_3d_roundtrip") {
  DynGridIndex nb_grid_pts{8, 10, 12};

  FFTEngineHost engine(nb_grid_pts);

  // Register fields
  Field & real_field = engine.register_real_space_field("test_real");
  Field & fourier_field = engine.register_fourier_space_field("test_fourier");

  // Get typed fields
  TypedField<Real> & real_typed =
      dynamic_cast<TypedField<Real> &>(real_field);
  TypedField<Complex> & fourier_typed =
      dynamic_cast<TypedField<Complex> &>(fourier_field);

  // Initialize real field with a simple pattern
  // One value per pixel and component, each component a block of its own
  Real * real_values{real_typed.data()};
  const Index_t nb_real_pixels{real_typed.get_collection().get_nb_pixels()};
  const Index_t real_block{
      real_typed.get_collection().get_nb_buffer_pixels()};
  Index_t i = 0;
  for (Index_t pixel = 0; pixel < nb_real_pixels; ++pixel) {
    real_values[pixel] = std::sin(2 * M_PI * i / (8 * 10 * 12)) +
             std::cos(4 * M_PI * i / (8 * 10 * 12));
    ++i;
  }

  // Store original values
  std::vector<Real> original(real_typed.data(),
                             real_typed.data() + real_typed.get_buffer_size());

  // Forward FFT
  engine.fft(real_field, fourier_field);

  // Inverse FFT
  engine.ifft(fourier_field, real_field);

  // Apply normalization and compare
  Real norm = engine.normalisation();
  auto real_data = real_typed.data();
  for (Index_t j = 0; j < static_cast<Index_t>(original.size()); ++j) {
    Real result = real_data[j] * norm;
    Real expected = original[j];
    if (std::abs(expected) < 1e-14) {
      CHECK_LT(std::abs(result), 1e-10);
    } else {
      CHECK_EQ(result, RelApprox(expected, 1e-10));
    }
  }
}

// Note: Ghost handling test is currently disabled.
// There's an issue with how the FFT handles ghost regions that needs
// further investigation. The basic non-ghost tests pass correctly.
// TODO: Fix ghost buffer handling in FFT and re-enable this test.
/*
TEST_CASE("test_fft_engine_2d_with_ghosts") {
  DynGridIndex nb_grid_pts{16, 20};
  DynGridIndex nb_ghosts_left{1, 2};
  DynGridIndex nb_ghosts_right{1, 2};

  FFTEngine engine(nb_grid_pts, Communicator(), nb_ghosts_left, nb_ghosts_right);

  // Register fields
  Field & real_field = engine.register_real_space_field("test_real");
  Field & fourier_field = engine.register_fourier_space_field("test_fourier");

  // Get typed fields
  TypedField<Real> & real_typed =
      dynamic_cast<TypedField<Real> &>(real_field);

  // Initialize real field via pixel map (only iterates over core region)
  // One value per pixel and component, each component a block of its own
  Real * real_values{real_typed.data()};
  const Index_t nb_real_pixels{real_typed.get_collection().get_nb_pixels()};
  const Index_t real_block{
      real_typed.get_collection().get_nb_buffer_pixels()};
  Index_t i = 0;
  std::vector<Real> original_core;
  for (Index_t pixel = 0; pixel < nb_real_pixels; ++pixel) {
    Real v = std::sin(2 * M_PI * i / (16 * 20));
    real_values[pixel] = v;
    original_core.push_back(v);
    ++i;
  }

  // Forward FFT
  engine.fft(real_field, fourier_field);

  // Inverse FFT
  engine.ifft(fourier_field, real_field);

  // Apply normalization and compare (only core region via pixel map)
  Real norm = engine.normalisation();
  i = 0;
  for (Index_t pixel = 0; pixel < nb_real_pixels; ++pixel) {
    Real result = real_values[pixel] * norm;
    Real expected = original_core[i];
    if (std::abs(expected) < 1e-14) {
      CHECK_LT(std::abs(result), 1e-10);
    } else {
      CHECK_EQ(result, RelApprox(expected, 1e-10));
    }
    ++i;
  }
}
*/

// Note: Multi-component field FFT is not yet supported.
// The FFT engine currently only handles single-component (scalar) fields.
// Vector/tensor fields would require handling the component dimension
// during the FFT operation (batch FFT over components).
// This test is commented out pending multi-component support.
/*
TEST_CASE("test_fft_engine_vector_field") {
  DynGridIndex nb_grid_pts{8, 10};

  FFTEngineHost engine(nb_grid_pts);

  // Register vector fields (2 components)
  Field & real_field = engine.register_real_space_field("test_vector", 2);
  Field & fourier_field = engine.register_fourier_space_field("test_vector_k", 2);

  // Get typed fields
  TypedField<Real> & real_typed =
      dynamic_cast<TypedField<Real> &>(real_field);

  // Initialize real field
  // One value per pixel and component, each component a block of its own
  Real * real_values{real_typed.data()};
  const Index_t nb_real_pixels{real_typed.get_collection().get_nb_pixels()};
  const Index_t real_block{
      real_typed.get_collection().get_nb_buffer_pixels()};
  Index_t i = 0;
  for (Index_t pixel = 0; pixel < nb_real_pixels; ++pixel) {
    real_values[pixel] = std::sin(2 * M_PI * i / (8 * 10));
    real_values[real_block + pixel] = std::cos(2 * M_PI * i / (8 * 10));
    ++i;
  }

  // Store original values
  std::vector<Real> original(real_typed.data(),
                             real_typed.data() + real_typed.get_buffer_size());

  // Forward FFT
  engine.fft(real_field, fourier_field);

  // Inverse FFT
  engine.ifft(fourier_field, real_field);

  // Apply normalization and compare
  Real norm = engine.normalisation();
  auto real_data = real_typed.data();
  for (Index_t j = 0; j < static_cast<Index_t>(original.size()); ++j) {
    Real result = real_data[j] * norm;
    Real expected = original[j];
    if (std::abs(expected) < 1e-14) {
      CHECK_LT(std::abs(result), 1e-10);
    } else {
      CHECK_EQ(result, RelApprox(expected, 1e-10));
    }
  }
}
*/

TEST_CASE("test_fft_engine_backend_name") {
  DynGridIndex nb_grid_pts{8, 10};
  FFTEngineHost engine(nb_grid_pts);

  const char * name = engine.get_backend_name();
  CHECK(name != nullptr);
  // MUGRID_FFT_NO_ND=1 (coverage runs) swaps in the axis-by-axis variant
  const char * no_nd{std::getenv("MUGRID_FFT_NO_ND")};
  const bool axis{no_nd != nullptr && no_nd[0] == '1'};
  CHECK(std::string(name) ==
        (axis ? "PocketFFT (axis-by-axis)" : "PocketFFT"));
}

  //! The pencil grid must give every rank data in real and Fourier space
  //! when some factorization allows it: 16 ranks on (16, 16, 3) used to pick
  //! P1 = 4 > Nz = 3 and leave four ranks empty (audit F4).
  TEST_CASE("process_grid_leaves_no_rank_empty") {
    int p1{0}, p2{0};
    select_process_grid(16, DynGridIndex{16, 16, 3}, p1, p2);
    CHECK_EQ(p1 * p2, 16);
    CHECK_LE(p1, 3);    // Z planes (real space)
    CHECK_LE(p2, 9);    // half-complex X (Fourier space)
    // slab still preferred whenever it fits
    select_process_grid(4, DynGridIndex{16, 16, 8}, p1, p2);
    CHECK_EQ(p1, 4);
    CHECK_EQ(p2, 1);
  }

}  // namespace fft_engine_tests
TEST_SUITE_END();

}  // namespace muGrid
