/**
 * @file   fft/fft_utils.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   18 Dec 2025
 *
 * @brief  Utility functions for FFT operations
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

#include "fft_utils.hh"

#include <algorithm>

#include <cmath>
#include <numeric>

namespace muGrid {

std::vector<Int> fft_freqind(Index_t n) {
  std::vector<Int> freq(n);

  // First half: 0, 1, 2, ..., n/2 - 1 (or (n-1)/2 for odd n)
  // Second half: -n/2, ..., -2, -1 (or -(n-1)/2, ..., -1 for odd n)
  Index_t half{(n + 1) / 2};  // Ceiling division

  for (Index_t i{0}; i < half; ++i) {
    freq[i] = static_cast<Int>(i);
  }

  for (Index_t i{half}; i < n; ++i) {
    freq[i] = static_cast<Int>(i - n);
  }

  return freq;
}

std::vector<Real> fft_freq(Index_t n, Real d) {
  std::vector<Int> indices = fft_freqind(n);
  std::vector<Real> freq(n);

  Real scale{1.0 / (n * d)};
  for (Index_t i{0}; i < n; ++i) {
    freq[i] = indices[i] * scale;
  }

  return freq;
}

std::vector<Int> rfft_freqind(Index_t n) {
  Index_t nout{n / 2 + 1};
  std::vector<Int> freq(nout);

  for (Index_t i{0}; i < nout; ++i) {
    freq[i] = static_cast<Int>(i);
  }

  return freq;
}

std::vector<Real> rfft_freq(Index_t n, Real d) {
  std::vector<Int> indices = rfft_freqind(n);
  std::vector<Real> freq(indices.size());

  Real scale{1.0 / (n * d)};
  for (size_t i = 0; i < indices.size(); ++i) {
    freq[i] = indices[i] * scale;
  }

  return freq;
}

DynGridIndex get_hermitian_grid_pts(const DynGridIndex & nb_grid_pts,
                                  Index_t r2c_axis) {
  const Index_t dim{nb_grid_pts.get_dim()};
  const Index_t axis{r2c_axis < 0 ? dim + r2c_axis : r2c_axis};
  if (axis < 0 || axis >= dim) {
    throw RuntimeError("get_hermitian_grid_pts: axis " +
                       std::to_string(r2c_axis) + " is out of range for a " +
                       std::to_string(dim) + "-dimensional grid");
  }
  DynGridIndex result = nb_grid_pts;
  result[axis] = nb_grid_pts[axis] / 2 + 1;
  return result;
}

Real fft_normalization(const DynGridIndex & nb_grid_pts) {
  Index_t total{1};
  for (Dim_t d{0}; d < nb_grid_pts.get_dim(); ++d) {
    total *= nb_grid_pts[d];
  }
  return 1.0 / total;
}

void distribute_dimension(Index_t global_size, int comm_size, int rank,
                          Index_t & local_size, Index_t & offset) {
  Index_t base_size{global_size / comm_size};
  Index_t remainder{global_size % comm_size};

  // First 'remainder' ranks get one extra element
  if (rank < remainder) {
    local_size = base_size + 1;
    offset = rank * (base_size + 1);
  } else {
    local_size = base_size;
    offset = remainder * (base_size + 1) + (rank - remainder) * base_size;
  }
}

void select_process_grid(int num_ranks, const DynGridIndex & nb_grid_pts, int & p1,
                         int & p2, const std::string & decomposition) {
  if (decomposition != "auto" && decomposition != "pencil" &&
      decomposition != "slab") {
    throw RuntimeError("Unknown decomposition '" + decomposition +
                       "'; expected 'auto', 'pencil' or 'slab'");
  }

  // For 1D grids: no MPI distribution supported
  if (nb_grid_pts.get_dim() == 1) {
    if (num_ranks != 1) {
      throw RuntimeError("1D FFT only supports serial execution (1 MPI rank)");
    }
    p1 = 1;
    p2 = 1;
    return;
  }

  // For 2D grids, we just have one distribution dimension (Y across P2). This
  // is already a slab, so all decomposition modes coincide.
  if (nb_grid_pts.get_dim() == 2) {
    p1 = 1;
    p2 = num_ranks;
    return;
  }

  Index_t Ny{nb_grid_pts[1]};
  Index_t Nz{nb_grid_pts[2]};

  // Slab: split only Z (P1 = num_ranks, P2 = 1). Y stays local, so the forward
  // and inverse FFTs transform the local (X, Y) plane with a single planned
  // N-D transform and need only one transpose (Y<->Z). Requires P1 <= Nz.
  if (decomposition == "slab") {
    if (num_ranks > Nz) {
      throw RuntimeError(
          "slab decomposition requires the number of MPI ranks (" +
          std::to_string(num_ranks) +
          ") to not exceed the first grid dimension (" +
          std::to_string(Nz) + ")");
    }
    p1 = num_ranks;
    p2 = 1;
    return;
  }

  // "auto" prefers slab whenever it fits (num_ranks <= Nz). Slab performs a
  // single fused N-D transform of the local (X, Y) plane and only one MPI
  // transpose (Y<->Z) instead of two, so it moves less data overall and is
  // measurably faster than pencil on both CPU and GPU. Only when more ranks
  // are requested than Z-planes (slab cannot scale past Nz) do we fall back to
  // the 2D pencil factorization below.
  if (decomposition == "auto" && num_ranks <= Nz) {
    p1 = num_ranks;
    p2 = 1;
    return;
  }

  // For 3D grids ("auto"/"pencil"), find P1 x P2 = num_ranks that minimizes
  // communication. Heuristic: prefer the most "square" factorization, and
  // factorizations where the grid dimensions are evenly divisible.

  int best_p1{1};
  int best_p2{num_ranks};
  double best_score = 0.0;

  // (Y is distributed among P2, Z among P1; Ny, Nz declared above.)

  // Try all factorizations
  for (int test_p1{1}; test_p1 <= num_ranks; ++test_p1) {
    if (num_ranks % test_p1 != 0) {
      continue;
    }
    int test_p2{num_ranks / test_p1};

    // Compute a score based on:
    // 1. Squareness (higher is better)
    // 2. Divisibility of grid dimensions (higher is better)
    double squareness =
        1.0 -
        std::abs(static_cast<double>(test_p1 - test_p2)) / (test_p1 + test_p2);

    // Check divisibility
    double divisibility = 0.0;
    if (Nz % test_p1 == 0)
      divisibility += 1.0;
    if (Ny % test_p2 == 0)
      divisibility += 1.0;

    // Every rank must hold data in both spaces: real space splits Z across
    // P1 and Y across P2, Fourier space the half-complex X across P2 and Y
    // across P1. A factorization violating P1 <= min(Nz, Ny) and
    // P2 <= min(Ny, Fx) leaves ranks with empty subdomains (e.g. 16 ranks on
    // a (16, 16, 3) grid with P1 = 4 > Nz = 3 would leave four ranks idle),
    // so the +10 bonus makes any fitting factorization beat every
    // non-fitting one; a non-fitting one is chosen only if none fits.
    const Index_t Fx{nb_grid_pts[0] / 2 + 1};
    const bool fits{test_p1 <= std::min(Nz, Ny) &&
                    test_p2 <= std::min(Ny, Fx)};

    double score = squareness + 0.5 * divisibility + (fits ? 10.0 : 0.0);

    if (score > best_score) {
      best_score = score;
      best_p1 = test_p1;
      best_p2 = test_p2;
    }
  }

  p1 = best_p1;
  p2 = best_p2;
}

}  // namespace muGrid
