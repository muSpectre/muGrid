/**
 * @file   mpi_test_communicator.cc
 *
 * @author Richard Leute <richard.leute@imtek.uni-freiburg.de>
 *
 * @date   02 Dez 2021
 *
 * @brief  testing the communicator functions
 *
 * Copyright © 2021 Till Junge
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

#include "mpi_context.hh"
#include "tests.hh"

#include "field/field_typed.hh"
#include "field/field_map.hh"
#include "grid/index_ops.hh"
#include "mpi/communicator.hh"
#include "mpi/mpi_environment.hh"
#include "mpi/cartesian_decomposition.hh"

namespace muGrid {
  TEST_SUITE_BEGIN("mpi_communicator_test");
  namespace mpi_communicator_test {

  // ----------------------------------------------------------------------
  TEST_CASE("sum_test") {
    auto & comm{MPIContext::get_context().comm};
    auto nb_cores{comm.size()};
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_mat(2, 3);
    send_mat(0, 0) = 1.;
    send_mat(0, 1) = 2.;
    send_mat(0, 2) = 3.;
    send_mat(1, 0) = 4.;
    send_mat(1, 1) = 5.;
    send_mat(1, 2) = 6.;
    auto res{comm.template sum<Real>(send_mat)};
    const auto nb_cols{send_mat.cols()};
    const auto nb_rows{send_mat.rows()};
    for (int row{0}; row < nb_rows; row++) {
      for (int col{0}; col < nb_cols; col++) {
        CHECK_EQ(res(row, col), (row * nb_cols + col + 1) * nb_cores);
      }
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("cumulative_sum_test") {
    auto & comm{MPIContext::get_context().comm};
    auto rank{comm.rank()};

    // Int values
    Int send_val_int{rank + 1};
    Int res_int{comm.template cumulative_sum<Int>(send_val_int)};
    // 1 + 2 + 3 + ... + n = n*(n+1)/2
    CHECK_EQ(res_int, rank * (rank + 1) / 2 + rank + 1);

    // Index_t values
    Index_t send_val_ind{rank + 1};
    Index_t res_ind{comm.template cumulative_sum<Index_t>(send_val_ind)};
    // 1 + 2 + 3 + ... + n = n*(n+1)/2
    CHECK_EQ(res_ind, rank * (rank + 1) / 2 + rank + 1);

    // Real values
    Real send_val_real{static_cast<Real>(rank + 1)};
    Real res_real{comm.template cumulative_sum<Real>(send_val_real)};
    // 1 + 2 + 3 + ... + n = n*(n+1)/2
    CHECK_EQ(res_real, rank * (rank + 1) / 2 + rank + 1);
  }

  // ----------------------------------------------------------------------
  TEST_CASE("bcast_test") {
    auto & comm{MPIContext::get_context().comm};
    auto nb_cores{comm.size()};
    Int arg = comm.rank();
    // Check bcast from rank 0
    if (comm.rank() == 0) {
      arg = 2;
    }
    Int res = comm.template bcast<Int>(arg, 0);
    CHECK_EQ(res, 2);

    // Check bcast from rank = size - 1
    if (nb_cores > 1) {
      if (comm.rank() == nb_cores - 1) {
        arg = 8;
      }
      Int res = comm.template bcast<Int>(arg, nb_cores - 1);
      CHECK_EQ(res, 8);
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("allgatherv_test") {
    auto & comm{MPIContext::get_context().comm};
    auto rank{comm.rank()};
    const int columns_offset_from_rank{2};
    const Dim_t nb_cols{rank + columns_offset_from_rank};
    const Dim_t nb_rows{2};

    int counter{0};  // for loop internal counting
    Int nb_rows_init{0};
    Int nb_cols_init{0};

    // --- full processors ---
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_mat(nb_rows,
                                                                 nb_cols);

    for (int col{0}; col < nb_cols; ++col) {
      send_mat.col(col) = send_mat.col(col).Ones(nb_rows, 1) * (rank + col);
    }

    auto res{comm.template allgatherv<Real>(send_mat)};
    counter = 0;
    for (int lrank{0}; lrank < comm.size(); ++lrank) {
      for (int col{0}; col < lrank + columns_offset_from_rank; ++col) {
        CHECK_EQ(res(0, counter), lrank + col);
        CHECK_EQ(res(1, counter), lrank + col);
        counter++;
      }
    }

    // --- empty processor at end (last rank) ---
    nb_rows_init = (rank == comm.size() - 1 and comm.size() > 1) ? 0 : nb_rows;
    nb_cols_init = (rank == comm.size() - 1 and comm.size() > 1) ? 0 : nb_cols;
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_mat_lr(
        nb_rows_init, nb_cols_init);

    for (int col{0}; col < nb_cols; ++col) {
      if (rank == comm.size() - 1 and comm.size() > 1) {
        // you do not have to fill the matrix of size 0x0 on the last rank
        break;
      }
      send_mat_lr.col(col) =
          send_mat_lr.col(col).Ones(nb_rows, 1) * (rank + col);
    }

    auto res_lr{comm.template allgatherv<Real>(send_mat_lr)};
    // check size of gathered matrix
    auto nb_cols_of_res{res_lr.cols()};
    CHECK_EQ(nb_cols_of_res, comm.size() > 1
                                 ? comm.sum(nb_cols) - comm.size() -
                                       columns_offset_from_rank + 1
                                 : comm.sum(nb_cols));
    auto nb_rows_of_res{res_lr.rows()};
    CHECK_EQ(nb_rows_of_res, nb_rows);

    // check values of gathered matrix
    counter = 0;
    for (int lrank{0}; lrank < comm.size(); ++lrank) {
      for (int col{0}; col < lrank + columns_offset_from_rank; ++col) {
        if (lrank != comm.size() - 1 or comm.size() == 1) {
          CHECK_EQ(res_lr(0, counter), lrank + col);
          CHECK_EQ(res_lr(1, counter), lrank + col);
          counter++;
        } else {
          // there should be no more entry in res_lr
        }
      }
    }

    // --- empty processor in between (rank = comm.size()//2) ---
    nb_rows_init =
        (rank == std::floor(comm.size() / 2) and comm.size() > 1) ? 0 : nb_rows;
    nb_cols_init =
        (rank == std::floor(comm.size() / 2) and comm.size() > 1) ? 0 : nb_cols;
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_mat_em(
        nb_rows_init, nb_cols_init);

    for (int col{0}; col < nb_cols; ++col) {
      if (rank == std::floor(comm.size() / 2) and comm.size() > 1) {
        // you do not have to fill the matrix of size 0x0 on the middle rank
        break;
      }
      send_mat_em.col(col) =
          send_mat_em.col(col).Ones(nb_rows, 1) * (rank + col);
    }

    auto res_em{comm.template allgatherv<Real>(send_mat_em)};
    // check size of gathered matrix
    auto nb_cols_of_res_em{res_em.cols()};
    auto nb_cols_of_res_em_expected{
        comm.size() > 1 ? comm.sum(nb_cols) - std::floor(comm.size() / 2) -
                              columns_offset_from_rank
                        : comm.sum(nb_cols)};
    CHECK_EQ(nb_cols_of_res_em, nb_cols_of_res_em_expected);
    auto nb_rows_of_res_em{res_em.rows()};
    CHECK_EQ(nb_rows_of_res_em, nb_rows);

    // check values of gathered matrix
    counter = 0;
    for (int lrank{0}; lrank < comm.size(); ++lrank) {
      for (int col{0}; col < lrank + columns_offset_from_rank; ++col) {
        if (lrank != std::floor(comm.size() / 2) or comm.size() == 1) {
          CHECK_EQ(res_em(0, counter), lrank + col);
          CHECK_EQ(res_em(1, counter), lrank + col);
          counter++;
        } else {
          // there should be no more entry in res_em
        }
      }
    }

    // --- gather empty fields on all processor such that the return should also
    // be an empty matrix ---
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_mat_empty(0, 0);

    auto res_empty{comm.template allgatherv<Real>(send_mat_empty)};
    CHECK_EQ(res_empty.rows(), 0);
    CHECK_EQ(res_empty.cols(), 0);

    // --- calling on row or column vectors ---
    // gather on row vector (not allowed/possible in current implementation)

    // gather on column vector
    int nb_cols_vec{rank + 2};
    Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> send_col_vec(
        1, nb_cols_vec);

    for (int col{0}; col < nb_cols_vec; col++) {
      send_col_vec(col) = rank + col;
    }

    auto res_col_vec{comm.template allgatherv<Real>(send_col_vec)};

    counter = 0;
    int offset{0};
    for (int lrank{0}; lrank < comm.size(); ++lrank) {
      for (int col{0}; col < lrank + 2; ++col) {
        CHECK_EQ(res_col_vec(col + offset), lrank + col);
        counter++;
      }
      offset += counter;
      counter = 0;  // reset counter
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("world_split_dup_compare_test") {
    // MPIContext has initialised MPI itself; world() must find that and
    // not claim it
    auto world{Communicator::world()};
    CHECK(!mpi_initialized_by_mugrid());
    auto & comm{MPIContext::get_context().comm};
    CHECK_EQ(world.size(), comm.size());
    CHECK_EQ(world.compare(comm), "identical");
    CHECK_EQ(world.node_size(), comm.size());

    // The stub has one communicator only, so everything is identical
    const std::string same_group{Communicator::has_mpi() ? "congruent"
                                                          : "identical"};
    auto dup{world.dup()};
    CHECK_EQ(world.compare(dup), same_group);
    CHECK_EQ(dup.node_rank(), world.node_rank());
    {
      auto copy{dup};  // shares the owned handle; freed with the last copy
      CHECK_EQ(copy.compare(dup), "identical");
    }
    CHECK_EQ(dup.size(), world.size());

    auto half{world.split(world.rank() % 2)};
    CHECK_EQ(half.size(),
             (world.size() + 1 - world.rank() % 2) / 2);
    CHECK_EQ(world.compare(half),
             world.size() == 1 ? same_group : "unequal");

#ifdef WITH_MPI
    Communicator serial{MPI_COMM_NULL};
    CHECK_EQ(serial.compare(Communicator{MPI_COMM_NULL}),
             "identical");
    CHECK_EQ(serial.node_size(), 1);
    CHECK_EQ(serial.split(0).size(), 1);

    Communicator wrapped{world.get_mpi_comm()};
    if (world.size() > 1) {
      // A single rank knows it is rank 0 of 1 on its node without asking
      CHECK_THROWS_AS(wrapped.node_rank(), RuntimeError);
    }
    wrapped.discover_node();
    CHECK_EQ(wrapped.node_rank(), world.node_rank());
#endif
  }

  // ----------------------------------------------------------------------
  // Buffer exchanges on host memory; the device paths share the code and
  // are exercised by the GPU tests
  TEST_CASE("buffer_allreduce_test") {
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    std::vector<Real> send{Real(rank), Real(-rank), 1.};
    std::vector<Real> recv(send.size());
    comm.allreduce(send.data(), recv.data(), 3, TypeDescriptor::Real,
                   ReduceOp::Sum, BufferLocation::Host);
    CHECK_EQ(recv[0], nb_ranks * (nb_ranks - 1) / 2);
    CHECK_EQ(recv[1], -nb_ranks * (nb_ranks - 1) / 2);
    CHECK_EQ(recv[2], nb_ranks);
    comm.allreduce(send.data(), recv.data(), 3, TypeDescriptor::Real,
                   ReduceOp::Max, BufferLocation::Host);
    CHECK_EQ(recv[0], nb_ranks - 1);
    CHECK_EQ(recv[1], 0);
    comm.allreduce(send.data(), recv.data(), 3, TypeDescriptor::Real,
                   ReduceOp::Min, BufferLocation::Host);
    CHECK_EQ(recv[0], 0);
    CHECK_EQ(recv[1], -(nb_ranks - 1));
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_iallreduce_test") {
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    std::vector<Real> send{Real(rank), 1.};
    std::vector<Real> recv(send.size(), -1.);
    auto request{comm.iallreduce(send.data(), recv.data(), 2,
                                 TypeDescriptor::Real, ReduceOp::Sum,
                                 BufferLocation::Host)};
    // A moved request is still the same reduction
    auto moved{std::move(request)};
    moved.wait();
    CHECK_EQ(recv[0], nb_ranks * (nb_ranks - 1) / 2);
    CHECK_EQ(recv[1], nb_ranks);
    moved.wait();  // a no-op once complete
    request.wait();  // NOLINT(bugprone-use-after-move): emptied, a no-op

    // A request destroyed before it is waited for completes then
    std::vector<Real> recv_max(send.size(), -1.);
    {
      auto pending{comm.iallreduce(send.data(), recv_max.data(), 2,
                                   TypeDescriptor::Real, ReduceOp::Max,
                                   BufferLocation::Host)};
    }
    CHECK_EQ(recv_max[0], nb_ranks - 1);
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_allgather_test") {
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    std::vector<Complex> send{Complex(rank, 1), Complex(0, rank)};
    std::vector<Complex> recv(2 * nb_ranks);
    comm.allgather(send.data(), recv.data(), 2, TypeDescriptor::Complex,
                   BufferLocation::Host);
    for (int p{0}; p < nb_ranks; ++p) {
      CHECK_EQ(recv[2 * p], Complex(p, 1));
      CHECK_EQ(recv[2 * p + 1], Complex(0, p));
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_allgatherv_test") {
    // Rank p contributes p + 1 bytes of value p, with a one-byte gap after
    // each block that must be left alone
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    std::vector<int> counts(nb_ranks), displs(nb_ranks);
    int offset{0};
    for (int p{0}; p < nb_ranks; ++p) {
      counts[p] = p + 1;
      displs[p] = offset;
      offset += p + 2;
    }
    std::vector<std::uint8_t> send(rank + 1, std::uint8_t(rank));
    std::vector<std::uint8_t> recv(offset, 255);
    comm.allgatherv(send.data(), rank + 1, recv.data(), counts, displs,
                    TypeDescriptor::Uint8, BufferLocation::Host);
    for (int p{0}; p < nb_ranks; ++p) {
      for (int i{0}; i < counts[p]; ++i) {
        CHECK_EQ(int(recv[displs[p] + i]), p);
      }
      CHECK_EQ(int(recv[displs[p] + counts[p]]), 255);
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_bcast_gatherv_test") {
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    const int root{nb_ranks - 1};
    std::vector<Real> values{rank == root ? 1.5 : -1., rank == root ? 2.5 : -1.};
    comm.bcast(values.data(), 2, TypeDescriptor::Real, root,
               BufferLocation::Host);
    CHECK_EQ(values[0], 1.5);
    CHECK_EQ(values[1], 2.5);

    // rank p contributes p + 1 bytes of value p; only the root receives
    std::vector<int> counts, displs;
    std::vector<std::uint8_t> recv;
    if (rank == root) {
      int offset{0};
      for (int p{0}; p < nb_ranks; ++p) {
        counts.push_back(p + 1);
        displs.push_back(offset);
        offset += p + 1;
      }
      recv.assign(offset, 255);
    }
    std::vector<std::uint8_t> send(rank + 1, std::uint8_t(rank));
    comm.gatherv(send.data(), rank + 1, recv.data(), counts, displs, root,
                 TypeDescriptor::Uint8, BufferLocation::Host);
    if (rank == root) {
      for (int p{0}; p < nb_ranks; ++p) {
        for (int i{0}; i < counts[p]; ++i) {
          CHECK_EQ(int(recv[displs[p] + i]), p);
        }
      }
    } else {
      CHECK(recv.empty());
    }
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_sendrecv_test") {
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    const int up{(rank + 1) % nb_ranks};
    const int down{(rank - 1 + nb_ranks) % nb_ranks};
    std::vector<Int> send{rank, 10 * rank};
    std::vector<Int> recv(2, -1);
    comm.sendrecv(send.data(), 2, up, recv.data(), 2, down,
                  TypeDescriptor::Int, BufferLocation::Host, 7);
    CHECK_EQ(recv[0], down);
    CHECK_EQ(recv[1], 10 * down);
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_sendrecv_pair_test") {
    // Both neighbours at once: up the ring and down it
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    const int up{(rank + 1) % nb_ranks};
    const int down{(rank - 1 + nb_ranks) % nb_ranks};
    std::vector<Int> to_up{rank, 10 * rank};
    std::vector<Int> to_down{-rank, -10 * rank};
    std::vector<Int> from_down(2, -1), from_up(2, -1);
    comm.sendrecv_pair(to_up.data(), up, from_down.data(), down,
                       to_down.data(), down, from_up.data(), up, 2,
                       TypeDescriptor::Int, BufferLocation::Host, 3);
    CHECK_EQ(from_down[0], down);
    CHECK_EQ(from_down[1], 10 * down);
    CHECK_EQ(from_up[0], -up);
    CHECK_EQ(from_up[1], -10 * up);
  }

  // ----------------------------------------------------------------------
  TEST_CASE("buffer_alltoallv_test") {
    // Rank p sends p + q + 1 values to rank q, each p * 100 + q
    auto & comm{MPIContext::get_context().comm};
    const int nb_ranks{comm.size()};
    const int rank{comm.rank()};
    std::vector<int> send_counts(nb_ranks), send_displs(nb_ranks);
    std::vector<int> recv_counts(nb_ranks), recv_displs(nb_ranks);
    int send_total{0}, recv_total{0};
    for (int q{0}; q < nb_ranks; ++q) {
      send_counts[q] = rank + q + 1;
      send_displs[q] = send_total;
      send_total += send_counts[q];
      recv_counts[q] = q + rank + 1;
      recv_displs[q] = recv_total;
      recv_total += recv_counts[q];
    }
    std::vector<Real32> send(send_total), recv(recv_total, -1);
    for (int q{0}; q < nb_ranks; ++q) {
      for (int i{0}; i < send_counts[q]; ++i) {
        send[send_displs[q] + i] = Real32(rank * 100 + q);
      }
    }
    comm.alltoallv(send.data(), send_counts, send_displs, recv.data(),
                   recv_counts, recv_displs, TypeDescriptor::Real32,
                   BufferLocation::Host);
    for (int q{0}; q < nb_ranks; ++q) {
      for (int i{0}; i < recv_counts[q]; ++i) {
        CHECK_EQ(recv[recv_displs[q] + i], Real32(q * 100 + rank));
      }
    }
  }

  }  // namespace mpi_communicator_test
  TEST_SUITE_END();

}  // namespace muGrid
