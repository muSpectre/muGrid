"""
MPI tests of the heterogeneous multigrid (muGrid.Multigrid): on 2^k ranks the
multigrid must reproduce the serial one. Each rank also solves the
serial problem on its own and compares.

The serial tests are in python_heterogeneous_multigrid_tests.py, whose
helpers this file reuses.
"""

import numpy as np
import pytest
from python_heterogeneous_multigrid_tests import (
    FusedProblem,
    cg_iterations,
    devices,
    global_rhs,
    host,
    phase_field,
    put,
)


def power_of_two_ranks(comm):
    """Distributed levels need an even number of nodes per rank and axis,
    which the grids here only give on 2^k ranks."""
    if comm.size & (comm.size - 1):
        pytest.skip("needs a power-of-two number of ranks")


@pytest.mark.parametrize("coarsening", ["galerkin", "rediscretised"])
@pytest.mark.parametrize("device", devices(),
                         ids=lambda d: "gpu" if d is not None else "cpu")
@pytest.mark.parametrize("nb_grid_pts, precision", [
    ((32, 32), "double"), ((16, 16, 16), "double"), ((32, 32), "single")])
def test_distributed_multigrid_matches_serial(comm, nb_grid_pts, precision,
                                              device, coarsening):
    """On 2^k ranks: the same V-cycle output, smoother bounds and CG
    iteration count as the serial multigrid of the same problem, with
    Galerkin and with re-discretised coarse levels (whose serial tail on rank
    0 starts from the gathered material)."""
    power_of_two_ranks(comm)
    scale = phase_field(nb_grid_pts, 1e4)
    serial = FusedProblem(nb_grid_pts, precision=precision, device=device,
                          coarsening=coarsening)
    distributed = FusedProblem(nb_grid_pts, precision=precision,
                               device=device, comm=comm,
                               coarsening=coarsening)
    for problem in (serial, distributed):
        problem.set_scale(scale)
        problem.mg.setup()
    dim = len(nb_grid_pts)
    outputs = []
    for problem in (serial, distributed):
        d = problem.decomposition
        r = d.real_field("vc-r", (dim,))
        z = d.real_field("vc-z", (dim,))
        put(r.s, global_rhs(problem, dim, 11))
        problem.mg(r, z)
        outputs.append(host(z.s))
    serial_bounds = [b for _, b, _ in serial.mg.level_summary()]
    distributed_bounds = [b for _, b, _ in distributed.mg.level_summary()]
    # every collective runs before any assertion, so a rank that fails cannot
    # leave the others waiting in a reduction
    iterations = (cg_iterations(serial), cg_iterations(distributed))
    expected = outputs[0][(slice(None), slice(None)) + distributed.window]
    tol = 1e-9 if precision == "double" else 1e-4
    np.testing.assert_allclose(outputs[1], expected, rtol=tol,
                               atol=tol * np.abs(outputs[0]).max())
    if comm.rank == 0:            # the tail's bounds live on rank 0
        np.testing.assert_allclose(distributed_bounds, serial_bounds,
                                   rtol=1e-12 if precision == "double"
                                   else 1e-5)
    # float32 sums in a different order may shift CG by one iteration
    assert abs(iterations[0] - iterations[1]) <= (0 if precision == "double"
                                                  else 1)


def test_distributed_multigrid_on_a_small_grid(comm):
    """A grid already below n_agglomerate still gets one distributed
    coarsening (the fine operator is a black box, so the level gathered on rank
    0 must be a stencil) and matches the serial iteration count."""
    power_of_two_ranks(comm)
    n = (16, 16)
    scale = phase_field(n, 1e3)
    serial = FusedProblem(n)
    distributed = FusedProblem(n, comm=comm)
    for problem in (serial, distributed):
        problem.set_scale(scale)
        problem.mg.setup()
    iterations = (cg_iterations(serial), cg_iterations(distributed))
    if comm.size > 1:
        assert len(distributed.mg.levels) == 2
    assert iterations[0] == iterations[1]


def test_too_large_coarsest_grid_is_refused_on_every_rank(comm):
    """The limit on the coarsest grid is that of the whole hierarchy (rank
    0's serial tail included) and is raised by every rank, before any
    collective."""
    from muGrid.Multigrid import MultigridPreconditioner
    from python_heterogeneous_multigrid_tests import decomposition

    d = decomposition((80, 80, 20), comm=comm)
    with pytest.raises(ValueError, match=r"\(20, 20, 5\).*max_coarsest"):
        MultigridPreconditioner(lambda x, y: None, d, 3, communicator=comm,
                                max_coarsest_unknowns=4096)


def test_setup_check_reaches_small_subdomains(comm):
    """Subdomains under 7 nodes per axis have no room for a patch of the
    construction-time comparison, which then compares nothing: wrong local
    matrices pass it. The comparison at nodes of every setup reads through
    the ghosts and refuses them, on every rank."""
    from muGrid.Multigrid import MultigridPreconditioner, ScaledLocalMatrices
    from python_heterogeneous_multigrid_tests import LAMBDA_0, MU_0

    power_of_two_ranks(comm)
    if comm.size > 4:
        pytest.skip("an 8 x 8 grid leaves a rank fewer than 4 nodes on an "
                    "axis beyond 4 ranks, and then has no coarse level")
    n = (8, 8)
    problem = FusedProblem(n, comm=comm)
    problem.set_scale(phase_field(n, 1e2))
    wrong = ScaledLocalMatrices(1.1 * ScaledLocalMatrices.isotropic_stiffness(
        problem.op, LAMBDA_0, MU_0, problem.scale).matrices, problem.scale)
    with pytest.raises(ValueError, match="not Σ_pixels"):
        mg = MultigridPreconditioner(problem.apply, problem.decomposition, 2,
                                     local_matrices=wrong, communicator=comm)
        mg.setup()


def test_setup_check_is_collective(comm):
    """Scales left behind in one corner of the grid: every rank raises (one
    reduction), also those whose own part agrees."""
    n = (32, 32)
    problem = FusedProblem(n, comm=comm)
    scale = phase_field(n, 1e2)
    problem.set_scale(scale)
    problem.mg.setup()
    changed = scale.copy()
    changed[:4, :4] *= 2.0
    problem.set_scale(changed)
    put(problem.scale.s[0], scale[problem.window])
    problem.decomposition.communicate_ghosts(problem.scale)
    with pytest.raises(ValueError, match="scales of local_matrices"):
        problem.mg.check_consistency(nb_nodes=4096)


@pytest.mark.parametrize("coarsening", ["galerkin", "rediscretised"])
def test_soft_layers_cost_a_distributed_float32_cycle_no_iterations(
        comm, coarsening):
    """Rank 0's serial tail removes the translations of its coarsest matrix
    exactly, as the serial multigrid does: a float32 cycle keeps the soft
    mode of a slab between two soft layers (contrast 1e6) and takes the
    iterations of a double one."""
    from python_heterogeneous_multigrid_tests import two_soft_layers

    power_of_two_ranks(comm)
    n = (64, 64)
    counts = []
    for precision in ("double", "single"):
        problem = FusedProblem(n, precision=precision, comm=comm,
                               coarsening=coarsening)
        problem.set_scale(two_soft_layers(n, 1e6))
        problem.mg.setup()
        counts.append(cg_iterations(problem))
    assert counts[0] <= 16
    assert counts[1] <= counts[0] + 1
