#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file    python_isotropic_stiffness_operator_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    31 Dec 2025

@brief   Tests for IsotropicStiffnessOperator (fused elliptic kernel)

Copyright © 2025 Lars Pastewka

µGrid is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public License as
published by the Free Software Foundation, either version 3, or (at
your option) any later version.

µGrid is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with µGrid; see the file COPYING. If not, write to the
Free Software Foundation, Inc., 59 Temple Place - Suite 330,
Boston, MA 02111-1307, USA.

Additional permission under GNU GPL version 3 section 7

If you modify this Program, or any covered work, by linking or combining it
with proprietary FFT implementations or numerical libraries, containing parts
covered by the terms of those libraries' licenses, the licensors of this
Program grant you additional permission to convey the resulting work.
"""

import numpy as np
import pytest

# Import GPU testing utilities from conftest
from conftest import (
    HAS_CUPY,
    cp,
    create_device,
    get_test_devices,
    skip_if_gpu_unavailable,
)
from muTimer import Timer

import muGrid

# =============================================================================
# Test Configuration
# =============================================================================

GPU_AVAILABLE = muGrid.has_gpu


# =============================================================================
# 2D Operator Tests
# =============================================================================


class TestIsotropicStiffnessOperator2D:
    """Test suite for IsotropicStiffnessOperator2D."""

    def test_construction(self):
        """Test that the operator can be constructed."""
        grid_spacing = [0.1, 0.1]
        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Check that G and V matrices have correct shape
        G = op.G
        V = op.V
        assert G.shape == (8, 8)
        assert V.shape == (8, 8)

    def test_symmetry(self):
        """Test that G and V matrices are symmetric."""
        grid_spacing = [0.1, 0.2]
        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        G = op.G
        V = op.V

        np.testing.assert_allclose(G, G.T, rtol=1e-10)
        np.testing.assert_allclose(V, V.T, rtol=1e-10)

    def test_apply_homogeneous_material(self):
        """Test apply with homogeneous material."""
        nx, ny = 8, 8
        grid_spacing = [1.0 / (nx - 1), 1.0 / (ny - 1)]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Create field collection with ghost cells on both sides
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        # Create fields
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Create material field collection (same size as node field, with ghosts)
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        # Set homogeneous material properties
        lam = 1.0
        mu = 1.0
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Set a simple displacement field (linear in x)
        x = np.arange(nx) * grid_spacing[0]
        y = np.arange(ny) * grid_spacing[1]
        X, Y = np.meshgrid(x, y, indexing="ij")
        displacement.p[0, ...] = X  # u_x = x
        displacement.p[1, ...] = 0  # u_y = 0

        # Fill ghost cells (periodic BC)
        displacement.pg[0, 1 : nx + 1, 1 : ny + 1] = displacement.p[0]
        displacement.pg[1, 1 : nx + 1, 1 : ny + 1] = displacement.p[1]
        displacement.pg[:, 0, :] = displacement.pg[:, nx, :]  # left ghost
        displacement.pg[:, nx + 1, :] = displacement.pg[:, 1, :]  # right ghost
        displacement.pg[:, :, 0] = displacement.pg[:, :, ny]  # bottom ghost
        displacement.pg[:, :, ny + 1] = displacement.pg[:, :, 1]  # top ghost

        # Fill material ghost cells
        lambda_field.pg[..., 1 : nx + 1, 1 : ny + 1] = lambda_field.p
        lambda_field.pg[..., 0, :] = lambda_field.pg[..., nx, :]
        lambda_field.pg[..., nx + 1, :] = lambda_field.pg[..., 1, :]
        lambda_field.pg[..., :, 0] = lambda_field.pg[..., :, ny]
        lambda_field.pg[..., :, ny + 1] = lambda_field.pg[..., :, 1]
        mu_field.pg[..., 1 : nx + 1, 1 : ny + 1] = mu_field.p
        mu_field.pg[..., 0, :] = mu_field.pg[..., nx, :]
        mu_field.pg[..., nx + 1, :] = mu_field.pg[..., 1, :]
        mu_field.pg[..., :, 0] = mu_field.pg[..., :, ny]
        mu_field.pg[..., :, ny + 1] = mu_field.pg[..., :, 1]

        # Apply operator
        op.apply(displacement, lambda_field, mu_field, force)

        # Force should be non-zero only at boundaries for uniform strain
        # (internal forces cancel out for constant strain)
        # Just check that it runs without error and force is finite
        assert np.all(np.isfinite(force.p))

    def test_compare_with_generic_operator(self):
        """Compare fused kernel with generic B^T C B computation."""
        nn = 6  # Number of nodes
        nel = nn  # Number of elements (periodic BC)
        grid_spacing = [0.25, 0.25]

        # Material properties (homogeneous)
        lam = 2.0
        mu = 1.5

        # Create the fused operator
        fused_op = muGrid.IsotropicStiffnessOperator2D(
            grid_spacing, muGrid.FEMElement.p1
        )

        # Create the generic gradient operator
        grad_op = muGrid.FEMGradientOperator(
            2, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create decomposition with ghosts for periodic BC
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nn, nn),
            nb_subdivisions=(1, 1),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Create material field collection with ghost cells for periodic BC
        # (ghost cells are filled via communicate_ghosts once before apply)
        fc_mat = muGrid.GlobalFieldCollection(
            (nel, nel), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Fill ghost cells with periodic copies
        # (This is done once if material field doesn't change during simulation)
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(mu_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        # Create displacement field
        displacement = decomposition.real_field("displacement", (2,))
        np.random.seed(42)
        displacement.p[...] = np.random.rand(*displacement.p.shape)
        decomposition.communicate_ghosts(displacement)

        # Force fields
        force_fused = decomposition.real_field("force_fused", (2,))
        force_generic = decomposition.real_field("force_generic", (2,))

        # Apply fused operator
        fused_op.apply(displacement, lambda_field, mu_field, force_fused)

        # Apply generic operator (gradient -> stress -> divergence)
        gradient = decomposition.real_field("gradient", (2, 2), "quad")
        grad_op.apply(displacement, gradient)

        # Compute stress using isotropic constitutive law
        stress = decomposition.real_field("stress", (2, 2), "quad")
        grad = gradient.s

        # Symmetric strain
        eps_xx = grad[0, 0, ...]
        eps_yy = grad[1, 1, ...]
        eps_xy = 0.5 * (grad[0, 1, ...] + grad[1, 0, ...])
        trace = eps_xx + eps_yy

        # Stress
        stress.s[0, 0, ...] = lam * trace + 2 * mu * eps_xx
        stress.s[1, 1, ...] = lam * trace + 2 * mu * eps_yy
        stress.s[0, 1, ...] = 2 * mu * eps_xy
        stress.s[1, 0, ...] = 2 * mu * eps_xy

        # Fill ghost cells for periodic contribution
        decomposition.communicate_ghosts(stress)

        # Apply divergence (transpose of gradient)
        force_generic.pg[...] = 0.0
        quad_weights = grad_op.quadrature_weights
        grad_op.transpose(stress, force_generic, quad_weights)

        # Compare results
        np.testing.assert_allclose(
            force_fused.p, force_generic.p, rtol=1e-10, atol=1e-10
        )

    def test_macro_rhs_and_average_vs_generic(self):
        """apply_macro_rhs and average_stress must match the generic
        gradient/stress/divergence path for a heterogeneous material."""
        nn = 6
        grid_spacing = [0.25, 0.25]
        E_macro = np.array([[0.01, 0.005], [0.005, -0.003]])

        fused_op = muGrid.IsotropicStiffnessOperator2D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            2, grid_spacing, element=muGrid.FEMElement.p1
        )
        comm = muGrid.Communicator()
        deco = muGrid.CartesianDecomposition(
            comm,
            (nn, nn),
            nb_subdivisions=(1, 1),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )
        lam = deco.real_field("lambda", (1,))
        mu = deco.real_field("mu", (1,))
        rng = np.random.default_rng(7)
        lam.p[...] = 1.0 + rng.random(lam.p.shape)
        mu.p[...] = 0.5 + rng.random(mu.p.shape)
        deco.communicate_ghosts(lam)
        deco.communicate_ghosts(mu)
        lam_p, mu_p = lam.p[0], mu.p[0]
        E_flat = E_macro.reshape(-1).tolist()
        qw = grad_op.quadrature_weights

        def iso_stress(strain_s):
            exx, eyy = strain_s[0, 0], strain_s[1, 1]
            exy = 0.5 * (strain_s[0, 1] + strain_s[1, 0])
            tr = exx + eyy
            s = deco.real_field("stress_tmp", (2, 2), "quad")
            s.s[0, 0] = lam_p * tr + 2 * mu_p * exx
            s.s[1, 1] = lam_p * tr + 2 * mu_p * eyy
            s.s[0, 1] = 2 * mu_p * exy
            s.s[1, 0] = 2 * mu_p * exy
            return s

        # --- apply_macro_rhs vs generic divergence of C E_macro ---
        rhs_fused = deco.real_field("rhs_fused", (2,))
        fused_op.apply_macro_rhs(lam, mu, E_flat, rhs_fused)

        strain_m = deco.real_field("strain_m", (2, 2), "quad")
        for i in range(2):
            for j in range(2):
                strain_m.s[i, j, ...] = E_macro[i, j]
        stress_m = iso_stress(strain_m.s)
        deco.communicate_ghosts(stress_m)
        rhs_generic = deco.real_field("rhs_generic", (2,))
        rhs_generic.pg[...] = 0.0
        grad_op.transpose(stress_m, rhs_generic, qw)
        np.testing.assert_allclose(rhs_fused.p, rhs_generic.p, rtol=1e-10, atol=1e-12)

        # --- average_stress vs generic volume integral of total stress ---
        u = deco.real_field("u", (2,))
        u.p[...] = rng.random(u.p.shape)
        deco.communicate_ghosts(u)
        local_int = np.array(fused_op.average_stress(u, lam, mu, E_flat)).reshape(2, 2)

        grad = deco.real_field("grad", (2, 2), "quad")
        grad_op.apply(u, grad)
        total = deco.real_field("total", (2, 2), "quad")
        for i in range(2):
            for j in range(2):
                total.s[i, j] = grad.s[i, j] + E_macro[i, j]
        stress_t = iso_stress(total.s)
        ref = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                ref[i, j] = sum(
                    qw[q] * np.sum(stress_t.s[i, j, q]) for q in range(len(qw))
                )
        np.testing.assert_allclose(local_int, ref, rtol=1e-10, atol=1e-12)

    def test_average_stress_with_padded_collection(self):
        """Regression guard: average_stress must integrate exactly the *owned*
        pixels, not the stencil-computable region (with_ghosts - 2).

        The FFTEngine real-space collection pads one axis beyond the requested
        ghosts. If average_stress counted that stencil-computable region, it
        would integrate the extra ghost/padding elements -- which carry nonzero
        *periodic* material -- and overcount the stress. A plain
        CartesianDecomposition (symmetric 1-cell ghosts) has
        with_ghosts - 2 == owned and therefore would NOT catch this bug; the
        padded FFT collection is what exposes it. (This was the bug behind a
        wrong C_eff under `-P reference`.)
        """
        nn = 16
        grid_spacing = [1.0 / nn, 1.0 / nn]
        E_macro = np.array([[0.01, 0.005], [0.005, -0.003]])

        comm = muGrid.Communicator()
        fft = muGrid.FFTEngine(
            (nn, nn),
            comm,
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            nb_sub_pts={"quad": 2},
            device=muGrid.Device.cpu(),
        )
        fc = fft.real_space_collection

        lam = fc.real_field("lambda", (1,))
        mu = fc.real_field("mu", (1,))
        # Guard the guard: this test is only meaningful if the collection pads
        # beyond the requested 1+1 ghosts on at least one axis (so that the
        # buggy "with_ghosts - 2" element count differs from the owned count).
        pad = [g - p for g, p in zip(lam.pg.shape[1:], lam.p.shape[1:])]
        assert any(d > 2 for d in pad), (
            f"expected padding beyond requested ghosts to exercise the bug, "
            f"got per-axis (with_ghosts - owned) = {pad}"
        )

        rng = np.random.default_rng(3)
        lam.p[...] = 1.0 + rng.random(lam.p.shape)
        mu.p[...] = 0.5 + rng.random(mu.p.shape)
        fft.communicate_ghosts(lam)
        fft.communicate_ghosts(mu)
        lam_p, mu_p = lam.p[0], mu.p[0]

        u = fc.real_field("u", (2,))
        u.p[...] = rng.random(u.p.shape)
        fft.communicate_ghosts(u)

        fused_op = muGrid.IsotropicStiffnessOperator2D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            2, grid_spacing, element=muGrid.FEMElement.p1
        )
        E_flat = E_macro.reshape(-1).tolist()
        qw = grad_op.quadrature_weights

        local_int = np.array(fused_op.average_stress(u, lam, mu, E_flat)).reshape(2, 2)

        # Reference: generic gradient -> total strain -> isotropic stress, then
        # the volume integral over the *owned* region (grad.s is the owned view,
        # so np.sum integrates only owned pixels regardless of padding).
        grad = fc.real_field("grad", (2, 2), "quad")
        grad_op.apply(u, grad)
        exx, eyy = grad.s[0, 0], grad.s[1, 1]
        exy = 0.5 * (grad.s[0, 1] + grad.s[1, 0])
        Exx = exx + E_macro[0, 0]
        Eyy = eyy + E_macro[1, 1]
        Exy = exy + E_macro[0, 1]
        tr = Exx + Eyy
        sxx = lam_p * tr + 2 * mu_p * Exx
        syy = lam_p * tr + 2 * mu_p * Eyy
        sxy = 2 * mu_p * Exy
        comp = {(0, 0): sxx, (1, 1): syy, (0, 1): sxy, (1, 0): sxy}
        ref = np.zeros((2, 2))
        for (i, j), s in comp.items():
            ref[i, j] = sum(qw[q] * np.sum(s[q]) for q in range(len(qw)))

        np.testing.assert_allclose(local_int, ref, rtol=1e-10, atol=1e-12)


# =============================================================================
# 3D Operator Tests
# =============================================================================


class TestIsotropicStiffnessOperator3D:
    """Test suite for IsotropicStiffnessOperator3D."""

    def test_construction(self):
        """Test that the operator can be constructed."""
        grid_spacing = [0.1, 0.1, 0.1]
        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # Check that G and V matrices have correct shape
        G = op.G
        V = op.V
        assert G.shape == (24, 24)
        assert V.shape == (24, 24)

    def test_symmetry(self):
        """Test that G and V matrices are symmetric."""
        grid_spacing = [0.1, 0.2, 0.15]
        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        G = op.G
        V = op.V

        np.testing.assert_allclose(G, G.T, rtol=1e-10)
        np.testing.assert_allclose(V, V.T, rtol=1e-10)

    def test_apply_homogeneous_material(self):
        """Test apply with homogeneous material."""
        nx, ny, nz = 6, 6, 6
        grid_spacing = [1.0 / (nx - 1), 1.0 / (ny - 1), 1.0 / (nz - 1)]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # Create field collection with ghost cells on both sides
        fc = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        # Create fields
        displacement = fc.real_field("displacement", (3,))
        force = fc.real_field("force", (3,))

        # Create material field collection (same size as node field, with ghosts)
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        # Set homogeneous material properties
        lam = 1.0
        mu = 1.0
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Set a simple displacement field (linear in x)
        x = np.arange(nx) * grid_spacing[0]
        y = np.arange(ny) * grid_spacing[1]
        z = np.arange(nz) * grid_spacing[2]
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        displacement.p[0, ...] = X  # u_x = x
        displacement.p[1, ...] = 0  # u_y = 0
        displacement.p[2, ...] = 0  # u_z = 0

        # Fill ghost cells with periodic copies
        displacement.pg[...] = np.pad(
            displacement.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(
            mu_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )

        # Apply operator
        op.apply(displacement, lambda_field, mu_field, force)

        # Just check that it runs without error and force is finite
        assert np.all(np.isfinite(force.p))

    def test_compare_with_generic_operator(self):
        """Compare fused kernel with generic B^T C B computation."""
        nn = 5  # Number of nodes
        nel = nn  # Number of elements (periodic BC)
        grid_spacing = [0.25, 0.25, 0.25]

        # Material properties (homogeneous)
        lam = 2.0
        mu = 1.5

        # Create the fused operator
        fused_op = muGrid.IsotropicStiffnessOperator3D(
            grid_spacing, muGrid.FEMElement.p1
        )

        # Create the generic gradient operator
        grad_op = muGrid.FEMGradientOperator(
            3, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create decomposition with ghosts for periodic BC
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nn, nn, nn),
            nb_subdivisions=(1, 1, 1),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Create material field collection with ghost cells for periodic BC
        fc_mat = muGrid.GlobalFieldCollection(
            (nel, nel, nel), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(
            mu_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )

        # Create displacement field
        displacement = decomposition.real_field("displacement", (3,))
        np.random.seed(42)
        displacement.p[...] = np.random.rand(*displacement.p.shape)
        decomposition.communicate_ghosts(displacement)

        # Force fields
        force_fused = decomposition.real_field("force_fused", (3,))
        force_generic = decomposition.real_field("force_generic", (3,))

        # Apply fused operator
        fused_op.apply(displacement, lambda_field, mu_field, force_fused)

        # Apply generic operator (gradient -> stress -> divergence)
        gradient = decomposition.real_field("gradient", (3, 3), "quad")
        grad_op.apply(displacement, gradient)

        # Compute stress using isotropic constitutive law
        stress = decomposition.real_field("stress", (3, 3), "quad")
        grad = gradient.s

        # Symmetric strain
        eps = np.zeros_like(stress.s)
        for i in range(3):
            for j in range(3):
                eps[i, j, ...] = 0.5 * (grad[i, j, ...] + grad[j, i, ...])

        trace = eps[0, 0, ...] + eps[1, 1, ...] + eps[2, 2, ...]

        # Stress
        for i in range(3):
            for j in range(3):
                stress.s[i, j, ...] = 2 * mu * eps[i, j, ...]
                if i == j:
                    stress.s[i, j, ...] += lam * trace

        # Fill ghost cells for periodic contribution
        decomposition.communicate_ghosts(stress)

        # Apply divergence (transpose of gradient)
        force_generic.pg[...] = 0.0
        quad_weights = grad_op.quadrature_weights
        grad_op.transpose(stress, force_generic, quad_weights)

        # Compare results
        np.testing.assert_allclose(
            force_fused.p, force_generic.p, rtol=1e-10, atol=1e-10
        )

    def test_macro_rhs_and_average_vs_generic(self):
        """apply_macro_rhs and average_stress must match the generic
        gradient/stress/divergence path for a heterogeneous 3D material."""
        nn = 5
        grid_spacing = [0.2, 0.2, 0.2]
        E_macro = np.array(
            [[0.01, 0.004, -0.002], [0.004, -0.003, 0.005], [-0.002, 0.005, 0.006]]
        )

        fused_op = muGrid.IsotropicStiffnessOperator3D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            3, grid_spacing, element=muGrid.FEMElement.p1
        )
        comm = muGrid.Communicator()
        deco = muGrid.CartesianDecomposition(
            comm,
            (nn, nn, nn),
            nb_subdivisions=(1, 1, 1),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )
        lam = deco.real_field("lambda", (1,))
        mu = deco.real_field("mu", (1,))
        rng = np.random.default_rng(11)
        lam.p[...] = 1.0 + rng.random(lam.p.shape)
        mu.p[...] = 0.5 + rng.random(mu.p.shape)
        deco.communicate_ghosts(lam)
        deco.communicate_ghosts(mu)
        lam_p, mu_p = lam.p[0], mu.p[0]
        E_flat = E_macro.reshape(-1).tolist()
        qw = grad_op.quadrature_weights

        def iso_stress(strain_s):
            tr = strain_s[0, 0] + strain_s[1, 1] + strain_s[2, 2]
            s = deco.real_field("stress_tmp", (3, 3), "quad")
            for i in range(3):
                for j in range(3):
                    eij = 0.5 * (strain_s[i, j] + strain_s[j, i])
                    s.s[i, j] = 2 * mu_p * eij + (lam_p * tr if i == j else 0.0)
            return s

        # --- apply_macro_rhs vs generic divergence of C E_macro ---
        rhs_fused = deco.real_field("rhs_fused", (3,))
        fused_op.apply_macro_rhs(lam, mu, E_flat, rhs_fused)
        strain_m = deco.real_field("strain_m", (3, 3), "quad")
        for i in range(3):
            for j in range(3):
                strain_m.s[i, j, ...] = E_macro[i, j]
        stress_m = iso_stress(strain_m.s)
        deco.communicate_ghosts(stress_m)
        rhs_generic = deco.real_field("rhs_generic", (3,))
        rhs_generic.pg[...] = 0.0
        grad_op.transpose(stress_m, rhs_generic, qw)
        np.testing.assert_allclose(rhs_fused.p, rhs_generic.p, rtol=1e-10, atol=1e-12)

        # --- average_stress vs generic volume integral of total stress ---
        u = deco.real_field("u", (3,))
        u.p[...] = rng.random(u.p.shape)
        deco.communicate_ghosts(u)
        local_int = np.array(fused_op.average_stress(u, lam, mu, E_flat)).reshape(3, 3)
        grad = deco.real_field("grad", (3, 3), "quad")
        grad_op.apply(u, grad)
        total = deco.real_field("total", (3, 3), "quad")
        for i in range(3):
            for j in range(3):
                total.s[i, j] = grad.s[i, j] + E_macro[i, j]
        stress_t = iso_stress(total.s)
        ref = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                ref[i, j] = sum(
                    qw[q] * np.sum(stress_t.s[i, j, q]) for q in range(len(qw))
                )
        np.testing.assert_allclose(local_int, ref, rtol=1e-10, atol=1e-12)


# =============================================================================
# Apply Increment Tests
# =============================================================================


class TestIsotropicStiffnessApplyIncrement:
    """Test apply_increment functionality."""

    def test_apply_increment_2d(self):
        """Test apply_increment in 2D."""
        nx, ny = 6, 6
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Create field collections with ghosts on both sides
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        # Material field same size as node field, with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        displacement = fc.real_field("displacement", (2,))
        force1 = fc.real_field("force1", (2,))
        force2 = fc.real_field("force2", (2,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        lambda_field.p[...] = 2.0
        mu_field.p[...] = 1.0
        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(mu_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        np.random.seed(42)
        displacement.pg[...] = np.random.rand(*displacement.pg.shape)

        # Apply once
        op.apply(displacement, lambda_field, mu_field, force1)

        # Apply with increment (alpha=2.0, starting from force1)
        force2.p[...] = force1.p[...]
        op.apply_increment(displacement, lambda_field, mu_field, 1.0, force2)

        # force2 should now be 2 * force1
        np.testing.assert_allclose(force2.p, 2.0 * force1.p, rtol=1e-10)

    def test_apply_increment_3d(self):
        """Test apply_increment in 3D."""
        nx, ny, nz = 5, 5, 5
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # Create field collections with ghosts on both sides
        fc = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        # Material field same size as node field, with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        displacement = fc.real_field("displacement", (3,))
        force1 = fc.real_field("force1", (3,))
        force2 = fc.real_field("force2", (3,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        lambda_field.p[...] = 2.0
        mu_field.p[...] = 1.0
        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(
            mu_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )

        np.random.seed(42)
        displacement.pg[...] = np.random.rand(*displacement.pg.shape)

        # Apply once
        op.apply(displacement, lambda_field, mu_field, force1)

        # Apply with increment (alpha=0.5, starting from zero)
        force2.p[...] = 0.0
        op.apply_increment(displacement, lambda_field, mu_field, 0.5, force2)

        # force2 should be 0.5 * force1
        np.testing.assert_allclose(force2.p, 0.5 * force1.p, rtol=1e-10)


# =============================================================================
# Smoke Tests (Parametrized on Device)
# =============================================================================


@pytest.mark.parametrize("device", get_test_devices())
class TestIsotropicStiffnessOperatorApply_smoke:
    """Smoke tests for IsotropicStiffnessOperator apply on different devices."""

    def test_2d_apply_smoke(self, device):
        """Test 2D operator apply smoke test."""
        skip_if_gpu_unavailable(device)

        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Create device field collections
        device_obj = create_device(device)
        fc_kwargs = {"device": device_obj} if device_obj else {}

        fc = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            **fc_kwargs,
        )
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            **fc_kwargs,
        )

        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        # Initialize
        displacement.set_zero()
        lambda_field.pg[...] = 2.0
        mu_field.pg[...] = 1.0

        # Apply should not raise
        op.apply(displacement, lambda_field, mu_field, force)

        # Check that force is finite
        if device == "gpu":
            assert force.is_on_gpu
            force_data = cp.asnumpy(force.p)
        else:
            force_data = force.p
        assert np.all(np.isfinite(force_data))

    def test_3d_apply_smoke(self, device):
        """Test 3D operator apply smoke test."""
        skip_if_gpu_unavailable(device)

        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # Create device field collections
        device_obj = create_device(device)
        fc_kwargs = {"device": device_obj} if device_obj else {}

        fc = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            **fc_kwargs,
        )
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            **fc_kwargs,
        )

        displacement = fc.real_field("displacement", (3,))
        force = fc.real_field("force", (3,))
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        # Initialize
        displacement.set_zero()
        lambda_field.pg[...] = 2.0
        mu_field.pg[...] = 1.0

        # Apply should not raise
        op.apply(displacement, lambda_field, mu_field, force)

        # Check that force is finite
        if device == "gpu":
            assert force.is_on_gpu
            force_data = cp.asnumpy(force.p)
        else:
            force_data = force.p
        assert np.all(np.isfinite(force_data))


# =============================================================================
# GPU vs CPU Consistency Tests (Dual-device comparison)
# =============================================================================


@pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU backend not available")
class TestIsotropicStiffnessOperatorGPUCorrectness:
    """Test GPU correctness by comparing with CPU."""

    def setup_method(self, method):
        """Skip tests if no GPU is available at runtime."""
        if not muGrid.is_gpu_available():
            pytest.skip("No GPU device available at runtime")
        if not HAS_CUPY:
            pytest.skip("CuPy not available for GPU tests")

    def test_gpu_cpu_consistency_2d(self):
        """Test that GPU and CPU give same results in 2D."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Both CPU and GPU use same ghost configuration for comparison
        fc_cpu = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        fc_mat_cpu = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        disp_cpu = fc_cpu.real_field("displacement", (2,))
        force_cpu = fc_cpu.real_field("force", (2,))
        lam_cpu = fc_mat_cpu.real_field("lambda", (1,))
        mu_cpu = fc_mat_cpu.real_field("mu", (1,))

        fc_gpu = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            device=muGrid.Device.gpu(),
        )
        fc_mat_gpu = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            device=muGrid.Device.gpu(),
        )

        disp_gpu = fc_gpu.real_field("displacement", (2,))
        force_gpu = fc_gpu.real_field("force", (2,))
        lam_gpu = fc_mat_gpu.real_field("lambda", (1,))
        mu_gpu = fc_mat_gpu.real_field("mu", (1,))

        # Initialize with same data
        np.random.seed(42)
        test_disp = np.random.rand(*disp_cpu.pg.shape)
        test_lam = 2.0 + np.random.rand(*lam_cpu.p.shape)
        test_mu = 1.0 + np.random.rand(*mu_cpu.p.shape)

        disp_cpu.pg[...] = test_disp
        lam_cpu.p[...] = test_lam
        mu_cpu.p[...] = test_mu
        # Fill ghost cells with periodic copies
        lam_cpu.pg[...] = np.pad(lam_cpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        mu_cpu.pg[...] = np.pad(mu_cpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        disp_gpu.pg[...] = cp.asarray(test_disp)
        lam_gpu.p[...] = cp.asarray(test_lam)
        mu_gpu.p[...] = cp.asarray(test_mu)
        # Fill ghost cells with periodic copies on GPU
        lam_gpu.pg[...] = cp.pad(lam_gpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        mu_gpu.pg[...] = cp.pad(mu_gpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        # Apply
        op.apply(disp_cpu, lam_cpu, mu_cpu, force_cpu)
        op.apply(disp_gpu, lam_gpu, mu_gpu, force_gpu)

        # Compare
        force_gpu_np = cp.asnumpy(force_gpu.p)
        np.testing.assert_allclose(force_gpu_np, force_cpu.p, rtol=1e-10)

    def test_gpu_cpu_consistency_3d(self):
        """Test that GPU and CPU give same results in 3D."""
        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # Both CPU and GPU use same ghost configuration for comparison
        fc_cpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        fc_mat_cpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        disp_cpu = fc_cpu.real_field("displacement", (3,))
        force_cpu = fc_cpu.real_field("force", (3,))
        lam_cpu = fc_mat_cpu.real_field("lambda", (1,))
        mu_cpu = fc_mat_cpu.real_field("mu", (1,))

        fc_gpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            device=muGrid.Device.gpu(),
        )
        fc_mat_gpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            device=muGrid.Device.gpu(),
        )

        disp_gpu = fc_gpu.real_field("displacement", (3,))
        force_gpu = fc_gpu.real_field("force", (3,))
        lam_gpu = fc_mat_gpu.real_field("lambda", (1,))
        mu_gpu = fc_mat_gpu.real_field("mu", (1,))

        # Initialize with same data
        np.random.seed(42)
        test_disp = np.random.rand(*disp_cpu.pg.shape)
        test_lam = 2.0 + np.random.rand(*lam_cpu.p.shape)
        test_mu = 1.0 + np.random.rand(*mu_cpu.p.shape)

        disp_cpu.pg[...] = test_disp
        lam_cpu.p[...] = test_lam
        mu_cpu.p[...] = test_mu
        # Fill ghost cells with periodic copies
        lam_cpu.pg[...] = np.pad(
            lam_cpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_cpu.pg[...] = np.pad(mu_cpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap")

        disp_gpu.pg[...] = cp.asarray(test_disp)
        lam_gpu.p[...] = cp.asarray(test_lam)
        mu_gpu.p[...] = cp.asarray(test_mu)
        # Fill ghost cells with periodic copies on GPU
        lam_gpu.pg[...] = cp.pad(
            lam_gpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_gpu.pg[...] = cp.pad(mu_gpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap")

        # Apply
        op.apply(disp_cpu, lam_cpu, mu_cpu, force_cpu)
        op.apply(disp_gpu, lam_gpu, mu_gpu, force_gpu)

        # Compare
        force_gpu_np = cp.asnumpy(force_gpu.p)
        np.testing.assert_allclose(force_gpu_np, force_cpu.p, rtol=1e-10)


# =============================================================================
# Unit Impulse Tests (systematic comparison with generic operator)
# =============================================================================


class TestUnitImpulse2D:
    """Test fused operator matches generic operator for unit impulses in 2D."""

    def _generic_apply(self, decomposition, displacement, force, lam, mu, grad_op):
        """Apply generic B^T C B operator using FEMGradientOperator."""
        gradient = decomposition.real_field("gradient", (2, 2), "quad")
        stress = decomposition.real_field("stress", (2, 2), "quad")

        grad_op.apply(displacement, gradient)
        grad = gradient.s

        # Symmetric strain
        eps_xx = grad[0, 0, ...]
        eps_yy = grad[1, 1, ...]
        eps_xy = 0.5 * (grad[0, 1, ...] + grad[1, 0, ...])
        trace = eps_xx + eps_yy

        # Stress (isotropic constitutive law)
        stress.s[0, 0, ...] = lam * trace + 2 * mu * eps_xx
        stress.s[1, 1, ...] = lam * trace + 2 * mu * eps_yy
        stress.s[0, 1, ...] = 2 * mu * eps_xy
        stress.s[1, 0, ...] = 2 * mu * eps_xy

        # Fill stress ghost cells for periodic contributions
        decomposition.communicate_ghosts(stress)

        # Divergence
        force.pg[...] = 0.0
        quad_weights = grad_op.quadrature_weights
        grad_op.transpose(stress, force, quad_weights)

    def _convolution_apply(
        self, decomposition, displacement, force, lam, mu, conv_op, quad_weights
    ):
        """Apply B^T C B operator using ConvolutionOperator.

        This uses a ConvolutionOperator created from FEMGradientOperator.coefficients
        to verify that both gradient operators produce identical results.

        Note: ConvolutionOperator.transpose doesn't apply quadrature weights internally,
        so we pre-multiply the stress by weights before calling transpose.
        """
        gradient = decomposition.real_field("gradient_conv", (2, 2), "quad")
        stress = decomposition.real_field("stress_conv", (2, 2), "quad")

        conv_op.apply(displacement, gradient)
        grad = gradient.s

        # Symmetric strain (same as _generic_apply)
        eps_xx = grad[0, 0, ...]
        eps_yy = grad[1, 1, ...]
        eps_xy = 0.5 * (grad[0, 1, ...] + grad[1, 0, ...])
        trace = eps_xx + eps_yy

        # Stress (isotropic constitutive law)
        stress.s[0, 0, ...] = lam * trace + 2 * mu * eps_xx
        stress.s[1, 1, ...] = lam * trace + 2 * mu * eps_yy
        stress.s[0, 1, ...] = 2 * mu * eps_xy
        stress.s[1, 0, ...] = 2 * mu * eps_xy

        # Pre-multiply stress by quadrature weights (ConvolutionOperator.transpose
        # doesn't apply weights internally like FEMGradientOperator does)
        for q in range(len(quad_weights)):
            stress.s[:, :, q, ...] *= quad_weights[q]

        # Fill stress ghost cells for periodic contributions
        decomposition.communicate_ghosts(stress)

        # Divergence using transpose of ConvolutionOperator (without weights)
        force.pg[...] = 0.0
        conv_op.transpose(stress, force, [])

    def test_unit_impulse_non_periodic(self):
        """Test unit impulse response for non-periodic BC.

        With node-based material field indexing, non-periodic vs periodic is
        distinguished only by how ghost cells are filled (not by kernel logic).
        This test uses zero-filled ghosts to simulate non-periodic BC.

        Compares three approaches:
        1. Fused IsotropicStiffnessOperator2D
        2. Generic FEMGradientOperator
        3. ConvolutionOperator with FEMGradientOperator.coefficients

        Also outputs timing information for the generic vs convolution approaches.
        """
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        lam = 2.0
        mu = 1.5

        fused_op = muGrid.IsotropicStiffnessOperator2D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            2, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create ConvolutionOperator from FEMGradientOperator coefficients
        conv_op = muGrid.GenericLinearOperator([0, 0], grad_op.coefficients)
        quad_weights = grad_op.quadrature_weights

        # Use CartesianDecomposition for ghost handling
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nx, ny),
            nb_subdivisions=(1, 1),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Material field same size as node field, with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        displacement = decomposition.real_field("displacement", (2,))
        force_fused = decomposition.real_field("force_fused", (2,))
        force_generic = decomposition.real_field("force_generic", (2,))
        force_convolution = decomposition.real_field("force_convolution", (2,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu
        # Fill ghost cells with periodic copies (same as periodic BC for material)
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(mu_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        timer = Timer()

        # Test unit impulses at a few interior nodes
        test_positions = [(2, 3), (4, 4), (5, 2)]
        for ix, iy in test_positions:
            for d in range(2):  # Test both displacement directions
                displacement.p[...] = 0.0
                displacement.p[d, ix, iy] = 1.0

                # communicate_ghosts for ghost handling
                decomposition.communicate_ghosts(displacement)

                force_fused.p[...] = 0.0
                force_generic.p[...] = 0.0
                force_convolution.p[...] = 0.0

                with timer("fused"):
                    fused_op.apply(displacement, lambda_field, mu_field, force_fused)

                with timer("FEMGradientOperator"):
                    self._generic_apply(
                        decomposition, displacement, force_generic, lam, mu, grad_op
                    )

                with timer("ConvolutionOperator"):
                    self._convolution_apply(
                        decomposition,
                        displacement,
                        force_convolution,
                        lam,
                        mu,
                        conv_op,
                        quad_weights,
                    )

                # Compare fused vs generic FEMGradientOperator
                # With node-based indexing, boundary forces are computed too
                np.testing.assert_allclose(
                    force_fused.p,
                    force_generic.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Fused vs generic mismatch at node ({ix}, {iy}), "
                    f"direction {d}",
                )

                # Compare generic FEMGradientOperator vs ConvolutionOperator
                np.testing.assert_allclose(
                    force_generic.p,
                    force_convolution.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Generic vs convolution mismatch at node ({ix}, {iy}), "
                    f"direction {d}",
                )

        timer.print_summary(title=f"2D Non-periodic ({nx}x{ny} grid)")

    def test_unit_impulse_periodic(self):
        """Test unit impulse response for periodic BC (N elements for N nodes).

        Compares three approaches:
        1. Fused IsotropicStiffnessOperator2D
        2. Generic FEMGradientOperator
        3. ConvolutionOperator with FEMGradientOperator.coefficients

        Also outputs timing information for the generic vs convolution approaches.
        """
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        lam = 2.0
        mu = 1.5

        fused_op = muGrid.IsotropicStiffnessOperator2D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            2, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create ConvolutionOperator from FEMGradientOperator coefficients
        conv_op = muGrid.GenericLinearOperator([0, 0], grad_op.coefficients)
        quad_weights = grad_op.quadrature_weights

        # Use CartesianDecomposition to handle ghost communication for periodic BC
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nx, ny),
            nb_subdivisions=(1, 1),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Periodic: material field has N elements (same as nodes) with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        displacement = decomposition.real_field("displacement", (2,))
        force_fused = decomposition.real_field("force_fused", (2,))
        force_generic = decomposition.real_field("force_generic", (2,))
        force_convolution = decomposition.real_field("force_convolution", (2,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(mu_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        timer = Timer()

        # Test unit impulses at various nodes including boundaries
        # For periodic BC, boundary nodes should also match
        test_positions = [(0, 0), (7, 7), (0, 4), (4, 0), (3, 5)]
        for ix, iy in test_positions:
            for d in range(2):
                # Set displacement and use communicate_ghosts for periodic filling
                displacement.p[...] = 0.0
                displacement.p[d, ix, iy] = 1.0

                # communicate_ghosts fills ghost cells with periodic copies
                decomposition.communicate_ghosts(displacement)

                force_fused.p[...] = 0.0
                force_generic.p[...] = 0.0
                force_convolution.p[...] = 0.0

                with timer("fused"):
                    fused_op.apply(displacement, lambda_field, mu_field, force_fused)

                with timer("FEMGradientOperator"):
                    self._generic_apply(
                        decomposition, displacement, force_generic, lam, mu, grad_op
                    )

                with timer("ConvolutionOperator"):
                    self._convolution_apply(
                        decomposition,
                        displacement,
                        force_convolution,
                        lam,
                        mu,
                        conv_op,
                        quad_weights,
                    )

                # Compare fused vs generic FEMGradientOperator
                np.testing.assert_allclose(
                    force_fused.p,
                    force_generic.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Fused vs generic mismatch at node ({ix}, {iy}), "
                    f"direction {d}",
                )

                # Compare generic FEMGradientOperator vs ConvolutionOperator
                np.testing.assert_allclose(
                    force_generic.p,
                    force_convolution.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Generic vs convolution mismatch at node ({ix}, {iy}), "
                    f"direction {d}",
                )

        timer.print_summary(title=f"2D Periodic ({nx}x{ny} grid)")


class TestUnitImpulse3D:
    """Test fused operator matches generic operator for unit impulses in 3D."""

    def _generic_apply(self, decomposition, displacement, force, lam, mu, grad_op):
        """Apply generic B^T C B operator using FEMGradientOperator."""
        gradient = decomposition.real_field("gradient", (3, 3), "quad")
        stress = decomposition.real_field("stress", (3, 3), "quad")

        grad_op.apply(displacement, gradient)
        grad = gradient.s

        # Symmetric strain
        eps = np.zeros_like(stress.s)
        for i in range(3):
            for j in range(3):
                eps[i, j, ...] = 0.5 * (grad[i, j, ...] + grad[j, i, ...])

        trace = eps[0, 0, ...] + eps[1, 1, ...] + eps[2, 2, ...]

        # Stress
        for i in range(3):
            for j in range(3):
                stress.s[i, j, ...] = 2 * mu * eps[i, j, ...]
                if i == j:
                    stress.s[i, j, ...] += lam * trace

        # Fill stress ghost cells for periodic contributions
        decomposition.communicate_ghosts(stress)

        # Divergence
        force.pg[...] = 0.0
        quad_weights = grad_op.quadrature_weights
        grad_op.transpose(stress, force, quad_weights)

    def _convolution_apply(
        self, decomposition, displacement, force, lam, mu, conv_op, quad_weights
    ):
        """Apply B^T C B operator using ConvolutionOperator.

        This uses a ConvolutionOperator created from FEMGradientOperator.coefficients
        to verify that both gradient operators produce identical results.

        Note: ConvolutionOperator.transpose doesn't apply quadrature weights internally,
        so we pre-multiply the stress by weights before calling transpose.
        """
        gradient = decomposition.real_field("gradient_conv", (3, 3), "quad")
        stress = decomposition.real_field("stress_conv", (3, 3), "quad")

        conv_op.apply(displacement, gradient)
        grad = gradient.s

        # Symmetric strain (same as _generic_apply)
        eps = np.zeros_like(stress.s)
        for i in range(3):
            for j in range(3):
                eps[i, j, ...] = 0.5 * (grad[i, j, ...] + grad[j, i, ...])

        trace = eps[0, 0, ...] + eps[1, 1, ...] + eps[2, 2, ...]

        # Stress (isotropic constitutive law)
        for i in range(3):
            for j in range(3):
                stress.s[i, j, ...] = 2 * mu * eps[i, j, ...]
                if i == j:
                    stress.s[i, j, ...] += lam * trace

        # Pre-multiply stress by quadrature weights (ConvolutionOperator.transpose
        # doesn't apply weights internally like FEMGradientOperator does)
        for q in range(len(quad_weights)):
            stress.s[:, :, q, ...] *= quad_weights[q]

        # Fill stress ghost cells for periodic contributions
        decomposition.communicate_ghosts(stress)

        # Divergence using transpose of ConvolutionOperator (without weights)
        force.pg[...] = 0.0
        conv_op.transpose(stress, force, [])

    def test_unit_impulse_non_periodic(self):
        """Test unit impulse response for non-periodic BC in 3D.

        With node-based material field indexing, non-periodic vs periodic is
        distinguished only by how ghost cells are filled (not by kernel logic).

        Compares three approaches:
        1. Fused IsotropicStiffnessOperator3D
        2. Generic FEMGradientOperator
        3. ConvolutionOperator with FEMGradientOperator.coefficients

        Also outputs timing information for the generic vs convolution approaches.
        """
        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        lam = 2.0
        mu = 1.5

        fused_op = muGrid.IsotropicStiffnessOperator3D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            3, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create ConvolutionOperator from FEMGradientOperator coefficients
        conv_op = muGrid.GenericLinearOperator([0, 0, 0], grad_op.coefficients)
        quad_weights = grad_op.quadrature_weights

        # Use CartesianDecomposition for ghost handling
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nx, ny, nz),
            nb_subdivisions=(1, 1, 1),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Material field same size as node field, with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        displacement = decomposition.real_field("displacement", (3,))
        force_fused = decomposition.real_field("force_fused", (3,))
        force_generic = decomposition.real_field("force_generic", (3,))
        force_convolution = decomposition.real_field("force_convolution", (3,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu
        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(
            mu_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )

        timer = Timer()

        # Test a few interior nodes
        test_positions = [(2, 2, 2), (3, 2, 4)]
        for ix, iy, iz in test_positions:
            for d in range(3):
                displacement.p[...] = 0.0
                displacement.p[d, ix, iy, iz] = 1.0

                decomposition.communicate_ghosts(displacement)

                force_fused.p[...] = 0.0
                force_generic.p[...] = 0.0
                force_convolution.p[...] = 0.0

                with timer("fused"):
                    fused_op.apply(displacement, lambda_field, mu_field, force_fused)

                with timer("FEMGradientOperator"):
                    self._generic_apply(
                        decomposition, displacement, force_generic, lam, mu, grad_op
                    )

                with timer("ConvolutionOperator"):
                    self._convolution_apply(
                        decomposition,
                        displacement,
                        force_convolution,
                        lam,
                        mu,
                        conv_op,
                        quad_weights,
                    )

                # Compare fused vs generic FEMGradientOperator
                # With node-based indexing, boundary forces are computed too
                np.testing.assert_allclose(
                    force_fused.p,
                    force_generic.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Fused vs generic mismatch at node ({ix}, {iy}, {iz}), "
                    f"direction {d}",
                )

                # Compare generic FEMGradientOperator vs ConvolutionOperator
                np.testing.assert_allclose(
                    force_generic.p,
                    force_convolution.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg="Generic vs convolution mismatch at node "
                    f"({ix}, {iy}, {iz}), "
                    f"direction {d}",
                )

        timer.print_summary(title=f"3D Non-periodic ({nx}x{ny}x{nz} grid)")

    def test_unit_impulse_periodic(self):
        """Test unit impulse response for periodic BC in 3D.

        Compares three approaches:
        1. Fused IsotropicStiffnessOperator3D
        2. Generic FEMGradientOperator
        3. ConvolutionOperator with FEMGradientOperator.coefficients
        """
        nx, ny, nz = 5, 5, 5
        grid_spacing = [0.25, 0.25, 0.25]

        lam = 2.0
        mu = 1.5

        fused_op = muGrid.IsotropicStiffnessOperator3D(
            grid_spacing, muGrid.FEMElement.p1
        )
        grad_op = muGrid.FEMGradientOperator(
            3, grid_spacing, element=muGrid.FEMElement.p1
        )

        # Create ConvolutionOperator from FEMGradientOperator coefficients
        conv_op = muGrid.GenericLinearOperator([0, 0, 0], grad_op.coefficients)
        quad_weights = grad_op.quadrature_weights

        # Use CartesianDecomposition to handle ghost communication for periodic BC
        comm = muGrid.Communicator()
        decomposition = muGrid.CartesianDecomposition(
            comm,
            (nx, ny, nz),
            nb_subdivisions=(1, 1, 1),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            nb_sub_pts={"quad": grad_op.nb_quad_pts},
        )

        # Periodic: material field with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        displacement = decomposition.real_field("displacement", (3,))
        force_fused = decomposition.real_field("force_fused", (3,))
        force_generic = decomposition.real_field("force_generic", (3,))
        force_convolution = decomposition.real_field("force_convolution", (3,))

        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = lam
        mu_field.p[...] = mu

        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(
            mu_field.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )

        timer = Timer()

        # Test boundary and interior nodes
        test_positions = [(0, 0, 0), (4, 4, 4), (2, 3, 1)]
        for ix, iy, iz in test_positions:
            for d in range(3):
                # Set displacement and use communicate_ghosts for periodic filling
                displacement.p[...] = 0.0
                displacement.p[d, ix, iy, iz] = 1.0

                # communicate_ghosts fills ghost cells with periodic copies
                decomposition.communicate_ghosts(displacement)

                force_fused.p[...] = 0.0
                force_generic.p[...] = 0.0
                force_convolution.p[...] = 0.0

                with timer("fused"):
                    fused_op.apply(displacement, lambda_field, mu_field, force_fused)

                with timer("FEMGradientOperator"):
                    self._generic_apply(
                        decomposition, displacement, force_generic, lam, mu, grad_op
                    )

                with timer("ConvolutionOperator"):
                    self._convolution_apply(
                        decomposition,
                        displacement,
                        force_convolution,
                        lam,
                        mu,
                        conv_op,
                        quad_weights,
                    )

                # Compare fused vs generic FEMGradientOperator
                np.testing.assert_allclose(
                    force_fused.p,
                    force_generic.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"Fused vs generic mismatch at node ({ix}, {iy}, {iz}), "
                    f"direction {d}",
                )

                # Compare generic FEMGradientOperator vs ConvolutionOperator
                np.testing.assert_allclose(
                    force_generic.p,
                    force_convolution.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg="Generic vs convolution mismatch at node "
                    f"({ix}, {iy}, {iz}), "
                    f"direction {d}",
                )

        timer.print_summary(title=f"3D Periodic ({nx}x{ny}x{nz} grid)")


# =============================================================================
# Validation Guard Tests
# =============================================================================


class TestValidationGuard2D:
    """Test that validation guards raise appropriate exceptions in 2D."""

    def test_wrong_material_field_size(self):
        """Test error when material field has wrong size."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Displacement field with proper ghosts
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Material field with wrong size (not same as node field)
        fc_mat_wrong = muGrid.GlobalFieldCollection(
            (nx - 2, ny - 2), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat_wrong.real_field("lambda", (1,))
        mu_field = fc_mat_wrong.real_field("mu", (1,))
        lambda_field.pg[...] = 1.0
        mu_field.pg[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        err_msg = str(exc_info.value).lower()
        assert "material field" in err_msg or "dimensions" in err_msg

    def test_missing_left_ghosts_node(self):
        """Test error when left ghost cells are missing for node field."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Only right ghosts for node field - this is invalid
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(0, 0), nb_ghosts_right=(1, 1)
        )
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Proper material field with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.pg[...] = 1.0
        mu_field.pg[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        err_msg = str(exc_info.value).lower()
        assert "ghost" in err_msg or "ghosts" in err_msg

    def test_missing_right_ghosts(self):
        """Test error when right ghost cells are missing."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # No right ghosts for node field
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(0, 0)
        )
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Proper material field with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.pg[...] = 1.0
        mu_field.pg[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        assert "ghost" in str(exc_info.value).lower()

    def test_missing_material_ghosts(self):
        """Test error when ghost cells are missing for material field."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Proper node field with ghost cells
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Material field without ghost cells
        fc_mat = muGrid.GlobalFieldCollection((nx, ny))
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.s[...] = 1.0
        mu_field.s[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        err_msg = str(exc_info.value).lower()
        # Error can be about ghosts or computable region mismatch
        assert (
            "ghost" in err_msg or "ghosts" in err_msg or "computable region" in err_msg
        )

    def test_valid_config(self):
        """Test that valid configuration does not raise."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # Node field with ghost cells
        fc = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        displacement = fc.real_field("displacement", (2,))
        force = fc.real_field("force", (2,))

        # Material field same size as node field, with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.p[...] = 1.0
        mu_field.p[...] = 1.0

        # Fill ghost cells with periodic copies
        lambda_field.pg[...] = np.pad(
            lambda_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap"
        )
        mu_field.pg[...] = np.pad(mu_field.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        # Should not raise
        op.apply(displacement, lambda_field, mu_field, force)


class TestValidationGuard3D:
    """Test that validation guards raise appropriate exceptions in 3D."""

    def test_wrong_material_field_size(self):
        """Test error when material field has wrong size in 3D."""
        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        fc = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        displacement = fc.real_field("displacement", (3,))
        force = fc.real_field("force", (3,))

        # Wrong size (not same as node field)
        fc_mat_wrong = muGrid.GlobalFieldCollection(
            (nx - 2, ny - 2, nz - 2),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
        )
        lambda_field = fc_mat_wrong.real_field("lambda", (1,))
        mu_field = fc_mat_wrong.real_field("mu", (1,))
        lambda_field.pg[...] = 1.0
        mu_field.pg[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        err_msg = str(exc_info.value).lower()
        assert "material field" in err_msg or "dimensions" in err_msg

    def test_missing_ghosts(self):
        """Test error when ghost cells are missing in 3D."""
        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # No ghosts at all for node field
        fc = muGrid.GlobalFieldCollection((nx, ny, nz))
        displacement = fc.real_field("displacement", (3,))
        force = fc.real_field("force", (3,))

        # Proper material field with ghost cells
        fc_mat = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))
        lambda_field.pg[...] = 1.0
        mu_field.pg[...] = 1.0

        with pytest.raises(RuntimeError) as exc_info:
            op.apply(displacement, lambda_field, mu_field, force)
        assert "ghost" in str(exc_info.value).lower()


# =============================================================================
# GPU Unit Impulse Tests (Dual-device comparison)
# =============================================================================


@pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU backend not available")
class TestGPUUnitImpulse:
    """Test GPU unit impulse response matches CPU."""

    def setup_method(self, method):
        """Skip tests if no GPU is available at runtime."""
        if not muGrid.is_gpu_available():
            pytest.skip("No GPU device available at runtime")
        if not HAS_CUPY:
            pytest.skip("CuPy not available for GPU tests")

    def test_gpu_unit_impulse_2d(self):
        """Test GPU unit impulse response in 2D."""
        nx, ny = 8, 8
        grid_spacing = [0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator2D(grid_spacing, muGrid.FEMElement.p1)

        # GPU kernels require ghosts on both sides
        fc_cpu = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )
        # Material field same size as node field, with ghost cells
        fc_mat_cpu = muGrid.GlobalFieldCollection(
            (nx, ny), nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

        disp_cpu = fc_cpu.real_field("displacement", (2,))
        force_cpu = fc_cpu.real_field("force", (2,))
        lam_cpu = fc_mat_cpu.real_field("lambda", (1,))
        mu_cpu = fc_mat_cpu.real_field("mu", (1,))

        lam_cpu.p[...] = 2.0
        mu_cpu.p[...] = 1.5
        # Fill ghost cells with periodic copies
        lam_cpu.pg[...] = np.pad(lam_cpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        mu_cpu.pg[...] = np.pad(mu_cpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        # GPU setup
        fc_gpu = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            device=muGrid.Device.gpu(),
        )
        fc_mat_gpu = muGrid.GlobalFieldCollection(
            (nx, ny),
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            device=muGrid.Device.gpu(),
        )

        disp_gpu = fc_gpu.real_field("displacement", (2,))
        force_gpu = fc_gpu.real_field("force", (2,))
        lam_gpu = fc_mat_gpu.real_field("lambda", (1,))
        mu_gpu = fc_mat_gpu.real_field("mu", (1,))

        lam_gpu.p[...] = 2.0
        mu_gpu.p[...] = 1.5
        # Fill ghost cells with periodic copies on GPU
        lam_gpu.pg[...] = cp.pad(lam_gpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        mu_gpu.pg[...] = cp.pad(mu_gpu.p, ((0, 0), (1, 1), (1, 1)), mode="wrap")

        # Test a few unit impulses
        test_positions = [(2, 2), (3, 4), (5, 5)]
        for ix, iy in test_positions:
            for d in range(2):
                # Set up CPU and GPU data independently (same logical values)
                disp_cpu.pg[...] = 0.0
                disp_cpu.pg[d, ix + 1, iy + 1] = 1.0

                disp_gpu.pg[...] = 0.0
                disp_gpu.pg[d, ix + 1, iy + 1] = 1.0

                force_cpu.p[...] = 0.0
                force_gpu.p[...] = 0.0

                op.apply(disp_cpu, lam_cpu, mu_cpu, force_cpu)
                op.apply(disp_gpu, lam_gpu, mu_gpu, force_gpu)

                force_gpu_np = cp.asnumpy(force_gpu.p)
                np.testing.assert_allclose(
                    force_gpu_np,
                    force_cpu.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"GPU mismatch at node ({ix}, {iy}), direction {d}",
                )

    def test_gpu_unit_impulse_3d(self):
        """Test GPU unit impulse response in 3D."""
        nx, ny, nz = 6, 6, 6
        grid_spacing = [0.25, 0.25, 0.25]

        op = muGrid.IsotropicStiffnessOperator3D(grid_spacing, muGrid.FEMElement.p1)

        # GPU kernels require ghosts on both sides
        fc_cpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )
        # Material field same size as node field, with ghost cells
        fc_mat_cpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz), nb_ghosts_left=(1, 1, 1), nb_ghosts_right=(1, 1, 1)
        )

        disp_cpu = fc_cpu.real_field("displacement", (3,))
        force_cpu = fc_cpu.real_field("force", (3,))
        lam_cpu = fc_mat_cpu.real_field("lambda", (1,))
        mu_cpu = fc_mat_cpu.real_field("mu", (1,))

        lam_cpu.p[...] = 2.0
        mu_cpu.p[...] = 1.5
        # Fill ghost cells with periodic copies
        lam_cpu.pg[...] = np.pad(
            lam_cpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_cpu.pg[...] = np.pad(mu_cpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap")

        # GPU setup
        fc_gpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            device=muGrid.Device.gpu(),
        )
        fc_mat_gpu = muGrid.GlobalFieldCollection(
            (nx, ny, nz),
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            device=muGrid.Device.gpu(),
        )

        disp_gpu = fc_gpu.real_field("displacement", (3,))
        force_gpu = fc_gpu.real_field("force", (3,))
        lam_gpu = fc_mat_gpu.real_field("lambda", (1,))
        mu_gpu = fc_mat_gpu.real_field("mu", (1,))

        lam_gpu.p[...] = 2.0
        mu_gpu.p[...] = 1.5
        # Fill ghost cells with periodic copies on GPU
        lam_gpu.pg[...] = cp.pad(
            lam_gpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap"
        )
        mu_gpu.pg[...] = cp.pad(mu_gpu.p, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="wrap")

        # Test a few unit impulses
        test_positions = [(2, 2, 2), (3, 2, 3), (4, 3, 2)]
        for ix, iy, iz in test_positions:
            for d in range(3):
                # Set up CPU and GPU data independently (same logical values)
                disp_cpu.pg[...] = 0.0
                disp_cpu.pg[d, ix + 1, iy + 1, iz + 1] = 1.0

                disp_gpu.pg[...] = 0.0
                disp_gpu.pg[d, ix + 1, iy + 1, iz + 1] = 1.0

                force_cpu.p[...] = 0.0
                force_gpu.p[...] = 0.0

                op.apply(disp_cpu, lam_cpu, mu_cpu, force_cpu)
                op.apply(disp_gpu, lam_gpu, mu_gpu, force_gpu)

                force_gpu_np = cp.asnumpy(force_gpu.p)
                np.testing.assert_allclose(
                    force_gpu_np,
                    force_cpu.p,
                    rtol=1e-10,
                    atol=1e-14,
                    err_msg=f"GPU mismatch at node ({ix}, {iy}, {iz}), direction {d}",
                )


# =============================================================================
# Uniform-coefficient apply (apply_uniform) — Parametrized on Device
# =============================================================================


@pytest.mark.parametrize("device", get_test_devices())
class TestIsotropicStiffnessApplyUniform:
    """apply_uniform(λ, μ scalars) must equal apply() fed uniform λ, μ fields.

    The spatially uniform path takes the Lamé constants as scalars and needs
    no material field — it is the action used by the reference-material
    (Green's function) preconditioner.
    """

    def _run(self, dim, device):
        skip_if_gpu_unavailable(device)
        n = (7,) * dim
        ghosts = (1,) * dim
        grid_spacing = [0.25] * dim
        lam, mu = 1.234, 0.789

        op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )(grid_spacing)

        device_obj = create_device(device)
        fc_kwargs = {"device": device_obj} if device_obj else {}
        fc = muGrid.GlobalFieldCollection(
            n, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts, **fc_kwargs
        )
        fc_mat = muGrid.GlobalFieldCollection(
            n, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts, **fc_kwargs
        )

        displacement = fc.real_field("displacement", (dim,))
        force_field = fc.real_field("force_field", (dim,))
        force_uniform = fc.real_field("force_uniform", (dim,))
        lambda_field = fc_mat.real_field("lambda", (1,))
        mu_field = fc_mat.real_field("mu", (1,))

        # Random displacement (including ghosts) — exercises the full stencil.
        rng = np.random.default_rng(0)
        u = rng.standard_normal(displacement.pg.shape)
        xp = cp if device == "gpu" else np
        displacement.pg[...] = xp.asarray(u)
        lambda_field.pg[...] = lam
        mu_field.pg[...] = mu

        # Field-based apply with uniform material vs. the scalar path.
        op.apply(displacement, lambda_field, mu_field, force_field)
        op.apply_uniform(displacement, lam, mu, force_uniform)

        a = cp.asnumpy(force_field.p) if device == "gpu" else force_field.p
        b = cp.asnumpy(force_uniform.p) if device == "gpu" else force_uniform.p
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-14)

        # apply_uniform_increment accumulates: force += alpha * K u. Seed it
        # with the field-based result (same memory space) and add K u once more.
        force_uniform.p[...] = force_field.p
        op.apply_uniform_increment(displacement, lam, mu, 1.0, force_uniform)
        c = cp.asnumpy(force_uniform.p) if device == "gpu" else force_uniform.p
        np.testing.assert_allclose(c, 2.0 * a, rtol=1e-12, atol=1e-14)

    def test_2d(self, device):
        self._run(2, device)

    def test_3d(self, device):
        self._run(3, device)


# =============================================================================
# Element type (simplex vs Q1) tests
# =============================================================================


class TestFEMElements:
    """The operator supports linear simplices and Q1 (bilinear/trilinear)
    elements, selected at construction. Both must pass the FE patch test."""

    @pytest.mark.parametrize("dim", [2, 3])
    @pytest.mark.parametrize("element", ["p1", "q1"])
    def test_patch_test(self, dim, element):
        """Patch test: for a homogeneous material and an affine displacement,
        average_stress reproduces the exact constant stress C:(E_macro+sym∇u)
        and the macro-strain RHS (divergence of a uniform stress) vanishes.
        This pins the element's G/V (via macro_rhs) and D̄ (via average_stress).
        """
        n = 6
        h = [1.0 / n] * dim
        lam, mu = 1.3, 0.7
        comm = muGrid.Communicator()
        deco = muGrid.CartesianDecomposition(
            comm,
            (n,) * dim,
            nb_subdivisions=(1,) * dim,
            nb_ghosts_left=(1,) * dim,
            nb_ghosts_right=(1,) * dim,
            nb_sub_pts={"quad": 1},
        )
        fc = deco.collection
        lam_f = fc.real_field("lambda")
        mu_f = fc.real_field("mu")
        lam_f.p[...] = lam
        mu_f.p[...] = mu
        deco.communicate_ghosts(lam_f)
        deco.communicate_ghosts(mu_f)

        el = muGrid.FEMElement.q1 if element == "q1" else muGrid.FEMElement.p1
        Op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )
        op = Op(tuple(h), el)

        E = (np.arange(dim * dim, dtype=float).reshape(dim, dim) + 1) * 0.01
        E = 0.5 * (E + E.T)
        # affine displacement with a constant (symmetric-ish) gradient G0
        G0 = np.zeros((dim, dim))
        G0[0, 0] = 0.02
        if dim >= 2:
            G0[0, 1] = 0.01
            G0[1, 0] = 0.01
        u = fc.real_field("u", (dim,))
        pg = u.pg
        idx = np.indices(pg.shape[1:])
        for i in range(dim):
            ui = np.zeros(pg.shape[1:])
            for j in range(dim):
                ui += G0[i, j] * idx[j] * h[j]
            pg[i, ...] = ui
        e_flat = [float(E[i, j]) for i in range(dim) for j in range(dim)]

        # average_stress == C:(E + sym(G0)) over the unit domain.
        Etot = E + 0.5 * (G0 + G0.T)
        sig = lam * np.trace(Etot) * np.eye(dim) + 2 * mu * Etot
        got = np.array(op.average_stress(u, lam_f, mu_f, e_flat)).reshape(dim, dim)
        np.testing.assert_allclose(got, sig, atol=1e-12)

        # macro RHS (divergence of uniform stress) is zero for a homogeneous
        # material in equilibrium.
        f = fc.real_field("f", (dim,))
        op.apply_macro_rhs(lam_f, mu_f, e_flat, f)
        assert np.abs(np.asarray(f.p)).max() < 1e-12

    @pytest.mark.parametrize("dim", [2, 3])
    def test_q1_and_simplex_apply_differ(self, dim):
        """Q1 and simplex build genuinely different element stiffness matrices,
        so applying them to the same displacement gives different forces — a
        guard that the element selection actually reaches precompute."""
        n = 5
        h = [1.0 / n] * dim
        comm = muGrid.Communicator()
        deco = muGrid.CartesianDecomposition(
            comm,
            (n,) * dim,
            nb_subdivisions=(1,) * dim,
            nb_ghosts_left=(1,) * dim,
            nb_ghosts_right=(1,) * dim,
            nb_sub_pts={"quad": 1},
        )
        fc = deco.collection
        lam_f = fc.real_field("lambda")
        mu_f = fc.real_field("mu")
        lam_f.p[...] = 1.3
        mu_f.p[...] = 0.7
        deco.communicate_ghosts(lam_f)
        deco.communicate_ghosts(mu_f)
        u = fc.real_field("u", (dim,))
        u.p[...] = np.random.default_rng(0).random(u.p.shape)
        deco.communicate_ghosts(u)
        Op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )
        f_s = fc.real_field("f_s", (dim,))
        f_q = fc.real_field("f_q", (dim,))
        Op(tuple(h), muGrid.FEMElement.p1).apply(u, lam_f, mu_f, f_s)
        Op(tuple(h), muGrid.FEMElement.q1).apply(u, lam_f, mu_f, f_q)
        assert np.abs(np.asarray(f_s.p) - np.asarray(f_q.p)).max() > 1e-6


# =============================================================================
# assemble_diagonal (Jacobi ingredient of the Green-Jacobi / J-FFT preconditioner)
# =============================================================================


def _fill_periodic(field, n, dim):
    """Fill one-cell periodic ghosts into a field's padded (pg) view."""
    if dim == 2:
        field.pg[:, 1 : n + 1, 1 : n + 1] = field.p
        field.pg[:, 0, :] = field.pg[:, n, :]
        field.pg[:, n + 1, :] = field.pg[:, 1, :]
        field.pg[:, :, 0] = field.pg[:, :, n]
        field.pg[:, :, n + 1] = field.pg[:, :, 1]
    else:
        field.pg[:, 1 : n + 1, 1 : n + 1, 1 : n + 1] = field.p
        field.pg[:, 0, :, :] = field.pg[:, n, :, :]
        field.pg[:, n + 1, :, :] = field.pg[:, 1, :, :]
        field.pg[:, :, 0, :] = field.pg[:, :, n, :]
        field.pg[:, :, n + 1, :] = field.pg[:, :, 1, :]
        field.pg[:, :, :, 0] = field.pg[:, :, :, n]
        field.pg[:, :, :, n + 1] = field.pg[:, :, :, 1]


def _brute_force_diagonal(op, n, dim, lambda_field, mu_field):
    """diag(K) computed column-by-column: apply K to each periodic unit impulse
    and read the entry at the impulse's own DOF. For n >= 3 the periodic images
    of an interior impulse stay outside its incident elements, so this yields
    the exact diagonal at every node."""
    ghosts = (1,) * dim
    fc = muGrid.GlobalFieldCollection(
        (n,) * dim, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
    )
    u = fc.real_field("bf_u", (dim,))
    f = fc.real_field("bf_f", (dim,))
    D = np.zeros((dim,) + (n,) * dim)
    for d in range(dim):
        for idx in np.ndindex(*(n,) * dim):
            u.p[...] = 0.0
            u.p[(d,) + idx] = 1.0
            _fill_periodic(u, n, dim)
            op.apply(u, lambda_field, mu_field, f)
            D[(d,) + idx] = f.p[(d,) + idx]
    return D


class TestAssembleDiagonal:
    """diag(K) assembled by the fused kernel must match the true diagonal."""

    @pytest.mark.parametrize("element", [muGrid.FEMElement.p1, muGrid.FEMElement.q1])
    @pytest.mark.parametrize("dim", [2, 3])
    def test_matches_brute_force(self, dim, element):
        n = 6 if dim == 2 else 4
        h = [0.7, 1.3, 1.1][:dim]
        Op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )
        op = Op(tuple(h), element)

        ghosts = (1,) * dim
        fcm = muGrid.GlobalFieldCollection(
            (n,) * dim, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        fc = muGrid.GlobalFieldCollection(
            (n,) * dim, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        lam = fcm.real_field("lambda", (1,))
        mu = fcm.real_field("mu", (1,))
        diag = fc.real_field("diag", (dim,))

        rng = np.random.default_rng(0)
        lam.p[...] = rng.uniform(0.5, 2.0, lam.p.shape)
        mu.p[...] = rng.uniform(0.5, 2.0, mu.p.shape)
        _fill_periodic(lam, n, dim)
        _fill_periodic(mu, n, dim)

        op.assemble_diagonal(lam, mu, diag)
        ref = _brute_force_diagonal(op, n, dim, lam, mu)

        # The analytic per-element diagonal must reproduce the matrix-free
        # diagonal to round-off (both come from the same K = 2μ G + λ V).
        np.testing.assert_allclose(np.asarray(diag.p), ref, rtol=1e-11, atol=1e-11)
        # And the diagonal of an SPD stiffness must be strictly positive.
        assert np.asarray(diag.p).min() > 0.0

    def test_void_gives_zero_diagonal(self):
        """A void pixel (λ = μ = 0) contributes nothing; nodes surrounded by
        void have a zero diagonal (handled downstream by the preconditioner)."""
        n, dim = 6, 2
        op = muGrid.IsotropicStiffnessOperator2D((0.5, 0.5), muGrid.FEMElement.q1)
        ghosts = (1, 1)
        fcm = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        fc = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        lam = fcm.real_field("lambda", (1,))
        mu = fcm.real_field("mu", (1,))
        diag = fc.real_field("diag", (2,))
        lam.p[...] = 1.0
        mu.p[...] = 1.0
        # Carve a void block; the node at its interior sees only void elements.
        lam.p[:, 1:4, 1:4] = 0.0
        mu.p[:, 1:4, 1:4] = 0.0
        _fill_periodic(lam, n, dim)
        _fill_periodic(mu, n, dim)
        op.assemble_diagonal(lam, mu, diag)
        # Node (2,2) is surrounded by the four void elements (1,1),(2,1),(1,2),(2,2).
        np.testing.assert_allclose(np.asarray(diag.p)[:, 2, 2], 0.0, atol=1e-14)

    @pytest.mark.parametrize("device", get_test_devices())
    def test_diagonal_cpu_gpu_parity(self, device):
        """The GPU diagonal kernel agrees with the CPU one (and both with the
        brute-force reference)."""
        skip_if_gpu_unavailable(device)
        n, dim = 6, 2
        op = muGrid.IsotropicStiffnessOperator2D((0.7, 1.3), muGrid.FEMElement.q1)
        ghosts = (1, 1)
        dev = create_device(device)
        fcm = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts, device=dev
        )
        fc = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts, device=dev
        )
        lam = fcm.real_field("lambda", (1,))
        mu = fcm.real_field("mu", (1,))
        diag = fc.real_field("diag", (2,))
        rng = np.random.default_rng(2)
        lam_vals = rng.uniform(0.5, 2.0, (1, n, n))
        mu_vals = rng.uniform(0.5, 2.0, (1, n, n))

        def host_or_dev(a):
            if device != "cpu":
                return cp.asarray(a)
            return a

        lam.p[...] = host_or_dev(lam_vals)
        mu.p[...] = host_or_dev(mu_vals)
        _fill_periodic(lam, n, dim)
        _fill_periodic(mu, n, dim)
        op.assemble_diagonal(lam, mu, diag)

        got = np.asarray(diag.p.get() if device != "cpu" else diag.p)

        # CPU reference on host fields with the same material.
        fcm_h = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        lam_h = fcm_h.real_field("lambda", (1,))
        mu_h = fcm_h.real_field("mu", (1,))
        lam_h.p[...] = lam_vals
        mu_h.p[...] = mu_vals
        _fill_periodic(lam_h, n, dim)
        _fill_periodic(mu_h, n, dim)
        ref = _brute_force_diagonal(op, n, dim, lam_h, mu_h)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


# =============================================================================
# compute_sensitivity (material-derivative geometry contractions for topology
# optimization; the Option-A SIMP driver applies the chain rule in Python)
# =============================================================================


def _sensitivity_reference(op, n, dim, fwd_p, cos_p, e_fwd, e_cos, h):
    """Per-pixel g_shear = aₑᵀ G bₑ, g_vol = aₑᵀ V bₑ with aₑ, bₑ the total
    (affine macro + fluctuation) element DOF vectors — the exact quantity the
    kernel must produce, assembled independently in numpy from the operator's
    G/V matrices."""
    G = np.asarray(op.G)
    V = np.asarray(op.V)
    nb_nodes = 2**dim
    # G and V number the corners of an element with the last axis as the
    # lowest bit
    offs = [
        tuple((node >> (dim - 1 - d)) & 1 for d in range(dim))
        for node in range(nb_nodes)
    ]

    def ustar(E):
        u = np.zeros(nb_nodes * dim)
        for node, off in enumerate(offs):
            for i in range(dim):
                u[node * dim + i] = sum(
                    E[i * dim + j] * off[j] * h[j] for j in range(dim)
                )
        return u

    uf, uc = ustar(e_fwd), ustar(e_cos)
    gs = np.zeros((n,) * dim)
    gv = np.zeros((n,) * dim)
    for idx in np.ndindex(*(n,) * dim):
        a = uf.copy()
        b = uc.copy()
        for node, off in enumerate(offs):
            npos = tuple((idx[d] + off[d]) % n for d in range(dim))
            for i in range(dim):
                a[node * dim + i] += fwd_p[(i,) + npos]
                b[node * dim + i] += cos_p[(i,) + npos]
        gs[idx] = a @ G @ b
        gv[idx] = a @ V @ b
    return gs, gv


class TestComputeSensitivity:
    """The fused sensitivity contraction must match the direct G/V bilinear."""

    @pytest.mark.parametrize("element", [muGrid.FEMElement.p1, muGrid.FEMElement.q1])
    @pytest.mark.parametrize("dim", [2, 3])
    def test_matches_gv_contraction(self, dim, element):
        n = 5 if dim == 2 else 4
        h = [0.7, 1.3, 1.1][:dim]
        Op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )
        op = Op(tuple(h), element)

        ghosts = (1,) * dim
        fc = muGrid.GlobalFieldCollection(
            (n,) * dim, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        fwd = fc.real_field("fwd", (dim,))
        cos = fc.real_field("cos", (dim,))
        g_shear = fc.real_field("g_shear", (1,))
        g_vol = fc.real_field("g_vol", (1,))

        rng = np.random.default_rng(4)
        fwd.p[...] = rng.standard_normal(fwd.p.shape)
        cos.p[...] = rng.standard_normal(cos.p.shape)
        _fill_periodic(fwd, n, dim)
        _fill_periodic(cos, n, dim)

        e_fwd = list(rng.standard_normal(dim * dim))
        e_cos = list(rng.standard_normal(dim * dim))

        op.compute_sensitivity(fwd, e_fwd, cos, e_cos, g_shear, g_vol)

        gs_ref, gv_ref = _sensitivity_reference(
            op, n, dim, np.asarray(fwd.p), np.asarray(cos.p), e_fwd, e_cos, h
        )
        np.testing.assert_allclose(
            np.asarray(g_shear.p)[0], gs_ref, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            np.asarray(g_vol.p)[0], gv_ref, rtol=1e-11, atol=1e-11
        )

    def test_simp_chain_rule_matches_energy_derivative(self):
        """Option A end-to-end: the assembled SIMP sensitivity
        s = 2μ'(ρ) g_shear + λ'(ρ) g_vol (macro strains zero) equals the
        finite-difference derivative of the bilinear λᵀ K(ρ) u w.r.t. the
        element density ρ, at strictly interior pixels (no periodic image)."""
        n, dim, p = 6, 2, 3.0
        lam0, mu0, lamv, muv = 2.0, 1.5, 1e-3, 1e-3
        op = muGrid.IsotropicStiffnessOperator2D((0.5, 0.5), muGrid.FEMElement.q1)
        ghosts = (1, 1)
        fc = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        fcm = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
        )
        u = fc.real_field("u", (2,))
        lam_adj = fc.real_field("lam_adj", (2,))
        g_shear = fcm.real_field("gs", (1,))
        g_vol = fcm.real_field("gv", (1,))
        lam = fcm.real_field("lambda", (1,))
        mu = fcm.real_field("mu", (1,))
        Ku = fc.real_field("Ku", (2,))

        rng = np.random.default_rng(5)
        u.p[...] = rng.standard_normal(u.p.shape)
        lam_adj.p[...] = rng.standard_normal(lam_adj.p.shape)
        _fill_periodic(u, n, dim)
        _fill_periodic(lam_adj, n, dim)
        rho = rng.uniform(0.3, 0.9, (1, n, n))

        def set_material(rho_arr):
            lam.p[...] = rho_arr**p * (lam0 - lamv) + lamv
            mu.p[...] = rho_arr**p * (mu0 - muv) + muv
            _fill_periodic(lam, n, dim)
            _fill_periodic(mu, n, dim)

        # Assembled SIMP sensitivity via the kernel + chain rule (macro = 0).
        zero = [0.0] * (dim * dim)
        op.compute_sensitivity(u, zero, lam_adj, zero, g_shear, g_vol)
        dtwomu = 2 * p * rho ** (p - 1) * (mu0 - muv)
        dlam = p * rho ** (p - 1) * (lam0 - lamv)
        s = dtwomu * np.asarray(g_shear.p) + dlam * np.asarray(g_vol.p)

        # Finite-difference of Q(ρ) = λᵀ K(ρ) u, per interior pixel.
        def energy(rho_arr):
            set_material(rho_arr)
            op.apply(u, lam, mu, Ku)
            return float(np.sum(np.asarray(lam_adj.p) * np.asarray(Ku.p)))

        d = 1e-6
        for iy in range(1, n - 1):
            for ix in range(1, n - 1):
                rp = rho.copy()
                rp[0, ix, iy] += d
                rm = rho.copy()
                rm[0, ix, iy] -= d
                fd = (energy(rp) - energy(rm)) / (2 * d)
                np.testing.assert_allclose(s[0, ix, iy], fd, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("device", get_test_devices())
    def test_sensitivity_cpu_gpu_parity(self, device):
        skip_if_gpu_unavailable(device)
        n, dim = 5, 2
        op = muGrid.IsotropicStiffnessOperator2D((0.7, 1.3), muGrid.FEMElement.q1)
        ghosts = (1, 1)
        dev = create_device(device)
        fc = muGrid.GlobalFieldCollection(
            (n, n), nb_ghosts_left=ghosts, nb_ghosts_right=ghosts, device=dev
        )
        fwd = fc.real_field("fwd", (2,))
        cos = fc.real_field("cos", (2,))
        g_shear = fc.real_field("g_shear", (1,))
        g_vol = fc.real_field("g_vol", (1,))
        rng = np.random.default_rng(6)
        fwd_v = rng.standard_normal((2, n, n))
        cos_v = rng.standard_normal((2, n, n))

        def hod(a):
            return cp.asarray(a) if device != "cpu" else a

        fwd.p[...] = hod(fwd_v)
        cos.p[...] = hod(cos_v)
        _fill_periodic(fwd, n, dim)
        _fill_periodic(cos, n, dim)
        e_fwd = list(rng.standard_normal(4))
        e_cos = list(rng.standard_normal(4))
        op.compute_sensitivity(fwd, e_fwd, cos, e_cos, g_shear, g_vol)

        gs = np.asarray(g_shear.p.get() if device != "cpu" else g_shear.p)
        gv = np.asarray(g_vol.p.get() if device != "cpu" else g_vol.p)
        gs_ref, gv_ref = _sensitivity_reference(
            op, n, dim, fwd_v, cos_v, e_fwd, e_cos, [0.7, 1.3]
        )
        np.testing.assert_allclose(gs[0], gs_ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(gv[0], gv_ref, rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestSinglePrecisionMatchesDouble:
    """The float32 kernels agree with the float64 reference to single-precision
    accuracy. Nothing else in this suite compares the Real32 path against a
    Real reference, so a float-summation-order regression in the vectorized
    single-precision kernels would otherwise go unnoticed."""

    @pytest.mark.parametrize(
        "element", [muGrid.FEMElement.p1, muGrid.FEMElement.q1]
    )
    @pytest.mark.parametrize("dim", [2, 3])
    def test_apply_diagonal_sensitivity(self, dim, element):
        n = 8
        h = [0.7, 1.3, 1.1][:dim]
        Op = (
            muGrid.IsotropicStiffnessOperator2D
            if dim == 2
            else muGrid.IsotropicStiffnessOperator3D
        )
        op = Op(tuple(h), element)

        rng = np.random.default_rng(11)
        u_vals = rng.standard_normal((dim,) + (n,) * dim)
        lam_vals = 1.0 + rng.random((1,) + (n,) * dim)
        mu_vals = 1.0 + rng.random((1,) + (n,) * dim)
        E_f = list(rng.standard_normal(dim * dim))
        E_c = list(rng.standard_normal(dim * dim))

        def run(dtype):
            ghosts = (1,) * dim
            fc = muGrid.GlobalFieldCollection(
                (n,) * dim, nb_ghosts_left=ghosts, nb_ghosts_right=ghosts
            )
            u = fc.real_field("u", (dim,), dtype=dtype)
            f = fc.real_field("f", (dim,), dtype=dtype)
            lam = fc.real_field("lam", (1,), dtype=dtype)
            mu = fc.real_field("mu", (1,), dtype=dtype)
            diag = fc.real_field("diag", (dim,), dtype=dtype)
            gs = fc.real_field("gs", (1,), dtype=dtype)
            gv = fc.real_field("gv", (1,), dtype=dtype)
            u.p[...] = u_vals.astype(dtype)
            lam.p[...] = lam_vals.astype(dtype)
            mu.p[...] = mu_vals.astype(dtype)
            for field in (u, lam, mu):
                _fill_periodic(field, n, dim)
            op.apply(u, lam, mu, f)
            op.assemble_diagonal(lam, mu, diag)
            op.compute_sensitivity(u, E_f, u, E_c, gs, gv)
            return (
                np.asarray(f.p, dtype=np.float64),
                np.asarray(diag.p, dtype=np.float64),
                np.asarray(gs.p, dtype=np.float64),
                np.asarray(gv.p, dtype=np.float64),
            )

        ref = run(np.float64)
        single = run(np.float32)
        scale = np.abs(ref[0]).max()
        for r, s in zip(ref, single):
            np.testing.assert_allclose(
                s, r, rtol=2e-5, atol=2e-5 * scale
            )
