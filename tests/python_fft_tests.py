#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_fft_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    18 Dec 2024

@brief   test FFT engine Python bindings

Copyright © 2024 Lars Pastewka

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

import unittest

import numpy as np
import pytest
from conftest import (
    fft_nd_disabled,
    get_array_module,
    get_test_devices,
    skip_if_gpu_unavailable,
)
from numpy.testing import assert_allclose, assert_array_equal

import muGrid


class FFTUtilsTest(unittest.TestCase):
    """Test FFT utility functions."""

    def test_get_hermitian_grid_pts_1d(self):
        """Test hermitian grid dimensions for 1D."""
        fourier = muGrid.get_hermitian_grid_pts([16])
        self.assertEqual(fourier[0], 9)  # 16/2 + 1

    def test_get_hermitian_grid_pts_2d(self):
        """Test hermitian grid dimensions for 2D."""
        fourier = muGrid.get_hermitian_grid_pts([8, 10])
        self.assertEqual(fourier[0], 8)
        self.assertEqual(fourier[1], 6)  # 10/2 + 1
        # Another axis on request
        self.assertEqual(
            tuple(muGrid.get_hermitian_grid_pts([8, 10], 0)), (5, 10))

    def test_get_hermitian_grid_pts_3d(self):
        """Test hermitian grid dimensions for 3D."""
        fourier = muGrid.get_hermitian_grid_pts([8, 10, 12])
        self.assertEqual(fourier[0], 8)
        self.assertEqual(fourier[1], 10)
        self.assertEqual(fourier[2], 7)  # 12/2 + 1

    def test_fft_normalization(self):
        """Test FFT normalization factor."""
        norm_2d = muGrid.fft_normalization([8, 10])
        self.assertAlmostEqual(norm_2d, 1.0 / 80, places=15)

        norm_3d = muGrid.fft_normalization([8, 10, 12])
        self.assertAlmostEqual(norm_3d, 1.0 / 960, places=15)


class FFTEngineCreationTest(unittest.TestCase):
    """Test FFT engine creation and properties."""

    def test_create_2d_engine(self):
        """Test creating a 2D FFT engine."""
        engine = muGrid.FFTEngine([16, 20])

        # Check real space dimensions
        self.assertEqual(engine.nb_domain_grid_pts[0], 16)
        self.assertEqual(engine.nb_domain_grid_pts[1], 20)

        # Check Fourier space dimensions (r2c transform)
        # The last axis is the half-complex one, as in numpy.fft.rfftn
        self.assertEqual(engine.nb_fourier_grid_pts[0], 16)
        self.assertEqual(engine.nb_fourier_grid_pts[1], 11)  # 20/2 + 1

    def test_create_3d_engine(self):
        """Test creating a 3D FFT engine."""
        engine = muGrid.FFTEngine([8, 10, 12])

        self.assertEqual(engine.nb_domain_grid_pts[0], 8)
        self.assertEqual(engine.nb_domain_grid_pts[1], 10)
        self.assertEqual(engine.nb_domain_grid_pts[2], 12)

        self.assertEqual(engine.nb_fourier_grid_pts[0], 8)
        self.assertEqual(engine.nb_fourier_grid_pts[1], 10)
        self.assertEqual(engine.nb_fourier_grid_pts[2], 7)  # 12/2 + 1

    def test_normalization(self):
        """Test normalization factor."""
        engine_2d = muGrid.FFTEngine([8, 10])
        self.assertAlmostEqual(engine_2d.normalisation, 1.0 / 80, places=15)

        engine_3d = muGrid.FFTEngine([8, 10, 12])
        self.assertAlmostEqual(engine_3d.normalisation, 1.0 / 960, places=15)

    def test_backend_name(self):
        """Test backend name is reported."""
        engine = muGrid.FFTEngine([8, 10])
        expected = "PocketFFT (axis-by-axis)" if fft_nd_disabled() else "PocketFFT"
        self.assertEqual(engine.backend_name, expected)


class FFT1DEngineTest(unittest.TestCase):
    """Test 1D FFT engine."""

    def test_create_1d_engine(self):
        """Test creating a 1D FFT engine."""
        engine = muGrid.FFTEngine([32])
        self.assertEqual(engine.nb_domain_grid_pts[0], 32)
        self.assertEqual(engine.nb_fourier_grid_pts[0], 17)  # 32/2 + 1
        self.assertEqual(engine.spatial_dim, 1)

    def test_1d_normalization(self):
        """Test 1D normalization factor."""
        engine = muGrid.FFTEngine([32])
        self.assertAlmostEqual(engine.normalisation, 1.0 / 32, places=15)

    def test_1d_roundtrip(self):
        """Test 1D FFT roundtrip."""
        N = 64
        engine = muGrid.FFTEngine([N])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(42)
        real_field.p[:] = np.random.randn(N)
        original = real_field.p.copy()

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        assert_allclose(real_field.p, original, atol=1e-14)

    def test_1d_compare_numpy(self):
        """Test 1D FFT matches numpy.fft.rfft."""
        N = 64
        engine = muGrid.FFTEngine([N])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(123)
        data = np.random.randn(N)
        real_field.p[:] = data

        engine.fft(real_field, fourier_field)

        numpy_result = np.fft.rfft(data)
        assert_allclose(fourier_field.p.flatten(), numpy_result, atol=1e-12)

    def test_1d_dc_component(self):
        """Test DC component of constant field."""
        N = 32
        engine = muGrid.FFTEngine([N])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        real_field.p[:] = 5.0
        engine.fft(real_field, fourier_field)

        # DC = sum = 5 * 32 = 160
        self.assertAlmostEqual(fourier_field.p[0].real, 160.0, places=10)
        self.assertAlmostEqual(fourier_field.p[0].imag, 0.0, places=10)

    def test_1d_vector_field_roundtrip(self):
        """Test 1D FFT roundtrip with multi-component field."""
        N = 64
        engine = muGrid.FFTEngine([N])
        real_field = engine.real_space_field("vector", components=(3,))
        fourier_field = engine.fourier_space_field("vector_k", components=(3,))

        np.random.seed(42)
        for c in range(3):
            real_field.p[c, :] = np.random.randn(N)
        original = real_field.p.copy()

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        assert_allclose(real_field.p, original, atol=1e-14)


class FFTFieldTest(unittest.TestCase):
    """Test FFT field creation and access."""

    def setUp(self):
        self.engine_2d = muGrid.FFTEngine([16, 20])
        self.engine_3d = muGrid.FFTEngine([8, 10, 12])

    def test_create_real_field(self):
        """Test creating real-space field."""
        field = self.engine_2d.real_space_field("test_real")
        self.assertEqual(field.name, "test_real")
        # Scalar fields have shape (sub_pts, spatial) = (1, nx, ny)
        self.assertEqual(field.s.shape, (1, 16, 20))

    def test_create_fourier_field(self):
        """Test creating Fourier-space field."""
        field = self.engine_2d.fourier_space_field("test_fourier")
        self.assertEqual(field.name, "test_fourier")
        # Scalar fields have shape (sub_pts, spatial) = (1, nx, ny_fourier)
        self.assertEqual(field.s.shape, (1, 16, 11))  # Half-complex

    def test_field_data_types(self):
        """Test field data types."""
        real_field = self.engine_2d.real_space_field("real")
        fourier_field = self.engine_2d.fourier_space_field("fourier")

        self.assertEqual(real_field.s.dtype, np.float64)
        self.assertEqual(fourier_field.s.dtype, np.complex128)

    def test_field_pixel_layout(self):
        """Test pixel layout access."""
        real_field = self.engine_2d.real_space_field("real_p")

        # Scalar field SubPt layout: (sub_pts, nx, ny)
        self.assertEqual(real_field.s.shape, (1, 16, 20))

        # Scalar field Pixel layout: (nx, ny)
        self.assertEqual(real_field.p.shape, (16, 20))

    def test_field_3d_shapes(self):
        """Test 3D field shapes."""
        real_field = self.engine_3d.real_space_field("real_3d")
        fourier_field = self.engine_3d.fourier_space_field("fourier_3d")

        # Scalar fields have shape (sub_pts, nx, ny, nz)
        self.assertEqual(real_field.s.shape, (1, 8, 10, 12))
        self.assertEqual(fourier_field.s.shape, (1, 8, 10, 7))

    def test_field_write_access(self):
        """Test that field data can be written."""
        field = self.engine_2d.real_space_field("writable")
        field.s[:] = 1.0
        self.assertTrue(np.all(field.s == 1.0))

        field.p[:] = 2.0
        self.assertTrue(np.all(field.p == 2.0))

    def test_real_space_field_returns_existing(self):
        """Test that real_space_field returns existing field if present."""
        field1 = self.engine_2d.real_space_field("shared_real")
        field1.s[:] = 42.0

        # Calling again with same name should return the same field
        field2 = self.engine_2d.real_space_field("shared_real")

        # Both should reference the same data
        self.assertTrue(np.all(field2.s == 42.0))

        # Modifying field2 should affect field1
        field2.s[:] = 99.0
        self.assertTrue(np.all(field1.s == 99.0))

    def test_fourier_space_field_returns_existing(self):
        """Test that fourier_space_field returns existing field if present."""
        field1 = self.engine_2d.fourier_space_field("shared_fourier")
        field1.s[:] = 42.0 + 0j

        # Calling again with same name should return the same field
        field2 = self.engine_2d.fourier_space_field("shared_fourier")

        # Both should reference the same data
        self.assertTrue(np.all(field2.s == 42.0 + 0j))

        # Modifying field2 should affect field1
        field2.s[:] = 99.0 + 1j
        self.assertTrue(np.all(field1.s == 99.0 + 1j))

    def test_register_real_space_field_throws_on_duplicate(self):
        """Test that register_real_space_field throws if field exists."""
        self.engine_2d.register_real_space_field("unique_real")

        # Registering again should raise
        with self.assertRaises(RuntimeError):
            self.engine_2d.register_real_space_field("unique_real")

    def test_register_fourier_space_field_throws_on_duplicate(self):
        """Test that register_fourier_space_field throws if field exists."""
        self.engine_2d.register_fourier_space_field("unique_fourier")

        # Registering again should raise
        with self.assertRaises(RuntimeError):
            self.engine_2d.register_fourier_space_field("unique_fourier")


class FFTRoundtripTest(unittest.TestCase):
    """Test FFT forward/inverse roundtrip."""

    def test_2d_roundtrip_sine(self):
        """Test 2D FFT roundtrip with sine wave."""
        engine = muGrid.FFTEngine([16, 20])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Initialize with sine wave (scalar field has shape (1, nx, ny))
        x = np.arange(16 * 20).reshape(1, 16, 20)
        real_field.s[:] = np.sin(2 * np.pi * x / (16 * 20))
        original = real_field.s.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)

        # Normalize
        real_field.s[:] *= engine.normalisation

        # Check roundtrip
        assert_allclose(real_field.s, original, atol=1e-14)

    def test_2d_roundtrip_random(self):
        """Test 2D FFT roundtrip with random data."""
        engine = muGrid.FFTEngine([16, 20])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Initialize with random data (scalar field has shape (1, nx, ny))
        np.random.seed(42)
        real_field.s[:] = np.random.randn(1, 16, 20)
        original = real_field.s.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.s[:] *= engine.normalisation

        # Check roundtrip
        assert_allclose(real_field.s, original, atol=1e-14)

    def test_3d_roundtrip(self):
        """Test 3D FFT roundtrip."""
        engine = muGrid.FFTEngine([8, 10, 12])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Initialize (scalar field has shape (1, nx, ny, nz))
        np.random.seed(42)
        real_field.s[:] = np.random.randn(1, 8, 10, 12)
        original = real_field.s.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.s[:] *= engine.normalisation

        # Check roundtrip
        assert_allclose(real_field.s, original, atol=1e-14)

    def test_fft_dc_component(self):
        """Test that constant field has only DC component."""
        engine = muGrid.FFTEngine([8, 10])
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Constant field
        real_field.s[:] = 5.0

        engine.fft(real_field, fourier_field)

        # DC component should be sum = 5 * 80 = 400
        # Scalar field .s has shape (sub_pts, nx, ny) = (1, 5, 10)
        self.assertAlmostEqual(fourier_field.s[0, 0, 0].real, 400.0, places=10)
        self.assertAlmostEqual(fourier_field.s[0, 0, 0].imag, 0.0, places=10)

        # All other components should be zero
        fourier_copy = fourier_field.s.copy()
        fourier_copy[0, 0, 0] = 0
        assert_allclose(fourier_copy, 0, atol=1e-12)


def _get_device_string(device):
    """Convert device parameter to device string for FFTEngine."""
    if device == "cpu":
        return None
    else:
        return "cuda:0"


@pytest.mark.parametrize("device", get_test_devices())
class TestFFTMultiComponent:
    """Test FFT with multi-component (vector/tensor) fields."""

    def test_2d_vector_field_roundtrip(self, device):
        """Test 2D FFT roundtrip with 2-component vector field."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine([16, 20], device=_get_device_string(device))
        real_field = engine.real_space_field("vector", components=(2,))
        fourier_field = engine.fourier_space_field("vector_k", components=(2,))

        # Initialize with different patterns for each component
        np.random.seed(42)
        real_field.p[0, ...] = xp.asarray(np.random.randn(16, 20))
        real_field.p[1, ...] = xp.asarray(np.random.randn(16, 20))
        original = real_field.p.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)

        # Normalize
        real_field.p[:] *= engine.normalisation

        # Check roundtrip for both components
        result = real_field.p
        if device == "gpu":
            result = result.get()
            original = original.get()
        assert_allclose(result, original, atol=1e-14)

    def test_2d_tensor_field_roundtrip(self, device):
        """Test 2D FFT roundtrip with 4-component (2x2 tensor) field."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine([16, 20], device=_get_device_string(device))
        real_field = engine.real_space_field("tensor", components=(4,))
        fourier_field = engine.fourier_space_field("tensor_k", components=(4,))

        # Initialize with different patterns for each component
        np.random.seed(123)
        for c in range(4):
            real_field.p[c, ...] = xp.asarray(np.random.randn(16, 20))
        original = real_field.p.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)

        # Normalize
        real_field.p[:] *= engine.normalisation

        # Check roundtrip for all components
        result = real_field.p
        if device == "gpu":
            result = result.get()
            original = original.get()
        assert_allclose(result, original, atol=1e-14)

    def test_3d_vector_field_roundtrip(self, device):
        """Test 3D FFT roundtrip with 3-component vector field."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine([8, 10, 12], device=_get_device_string(device))
        real_field = engine.real_space_field("vector3d", components=(3,))
        fourier_field = engine.fourier_space_field("vector3d_k", components=(3,))

        # Initialize with different patterns for each component
        np.random.seed(456)
        for c in range(3):
            real_field.p[c, ...] = xp.asarray(np.random.randn(8, 10, 12))
        original = real_field.p.copy()

        # Forward and inverse FFT
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)

        # Normalize
        real_field.p[:] *= engine.normalisation

        # Check roundtrip for all components
        result = real_field.p
        if device == "gpu":
            result = result.get()
            original = original.get()
        assert_allclose(result, original, atol=1e-14)

    def test_vector_field_dc_component(self, device):
        """Test that constant vector field has only DC components."""
        skip_if_gpu_unavailable(device)

        engine = muGrid.FFTEngine([8, 10], device=_get_device_string(device))
        real_field = engine.real_space_field("vec", components=(2,))
        fourier_field = engine.fourier_space_field("vec_k", components=(2,))

        # Constant field: component 0 = 3.0, component 1 = 5.0
        real_field.p[0, ...] = 3.0
        real_field.p[1, ...] = 5.0

        engine.fft(real_field, fourier_field)

        # Get result on CPU for comparison
        fourier_p = fourier_field.p
        if device == "gpu":
            fourier_p = fourier_p.get()

        # DC components should be sum = value * 80
        # Component 0: 3 * 80 = 240
        # Component 1: 5 * 80 = 400
        assert abs(fourier_p[0, 0, 0].real - 240.0) < 1e-10
        assert abs(fourier_p[0, 0, 0].imag) < 1e-10
        assert abs(fourier_p[1, 0, 0].real - 400.0) < 1e-10
        assert abs(fourier_p[1, 0, 0].imag) < 1e-10

        # All other Fourier coefficients should be zero
        fourier_copy = fourier_p.copy()
        fourier_copy[:, 0, 0] = 0
        assert_allclose(fourier_copy, 0, atol=1e-12)

    def test_components_independent(self, device):
        """Test that FFT of each component is independent."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine([16, 20], device=_get_device_string(device))

        # Multi-component field
        real_multi = engine.real_space_field("multi", components=(2,))
        fourier_multi = engine.fourier_space_field("multi_k", components=(2,))

        # Single component fields for reference
        real_single0 = engine.real_space_field("single0", components=(1,))
        fourier_single0 = engine.fourier_space_field("single0_k", components=(1,))
        real_single1 = engine.real_space_field("single1", components=(1,))
        fourier_single1 = engine.fourier_space_field("single1_k", components=(1,))

        # Initialize with same data
        np.random.seed(789)
        data0 = np.random.randn(16, 20)
        data1 = np.random.randn(16, 20)

        real_multi.p[0, ...] = xp.asarray(data0)
        real_multi.p[1, ...] = xp.asarray(data1)
        real_single0.p[0, ...] = xp.asarray(data0)
        real_single1.p[0, ...] = xp.asarray(data1)

        # FFT all fields
        engine.fft(real_multi, fourier_multi)
        engine.fft(real_single0, fourier_single0)
        engine.fft(real_single1, fourier_single1)

        # Get results on CPU for comparison
        fourier_multi_p = fourier_multi.p
        fourier_single0_p = fourier_single0.p
        fourier_single1_p = fourier_single1.p
        if device == "gpu":
            fourier_multi_p = fourier_multi_p.get()
            fourier_single0_p = fourier_single0_p.get()
            fourier_single1_p = fourier_single1_p.get()

        # Multi-component FFT should match single-component FFTs
        assert_allclose(fourier_multi_p[0, ...], fourier_single0_p[0, ...], atol=1e-14)
        assert_allclose(fourier_multi_p[1, ...], fourier_single1_p[0, ...], atol=1e-14)


class FFTFrequencyTest(unittest.TestCase):
    """Test FFT frequency and coordinate properties."""

    def test_fftfreq_2d(self):
        """Test 2D fftfreq property matches numpy."""
        nb_grid_pts = [7, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        # Build reference from numpy
        freq_ref = np.array(
            np.meshgrid(*(np.fft.fftfreq(n) for n in nb_grid_pts), indexing="ij")
        )
        # Slice for half-complex (r2c) transform along the last axis
        freq_ref = freq_ref[:, :, : ny // 2 + 1]
        # rfftfreq: the Nyquist mode of an even axis is +0.5
        freq_ref[1] = np.abs(freq_ref[1])

        assert_allclose(engine.fftfreq, freq_ref)

    def test_ifftfreq_2d(self):
        """Test 2D ifftfreq property (integer indices)."""
        nb_grid_pts = [7, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        # Build reference from numpy
        freq_ref = np.array(
            np.meshgrid(
                *(np.fft.fftfreq(n, 1 / n) for n in nb_grid_pts),
                indexing="ij",
            )
        )
        freq_ref = freq_ref[:, :, : ny // 2 + 1]
        freq_ref[1] = np.abs(freq_ref[1])

        assert_allclose(engine.ifftfreq, freq_ref)

    def test_fftfreq_3d(self):
        """Test 3D fftfreq property matches numpy."""
        nb_grid_pts = [6, 4, 5]
        nx, ny, nz = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        # Build reference from numpy: rfftfreq on the half-complex last axis
        # (an even Nyquist mode is +0.5), fftfreq on the others
        freq_ref = np.array(
            np.meshgrid(np.fft.fftfreq(nx), np.fft.fftfreq(ny),
                        np.fft.rfftfreq(nz), indexing="ij")
        )

        assert_allclose(engine.fftfreq, freq_ref)

    def test_coords_2d(self):
        """Test 2D coords property."""
        nb_grid_pts = [7, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        x, y = engine.coords
        xref, yref = np.mgrid[0:nx, 0:ny]

        assert_allclose(x, xref / nx)
        assert_allclose(y, yref / ny)

    def test_coords_2d_with_ghosts(self):
        """Test 2D coords/coordsg with ghost cells.

        pixels_without_ghosts carries the ghost-buffer strides (e.g. [1, 6]
        for a 4x4 grid in a 6x6 buffer), which are not the strides of the
        interior numpy view. Using them for the numpy layout leaves the last
        column of coords uninitialized (garbage).
        """
        nb_grid_pts = [4, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(
            nb_grid_pts,
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
        )

        # --- coords (without ghosts): shape [2, nx, ny] ---
        coords = engine.coords
        assert_array_equal(coords.shape, [2, nx, ny])

        xref, yref = np.mgrid[0:nx, 0:ny]
        # Every element must be a valid fraction in [0, 1).
        # The bug manifested as garbage (e.g. 1e-322) in the last column.
        assert_allclose(coords[0], xref / nx, atol=1e-15,
                        err_msg="x-coords broken (last column likely uninitialized)")
        assert_allclose(coords[1], yref / ny, atol=1e-15,
                        err_msg="y-coords broken (last column likely uninitialized)")

        # --- coordsg (with ghosts) ---
        # The engine pads the ghost buffers along the last axis so that GPU
        # FFT base pointers stay 16-byte aligned: the left ghost count and
        # the storage width of that axis must be even. Requested ghosts
        # (1, 1) along it thus become (2, 2): shape [2, nx+2, ny+4].
        coordsg = engine.coordsg
        assert_array_equal(coordsg.shape, [2, nx + 2, ny + 4])

        # Ghost indices wrap around periodically.
        # Axis-0 ghost positions: -1 → (nx-1)/nx, 0..nx-1 → i/nx, nx → 0
        x_ghost_indices = np.array([-1] + list(range(nx)) + [nx])
        y_ghost_indices = np.array([-2, -1] + list(range(ny)) + [ny, ny + 1])
        xgref, ygref = np.meshgrid(
            x_ghost_indices % nx / nx,
            y_ghost_indices % ny / ny,
            indexing="ij",
        )
        assert_allclose(coordsg[0], xgref, atol=1e-15)
        assert_allclose(coordsg[1], ygref, atol=1e-15)

    def test_coords_3d(self):
        """Test 3D coords property."""
        nb_grid_pts = [7, 4, 5]
        nx, ny, nz = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        assert_array_equal(engine.coords.shape, [3] + nb_grid_pts)

        x, y, z = engine.coords
        xref, yref, zref = np.mgrid[0:nx, 0:ny, 0:nz]

        assert_allclose(x, xref / nx)
        assert_allclose(y, yref / ny)
        assert_allclose(z, zref / nz)

    def test_icoords_2d(self):
        """Test 2D icoords property (integer indices)."""
        nb_grid_pts = [7, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        x, y = engine.coords
        ix, iy = engine.icoords

        # Integer coords should equal fractional * n
        assert_allclose(ix, x * nx)
        assert_allclose(iy, y * ny)

    def test_icoords_dtype(self):
        """Test that icoords returns integer type."""
        engine = muGrid.FFTEngine([7, 4])
        ix, iy = engine.icoords
        self.assertTrue(np.issubdtype(ix.dtype, np.integer))
        self.assertTrue(np.issubdtype(iy.dtype, np.integer))

    def test_ifftfreq_dtype(self):
        """Test that ifftfreq returns integer type."""
        engine = muGrid.FFTEngine([7, 4])
        iqx, iqy = engine.ifftfreq
        self.assertTrue(np.issubdtype(iqx.dtype, np.integer))
        self.assertTrue(np.issubdtype(iqy.dtype, np.integer))

    def test_frequency_coordinate_consistency(self):
        """Test that setting Fourier modes using fftfreq produces correct result."""
        nb_grid_pts = [7, 4]
        nx, ny = nb_grid_pts
        engine = muGrid.FFTEngine(nb_grid_pts)

        x, y = engine.coords
        qx, qy = engine.fftfreq

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Set a single x-direction mode
        # Scalar field .s has shape (sub_pts, nx_fourier, ny) = (1, 4, 4)
        fourier_field.s[:] = 0
        fourier_field.s[
            0,
            np.logical_and(
                np.abs(np.abs(qx) * nx - 1) < 1e-6, np.abs(np.abs(qy) * ny - 0) < 1e-6
            ),
        ] = 0.5

        engine.ifft(fourier_field, real_field)
        # Should produce cos(2*pi*x)
        # Scalar field .p has shape (nx, ny)
        assert_allclose(real_field.p, np.cos(2 * np.pi * x), atol=1e-12)

        # Set a single y-direction mode
        fourier_field.s[:] = 0
        fourier_field.s[
            0,
            np.logical_and(
                np.abs(np.abs(qx) * nx - 0) < 1e-6, np.abs(np.abs(qy) * ny - 1) < 1e-6
            ),
        ] = 0.5

        engine.ifft(fourier_field, real_field)
        # Should produce cos(2*pi*y)
        assert_allclose(real_field.p, np.cos(2 * np.pi * y), atol=1e-12)

    def test_properties_return_tuples(self):
        """Test that dimension properties return tuples."""
        engine = muGrid.FFTEngine([8, 10])

        # These should all be tuples, not DynGridIndex objects
        self.assertIsInstance(engine.nb_fourier_grid_pts, tuple)
        self.assertIsInstance(engine.nb_fourier_subdomain_grid_pts, tuple)
        self.assertIsInstance(engine.fourier_subdomain_locations, tuple)
        self.assertIsInstance(engine.nb_subdomain_grid_pts, tuple)
        self.assertIsInstance(engine.subdomain_locations, tuple)
        self.assertIsInstance(engine.process_grid, tuple)
        self.assertIsInstance(engine.process_coords, tuple)

    def test_spatial_dim_property(self):
        """Test spatial_dim property."""
        engine_2d = muGrid.FFTEngine([8, 10])
        self.assertEqual(engine_2d.spatial_dim, 2)

        engine_3d = muGrid.FFTEngine([8, 10, 12])
        self.assertEqual(engine_3d.spatial_dim, 3)


@pytest.mark.parametrize("device", get_test_devices())
class TestFFTGhostAlignment:
    """FFT on fields with ghost buffers.

    Regression tests for the cuFFT alignment requirement: the real array of
    a D2Z/Z2D transform must be 16-byte aligned. An odd left ghost count in
    x shifts every slab base pointer by an odd number of doubles, which used
    to fail (or deadlock under MPI) on the GPU even for even grids. Device
    layouts are now padded to keep base pointers aligned (see
    CartesianDecomposition::initialise).
    """

    @pytest.mark.parametrize("nb_grid_pts", [[8, 10, 12], [7, 9, 11]])
    def test_3d_roundtrip_with_odd_ghosts(self, device, nb_grid_pts):
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine(
            nb_grid_pts,
            nb_ghosts_left=(1, 1, 1),
            nb_ghosts_right=(1, 1, 1),
            device=_get_device_string(device),
        )
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(42)
        real_field.p[...] = xp.asarray(np.random.randn(1, *nb_grid_pts))
        original = real_field.p.copy()

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        result = real_field.p
        if device == "gpu":
            result = result.get()
            original = original.get()
        assert_allclose(result, original, atol=1e-14)

    @pytest.mark.parametrize("nb_grid_pts", [[16, 20], [15, 17]])
    def test_2d_roundtrip_with_odd_ghosts(self, device, nb_grid_pts):
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        engine = muGrid.FFTEngine(
            nb_grid_pts,
            nb_ghosts_left=(1, 1),
            nb_ghosts_right=(1, 1),
            device=_get_device_string(device),
        )
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(43)
        real_field.p[...] = xp.asarray(np.random.randn(1, *nb_grid_pts))
        original = real_field.p.copy()

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        result = real_field.p
        if device == "gpu":
            result = result.get()
            original = original.get()
        assert_allclose(result, original, atol=1e-14)

    def test_engine_layout_is_padded(self, device):
        """The padding invariant itself: the storage row width along the
        last axis (incl. ghosts) and the left ghost count of an engine's
        real-space fields must be even so that GPU FFT base pointers stay
        16-byte aligned.
        Host engines are padded identically so host/device engine twins
        keep identical buffer layouts (e.g. for deep_copy)."""
        skip_if_gpu_unavailable(device)

        engine = muGrid.FFTEngine(
            [11, 9, 7],
            nb_ghosts_left=(0, 0, 1),
            nb_ghosts_right=(0, 0, 0),
            device=_get_device_string(device),
        )
        real_field = engine.real_space_field("real")
        # Scalar fields have no leading component axis
        storage = real_field.pg.shape[-1]
        interior = real_field.p.shape[-1]

        assert interior == 7
        # left ghosts: 1 -> 2, then the row 2 + 7 + 0 -> padded right to 10
        assert storage == 10


class TestFFTSubPointFields:
    """FFT of fields with multiple sub-points (issue #192).

    The sub-point axis is a pure batch axis, exactly like the component
    axis: each (component, sub-point) slice must be transformed
    independently. The transform paths used to batch over
    ``get_nb_components()`` only, which excludes sub-points, so the strides
    were wrong by a factor of ``nb_sub_pts`` and the transform returned
    garbage.
    """

    nb_grid_pts = [8, 6]
    nb_quad = 2

    def make_engine(self):
        return muGrid.FFTEngine(
            self.nb_grid_pts, nb_sub_pts={"quad": self.nb_quad}
        )

    def fourier_reference(self, real_slice):
        """muGrid convention: transform over all axes, half-complex along
        the last axis, as numpy.fft.rfftn."""
        return np.fft.rfftn(real_slice)

    @pytest.mark.parametrize("components", [(), (3,)])
    def test_forward_matches_numpy(self, components):
        engine = self.make_engine()
        real_field = engine.real_space_collection.real_field(
            "real-field", components, sub_pt="quad"
        )
        fourier_field = engine.fourier_space_collection.complex_field(
            "fourier-field", components, sub_pt="quad"
        )

        rng = np.random.default_rng(42)
        real_field.s[...] = rng.random(real_field.s.shape)

        engine.fft(real_field, fourier_field)

        # Each (component, sub-point) slice must transform independently
        flat_real = real_field.s.reshape((-1,) + tuple(self.nb_grid_pts))
        nb_fourier_pts = fourier_field.s.shape[-2:]
        flat_fourier = fourier_field.s.reshape((-1,) + nb_fourier_pts)
        for dof in range(flat_real.shape[0]):
            assert_allclose(
                flat_fourier[dof],
                self.fourier_reference(flat_real[dof]),
                atol=1e-13,
                err_msg=f"FFT of (component, sub-point) slice {dof} is wrong",
            )

    @pytest.mark.parametrize("components", [(), (3,)])
    @pytest.mark.parametrize(
        "real_dtype,cplx_dtype,tol",
        [(np.float64, np.complex128, 1e-14), (np.float32, np.complex64, 1e-6)],
    )
    def test_roundtrip(self, components, real_dtype, cplx_dtype, tol):
        if real_dtype == np.float32 and fft_nd_disabled():
            pytest.skip("single precision needs the N-D backend path")
        engine = self.make_engine()
        real_field = engine.real_space_collection.real_field(
            "real-field", components, sub_pt="quad", dtype=real_dtype
        )
        fourier_field = engine.fourier_space_collection.complex_field(
            "fourier-field", components, sub_pt="quad", dtype=cplx_dtype
        )

        rng = np.random.default_rng(123)
        real_field.s[...] = rng.random(real_field.s.shape)
        original = real_field.s.copy()

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.s[...] *= engine.normalisation

        assert_allclose(real_field.s, original, atol=tol)

    def test_sub_point_mismatch_rejected(self):
        """A quad-point real field paired with a pixel Fourier field (or
        vice versa) must be rejected, not silently produce garbage."""
        engine = self.make_engine()
        real_quad = engine.real_space_collection.real_field(
            "real-quad", (), sub_pt="quad"
        )
        fourier_pixel = engine.fourier_space_field("fourier-pixel")
        with pytest.raises(RuntimeError):
            engine.fft(real_quad, fourier_pixel)
        with pytest.raises(RuntimeError):
            engine.ifft(fourier_pixel, real_quad)

        real_pixel = engine.real_space_field("real-pixel")
        fourier_quad = engine.fourier_space_collection.complex_field(
            "fourier-quad", (), sub_pt="quad"
        )
        with pytest.raises(RuntimeError):
            engine.fft(real_pixel, fourier_quad)
        with pytest.raises(RuntimeError):
            engine.ifft(fourier_quad, real_pixel)

    def test_engine_helpers_accept_sub_pt(self):
        """The engine's field helpers pass a sub_pt tag through."""
        engine = self.make_engine()
        real_field = engine.real_space_field(
            "real-field", (3,), sub_pt="quad"
        )
        fourier_field = engine.fourier_space_field(
            "fourier-field", (3,), sub_pt="quad"
        )
        assert real_field.s.shape[:2] == (3, self.nb_quad)
        assert fourier_field.s.shape[:2] == (3, self.nb_quad)

        # Get-or-create: same name returns the existing field
        again = engine.real_space_field("real-field", (3,), sub_pt="quad")
        assert again.s.shape == real_field.s.shape

        # Register variants raise on duplicates
        with pytest.raises(RuntimeError):
            engine.register_real_space_field(
                "real-field", (3,), sub_pt="quad"
            )
        with pytest.raises(RuntimeError):
            engine.register_fourier_space_field(
                "fourier-field", (3,), sub_pt="quad"
            )

        # The fields work in a transform
        rng = np.random.default_rng(7)
        real_field.s[...] = rng.random(real_field.s.shape)
        original = real_field.s.copy()
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.s[...] *= engine.normalisation
        assert_allclose(real_field.s, original, atol=1e-14)


@pytest.mark.skipif(
    not fft_nd_disabled(), reason="only meaningful with MUGRID_FFT_NO_ND=1"
)
class TestAxisByAxisBackend:
    """With MUGRID_FFT_NO_ND=1 the host engine gets a pocketfft backend that
    hides its N-D transforms, so the rest of this file runs the axis-by-axis
    paths. These tests pin down the two observable differences."""

    def test_backend_name(self):
        engine = muGrid.FFTEngine([8, 8])
        assert engine.backend_name == "PocketFFT (axis-by-axis)"

    @pytest.mark.parametrize("nb_grid_pts", [[8], [8, 6], [7, 6, 5]])
    def test_single_precision_runs_axis_by_axis(self, nb_grid_pts):
        """fp32 transforms used to exist only on top of the N-D entry point
        and threw here (audit finding F1); they now take the per-axis path,
        which must agree with the fp64 transform to fp32 accuracy."""
        engine = muGrid.FFTEngine(nb_grid_pts)
        real32 = engine.real_space_field("real32", dtype=np.float32)
        fourier32 = engine.fourier_space_field("fourier32", dtype=np.complex64)
        real64 = engine.real_space_field("real64")
        fourier64 = engine.fourier_space_field("fourier64")
        values = np.random.default_rng(3).random(real64.p.shape)
        real64.p[...] = values
        real32.p[...] = values.astype(np.float32)
        engine.fft(real64, fourier64)
        engine.fft(real32, fourier32)
        scale = np.abs(fourier64.p).max()
        assert np.abs(fourier32.p - fourier64.p).max() < 1e-5 * scale
        engine.ifft(fourier32, real32)
        assert_allclose(np.asarray(real32.p) * engine.normalisation, values,
                        rtol=1e-5, atol=1e-6)


class TestFFTDtypeValidation:
    """The transform paths cast raw data pointers based on the field dtypes,
    so fft/ifft must reject any (real, Fourier) pairing other than
    (float64, complex128) and (float32, complex64). The Python wrapper
    raises ValueError with a dtype-based message; the C++ layer raises
    RuntimeError for callers that bypass the wrapper."""

    def test_mismatched_precision_rejected(self):
        engine = muGrid.FFTEngine([8, 8])
        real32 = engine.real_space_field("real32", dtype=np.float32)
        fourier64 = engine.fourier_space_field("fourier64")  # complex128
        with pytest.raises(ValueError):
            engine.fft(real32, fourier64)
        with pytest.raises(ValueError):
            engine.ifft(fourier64, real32)

    def test_mismatched_precision_rejected_other_way(self):
        engine = muGrid.FFTEngine([8, 8])
        real64 = engine.real_space_field("real64")  # float64
        fourier32 = engine.fourier_space_field(
            "fourier32", dtype=np.complex64
        )
        with pytest.raises(ValueError):
            engine.fft(real64, fourier32)
        with pytest.raises(ValueError):
            engine.ifft(fourier32, real64)

    def test_mismatched_precision_rejected_in_cpp(self):
        """Bypass the wrapper's dtype check to exercise the C++ guard."""
        engine = muGrid.FFTEngine([8, 8])
        real32 = engine.real_space_field("real32", dtype=np.float32)
        fourier64 = engine.fourier_space_field("fourier64")  # complex128
        with pytest.raises(RuntimeError):
            engine._cpp.fft(real32._cpp, fourier64._cpp)
        with pytest.raises(RuntimeError):
            engine._cpp.ifft(fourier64._cpp, real32._cpp)

    def test_integer_field_rejected_in_cpp(self):
        """Integer fields must not be silently reinterpreted as reals."""
        engine = muGrid.FFTEngine([8, 8])
        ints = engine.real_space_collection.int_field("ints")
        fourier = engine.fourier_space_field("fourier")
        with pytest.raises(RuntimeError):
            engine._cpp.fft(ints._cpp, fourier._cpp)


class TestGhostCommunicationGuard:
    """Ghost communication must reject Fourier-space fields (issue #191).

    communicate_ghosts is a real-space operation on the decomposed grid: it
    combines the decomposition's real-space subdomain extents and ghost
    counts with the strides of the field it is handed. A Fourier-space field
    lives on a different (half-complex, ghost-free) grid, so the operation
    would copy unset ghost buffers over the low-k entries.
    """

    def make_engine(self):
        return muGrid.FFTEngine(
            [8, 8], nb_ghosts_left=(1, 1), nb_ghosts_right=(1, 1)
        )

    def test_communicate_ghosts_rejects_fourier_field(self):
        engine = self.make_engine()
        real_field = engine.real_space_field("real-field")
        fourier_field = engine.fourier_space_field("fourier-field")

        rng = np.random.default_rng(42)
        real_field.p[...] = rng.random(real_field.p.shape)
        engine.fft(real_field, fourier_field)
        fourier_before = np.copy(fourier_field.p)

        with pytest.raises(RuntimeError):
            engine.communicate_ghosts(fourier_field)

        # The rejected call must not have touched the spectral data
        assert_array_equal(fourier_field.p, fourier_before)

    def test_reduce_ghosts_rejects_fourier_field(self):
        engine = self.make_engine()
        fourier_field = engine.fourier_space_field("fourier-field")
        with pytest.raises(RuntimeError):
            engine.reduce_ghosts(fourier_field)

    def test_ghost_communication_accepts_real_field(self):
        engine = self.make_engine()
        real_field = engine.real_space_field("real-field")
        real_field.sg[...] = 1.0
        engine.communicate_ghosts(real_field)
        engine.reduce_ghosts(real_field)


if __name__ == "__main__":
    unittest.main()


def test_half_complex_axis_follows_rfftfreq():
    """The half-complex last axis reports rfftfreq, so an even Nyquist mode
    is +0.5 as in numpy and the C++ rfft_freq; it used to be folded to -0.5
    (audit finding F6). The other axes follow fftfreq."""
    engine = muGrid.FFTEngine([6, 8])
    qx, qy = engine.fftfreq
    np.testing.assert_array_equal(qx[:, 0], np.fft.fftfreq(6))
    np.testing.assert_array_equal(qy[0, :], np.fft.rfftfreq(8))
    _, iqy = engine.ifftfreq
    np.testing.assert_array_equal(iqy[0, :], np.arange(5))
