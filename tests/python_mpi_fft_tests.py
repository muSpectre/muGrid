#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_mpi_fft_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    19 Dec 2024

@brief   Test MPI parallel FFT engine Python bindings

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

import numpy as np
import pytest

# Import GPU testing utilities from conftest
from conftest import (
    fft_nd_disabled,
    get_array_module,
    get_test_devices,
    skip_if_gpu_unavailable,
)
from numpy.testing import assert_allclose

from muGrid import FFTEngine, GlobalFieldCollection, linalg


def get_device_for_rank(device, comm):
    """Get device specification for a given MPI rank.

    For CPU tests, returns None (default device).
    For GPU tests, returns "cuda:N" where N is the MPI rank modulo the
    number of available GPUs, so ranks are distributed round-robin across
    the devices. (A plain "cuda:{rank}" raises cudaErrorInvalidDevice on
    ranks beyond the device count; since only those ranks raise, the
    remaining ranks deadlock in the next collective.)

    Parameters
    ----------
    device : str
        Either "cpu" or "gpu"
    comm : Communicator
        MPI communicator

    Returns
    -------
    str or None
        Device string for FFTEngine, or None for CPU.
    """
    if device == "cpu":
        return None
    # For GPU, distribute ranks round-robin across the available devices
    import cupy

    nb_devices = cupy.cuda.runtime.getDeviceCount()
    return f"cuda:{comm.rank % nb_devices}"


def make_subdomain_slices(locations, nb_pts):
    """Create slice objects for extracting subdomain from global array.

    Parameters
    ----------
    locations : tuple
        Starting indices of subdomain
    nb_pts : tuple
        Number of points in subdomain

    Returns
    -------
    tuple of slices
        Slices for each dimension
    """
    return tuple(slice(loc, loc + n) for loc, n in zip(locations, nb_pts))


def make_fourier_slices(locations, nb_pts):
    """Create slice objects for extracting subdomain from global Fourier array.

    Parameters
    ----------
    locations : tuple
        Starting indices of Fourier subdomain
    nb_pts : tuple
        Number of points in Fourier subdomain

    Returns
    -------
    tuple of slices
        Slices for each dimension
    """
    return tuple(slice(loc, loc + n) for loc, n in zip(locations, nb_pts))


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTEngineConstruction:
    """Test FFT engine construction with MPI."""

    def test_create_engine_with_communicator(self, comm, device):
        """Test that FFT engine can be created with an MPI communicator."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Check global dimensions
        assert engine.nb_domain_grid_pts[0] == nb_grid_pts[0]
        assert engine.nb_domain_grid_pts[1] == nb_grid_pts[1]

        # Check Fourier dimensions (r2c transform)
        assert engine.nb_fourier_grid_pts[-1] == nb_grid_pts[-1] // 2 + 1
        assert engine.nb_fourier_grid_pts[0] == nb_grid_pts[0]

    def test_subdomain_decomposition_sums_to_total(self, comm, device):
        """Test that subdomain sizes sum to total domain size."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Sum subdomain sizes across all ranks
        local_pts = np.prod(engine.nb_subdomain_grid_pts)
        total_pts = comm.sum(local_pts)
        assert total_pts == np.prod(nb_grid_pts)

    def test_subdomain_decomposition_3d(self, comm, device):
        """Test 3D subdomain decomposition."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [8 * max(1, comm.size), 10, 12]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Sum subdomain sizes across all ranks
        local_pts = np.prod(engine.nb_subdomain_grid_pts)
        total_pts = comm.sum(local_pts)
        assert total_pts == np.prod(nb_grid_pts)

    def test_fourier_subdomain_decomposition_sums_to_total(self, comm, device):
        """Test that Fourier subdomain sizes sum to total Fourier domain."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Sum Fourier subdomain sizes across all ranks
        local_pts = np.prod(engine.nb_fourier_subdomain_grid_pts)
        total_pts = comm.sum(local_pts)
        assert total_pts == np.prod(engine.nb_fourier_grid_pts)

    def test_normalization_factor(self, comm, device):
        """Test that normalization factor is correct."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [16, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)
        expected_norm = 1.0 / np.prod(nb_grid_pts)
        assert abs(engine.normalisation - expected_norm) < 1e-15

    def test_backend_name(self, comm, device):
        """Test that backend name is reported."""
        skip_if_gpu_unavailable(device)
        nb_grid_pts = [16, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)
        # Should be PocketFFT for CPU, and the native GPU backend for GPU
        # (cuFFT on NVIDIA, rocFFT on AMD).
        if device == "cpu":
            expected = "PocketFFT (axis-by-axis)" if fft_nd_disabled() else "PocketFFT"
            assert engine.backend_name == expected
        else:
            assert engine.backend_name in ("cuFFT", "rocFFT")


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTForwardTransform:
    """Test forward FFT with MPI parallelization."""

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [32, 24],
        ],
    )
    def test_forward_transform_2d(self, comm, device, nb_grid_pts):
        """Test 2D forward FFT against numpy reference."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        # Scale grid with number of processes
        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create global input array (numpy for reference)
        np.random.seed(42)
        global_input = np.random.randn(*nb_grid_pts)

        # Compute global reference using numpy
        # The transform is numpy's rfftn: the last axis is the half-complex one
        global_ref = np.fft.rfftn(global_input)

        # Extract local subdomain
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        local_input = global_input[subdomain_slices]

        # Set local field data
        # Scalar field .p has shape (nx, ny), no component dimension
        # Convert to device array if needed
        real_field.p[...] = xp.asarray(local_input)

        # Perform FFT
        engine.fft(real_field, fourier_field)

        # Extract expected local Fourier data
        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        expected_local = global_ref[fourier_slices]

        # Compare - scalar field .p has shape (nx_fourier, ny)
        # Convert result to numpy for comparison
        result = fourier_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [8, 10, 12],
        ],
    )
    def test_forward_transform_3d(self, comm, device, nb_grid_pts):
        """Test 3D forward FFT against numpy reference."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create global input array (numpy for reference)
        np.random.seed(42)
        global_input = np.random.randn(*nb_grid_pts)

        # Compute global reference using numpy
        global_ref = np.fft.rfftn(global_input)

        # Extract local subdomain
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        local_input = global_input[subdomain_slices]
        # Scalar field .p has shape (nx, ny, nz), no component dimension
        real_field.p[...] = xp.asarray(local_input)

        # Perform FFT
        engine.fft(real_field, fourier_field)

        # Extract expected local Fourier data
        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        expected_local = global_ref[fourier_slices]

        # Convert result to numpy for comparison - scalar .p has no component dim
        result = fourier_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [8, 9, 12],   # odd Y, not divisible by typical process grids
            [7, 9, 11],   # all odd, nothing divides evenly
            [12, 5, 9],   # Y smaller than typical rank counts
        ],
    )
    def test_forward_transform_3d_odd_sizes(self, comm, device, nb_grid_pts):
        """Test 3D forward FFT against numpy for grids that do not divide
        evenly across the process grid.

        Unlike test_forward_transform_3d, the grid is NOT scaled with the
        number of ranks, so Y and Z splits are uneven and exercise the
        remainder handling of the pencil transposes.
        """
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create global input array (numpy for reference)
        np.random.seed(42)
        global_input = np.random.randn(*nb_grid_pts)

        # Compute global reference using numpy
        global_ref = np.fft.rfftn(global_input)

        # Extract local subdomain
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        local_input = global_input[subdomain_slices]
        # Scalar field .p has shape (nx, ny, nz), no component dimension
        real_field.p[...] = xp.asarray(local_input)

        # Perform FFT
        engine.fft(real_field, fourier_field)

        # Extract expected local Fourier data
        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        expected_local = global_ref[fourier_slices]

        # Convert result to numpy for comparison - scalar .p has no component dim
        result = fourier_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTInverseTransform:
    """Test inverse FFT with MPI parallelization."""

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [32, 24],
        ],
    )
    def test_inverse_transform_2d(self, comm, device, nb_grid_pts):
        """Test 2D inverse FFT against numpy reference."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create global Fourier input array (numpy for reference)
        fourier_shape = list(engine.nb_fourier_grid_pts)
        np.random.seed(42)
        global_fourier = np.zeros(fourier_shape, dtype=complex)
        global_fourier.real = np.random.randn(*fourier_shape)
        global_fourier.imag = np.random.randn(*fourier_shape)

        # Compute global reference using numpy
        global_ref = np.fft.irfftn(global_fourier)

        # Extract local Fourier subdomain
        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        local_fourier = global_fourier[fourier_slices]
        # Scalar field .p has shape (nx_fourier, ny), no component dimension
        fourier_field.p[...] = xp.asarray(local_fourier)

        # Perform inverse FFT
        engine.ifft(fourier_field, real_field)
        real_field.p[...] *= engine.normalisation

        # Extract expected local real data
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        expected_local = global_ref[subdomain_slices]

        # Convert result to numpy for comparison - scalar .p has no component dim
        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [8, 10, 12],
            [8, 9, 11],  # odd sizes, uneven splits
        ],
    )
    def test_inverse_transform_3d(self, comm, device, nb_grid_pts):
        """Test 3D inverse FFT against numpy reference."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create a global real array and obtain a self-consistent Fourier
        # representation (satisfies the Hermitian symmetry of r2c data)
        np.random.seed(42)
        global_real = np.random.randn(*nb_grid_pts)
        global_fourier = np.fft.rfftn(global_real)

        # Extract local Fourier subdomain
        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        local_fourier = global_fourier[fourier_slices]
        fourier_field.p[...] = xp.asarray(local_fourier)

        # Perform inverse FFT
        engine.ifft(fourier_field, real_field)
        real_field.p[...] *= engine.normalisation

        # Extract expected local real data
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        expected_local = global_real[subdomain_slices]

        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTRoundtrip:
    """Test FFT roundtrip (forward + inverse)."""

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [8, 10, 12],
        ],
    )
    def test_roundtrip(self, comm, device, nb_grid_pts):
        """Test that ifft(fft(x)) * normalisation == x."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Initialize with random data (numpy for reference)
        np.random.seed(42 + comm.rank)  # Different seed per rank
        original = np.random.randn(*engine.nb_subdomain_grid_pts)
        # Scalar field .p has shape matching subdomain, no component dimension
        real_field.p[...] = xp.asarray(original)

        # Forward FFT
        engine.fft(real_field, fourier_field)

        # Inverse FFT
        engine.ifft(fourier_field, real_field)

        # Normalize
        real_field.p[...] *= engine.normalisation

        # Check roundtrip - scalar .p has no component dim
        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        assert_allclose(result, original, atol=1e-14)

    def test_roundtrip_sine_wave(self, comm, device):
        """Test roundtrip with sine wave pattern."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [32 * max(1, comm.size), 32]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Create sine wave (numpy for reference)
        x = np.arange(
            engine.subdomain_locations[0],
            engine.subdomain_locations[0] + engine.nb_subdomain_grid_pts[0],
        )
        y = np.arange(
            engine.subdomain_locations[1],
            engine.subdomain_locations[1] + engine.nb_subdomain_grid_pts[1],
        )
        X, Y = np.meshgrid(x, y, indexing="ij")

        original = np.sin(2 * np.pi * X / nb_grid_pts[0]) * np.cos(
            2 * np.pi * Y / nb_grid_pts[1]
        )
        # Scalar field .p has shape (nx, ny), no component dimension
        real_field.p[...] = xp.asarray(original)

        # Roundtrip
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[...] *= engine.normalisation

        # Scalar .p has no component dim
        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        assert_allclose(result, original, atol=1e-13)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTSubPointFields:
    """MPI FFT of fields with multiple sub-points (issue #192).

    Exercises the decomposed (transpose) path with the sub-point axis as an
    additional batch axis alongside components.
    """

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [8, 10, 12],
        ],
    )
    def test_roundtrip_quad_field(self, comm, device, nb_grid_pts):
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(
            nb_grid_pts, comm, nb_sub_pts={"quad": 2}, device=dev
        )

        real_field = engine.real_space_field(
            "real-quad", components=(3,), sub_pt="quad"
        )
        fourier_field = engine.fourier_space_field(
            "fourier-quad", components=(3,), sub_pt="quad"
        )

        np.random.seed(42 + comm.rank)
        original = np.random.randn(3, 2, *engine.nb_subdomain_grid_pts)
        real_field.s[...] = xp.asarray(original)

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.s[...] *= engine.normalisation

        result = real_field.s
        if device == "gpu":
            result = result.get()
        assert_allclose(result, original, atol=1e-13)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTMultipleComponents:
    """Test FFT with multi-component fields."""

    def test_vector_field_2d(self, comm, device):
        """Test FFT of 2D vector field (2 components)."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Create 2-component fields
        real_field = engine.real_space_field("real_vec", components=(2,))
        fourier_field = engine.fourier_space_field("fourier_vec", components=(2,))

        # Initialize with random data (numpy for reference)
        np.random.seed(42 + comm.rank)
        original = np.random.randn(2, *engine.nb_subdomain_grid_pts)
        real_field.p[:] = xp.asarray(original)

        # Roundtrip
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        assert_allclose(result, original, atol=1e-14)

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [8, 9, 11],  # odd 3D grid, uneven splits
            [8, 10, 12],
        ],
    )
    def test_vector_field_forward_vs_numpy(self, comm, device, nb_grid_pts):
        """Test multi-component forward FFT against numpy reference.

        Roundtrip tests cannot detect a transpose that garbles components
        in a self-inverse way; comparing each component against numpy can.
        """
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_components = 3
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real_vec", components=(nb_components,))
        fourier_field = engine.fourier_space_field(
            "fourier_vec", components=(nb_components,)
        )

        # Global input, component index first
        np.random.seed(42)
        global_input = np.random.randn(nb_components, *nb_grid_pts)

        # numpy reference per component
        global_ref = np.array(
            [np.fft.rfftn(global_input[c]) for c in range(nb_components)]
        )

        # Extract local subdomain
        subdomain_slices = make_subdomain_slices(
            engine.subdomain_locations, engine.nb_subdomain_grid_pts
        )
        local_input = global_input[(slice(None),) + subdomain_slices]
        real_field.p[...] = xp.asarray(local_input)

        engine.fft(real_field, fourier_field)

        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations, engine.nb_fourier_subdomain_grid_pts
        )
        expected_local = global_ref[(slice(None),) + fourier_slices]

        result = fourier_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        tol = 1e-12 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol)

    def test_tensor_field_3d(self, comm, device):
        """Test FFT of 3x3 tensor field in 3D."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [8, 8, 8]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Create 9-component field (3x3 tensor)
        real_field = engine.real_space_field("real_tensor", components=(9,))
        fourier_field = engine.fourier_space_field("fourier_tensor", components=(9,))

        # Initialize with random data (numpy for reference)
        np.random.seed(42)
        original = np.random.randn(9, *engine.nb_subdomain_grid_pts)
        real_field.p[:] = xp.asarray(original)

        # Roundtrip
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[:] *= engine.normalisation

        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        assert_allclose(result, original, atol=1e-14)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTDCComponent:
    """Test DC (zero frequency) component handling."""

    def test_constant_field_dc_component(self, comm, device):
        """Test that constant field has only DC component."""
        skip_if_gpu_unavailable(device)

        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        # Constant field - scalar .p has shape (nx, ny), no component dimension
        constant_value = 5.0
        real_field.p[...] = constant_value

        engine.fft(real_field, fourier_field)

        # DC component should be at (0,0) = constant_value * total_points
        expected_dc = constant_value * np.prod(nb_grid_pts)

        # Get result on CPU for comparison - scalar .p has no component dim
        fourier_p = fourier_field.p
        if device == "gpu":
            fourier_p = fourier_p.get()  # CuPy to numpy

        # Check if this rank has the DC component
        if (
            engine.fourier_subdomain_locations[0] == 0
            and engine.fourier_subdomain_locations[1] == 0
        ):
            assert abs(fourier_p[0, 0].real - expected_dc) < 1e-10
            assert abs(fourier_p[0, 0].imag) < 1e-10

        # All other components should be zero (globally)
        local_non_dc_sum = 0.0
        for i in range(engine.nb_fourier_subdomain_grid_pts[0]):
            for j in range(engine.nb_fourier_subdomain_grid_pts[1]):
                gi = engine.fourier_subdomain_locations[0] + i
                gj = engine.fourier_subdomain_locations[1] + j
                if gi != 0 or gj != 0:
                    local_non_dc_sum += abs(fourier_p[i, j])

        global_non_dc_sum = comm.sum(local_non_dc_sum)
        assert global_non_dc_sum < 1e-10


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTProcessGrid:
    """Test process grid properties."""

    def test_process_grid_matches_communicator_size(self, comm, device):
        """Test that process grid size matches communicator size."""
        skip_if_gpu_unavailable(device)

        nb_grid_pts = [16 * max(1, comm.size), 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        p1, p2 = engine.process_grid
        assert p1 * p2 == comm.size

    def test_process_coords_unique(self, comm, device):
        """Test that each rank has unique process coordinates."""
        skip_if_gpu_unavailable(device)

        if comm.size == 1:
            pytest.skip("Need multiple processes for this test")

        nb_grid_pts = [16 * comm.size, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Gather all process coordinates
        local_coords = np.array(engine.process_coords, dtype=np.int32).reshape(1, -1)
        all_coords = comm.allgatherv(local_coords)

        if comm.rank == 0:
            # Check all coordinates are unique
            # allgatherv concatenates the (1, 2) rows to (comm.size, 2)
            all_coords = all_coords.reshape(comm.size, 2)
            coord_tuples = [tuple(row) for row in all_coords]
            coord_set = set(coord_tuples)
            assert len(coord_set) == comm.size


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTEdgeCases:
    """Test edge cases for MPI FFT."""

    def test_small_grid_large_process_count(self, comm, device):
        """Test behavior with grid smaller than optimal for process count."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        if comm.size > 4:
            pytest.skip("Test designed for <= 4 processes")

        # Small grid that may not divide evenly
        nb_grid_pts = [7, 5]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Should still work correctly
        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(42 + comm.rank)
        subdomain_shape = engine.nb_subdomain_grid_pts
        if np.prod(subdomain_shape) > 0:
            original = np.random.randn(*subdomain_shape)
            # Scalar field .p has shape matching subdomain, no component dimension
            real_field.p[...] = xp.asarray(original)

            engine.fft(real_field, fourier_field)
            engine.ifft(fourier_field, real_field)
            real_field.p[...] *= engine.normalisation

            # Compare - scalar .p has no component dim
            result = real_field.p
            if device == "gpu":
                result = result.get()  # CuPy to numpy
            assert_allclose(result, original, atol=1e-14)

    def test_non_power_of_two_grid(self, comm, device):
        """Test FFT with non-power-of-two grid sizes."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [17 * max(1, comm.size), 23]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real")
        fourier_field = engine.fourier_space_field("fourier")

        np.random.seed(42 + comm.rank)
        original = np.random.randn(*engine.nb_subdomain_grid_pts)
        # Scalar field .p has shape matching subdomain, no component dimension
        real_field.p[...] = xp.asarray(original)

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[...] *= engine.normalisation

        # Scalar .p has no component dim
        result = real_field.p
        if device == "gpu":
            result = result.get()  # CuPy to numpy
        assert_allclose(result, original, atol=1e-14)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTCollectionWrappers:
    """Test that FFT engine collection properties return wrapped collections."""

    def test_real_space_collection_is_wrapped(self, comm, device):
        """Test that real_space_collection returns a wrapped GlobalFieldCollection."""
        skip_if_gpu_unavailable(device)

        nb_grid_pts = [16, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        collection = engine.real_space_collection

        # Check that it's the wrapped type, not the raw C++ type
        assert isinstance(collection, GlobalFieldCollection)
        # Check that the wrapper has the expected attributes
        assert hasattr(collection, "_cpp")
        assert hasattr(collection, "nb_grid_pts")
        # Check that wrapper methods work
        field = collection.real_field("test_field")
        assert field is not None

    def test_fourier_space_collection_is_wrapped(self, comm, device):
        """
        Test that fourier_space_collection returns a wrapped
        GlobalFieldCollection.
        """
        skip_if_gpu_unavailable(device)

        nb_grid_pts = [16, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        collection = engine.fourier_space_collection

        # Check that it's the wrapped type, not the raw C++ type
        assert isinstance(collection, GlobalFieldCollection)
        # Check that the wrapper has the expected attributes
        assert hasattr(collection, "_cpp")
        assert hasattr(collection, "nb_grid_pts")
        # Check that wrapper methods work
        field = collection.complex_field("test_field")
        assert field is not None

    def test_collection_field_creation(self, comm, device):
        """Test that fields created via collection work correctly."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [16, 20]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        # Create fields via collection - use 1 component (nb_components=1)
        real_coll = engine.real_space_collection
        fourier_coll = engine.fourier_space_collection

        real_field = real_coll.real_field("real_via_coll", components=(1,))
        fourier_field = fourier_coll.complex_field("fourier_via_coll", components=(1,))

        # Fill real field with data
        np.random.seed(42 + comm.rank)
        original = np.random.randn(*engine.nb_subdomain_grid_pts)
        real_field.p[0, ...] = xp.asarray(original)

        # Perform FFT roundtrip
        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[0, ...] *= engine.normalisation

        # Check result
        result = real_field.p.squeeze()
        if device == "gpu":
            result = result.get()
        assert_allclose(result, original, atol=1e-14)


@pytest.mark.skipif(
    fft_nd_disabled(), reason="single precision needs the N-D backend path"
)
@pytest.mark.parametrize("device", get_test_devices())
class TestMPIFFTSinglePrecision:
    """Single-precision (float32 / complex64) MPI FFTs.

    Covers the multi-GPU single-precision path. fp32 transforms reach the GPU
    FFT backends (rocFFT, cuFFT) through the MPI pencil path (the 1D r2c/c2r/
    c2c primitives) and through the serial N-D path; a backend that implements
    only double precision raises "single-precision … not supported by this FFT
    backend" on either. These tests drive a real fp32 transform end to end and
    compare against a float64 numpy reference.

    The tolerance is scaled by the grid size: the float32 r2c relative error
    grows with the transform length, and the Fourier coefficients of unit-
    variance noise have magnitude O(sqrt(N)). A transpose that garbled
    components (a bug a roundtrip cannot see) would produce errors of order the
    signal itself, far above this tolerance.
    """

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [8, 10, 12],
            [8, 9, 11],  # odd 3D grid, uneven splits
        ],
    )
    @pytest.mark.parametrize("nb_components", [1, 3])
    def test_forward_vs_numpy(self, comm, device, nb_grid_pts, nb_components):
        """fp32 forward FFT against a float64 numpy reference, per component."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        components = () if nb_components == 1 else (nb_components,)
        real_field = engine.real_space_field(
            "real_sp", components, dtype=np.float32
        )
        fourier_field = engine.fourier_space_field(
            "fourier_sp", components, dtype=np.complex64
        )

        # The Fourier dtype must actually be single precision, else the engine
        # silently ran a double transform and the test would be vacuous.
        assert real_field.p.dtype == np.float32
        assert fourier_field.p.dtype == np.complex64

        np.random.seed(42)
        if nb_components == 1:
            global_input = np.random.randn(*nb_grid_pts).astype(np.float32)
            global_ref = np.fft.rfftn(global_input.astype(np.float64))
            subdomain_slices = make_subdomain_slices(
                engine.subdomain_locations, engine.nb_subdomain_grid_pts
            )
            real_field.p[...] = xp.asarray(global_input[subdomain_slices])
        else:
            global_input = np.random.randn(nb_components, *nb_grid_pts).astype(
                np.float32
            )
            global_ref = np.array(
                [
                    np.fft.rfftn(global_input[c].astype(np.float64))
                    for c in range(nb_components)
                ]
            )
            subdomain_slices = make_subdomain_slices(
                engine.subdomain_locations, engine.nb_subdomain_grid_pts
            )
            real_field.p[...] = xp.asarray(
                global_input[(slice(None),) + subdomain_slices]
            )

        engine.fft(real_field, fourier_field)

        fourier_slices = make_fourier_slices(
            engine.fourier_subdomain_locations,
            engine.nb_fourier_subdomain_grid_pts,
        )
        if nb_components == 1:
            expected_local = global_ref[fourier_slices]
        else:
            expected_local = global_ref[(slice(None),) + fourier_slices]

        result = fourier_field.p
        if device == "gpu":
            result = result.get()
        tol = 1e-4 * np.prod(nb_grid_pts)
        assert_allclose(result, expected_local, atol=tol, rtol=1e-3)

    @pytest.mark.parametrize(
        "nb_grid_pts",
        [
            [16, 20],
            [8, 10, 12],
        ],
    )
    def test_roundtrip(self, comm, device, nb_grid_pts):
        """fp32 ifft(fft(x)) * normalisation == x across the MPI pencil path."""
        skip_if_gpu_unavailable(device)
        xp = get_array_module(device)

        nb_grid_pts = [n * max(1, comm.size) for n in nb_grid_pts]
        dev = get_device_for_rank(device, comm)
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        real_field = engine.real_space_field("real_sp", dtype=np.float32)
        fourier_field = engine.fourier_space_field(
            "fourier_sp", dtype=np.complex64
        )

        np.random.seed(42 + comm.rank)
        original = np.random.randn(*engine.nb_subdomain_grid_pts).astype(
            np.float32
        )
        real_field.p[...] = xp.asarray(original)

        engine.fft(real_field, fourier_field)
        engine.ifft(fourier_field, real_field)
        real_field.p[...] *= engine.normalisation

        result = real_field.p
        if device == "gpu":
            result = result.get()
        assert result.dtype == np.float32
        assert_allclose(result, original, atol=1e-5)


@pytest.mark.parametrize("device", get_test_devices())
class TestMPIEmptySubdomainKernels:
    """Per-pixel fused kernels must tolerate empty (zero-pixel) MPI subdomains.

    With more ranks than grid planes along the decomposed axis, the pencil
    decomposition leaves some ranks owning no local pixels. The fused kernels
    have to be a no-op on those ranks rather than erroring, otherwise the empty
    ranks die and the ranks that do own data deadlock in the next collective.
    """

    def test_cross_on_empty_fourier_subdomain(self, comm, device):
        """``linalg.cross`` must be a no-op, not raise, on a rank with no pixels.

        This is the pseudo-spectral ``cross(ik, u)`` call on the Fourier-space
        velocity. On an empty subdomain the three fields share a null data
        buffer, so ``cross``'s output-aliasing guard ("output must be a field
        distinct from both inputs") must not fire on CPU, and the GPU kernel
        launch must be skipped rather than attempted. An empty rank that
        raises here dies while the ranks that own data hang in the following
        collective.

        The engine decomposes Fourier space along its first axis, so a first
        grid axis of 1 gives a Fourier extent of ``1 // 2 + 1 == 1`` there:
        every pixel lands on rank 0 and all other ranks get an empty Fourier
        subdomain. Fourier fields are complex, exactly as in the solver.
        """
        skip_if_gpu_unavailable(device)
        if comm.size < 2:
            pytest.skip("needs >= 2 ranks to produce an empty subdomain")
        xp = get_array_module(device)
        dev = get_device_for_rank(device, comm)

        # The half-complex last axis has one mode and is what the ranks
        # share in Fourier space -> empties
        nb_grid_pts = [4 * comm.size, 1]
        engine = FFTEngine(nb_grid_pts, comm, device=dev)

        a = engine.fourier_space_field("a", components=(3,))
        b = engine.fourier_space_field("b", components=(3,))
        out = engine.fourier_space_field("out", components=(3,))

        # Distinct complex per-component data; empty ranks fill a zero-size
        # array (a no-op), non-empty ranks get reproducible values. Component
        # axis is first.
        idx = np.arange(a.p.size, dtype=float)
        a_val = (idx + 1j * (idx + 1)).reshape(a.p.shape)
        b_val = (idx + 0.5 - 1j * (idx + 2)).reshape(b.p.shape)
        a.p[...] = xp.asarray(a_val)
        b.p[...] = xp.asarray(b_val)

        # Guard against the decomposition silently making this test vacuous: at
        # least one rank must have an empty Fourier subdomain. This collective
        # runs *before* cross() so that, on a buggy build where cross() raises
        # on the empty ranks, the failure is immediate rather than a deadlock.
        local = int(np.prod(engine.nb_fourier_subdomain_grid_pts))
        assert comm.sum(1 if local == 0 else 0) >= 1

        # The regression: this call must not raise on the empty ranks.
        linalg.cross(a, b, out)

        # Where there is data, the result is the per-pixel cross product.
        result = out.p
        if device == "gpu":
            result = result.get()
        assert_allclose(result, np.cross(a_val, b_val, axis=0), atol=1e-13)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
