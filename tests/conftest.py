"""
Pytest configuration and shared fixtures for muGrid tests.

This module provides:
- Common fixtures (comm, gpu_device)
- GPU testing utilities (skip_if_gpu_unavailable, get_test_devices, create_device)
- CuPy availability checking
"""

import os

import pytest

import muGrid

# =============================================================================
# CuPy availability
# =============================================================================

try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False
    cp = None


# =============================================================================
# GPU testing utilities
# =============================================================================


def get_test_devices():
    """Return list of device strings for parametrized tests.

    Returns ["cpu"] if GPU support is not compiled in, otherwise ["cpu", "gpu"].
    Use with @pytest.mark.parametrize("device", get_test_devices()).
    """
    devices = ["cpu"]
    if muGrid.has_gpu:
        devices.append("gpu")
    return devices


def create_device(device_str):
    """Create a Device object from string.

    Parameters
    ----------
    device_str : str
        Either "cpu" or "gpu".

    Returns
    -------
    Device or None
        None for CPU (uses default), Device.gpu() for GPU.
    """
    if device_str == "cpu":
        return None  # CPU uses default (no device argument)
    elif device_str == "gpu":
        return muGrid.Device.gpu()
    raise ValueError(f"Unknown device: {device_str}")


def skip_if_gpu_unavailable(device):
    """Skip a test if GPU is requested but not available.

    Call this at the start of parametrized tests that use the "device" parameter.
    Skips if:
    - device is "gpu" and no GPU hardware is available at runtime
    - device is "gpu" and CuPy is not installed (needed for GPU array access)

    Parameters
    ----------
    device : str
        The device string ("cpu" or "gpu").

    Example
    -------
    @pytest.mark.parametrize("device", get_test_devices())
    def test_something(device):
        skip_if_gpu_unavailable(device)
        # ... rest of test
    """
    if device == "gpu":
        if not muGrid.is_gpu_available():
            pytest.skip("No GPU device available at runtime")
        if not HAS_CUPY:
            pytest.skip("CuPy not available for GPU array access")


def fft_nd_disabled():
    """True when MUGRID_FFT_NO_ND=1 hides the host backend's N-D transforms.

    The FFT engine then runs its axis-by-axis paths (see
    ``PocketFFTAxisBackend``). Single-precision transforms are only
    implemented on top of the N-D entry point and raise in this mode, so
    their tests skip.
    """
    return os.environ.get("MUGRID_FFT_NO_ND", "") == "1"


def get_array_module(device):
    """Get the array module (numpy or cupy) for the given device.

    Parameters
    ----------
    device : str
        Either "cpu" or "gpu".

    Returns
    -------
    module
        numpy for CPU, cupy for GPU.
    """
    if device == "gpu":
        return cp
    import numpy as np

    return np


def assert_all_allclose(comm, actual, desired, **kwargs):
    """``numpy.testing.assert_allclose`` on every rank of `comm`, failing on
    all ranks if it fails on one: a rank that failed alone would leave the
    others waiting in the collective calls of the next test."""
    import numpy as np

    error = None
    try:
        np.testing.assert_allclose(actual, desired, **kwargs)
    except AssertionError as exc:
        error = exc
    if comm.sum(int(error is not None)) > 0:
        raise error if error is not None else AssertionError(
            "assert_allclose failed on another rank")


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def comm():
    """MPI_COMM_WORLD in an MPI build (starting MPI), else the serial
    communicator. No mpi4py needed."""
    if muGrid.has_mpi:
        return muGrid.Communicator.world()
    return muGrid.Communicator()


@pytest.fixture
def gpu_device():
    """Provide a GPU device, skipping if unavailable.

    Use this fixture when a test requires GPU hardware.
    """
    if not muGrid.is_gpu_available():
        pytest.skip("No GPU device available at runtime")
    if not HAS_CUPY:
        pytest.skip("CuPy not available for GPU array access")
    return muGrid.Device.gpu()
