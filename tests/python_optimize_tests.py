"""
Tests for the linalg kernels of a box-constrained minimiser (norm_inf,
axpy_clip, mask_bound_active). The minimisers of muGrid.Optimize have test
files of their own.
"""

import numpy as np
import pytest
from conftest import (
    create_device,
    get_array_module,
    get_test_devices,
    skip_if_gpu_unavailable,
)

import muGrid
from muGrid import Communicator, GlobalFieldCollection, linalg

serial_only = pytest.mark.skipif(
    Communicator().size > 1, reason="Test only works in serial"
)


def to_host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------


class KernelSetup:
    """Fields with ghost layers, filled with random numbers everywhere --
    the ghosts too, with large values that a reduction must not see."""

    def __init__(self, comm, device, dtype, nb_components=2):
        self.xp = get_array_module(device)
        self.dtype = dtype
        self.decomposition = muGrid.CartesianDecomposition(
            comm, (8, 6), nb_ghosts_left=(1, 2), nb_ghosts_right=(2, 1),
            device=create_device(device))
        self.nb_components = nb_components
        self.rng = np.random.default_rng(comm.rank)

    def field(self, name, low=-1.0, high=1.0):
        field = self.decomposition.real_field(
            name, (self.nb_components,), dtype=self.dtype)
        field.sg[...] = 1e6                       # ghosts (and interior)
        field.s[...] = self.xp.asarray(
            self.rng.uniform(low, high, field.s.shape), dtype=self.dtype)
        return field


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_norm_inf_ignores_ghosts(comm, device, dtype):
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    x = setup.field("x")
    expected = float(abs(to_host(x.s)).max())
    assert linalg.norm_inf(x) == expected
    # a negative entry of largest magnitude
    x.s[0, 0, 1, 1] = -7.5
    assert linalg.norm_inf(x) == 7.5


@pytest.mark.parametrize("device", get_test_devices())
def test_norm_inf_without_ghosts(device):
    skip_if_gpu_unavailable(device)
    kwargs = {} if device == "cpu" else {"device": create_device(device)}
    fc = GlobalFieldCollection((5, 7), **kwargs)
    x = fc.real_field("x", (3,))
    xp = get_array_module(device)
    values = np.random.default_rng(0).standard_normal(x.s.shape)
    x.s[...] = xp.asarray(values)
    assert linalg.norm_inf(x) == abs(values).max()
    x.set_zero()
    assert linalg.norm_inf(x) == 0.0


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("bounds", ["scalars", "fields"])
def test_axpy_clip(comm, device, dtype, bounds):
    """out = clip(x + alpha d), with scalar bounds and with bound fields"""
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    x, d, out = setup.field("x"), setup.field("d"), setup.field("out")
    if bounds == "scalars":
        lower, upper = -0.3, 0.4
        lower_values, upper_values = lower, upper
    else:
        lower = setup.field("lower", -0.8, -0.1)
        upper = setup.field("upper", 0.1, 0.8)
        lower_values, upper_values = to_host(lower.s), to_host(upper.s)
    alpha = 0.7
    expected = np.clip(
        to_host(x.s) + dtype(alpha) * to_host(d.s), lower_values, upper_values)
    linalg.axpy_clip(alpha, d, x, lower, upper, out)
    # the kernel may fuse the multiplication and the addition, which
    # changes the last bits of a sum of order one
    np.testing.assert_allclose(to_host(out.s), expected,
                               rtol=0, atol=4 * np.finfo(dtype).eps)
    # the bounds themselves are met exactly, in the precision of the field
    assert to_host(out.s).min() >= np.min(np.asarray(lower_values, dtype))
    assert to_host(out.s).max() <= np.max(np.asarray(upper_values, dtype))
    # in place, on x
    linalg.axpy_clip(alpha, d, x, lower, upper, x)
    np.testing.assert_array_equal(to_host(x.s), to_host(out.s))


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("bounds", ["scalars", "fields"])
def test_mask_bound_active(comm, device, dtype, bounds):
    """out = v on the free variables, 0 where x sits on a bound and the
    gradient pushes it out of the box"""
    skip_if_gpu_unavailable(device)
    setup = KernelSetup(comm, device, dtype)
    xp = setup.xp
    x, g = setup.field("x", -0.5, 1.5), setup.field("g")
    v, out = setup.field("v"), setup.field("out")
    if bounds == "scalars":
        lower, upper = 0.0, 1.0
        lower_values = np.zeros(x.s.shape, dtype)
        upper_values = np.ones(x.s.shape, dtype)
    else:
        lower = setup.field("lower", -0.2, 0.2)
        upper = setup.field("upper", 0.8, 1.2)
        lower_values, upper_values = to_host(lower.s), to_host(upper.s)
    # put about half of the variables onto their bounds
    x.s[...] = xp.asarray(
        np.clip(to_host(x.s), lower_values, upper_values))
    x_values, g_values = to_host(x.s), to_host(g.s)
    active = ((x_values <= lower_values) & (g_values >= 0)) | (
        (x_values >= upper_values) & (g_values <= 0))
    assert 0 < active.sum() < active.size
    expected = np.where(active, 0, to_host(v.s))

    linalg.mask_bound_active(g, x, lower, upper, v, out)
    np.testing.assert_array_equal(to_host(out.s), expected)
    # in place, on v
    linalg.mask_bound_active(g, x, lower, upper, v, v)
    np.testing.assert_array_equal(to_host(v.s), expected)


def test_infinite_bounds_leave_everything_free():
    fc = GlobalFieldCollection((16,))
    x, g, out = (fc.real_field(name) for name in "xgo")
    x.s[...] = np.linspace(-5, 5, 16)
    g.s[...] = 1.0
    linalg.mask_bound_active(g, x, -np.inf, np.inf, g, out)
    np.testing.assert_array_equal(out.s, g.s)
    linalg.axpy_clip(2.0, g, x, -np.inf, np.inf, out)
    np.testing.assert_array_equal(out.s, x.s + 2.0)


def test_kernels_reject_fields_of_another_collection():
    a = GlobalFieldCollection((8,)).real_field("a")
    b = GlobalFieldCollection((8,)).real_field("b")
    with pytest.raises(RuntimeError, match="same collection"):
        linalg.axpy_clip(1.0, a, b, 0.0, 1.0, b)
    with pytest.raises(RuntimeError, match="same collection"):
        linalg.mask_bound_active(a, b, 0.0, 1.0, b, b)
