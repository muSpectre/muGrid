"""
Operators reject fields whose number of values per pixel is not the one
their kernels address. Without these checks the kernels read and write such
fields with the wrong strides and, for a field with fewer values, past its
end.
"""

import pytest
from conftest import create_device, get_test_devices, skip_if_gpu_unavailable

import muGrid


def collection(grid, device, **kwargs):
    if device != "cpu":
        kwargs["device"] = create_device(device)
    return muGrid.GlobalFieldCollection(
        list(grid), nb_ghosts_left=[1] * len(grid),
        nb_ghosts_right=[1] * len(grid), **kwargs)


@pytest.mark.parametrize("device", get_test_devices())
def test_fem_gradient_rejects_another_number_of_quadrature_points(device):
    """The trilinear hexahedron has 8 quadrature points, its reduced variant
    one: neither accepts the gradient field of the other."""
    skip_if_gpu_unavailable(device)
    fc = collection((6, 5, 4), device)
    fc.set_nb_sub_pts("one", 1)
    fc.set_nb_sub_pts("eight", 8)
    u = fc.real_field("u")
    one = fc.real_field("one", (3,), "one")
    eight = fc.real_field("eight", (3,), "eight")
    full = muGrid.FEMGradientOperator(3, [1.0] * 3, muGrid.FEMElement.q1)
    reduced = muGrid.FEMGradientOperator(3, [1.0] * 3,
                                         muGrid.FEMElement.q1_reduced)
    full.apply(u, eight)
    reduced.apply(u, one)
    for operator, wrong in ((full, one), (reduced, eight)):
        with pytest.raises(RuntimeError, match="sub-point mismatch"):
            operator.apply(u, wrong)
        with pytest.raises(RuntimeError, match="sub-point mismatch"):
            operator.transpose(wrong, u)


@pytest.mark.parametrize("device", get_test_devices())
def test_fem_gradient_rejects_nodal_sub_points(device):
    skip_if_gpu_unavailable(device)
    fc = collection((6, 5), device)
    fc.set_nb_sub_pts("two", 2)
    operator = muGrid.FEMGradientOperator(2, [1.0, 1.0])
    fc.set_nb_sub_pts("quad", operator.nb_quad_pts)
    u = fc.real_field("u", (), "two")
    gradient = fc.real_field("gradient", (2,), "quad")
    with pytest.raises(RuntimeError, match="sub-point mismatch"):
        operator.apply(u, gradient)


@pytest.mark.parametrize("device", get_test_devices())
@pytest.mark.parametrize("dim", [2, 3])
def test_stiffness_rejects_fields_of_another_shape(device, dim):
    """Displacement, force and diagonal carry dim values per pixel, the
    material and sensitivity fields one."""
    skip_if_gpu_unavailable(device)
    fc = collection((6, 5, 4)[:dim], device)
    fc.set_nb_sub_pts("two", 2)
    operator = getattr(muGrid, f"IsotropicStiffnessOperator{dim}D")(
        [1.0] * dim)
    u, f = fc.real_field("u", (dim,)), fc.real_field("f", (dim,))
    lam, mu = fc.real_field("lam"), fc.real_field("mu")
    scalar = fc.real_field("scalar")
    two = fc.real_field("two", (dim,), "two")
    vector_material = fc.real_field("vector-material", (dim,))
    operator.apply(u, lam, mu, f)
    for arguments in ((scalar, lam, mu, f), (u, lam, mu, scalar),
                      (two, lam, mu, f), (u, vector_material, mu, f),
                      (u, lam, vector_material, f)):
        with pytest.raises(RuntimeError, match="per pixel"):
            operator.apply(*arguments)
    with pytest.raises(RuntimeError, match="per pixel"):
        operator.apply_uniform(scalar, 1.0, 1.0, f)
    with pytest.raises(RuntimeError, match="per pixel"):
        operator.apply_uniform(u, 1.0, 1.0, scalar)


@pytest.mark.parametrize("device", get_test_devices())
def test_nodal_moments_reject_sub_points(device):
    skip_if_gpu_unavailable(device)
    fc = collection((6, 5), device)
    fc.set_nb_sub_pts("two", 2)
    operator = muGrid.NodalMomentOperator2D([1.0, 1.0])
    rho = fc.real_field("rho")
    moments, gradients = fc.real_field("m", 3), fc.real_field("g", 3)
    operator.compute(rho, moments, gradients)
    with pytest.raises(RuntimeError, match="sub-point"):
        operator.compute(fc.real_field("rho2", (), "two"), moments, gradients)
    with pytest.raises(RuntimeError, match="sub-point"):
        operator.compute(rho, fc.real_field("m2", 3, "two"), gradients)


@pytest.mark.parametrize("nb_components", [1, 2])
def test_grid_transfer_rejects_structure_of_arrays_on_the_host(nb_components):
    """The host kernels address the degrees of freedom of a pixel next to
    each other. With one value per pixel the two layouts are the same."""
    AoS = muGrid.StorageOrder.ArrayOfStructures
    SoA = muGrid.StorageOrder.StructureOfArrays

    def soa_collection(grid):
        return muGrid.GlobalFieldCollection(list(grid), [], [], AoS, {}, SoA,
                                            [1, 1], [1, 1])

    coarse, fine = soa_collection((3, 5)), soa_collection((6, 10))
    c = coarse.real_field("c", (nb_components,))
    f = fine.real_field("f", (nb_components,))
    transfer = muGrid.GridTransfer2D()
    if nb_components == 1:
        transfer.prolong(c, f)
        transfer.restrict(f, c)
    else:
        with pytest.raises(RuntimeError, match="dof storage"):
            transfer.prolong(c, f)
        with pytest.raises(RuntimeError, match="dof storage"):
            transfer.restrict(f, c)
