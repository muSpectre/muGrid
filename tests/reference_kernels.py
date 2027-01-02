#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     reference_kernels.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    02 Jan 2027

@brief   what the kernels compute, written in NumPy from the formulas: slow,
         in double precision, and without anything in common with the kernels

Copyright © 2027 Lars Pastewka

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
"""

import itertools

import numpy as np

import muGrid


# --------------------------------------------------------------------------- #
# Nodes and their neighbours
# --------------------------------------------------------------------------- #


def offsets(dim, values=(0, 1)):
    """All offsets of a stencil, the last axis fastest"""
    return list(itertools.product(values, repeat=dim))


def inner(dim):
    """All nodes but the outermost layer"""
    return (Ellipsis, *[slice(1, -1)] * dim)


def at(array, offset):
    """The values at the nodes of `inner`, moved by an offset of up to one"""
    return array[(Ellipsis, *(slice(1 + s, n - 1 + s) for s, n in
                              zip(offset, array.shape[-len(offset):])))]


def updated(old, values, dim, alpha=None):
    """What an operator leaves: new values at the inner nodes, or `alpha`
    times those added, and everything else as it was"""
    new = old.astype(float)
    if alpha is None:
        new[inner(dim)] = values
    else:
        new[inner(dim)] += alpha * values
    return new


# --------------------------------------------------------------------------- #
# Stencils. Arrays are [component, (operator, quadrature point,) grid...]
# --------------------------------------------------------------------------- #


def laplace(x, scale, spacing):
    dim = len(spacing)
    x = x.astype(float)
    total = 0
    for axis, h in enumerate(spacing):
        step = np.eye(dim, dtype=int)[axis]
        total = total + scale / h ** 2 * (
            at(x, step) - 2 * at(x, 0 * step) + at(x, -step))
    return total


def stencil_apply(stencil, offset, x, old, alpha=None):
    """y[v, k, q](n) = sum_s B[k, q, s] x[v](n + offset + s), wherever all of
    the n + offset + s are in the buffer, ghosts or not; everything else stays
    as it was in `old`. With `alpha` that is added, times `alpha`."""
    dim = stencil.ndim - 2
    x, new = x.astype(float), old.astype(float)
    shape = stencil.shape[2:]
    first = [max(0, -o) for o in offset]
    last = [min(n, n - (o + w - 1)) for n, o, w in
            zip(x.shape[-dim:], offset, shape)]
    values = sum(
        np.einsum("kq,v...->vkq...", stencil[(Ellipsis, *s)],
                  x[(Ellipsis, *(slice(f + o + i, l + o + i) for f, l, o, i in
                                 zip(first, last, offset, s)))])
        for s in np.ndindex(shape))
    region = (Ellipsis, *map(slice, first, last))
    values = values.reshape(new[region].shape)
    new[region] = values if alpha is None else new[region] + alpha * values
    return new


def stencil_transpose(stencil, offset, y, weights):
    """x[v](n) = sum_s,k,q B[k, q, s] w[q] y[v, k, q](n - offset - s)"""
    return sum(np.einsum("kq,q,vkq...->v...", stencil[(Ellipsis, *s)],
                         weights, at(y.astype(float), -np.add(offset, s)))
               for s in np.ndindex(stencil.shape[2:]))


def half_offsets(dim):
    """Of each pair of opposite offsets the later one, the last axis fastest"""
    return [s for s in offsets(dim, (-1, 0, 1)) if s > (0,) * dim]


def variable_stencil(entries, x, dim):
    """A symmetric operator: of each pair of blocks A(n, m) and A(m, n) one is
    stored, and of the block A(n, n) the upper triangle"""
    nc = len(x)
    entries, x = entries.astype(float), x.astype(float)
    total = np.zeros_like(x[inner(dim)])
    grid = x.shape[1:]
    halves = half_offsets(dim)
    for k, s in enumerate(halves):
        block = entries[k * nc * nc:(k + 1) * nc * nc].reshape(nc, nc, *grid)
        back = tuple(-i for i in s)
        zero = (0,) * dim
        total += np.einsum("ij...,j...->i...", at(block, zero), at(x, s))
        total += np.einsum("ji...,j...->i...", at(block, back), at(x, back))
    triangle = entries[len(halves) * nc * nc:]
    for p, (i, j) in enumerate(
            itertools.combinations_with_replacement(range(nc), 2)):
        value = triangle[p][inner(dim)]
        total[i] += value * x[j][inner(dim)]
        if i != j:
            total[j] += value * x[i][inner(dim)]
    return total


# --------------------------------------------------------------------------- #
# Grid transfer, axis by axis
# --------------------------------------------------------------------------- #


def prolong(coarse, dim):
    """fine[2 c] = coarse[c], fine[2 c + 1] = (coarse[c] + coarse[c + 1]) / 2
    for the fine nodes that are no ghosts"""
    values = coarse.astype(float)
    for axis in range(-dim, 0):
        values = np.moveaxis(values, axis, 0)
        fine = np.empty((2 * (len(values) - 2), *values.shape[1:]))
        fine[::2] = values[1:-1]
        fine[1::2] = (values[1:-1] + values[2:]) / 2
        values = np.moveaxis(fine, 0, axis)
    return values


def restrict(fine, dim):
    """coarse[c] = fine[2 c] + (fine[2 c - 1] + fine[2 c + 1]) / 2"""
    values = fine.astype(float)
    for axis in range(-dim, 0):
        values = np.moveaxis(values, axis, 0)
        values = values[1:-1:2] + (values[:-2:2] + values[2::2]) / 2
        values = np.moveaxis(values, 0, axis)
    return values


# --------------------------------------------------------------------------- #
# Finite elements. The element matrices are assembled here from the gradients
# of the shape functions, not taken from the operators.
# --------------------------------------------------------------------------- #


class Element:
    """Gradients and weights of the quadrature points of one element; its
    nodes are those of `offsets`, its degrees of freedom node by node"""

    def __init__(self, dim, spacing, kind):
        op = muGrid.FEMGradientOperator(dim, list(spacing), kind)
        self.dim = dim
        self.spacing = np.array(spacing, dtype=float)
        self.nodes = offsets(dim)
        # [derivative, quadrature point, node]
        self.gradients = np.array(op.coefficients, dtype=float).reshape(
            dim, op.nb_quad_pts, len(self.nodes))
        self.weights = np.array(op.quadrature_weights, dtype=float)
        self.volume = np.prod(self.spacing)

    def matrices(self):
        """G and V: 2 mu G + lambda V is the stiffness of the element"""
        nb_nodes = len(self.nodes)
        shape = (nb_nodes * self.dim,) * 2
        # displacement gradient [quadrature point, i, j, node, component]
        grad = np.einsum("jqn,ic->qijnc", self.gradients, np.eye(self.dim))
        strain = (grad + grad.transpose(0, 2, 1, 3, 4)) / 2
        trace = np.einsum("qiinc->qnc", grad)
        shear = np.einsum("q,qijnc,qijmd->ncmd", self.weights, strain, strain)
        volumetric = np.einsum("q,qnc,qmd->ncmd", self.weights, trace, trace)
        return shear.reshape(shape), volumetric.reshape(shape)

    def gather(self, u):
        """Degrees of freedom [node * dim + component, cell...] of the cells
        between all nodes of the buffer"""
        cells = [n - 1 for n in u.shape[1:]]
        return np.concatenate([
            u[(slice(None), *(slice(o, o + n) for o, n in zip(node, cells)))]
            for node in self.nodes]).astype(float)

    def scatter(self, forces):
        """Sum over the cells around each of the inner nodes"""
        dim = self.dim
        total = np.zeros((dim, *(n + 1 for n in forces.shape[1:])))
        for k, node in enumerate(self.nodes):
            total[(slice(None), *(slice(o, o + n) for o, n in
                                  zip(node, forces.shape[1:])))] += forces[
                k * dim:(k + 1) * dim]
        return total[inner(dim)]

    def affine(self, strain):
        """Degrees of freedom of the displacement E x"""
        strain = np.reshape(strain, (self.dim, self.dim))
        return np.concatenate([strain @ (np.array(node) * self.spacing)
                               for node in self.nodes])


def cells(field, dim):
    """A value per pixel, for the cells between all nodes of the buffer"""
    return field.reshape(field.shape[-dim:])[(slice(None, -1),) * dim].astype(
        float)


def stiffness(element, u, lam, mu):
    shear, volumetric = element.matrices()
    strain = element.gather(u)
    return element.scatter(
        2 * cells(mu, element.dim) * np.tensordot(shear, strain, 1)
        + cells(lam, element.dim) * np.tensordot(volumetric, strain, 1))


def stiffness_of_vectors(element, shear, volumetric, lam, mu):
    """The same vector in each cell, times 2 mu, and one times lambda"""
    return element.scatter(
        2 * np.multiply.outer(shear, cells(mu, element.dim))
        + np.multiply.outer(volumetric, cells(lam, element.dim)))


def macro_rhs(element, lam, mu, strain):
    shear, volumetric = element.matrices()
    u = element.affine(strain)
    return stiffness_of_vectors(element, shear @ u, volumetric @ u, lam, mu)


def stiffness_diagonal(element, lam, mu):
    return stiffness_of_vectors(element, *map(np.diag, element.matrices()),
                                lam, mu)


def sensitivity(element, u, strain_u, v, strain_v):
    """u G v and u V v in each cell, of the total displacements"""
    def total(w, strain):
        fluctuation = element.gather(w)
        affine = element.affine(strain)
        return fluctuation + affine.reshape(-1, *[1] * element.dim)

    a, b = total(u, strain_u), total(v, strain_v)
    return [np.sum(a * np.tensordot(matrix, b, 1), axis=0)
            for matrix in element.matrices()]


def stress_integral(element, u, lam, mu, strain, owned):
    """Integral of the stress over the owned cells. A macroscopic strain that
    is not symmetric is used as it is."""
    dim = element.dim
    dofs = element.gather(u)
    dofs = dofs.reshape(len(element.nodes), dim, *dofs.shape[1:])[
        (Ellipsis, *owned)]
    lam, mu = cells(lam, dim)[owned], cells(mu, dim)[owned]
    mean = np.einsum("q,jqn->jn", element.weights,
                     element.gradients) / element.volume
    grad = np.einsum("jn,ni...->ij...", mean, dofs)
    total = (grad + np.swapaxes(grad, 0, 1)) / 2 + np.reshape(
        strain, (dim, dim, *[1] * dim))
    stress = 2 * mu * total + np.multiply.outer(
        np.eye(dim), lam * np.einsum("ii...->...", total))
    return element.volume * stress.reshape(dim * dim, -1).sum(axis=1)


def homogeneous(values, degree):
    """Complete homogeneous symmetric polynomial: the sum of all products of
    `degree` of the values, with repetition"""
    return sum(np.prod([values[i] for i in chosen], axis=0) for chosen in
               itertools.combinations_with_replacement(range(len(values)),
                                                       degree))


def nodal_moments(element, rho, simplices):
    """Integral of rho^k over each cell and its derivative with respect to
    each node, k = 2, 3, 4, at the inner nodes; rho is [grid...].

    Exactly: over a simplex of volume V with the values r_0 ... r_d at its
    corners the integral is V k! d! / (k + d)! h_k(r_0, ..., r_d). The square
    or cube has a Gauss rule of sufficient order."""
    dim = element.dim
    corners = element.gather(rho[np.newaxis].repeat(dim, axis=0))[::dim]
    moments, gradients = [], []
    for k in (2, 3, 4):
        moment = 0
        by_node = [np.zeros(corners.shape[1:]) for _ in element.nodes]
        if simplices:
            for q, weight in enumerate(element.weights):
                # a simplex has gradients of its own corners only
                mine = np.flatnonzero(
                    np.abs(element.gradients[:, q]).max(axis=0) > 0)
                assert len(mine) == dim + 1
                factor = weight / np.prod(
                    [(k + i) / i for i in range(1, dim + 1)])
                values = [corners[n] for n in mine]
                moment = moment + factor * homogeneous(values, k)
                for n in mine:
                    by_node[n] += factor * homogeneous(
                        values + [corners[n]], k - 1)
        else:
            points, weights = np.polynomial.legendre.leggauss(4)
            points, weights = (points + 1) / 2, weights / 2
            for point in itertools.product(range(4), repeat=dim):
                shape = [np.prod([points[p] if o else 1 - points[p]
                                  for p, o in zip(point, node)])
                         for node in element.nodes]
                weight = element.volume * np.prod(weights[list(point)])
                value = np.tensordot(shape, corners, 1)
                moment = moment + weight * value ** k
                for n, function in enumerate(shape):
                    by_node[n] += weight * k * function * value ** (k - 1)
        # the cell of a node is the one to its right
        moments.append(moment[(slice(1, None),) * dim])
        gradients.append(element.scatter(np.repeat(by_node, dim, axis=0))[0])
    return np.array(moments), np.array(gradients)


# --------------------------------------------------------------------------- #
# Operations on every mode of a Fourier field
# --------------------------------------------------------------------------- #


def block_thomas(rhs, head, exc, exc_index, upper, lower):
    """Forward and backward substitution with given inverses of the pivots.
    Returns (y, x)."""
    nz = len(rhs)
    inverse = head[np.minimum(np.arange(nz), len(head) - 1)].astype(complex)
    own = exc_index >= 0
    inverse[:, own] = exc[:, exc_index[own]]

    def times(matrix, vector):
        return np.einsum("mij,mj->mi", matrix.astype(complex), vector)

    y = rhs.astype(complex)
    for k in range(1, nz):
        y[k] -= times(lower, times(inverse[k - 1], y[k - 1]))
    x = y.copy()
    for k in reversed(range(nz)):
        x[k] = times(inverse[k],
                     y[k] - (times(upper, x[k + 1]) if k + 1 < nz else 0))
    return y, x


def green_symbol(field, stencil, tables, normalisation):
    """normalisation * K(q)^-1 v, zero at q = 0. The modes have the first
    axis fastest. Lengths cancel in the symbol of long waves: it is summed in
    extended precision."""
    dim = len(tables)
    q = np.array([axis.ravel(order="F") for axis in
                  np.meshgrid(*tables, indexing="ij")])
    symbol = np.zeros((q.shape[1], dim, dim), np.clongdouble)
    for offset in offsets(dim, (-1, 0, 1)):
        angle = 2 * np.longdouble(np.pi) * (np.array(offset) @ q)
        phase = np.cos(angle) - 1j * np.sin(angle)
        symbol += np.multiply.outer(
            phase, stencil[tuple(i + 1 for i in offset)])
    result = np.zeros(field.shape, complex)
    waves = np.any(q != 0, axis=0)
    result[:, waves] = normalisation * np.linalg.solve(
        symbol[waves].astype(complex),
        field.T[waves].astype(complex)[..., np.newaxis])[..., 0].T
    return result


def block_products(blocks, x):
    """blocks [i, j, mode] times x [j, mode]"""
    return np.einsum("ijm,jm->im", blocks.astype(complex), x)


def hermitian(diagonal, upper):
    """Blocks from their diagonal and their upper triangle, row by row"""
    n = len(diagonal)
    blocks = np.zeros((n, n, diagonal.shape[1]), complex)
    blocks[range(n), range(n)] = diagonal
    for p, (i, j) in enumerate(itertools.combinations(range(n), 2)):
        blocks[i, j], blocks[j, i] = upper[p], upper[p].conj()
    return blocks


def cyclic_reduction_step(dim, dinv, a, c, x, from_low, from_high):
    """x' = D^-1 x - A R(p - s) - C L(p + s)"""
    m = 2 * dim
    return (block_products(dinv.reshape(m, m, -1), x)
            - block_products(a.reshape(m, dim, -1), from_low)
            - block_products(c.reshape(m, dim, -1), from_high))
