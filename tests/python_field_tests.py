#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_field_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    18 Oct 2019

@brief   test field collections and fields

Copyright © 2018 Till Junge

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

import muGrid
from muGrid import wrap_field


class FieldCheck(unittest.TestCase):
    def setUp(self):
        self.nb_grid_pts = (10, 11, 21)

    def test_buffer_size_one_quad_pt(self):
        values = np.random.rand(*self.nb_grid_pts)

        nb_grid_pts2 = (4,) + self.nb_grid_pts
        values2 = np.random.rand(*nb_grid_pts2)

        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)

        # Scalar - wrap field to access p/s/pg/sg properties
        fs_cpp = fc.register_real_field("test-field-scalar")
        fs = wrap_field(fs_cpp)
        self.assertEqual(fs.p.shape, self.nb_grid_pts)
        self.assertEqual(fs.s.shape, (1,) + self.nb_grid_pts)

        # Single component
        f_cpp = fc.register_real_field("test-field", 1)
        f = wrap_field(f_cpp)
        self.assertEqual(f.p.shape, (1,) + self.nb_grid_pts)
        self.assertEqual(f.s.shape, (1, 1) + self.nb_grid_pts)

        # Four components
        f2_cpp = fc.register_real_field("test-field2", 4)
        f2 = wrap_field(f2_cpp)
        self.assertEqual(f2.p.shape, nb_grid_pts2)
        self.assertEqual(f2.s.shape, (4, 1) + self.nb_grid_pts)

        # Check that we get those fields back
        self.assertEqual(fc.get_field("test-field-scalar"), fs_cpp)
        self.assertEqual(fc.get_field("test-field"), f_cpp)
        self.assertEqual(fc.get_field("test-field2"), f2_cpp)

        # Check strides
        self.assertEqual(fs.stride(muGrid.Pixel), 1)
        self.assertEqual(f.stride(muGrid.Pixel), 1)
        self.assertEqual(f2.stride(muGrid.Pixel), 4)
        self.assertEqual(fs.stride(muGrid.SubPt), 1)
        self.assertEqual(f.stride(muGrid.SubPt), 1)
        self.assertEqual(f2.stride(muGrid.SubPt), 4)

        # Check subpoint-shaped convenience access (read) and data assignment
        self.assertEqual(fs.s.shape, (1,) + self.nb_grid_pts)
        fs.s[...] = values.reshape((1,) + self.nb_grid_pts)
        np.testing.assert_allclose(fs.s, values.reshape((1,) + self.nb_grid_pts))

        self.assertEqual(f.s.shape, (1, 1) + self.nb_grid_pts)
        f.s[...] = values.reshape((1, 1) + self.nb_grid_pts)
        np.testing.assert_allclose(f.s, values.reshape((1, 1) + self.nb_grid_pts))

        self.assertEqual(f2.s.shape, (4, 1) + self.nb_grid_pts)

        # Check pixel-shaped convenience access (read) and data assignment
        self.assertEqual(fs.p.shape, self.nb_grid_pts)
        fs.p[...] = values
        np.testing.assert_allclose(fs.p, values)

        self.assertEqual(f.p.shape, (1,) + self.nb_grid_pts)
        f.p[...] = values.reshape((1,) + self.nb_grid_pts)
        np.testing.assert_allclose(f.p, values.reshape((1,) + self.nb_grid_pts))

        self.assertEqual(f2.p.shape, nb_grid_pts2)
        f2.p[...] = values2
        np.testing.assert_allclose(f2.p, values2)

    def test_buffer_size_four_quad_pt(self):
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts, sub_pts={"quad": 4})
        # Single component
        f_cpp = fc.register_real_field("test-field", 1, "quad")
        f = wrap_field(f_cpp)
        self.assertEqual(f.p.shape, (4,) + self.nb_grid_pts)
        self.assertEqual(f.s.shape, (1, 4) + self.nb_grid_pts)
        # Four components
        f2_cpp = fc.register_real_field("test-field2", 3, "quad")
        f2 = wrap_field(f2_cpp)
        self.assertEqual(f2.p.shape, (3 * 4,) + self.nb_grid_pts)
        self.assertEqual(f2.s.shape, (3, 4) + self.nb_grid_pts)
        # Check that we get those fields back
        self.assertEqual(fc.get_field("test-field"), f_cpp)
        self.assertEqual(fc.get_field("test-field2"), f2_cpp)
        # Check strides
        self.assertEqual(f.stride(muGrid.Pixel), 4)
        self.assertEqual(f2.stride(muGrid.Pixel), 3 * 4)
        self.assertEqual(f.stride(muGrid.SubPt), 1)
        self.assertEqual(f2.stride(muGrid.SubPt), 3)

    def test_buffer_access(self):
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts, sub_pts={"quad": 4})
        # Single component
        f_cpp = fc.register_real_field("test-field", 1, "quad")
        f = wrap_field(f_cpp)

        # Access via DLPack - arrays from sg (full buffer)
        arr1 = f.sg  # SubPt layout with ghosts (full buffer)
        self.assertFalse(arr1.flags.owndata)
        # One block of pixels per sub-point, last grid axis fastest: the
        # buffer is one C-ordered array
        self.assertTrue(arr1[0, 0].flags.c_contiguous)
        self.assertEqual(arr1.strides[1], arr1[0, 0].nbytes)
        self.assertTrue(arr1.flags.c_contiguous)

        arr2 = f.p  # Pixel layout
        self.assertFalse(arr2.flags.owndata)
        self.assertTrue(arr2.flags.c_contiguous)

        arr1[0, 0, 2, 1, 0] = 10
        self.assertEqual(arr2[0, 2, 1, 0], 10)

        f2_cpp = fc.register_real_field("test-field-2", 3, "quad")
        # Different fields should have different data buffers
        self.assertTrue(
            np.from_dlpack(f_cpp).ctypes.data != np.from_dlpack(f2_cpp).ctypes.data
        )

    def test_structure_of_arrays(self):
        """One block of pixels per component, the components and the pixels
        counted with their last index fastest: a C-ordered array"""
        dims = (3, 4)
        fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts, self.nb_grid_pts, (0,) * len(self.nb_grid_pts), {}
        )
        f_cpp = fc.register_real_field("test-field", dims)
        a = np.from_dlpack(f_cpp)
        self.assertEqual(a.shape, dims + (1,) + tuple(self.nb_grid_pts))
        nb_pixels = int(np.prod(self.nb_grid_pts))
        pixel_strides = np.append(
            [1], np.cumprod(self.nb_grid_pts[::-1]))[-2::-1]
        strides = 8 * np.concatenate(
            [[dims[1] * nb_pixels, nb_pixels, nb_pixels], pixel_strides])
        self.assertEqual(a.strides, tuple(strides))
        self.assertTrue(a.flags.c_contiguous)

    def test_first_axis_fastest_pixels(self):
        """With the pixels counted with their first index fastest (given as
        strides) each block of pixels is Fortran-ordered"""
        dims = (3, 4)
        pixel_strides = np.append([1], np.cumprod(self.nb_grid_pts))[:-1]
        fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts,
            self.nb_grid_pts,
            [0] * len(self.nb_grid_pts),
            [int(n) for n in pixel_strides],
            {},
        )
        f_cpp = fc.register_real_field("test-field", dims)
        a = np.from_dlpack(f_cpp)
        self.assertFalse(a.flags.c_contiguous)
        for component in np.ndindex(*dims):
            self.assertTrue(a[component][0].flags.f_contiguous)
        self.assertEqual(a.shape, dims + (1,) + tuple(self.nb_grid_pts))

    def test_local_field_collection(self):
        lfc_name = "ArbitraryLocalFieldCollectionName"
        lfc_field_name = "MyLocalField"
        fc = muGrid.LocalFieldCollection(3, lfc_name)
        fc.add_pixel(1)  # add pixel with global_index = 1
        fc.initialise()
        field_cpp = fc.register_real_field(lfc_field_name, 1, "pixel")
        field_array = np.from_dlpack(field_cpp)
        field_array[:] = 5  # assigne value 5 to pixel 1

        self.assertEqual(fc.name, lfc_name)

    def test_accessors(self):
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)
        field_cpp = fc.register_real_field("test-field", 1, "pixel")
        field = wrap_field(field_cpp)
        # Without ghosts, p and pg should have the same shape
        # Similarly for s and sg
        assert field.p.shape == field.pg.shape
        assert field.s.shape == field.sg.shape

    def test_dlpack_writability(self):
        """Test that arrays obtained via DLPack are writable."""
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)
        field_cpp = fc.register_real_field("test-field", 1, "pixel")
        arr = np.from_dlpack(field_cpp)

        # Should be writable
        self.assertTrue(arr.flags.writeable)

        # Test actual write
        arr[0, 0, 0, 0, 0] = 42.0
        self.assertEqual(arr[0, 0, 0, 0, 0], 42.0)

    def test_field_wrapper_properties(self):
        """Test the Python Field wrapper properties."""
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)
        field_cpp = fc.register_real_field("test-field", 3, "pixel")
        field = wrap_field(field_cpp)

        # Check that wrapper provides all expected properties
        self.assertEqual(field.name, "test-field")
        self.assertEqual(field.nb_components, 3)

        # Check array access
        self.assertEqual(field.sg.shape, (3, 1) + self.nb_grid_pts)
        self.assertEqual(field.s.shape, (3, 1) + self.nb_grid_pts)
        self.assertEqual(field.pg.shape, (3,) + self.nb_grid_pts)
        self.assertEqual(field.p.shape, (3,) + self.nb_grid_pts)

    def test_pop_field_keeps_dlpack_export_alive(self):
        """Arrays exported via DLPack must survive pop_field.

        pop_field removes the field from the collection, but the buffer must
        stay alive as long as a DLPack consumer (e.g. a numpy array) still
        references it.
        """
        fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)
        field_cpp = fc.register_real_field("popped", 1, "pixel")
        arr = np.from_dlpack(field_cpp)
        arr[...] = 42.0
        del field_cpp

        fc.pop_field("popped")
        self.assertFalse(fc.field_exists("popped"))
        # The buffer must still be readable and writable through the array.
        self.assertTrue(np.all(arr == 42.0))
        arr[...] = 7.0
        self.assertTrue(np.all(arr == 7.0))

        # Popping a field with no outstanding references frees it right away
        # (no way to observe the free directly; this is a smoke test that the
        # immediate-release path does not crash).
        fc.register_real_field("transient", 1, "pixel")
        fc.pop_field("transient")
        self.assertFalse(fc.field_exists("transient"))

    def test_pixels_iterator_outlives_temporary(self):
        """Iterating pixels of an expression temporary must be safe: the
        iterator keeps the Pixels (and collection) alive."""
        it = iter(muGrid.GlobalFieldCollection(self.nb_grid_pts).pixels)
        coords = list(it)
        self.assertEqual(len(coords), np.prod(self.nb_grid_pts))

    def test_pixel_view_multicomponent_subpts(self):
        """Fields where both the last component count and the sub-point
        count exceed one: the pixel layout merges the two with the
        sub-points fastest, as a view."""
        fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts, sub_pts={"quad": 2}
        )
        field = wrap_field(fc.register_real_field("tensor", (3, 3), "quad"))
        sg = field.sg  # shape (3, 3, 2, *grid)
        values = np.random.default_rng(42).standard_normal(sg.shape)
        sg[...] = values
        np.testing.assert_array_equal(field.sg, values)
        self.assertTrue(np.shares_memory(field.pg, field.sg))
        self.assertEqual(field.pg.shape, (3, 6) + tuple(self.nb_grid_pts))
        for c in range(3):
            for s in range(2):
                np.testing.assert_array_equal(
                    field.pg[:, c * 2 + s], values[:, c, s])
                np.testing.assert_array_equal(
                    field.p[:, c * 2 + s], values[:, c, s])
        # A single last component: the pixel layout is a view, with the
        # sub-points counted fastest
        vector = wrap_field(fc.register_real_field("vec", (3, 1), "quad"))
        vector.sg[...] = np.random.default_rng(7).standard_normal(
            vector.sg.shape)
        self.assertTrue(np.shares_memory(vector.pg, vector.sg))
        self.assertEqual(vector.pg.shape, (3, 2) + tuple(self.nb_grid_pts))
        for s in range(2):
            np.testing.assert_array_equal(vector.pg[:, s], vector.sg[:, 0, s])
        vector.pg[...] = 0.0
        self.assertTrue(np.all(vector.sg == 0.0))

    def test_pixel_view_scalar_subpts(self):
        """Scalar fields with several sub-points: shape_pg and strides_p
        must be consistent (the folded sub-point axis needs a stride) and
        the accessor must be a view."""
        fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts, sub_pts={"quad": 2}
        )
        field = wrap_field(fc.register_real_field("scalar", (), "quad"))
        self.assertEqual(
            len(field._cpp.shape_pg), len(field._cpp.strides_p)
        )
        sg = field.sg  # shape (2, *grid)
        sg[...] = np.random.default_rng(3).standard_normal(sg.shape)
        pg = field.pg
        self.assertTrue(np.shares_memory(pg, sg))
        np.testing.assert_array_equal(pg, sg)


if __name__ == "__main__":
    unittest.main()
