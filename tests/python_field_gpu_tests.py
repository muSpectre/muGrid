#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_field_gpu_tests.py

@author  Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>

@date    09 Dec 2024

@brief   Test GPU field functionality (CUDA/ROCm)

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

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import muGrid
from muGrid.Parallel import _MPI_LAUNCHER_SIZE_VARS

# Try to import CuPy for GPU tests
try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


# Use compile-time feature flag for GPU availability
GPU_AVAILABLE = muGrid.has_gpu


class HostFieldDeviceInfoTests(unittest.TestCase):
    """Test device introspection for host fields."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        self.fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)

    def test_host_field_device_property(self):
        """Test that host fields report 'cpu' as device."""
        field_cpp = self.fc.register_real_field("test", 3)
        self.assertEqual(field_cpp.device, "cpu")

    def test_host_field_is_on_gpu(self):
        """Test that host fields report is_on_gpu = False."""
        field_cpp = self.fc.register_real_field("test", 3)
        self.assertFalse(field_cpp.is_on_gpu)

    def test_host_field_dlpack_device(self):
        """Test that host fields report correct DLPack device tuple."""
        field_cpp = self.fc.register_real_field("test", 3)
        device_type, device_id = field_cpp.__dlpack_device__()
        # kDLCPU = 1
        self.assertEqual(device_type, 1)
        self.assertEqual(device_id, 0)

    def test_wrapped_field_device_properties(self):
        """Test device properties through Python Field wrapper."""
        field = self.fc.real_field("wrapped_test", (3,))
        self.assertEqual(field.device, "cpu")
        self.assertFalse(field.is_on_gpu)

    def test_host_collection_is_on_device(self):
        """Test that host collection reports is_on_device = False."""
        self.assertFalse(self.fc.is_on_device)

    def test_host_collection_device(self):
        """Test that host collection reports CPU device."""
        self.assertTrue(self.fc.device.is_host)


class HostFieldAccessTests(unittest.TestCase):
    """Test host field memory access."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        self.fc = muGrid.GlobalFieldCollection(self.nb_grid_pts)

    def test_host_field_returns_numpy(self):
        """Test that host field accessors return numpy arrays."""
        field = self.fc.real_field("numpy_test", (3,))
        arr = field.s
        self.assertIsInstance(arr, np.ndarray)

    def test_all_field_types_host(self):
        """Test all field types with host memory space."""
        real_f = self.fc.real_field("real_host")
        int_f = self.fc.int_field("int_host")
        uint_f = self.fc.uint_field("uint_host")
        complex_f = self.fc.complex_field("complex_host")

        for f in [real_f, int_f, uint_f, complex_f]:
            self.assertFalse(f.is_on_gpu)
            self.assertEqual(f.device, "cpu")


@unittest.skipUnless(GPU_AVAILABLE, "GPU backend not available")
class DeviceCollectionTests(unittest.TestCase):
    """Test device collection creation (requires GPU backend)."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        # Create a device collection
        self.fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts,
            device=muGrid.Device.gpu()
        )

    def test_device_collection_is_on_device(self):
        """Test that device collection reports is_on_device = True."""
        self.assertTrue(self.fc.is_on_device)

    def test_device_collection_device(self):
        """Test that device collection reports CUDA/ROCm device."""
        self.assertTrue(self.fc.device.is_device)

    def test_device_field_is_on_gpu(self):
        """Test that fields in device collection report is_on_gpu = True."""
        field = self.fc.register_real_field("device_test", 3)
        self.assertTrue(field.is_on_gpu)

    def test_device_field_device_property(self):
        """Test that device fields report correct device string."""
        field = self.fc.register_real_field("device_test", 3)
        # Should be "cuda:0" or "rocm:0"
        device = field.device
        self.assertTrue(device.startswith("cuda:") or device.startswith("rocm:"))

    def test_device_field_dlpack_device(self):
        """Test that device fields report correct DLPack device tuple."""
        field = self.fc.register_real_field("device_test", 3)
        device_type, device_id = field.__dlpack_device__()
        # kDLCUDA = 2, kDLROCm = 10
        self.assertIn(device_type, [2, 10])
        self.assertEqual(device_id, 0)

    def test_all_device_field_types(self):
        """Test creation of all device field types."""
        real_f = self.fc.register_real_field("real_device", 2)
        complex_f = self.fc.register_complex_field("complex_device", 2)
        int_f = self.fc.register_int_field("int_device", 2)
        uint_f = self.fc.register_uint_field("uint_device", 2)

        for f in [real_f, complex_f, int_f, uint_f]:
            self.assertTrue(f.is_on_gpu)

    def test_device_field_set_zero(self):
        """Test that set_zero works on device fields."""
        field = self.fc.register_real_field("zero_test", 3)
        # Should not raise
        field.set_zero()


@unittest.skipUnless(GPU_AVAILABLE, "GPU backend not available")
class DeviceFieldFactoryTests(unittest.TestCase):
    """Test device field creation via factory functions."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        # Create a device collection
        self.fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts,
            device=muGrid.Device.gpu()
        )

    def test_real_field_on_device_collection(self):
        """Test creating real field on device collection."""
        field = self.fc.real_field("device_real", (3,))
        self.assertTrue(field.is_on_gpu)

    def test_all_field_types_device(self):
        """Test all field factory functions on device collection."""
        real_f = self.fc.real_field("real_dev")
        int_f = self.fc.int_field("int_dev")
        uint_f = self.fc.uint_field("uint_dev")
        complex_f = self.fc.complex_field("complex_dev")

        for f in [real_f, int_f, uint_f, complex_f]:
            self.assertTrue(f.is_on_gpu)


@unittest.skipUnless(GPU_AVAILABLE and HAS_CUPY, "GPU backend or CuPy not available")
class CuPyIntegrationTests(unittest.TestCase):
    """Test CuPy integration for GPU fields."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        # Create a device collection
        self.fc = muGrid.GlobalFieldCollection(
            self.nb_grid_pts,
            device=muGrid.Device.gpu()
        )

    def test_device_field_returns_cupy_array(self):
        """Test that device field accessors return CuPy arrays."""
        field = self.fc.real_field("cupy_test", (3,))

        # Access should return CuPy array
        arr = field.s
        self.assertIsInstance(arr, cp.ndarray)

    def test_cupy_array_shape(self):
        """Test that CuPy array has correct shape."""
        field = self.fc.real_field("shape_test", (2, 3))

        arr = field.s
        # Shape should be (2, 3, 1) + nb_grid_pts for SubPt layout
        expected_shape = (2, 3, 1) + self.nb_grid_pts
        self.assertEqual(arr.shape, expected_shape)

    def test_cupy_array_writability(self):
        """Test that CuPy arrays from device fields are writable."""
        field = self.fc.real_field("write_test", (2,))

        arr = field.s
        # Fill with values
        arr[:] = 42.0

        # Read back
        cp.testing.assert_array_equal(arr, 42.0)

    def test_cupy_numpy_round_trip(self):
        """Test data transfer between CuPy (device) and NumPy (host)."""
        # Create host collection
        fc_host = muGrid.GlobalFieldCollection(self.nb_grid_pts)

        # Create both host and device fields
        host_field = fc_host.real_field("host", (2,))
        device_field = self.fc.real_field("device", (2,))

        # Initialize host field with test data
        test_data = np.random.rand(*host_field.s.shape).astype(np.float64)
        host_field.s[...] = test_data

        # Copy host to device via CuPy
        device_arr = device_field.s
        device_arr[...] = cp.asarray(host_field.s)

        # Read back from device to host
        result = cp.asnumpy(device_arr)

        # Should match
        np.testing.assert_allclose(result, test_data)

    def test_all_accessors_return_cupy(self):
        """Test that all field accessors (s, sg, p, pg) return CuPy arrays."""
        field = self.fc.real_field("accessor_test", (2,))

        # All accessors should return CuPy arrays
        self.assertIsInstance(field.s, cp.ndarray)
        self.assertIsInstance(field.sg, cp.ndarray)
        self.assertIsInstance(field.p, cp.ndarray)
        self.assertIsInstance(field.pg, cp.ndarray)


@unittest.skipUnless(GPU_AVAILABLE and HAS_CUPY, "GPU backend or CuPy not available")
class MixedHostDeviceTests(unittest.TestCase):
    """Test scenarios with both host and device collections."""

    def setUp(self):
        self.nb_grid_pts = (8, 8)
        # Create host collection
        self.fc_host = muGrid.GlobalFieldCollection(self.nb_grid_pts)
        # Create device collection
        self.fc_device = muGrid.GlobalFieldCollection(
            self.nb_grid_pts,
            device=muGrid.Device.gpu()
        )

    def test_host_and_device_collections(self):
        """Test that host and device collections can coexist."""
        host_field = self.fc_host.register_real_field("host", 2)
        device_field = self.fc_device.register_real_field("device", 2)

        self.assertFalse(host_field.is_on_gpu)
        self.assertTrue(device_field.is_on_gpu)

        # Both should be accessible via DLPack
        np.from_dlpack(host_field)
        cp.from_dlpack(device_field)

    def test_different_array_types(self):
        """Test that host returns numpy, device returns cupy."""
        host_field = self.fc_host.real_field("host")
        device_field = self.fc_device.real_field("device")

        host_arr = host_field.s
        device_arr = device_field.s

        self.assertIsInstance(host_arr, np.ndarray)
        self.assertIsInstance(device_arr, cp.ndarray)


@unittest.skipUnless(GPU_AVAILABLE and HAS_CUPY, "GPU backend or CuPy not available")
class CupyAllocatorTests(unittest.TestCase):
    """muGrid device allocations routed through cupy's memory pool."""

    def tearDown(self):
        muGrid.clear_device_allocator()

    def test_field_memory_from_cupy_pool(self):
        muGrid.use_cupy_allocator()
        # Drop garbage from earlier tests so the pool baseline is stable
        import gc

        gc.collect()
        pool = cp.get_default_memory_pool()
        used_before = pool.used_bytes()

        fc = muGrid.GlobalFieldCollection([16, 16], device=muGrid.Device.gpu())
        field = fc.real_field("pooled")
        # The field's buffer must have been drawn from cupy's pool
        self.assertGreaterEqual(
            pool.used_bytes() - used_before, 16 * 16 * 8
        )

        # The field is fully functional
        field.s[...] = 3.0
        self.assertAlmostEqual(float(cp.sum(field.s)), 3.0 * 16 * 16)

        # Destroying the collection returns the memory to the pool
        del field, fc
        gc.collect()
        self.assertEqual(pool.used_bytes(), used_before)

    def test_clear_keeps_live_fields_valid(self):
        # Clearing the allocator used to drop the cupy MemoryPointers backing
        # live fields, returning their blocks to the pool for reuse.
        import gc

        muGrid.use_cupy_allocator()
        gc.collect()
        pool = cp.get_default_memory_pool()
        used_before = pool.used_bytes()

        fc = muGrid.GlobalFieldCollection([16, 16], device=muGrid.Device.gpu())
        field = fc.real_field("survivor")
        field.s[...] = 2.0
        muGrid.clear_device_allocator()

        # The pool block is still held, so new cupy arrays cannot reuse it
        self.assertGreaterEqual(pool.used_bytes() - used_before, 16 * 16 * 8)
        clobber = cp.full(16 * 16, 7.0)
        self.assertAlmostEqual(float(cp.sum(field.s)), 2.0 * 16 * 16)

        # Freeing the field returns its block through the cleared allocator
        del clobber, field, fc
        gc.collect()
        self.assertEqual(pool.used_bytes(), used_before)

    def test_clear_restores_default_allocator(self):
        muGrid.use_cupy_allocator()
        pool = cp.get_default_memory_pool()
        muGrid.clear_device_allocator()

        used_before = pool.used_bytes()
        fc = muGrid.GlobalFieldCollection([8, 8], device=muGrid.Device.gpu())
        fc.real_field("unpooled")
        # Allocation no longer comes from the pool
        self.assertEqual(pool.used_bytes(), used_before)


# Writes a field, and reads into it, while a kernel that sets it still runs
PENDING_KERNEL_PROGRAM = """
import cupy as cp
import numpy as np
import muGrid

blocks = {}

def malloc(nb_bytes, device):
    block = cp.cuda.PinnedMemory(max(nb_bytes, 1))
    blocks[block.ptr] = block
    return block.ptr

def free(ptr, device):
    blocks.pop(ptr, None)

allocator = cp.cuda.PythonFunctionAllocator(malloc, free)
cp.cuda.set_allocator(allocator.malloc)
muGrid.use_cupy_allocator()

shape = (4, 5)
fc = muGrid.GlobalFieldCollection(shape, device=muGrid.Device.gpu())
field = fc.real_field("rho")
# Allocated here: freeing pinned memory would wait for the kernel
values = {value: cp.full(shape, float(value)) for value in (1, 2, 3)}
slow_fill = cp.ElementwiseKernel(
    "float64 x", "float64 y",
    "double a = x;"
    "for (int k = 0; k < 50000000; ++k) a = 0.5 * a + 0.5 * x;"
    "y = a;", "slow_fill")
stream = cp.cuda.get_current_stream()

def launch(value):
    slow_fill(values[value], field.s)
    assert not stream.done, "the kernel has finished already"

launch(1)  # compiles the kernel
stream.synchronize()

writer = muGrid.FileIONetCDF("pending.nc", muGrid.OpenMode.Overwrite)
writer.register_field_collection(fc)
assert writer.staging_buffer_size == 0, "the field is not accessed in place"
frame = writer.append_frame()
launch(2)
frame.write()
stream.synchronize()
writer.close()

host_fc = muGrid.GlobalFieldCollection(shape)
host_field = host_fc.real_field("rho")
reader = muGrid.FileIONetCDF("pending.nc", muGrid.OpenMode.Read)
reader.register_field_collection(host_fc)
reader.read(0)
reader.close()
assert np.all(host_field.s == 2), f"stale data in the file: {host_field.s}"

reader = muGrid.FileIONetCDF("pending.nc", muGrid.OpenMode.Read)
reader.register_field_collection(fc)
launch(3)
reader.read(0)
stream.synchronize()
reader.close()
assert np.all(field.s.get() == 2), f"the kernel overwrote the read: {field.s}"
print("done")
"""


@unittest.skipUnless(
    GPU_AVAILABLE and HAS_CUPY and muGrid.has_netcdf,
    "GPU backend, CuPy or NetCDF not available",
)
class DeviceFieldNetCDFTests(unittest.TestCase):
    """A device field round-trips through NetCDF whether its memory is plain
    or managed. On a unified-memory APU the two take different paths: managed
    memory, which the runtime reports host-readable, is written in place, and
    plain device memory is staged through the host."""

    def tearDown(self):
        muGrid.clear_device_allocator()
        cp.cuda.set_allocator(cp.get_default_memory_pool().malloc)

    def _round_trip(self, fname):
        import os

        # Under mpirun every rank runs this serial test: one file per process
        fname = f"{os.getpid()}_{fname}"
        nb_grid_pts = [4, 5]
        fc = muGrid.GlobalFieldCollection(nb_grid_pts, device=muGrid.Device.gpu())
        field = fc.real_field("rho")
        ref = cp.arange(np.prod(nb_grid_pts), dtype=float).reshape(nb_grid_pts)
        field.s[...] = ref
        if os.path.exists(fname):
            os.remove(fname)
        writer = muGrid.FileIONetCDF(fname, muGrid.OpenMode.Write)
        writer.register_field_collection(fc)
        writer.append_frame().write()
        writer.close()

        field.s[...] = 0.0
        reader = muGrid.FileIONetCDF(fname, muGrid.OpenMode.Read)
        reader.register_field_collection(fc)
        reader.read(0)
        reader.close()
        os.remove(fname)
        np.testing.assert_array_equal(cp.asnumpy(field.s).reshape(nb_grid_pts),
                                      cp.asnumpy(ref))

    def test_plain_device_memory(self):
        self._round_trip("python_device_field_plain.nc")

    def test_managed_memory(self):
        cp.cuda.set_allocator(cp.cuda.MemoryPool(cp.cuda.malloc_managed).malloc)
        muGrid.use_cupy_allocator()
        self._round_trip("python_device_field_managed.nc")

    def test_staging_buffer_without_ghosts(self):
        # Nothing to leave out: one copy of the field, not two
        fname = f"{os.getpid()}_python_device_field_staging.nc"
        fc = muGrid.GlobalFieldCollection([4, 5], device=muGrid.Device.gpu())
        field = fc.real_field("rho", (3,))
        if muGrid.Device.gpu().is_host_accessible:
            self.skipTest("the field is written in place")
        writer = muGrid.FileIONetCDF(fname, muGrid.OpenMode.Overwrite)
        writer.register_field_collection(fc)
        self.assertEqual(writer.staging_buffer_size, 3 * 4 * 5 * 8)
        writer.close()
        os.remove(fname)

    def test_ghosts_and_reordered_pixels(self):
        """The whole buffer of the field is copied to the host, and the block
        of the file is packed from it or unpacked into it there"""
        comm = (muGrid.Communicator.world() if muGrid.has_mpi
                else muGrid.Communicator())
        gpu = muGrid.Device.gpu()
        fname = f"python_device_field_packed_np{comm.size}.nc"
        nb_grid_pts = (8, 5, 4)
        decomposition = muGrid.CartesianDecomposition(
            comm, nb_grid_pts, [comm.size, 1, 1], [1] * 3, [1] * 3,
            device=gpu, nb_sub_pts={"quad": 2})
        field = decomposition.real_field("f", (3,), "quad")
        icoords = decomposition.icoords
        pixels = np.ravel_multi_index(
            icoords.get() if hasattr(icoords, "get") else np.asarray(icoords),
            nb_grid_pts)

        def values(where, frame):
            return np.stack([[where + 1000.0 * (2 * c + q) + 1e5 * frame
                              for q in range(2)] for c in range(3)])

        def make_local(step):
            local = muGrid.LocalFieldCollection(3, "part", {"quad": 2},
                                                device=gpu)
            chosen = np.flatnonzero(pixels.reshape(-1) % 3 == 0)[::step]
            for pixel in chosen:
                local.add_pixel(int(pixel))
            local.initialise()
            return (local, local.real_field("l", (3,), "quad"),
                    pixels.reshape(-1)[chosen])

        local, local_field, where = make_local(1)
        writer = muGrid.FileIONetCDF(fname, "overwrite", comm)
        writer.register_field_collection(decomposition)
        if not gpu.is_host_accessible:
            # the field with its ghosts, and the block of the file
            self.assertEqual(
                writer.staging_buffer_size,
                8 * 3 * 2 * (np.prod(field.sg.shape[2:]) + pixels.size))
        writer.register_field_collection(local)
        for frame in range(2):
            field.sg[...] = -1.0
            field.s[...] = cp.asarray(values(pixels, frame))
            local_field.s[...] = cp.asarray(values(where, frame))
            writer.append_frame().write()
        writer.close()

        for step in (1, -1):
            local, local_field, where = make_local(step)
            reader = muGrid.FileIONetCDF(fname, "read", comm)
            reader.register_field_collection(decomposition)
            reader.register_field_collection(local)
            for frame in (1, 0):
                field.sg[...] = -7.0
                local_field.s[...] = -7.0
                reader.read(frame)
                np.testing.assert_array_equal(cp.asnumpy(field.s),
                                              values(pixels, frame))
                # the ghosts are as they were
                self.assertEqual(int((field.sg == -7.0).sum()),
                                 field.sg.size - field.s.size)
                np.testing.assert_array_equal(cp.asnumpy(local_field.s),
                                              values(where, frame))
            reader.close()
        comm.barrier()
        if comm.rank == 0:
            os.remove(fname)

    @unittest.skipIf(
        any(var in os.environ for var in _MPI_LAUNCHER_SIZE_VARS),
        "a child process would join the MPI launcher's job",
    )
    def test_in_place_access_waits_for_kernels(self):
        """A field that the host can access is written and read in place, which
        must wait for the kernels that still use it. Pinned host memory stands
        in for unified memory. This needs its own process, since the answer to
        MUGRID_UNIFIED_MEMORY is cached per device."""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", PENDING_KERNEL_PROGRAM],
                capture_output=True, text=True, timeout=120, cwd=directory,
                env=dict(os.environ, MUGRID_UNIFIED_MEMORY="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.splitlines()[-1:], ["done"])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(GPU_AVAILABLE, "GPU backend not available")
class PixelLayoutPortabilityTests(unittest.TestCase):
    """The pixel layout (.p) folds sub-points into the last component axis.
    Host and device fields have the same layout, so they agree: the folded
    axis runs sub-point fastest on both."""

    def _fields(self, components, nb_quad):
        out = []
        for kw in ({}, {"device": muGrid.Device.gpu()}):
            fc = muGrid.GlobalFieldCollection(
                (3, 2), sub_pts={"quad": nb_quad}, **kw)
            out.append(fc.real_field("f", components, "quad"))
        host, device = out
        values = np.arange(np.prod(host.s.shape), dtype=float).reshape(
            host.s.shape)
        host.s[...] = values
        device.s[...] = cp.asarray(values)
        return host, device

    def test_s_layout_agrees(self):
        host, device = self._fields((2,), 3)
        np.testing.assert_array_equal(host.s, cp.asnumpy(device.s))

    def test_pixel_layout_counts_the_sub_points_fastest(self):
        host, device = self._fields((2,), 3)
        np.testing.assert_array_equal(host.p, cp.asnumpy(device.p))
        np.testing.assert_array_equal(host.pg, cp.asnumpy(device.pg))
        for c in range(2):
            for s in range(3):
                np.testing.assert_array_equal(
                    host.p[c * 3 + s], host.s[c, s])
                np.testing.assert_array_equal(
                    cp.asnumpy(device.p[c * 3 + s]),
                    cp.asnumpy(device.s[c, s]))

    def test_pixel_layout_agrees_for_other_shapes(self):
        for components, nb_quad in (((1,), 3), ((), 4), ((3,), 1),
                                    ((2, 3), 2)):
            host, device = self._fields(components, nb_quad)
            np.testing.assert_array_equal(host.p, cp.asnumpy(device.p))
