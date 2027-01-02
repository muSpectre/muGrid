#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
@file     python_file_io_tests.py

@author  Richard Leute <richard.leute@imtek.uni-freiburg.de>

@date    11 Sep 2020

@brief   test the python bindings for the file I/O

Copyright © 2020 Till Junge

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

import numpy as np
import pytest

import muGrid

pytestmark = pytest.mark.skipif(
    not hasattr(muGrid, "OpenMode"), reason="muGrid was built without NetCDF")

try:
    import netCDF4
except ImportError:
    netCDF4 = None
try:
    import xarray
except ImportError:
    xarray = None

comm = muGrid.Communicator.world() if muGrid.has_mpi else muGrid.Communicator()
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@pytest.fixture
def path(request):
    """A file name that all processes share, removed before and after"""
    name = f"python_file_io_{request.node.name}_np{comm.size}.nc"

    def remove():
        comm.barrier()
        if comm.rank == 0 and os.path.exists(name):
            os.remove(name)
        comm.barrier()

    remove()
    yield name
    remove()


def make_grid(communicator=None, nb_grid_pts=(8, 5, 4), nb_ghosts=1):
    """A decomposed grid with ghosts, fields on it, and the index of every
    pixel in the domain, by which the fields are filled"""
    communicator = comm if communicator is None else communicator
    dim = len(nb_grid_pts)
    decomposition = muGrid.CartesianDecomposition(
        communicator, nb_grid_pts, [communicator.size] + [1] * (dim - 1),
        [nb_ghosts] * dim, [nb_ghosts] * dim, nb_sub_pts={"quad": 2})
    fc = decomposition.collection
    fields = {
        "strain": fc.real_field("strain", (dim, dim), "quad"),
        "stress": fc.real_field("stress", (6,)),
        "ids": fc.int_field("ids"),
    }
    index = np.ravel_multi_index(decomposition.icoords, nb_grid_pts)
    return decomposition, fields, index


def fill(fields, index, frame, ghosts=-1):
    """Every entry gets a value of its own; ghosts are marked"""
    for field in fields.values():
        field.sg[...] = ghosts
        for entry in np.ndindex(field.s.shape[:-index.ndim]):
            offset = int(np.ravel_multi_index(entry, field.s.shape[:-index.ndim])
                         ) if entry else 0
            field.s[entry] = index + 1000 * offset + 100000 * frame


def expected(fields, index, frame, ghosts=-1):
    copies = {}
    for name, field in fields.items():
        saved = np.array(field.sg)
        fill({name: field}, index, frame, ghosts)
        copies[name] = np.array(field.sg)
        field.sg[...] = saved
    return copies


def write_frames(name, communicator=None, nb_frames=2, **kwargs):
    decomposition, fields, index = make_grid(communicator)
    file = muGrid.FileIONetCDF(name, muGrid.OpenMode.Overwrite,
                               communicator or comm)
    file.register_field_collection(decomposition, **kwargs)
    for frame in range(nb_frames):
        fill(fields, index, frame)
        file.append_frame().write()
    return file, decomposition, fields, index


def test_fields_round_trip_without_their_ghosts(path):
    file, *_ = write_frames(path, nb_frames=3)
    assert len(file) == 3
    # ghosts go through one staging buffer: the largest field of this process
    decomposition, fields, index = make_grid()
    assert file.staging_buffer_size == 8 * 3 * 3 * 2 * index.size
    with pytest.raises(RuntimeError, match="does not exist"):
        file.write(3)
    with pytest.raises(RuntimeError, match="neither"):
        file.write(0, ["no such field"])
    file.close()
    assert not file.is_open

    with muGrid.FileIONetCDF(path, "read", comm) as file:
        file.register_field_collection(decomposition)
        assert len(file) == 3
        assert [frame.index for frame in file] == [0, 1, 2]
        for number, frame in enumerate(file):
            fill(fields, index, 50, ghosts=-3)
            frame.read()
            for name, values in expected(fields, index, number, -3).items():
                np.testing.assert_array_equal(fields[name].sg, values)
        # by index, from the end, and a selection
        fill(fields, index, 50, ghosts=-3)
        file[-1].read(["ids"])
        np.testing.assert_array_equal(
            fields["ids"].sg, expected(fields, index, 2, -3)["ids"])
        np.testing.assert_array_equal(
            fields["stress"].sg, expected(fields, index, 50, -3)["stress"])
        file.read(0, ["stress"])
        np.testing.assert_array_equal(
            fields["stress"].sg, expected(fields, index, 0, -3)["stress"])
        with pytest.raises(RuntimeError, match="reading only"):
            file.append_frame()
    assert not file.is_open
    with pytest.raises(RuntimeError, match="closed"):
        file.read(0)


def test_frames_are_appended(path):
    file, decomposition, fields, index = write_frames(path, nb_frames=1)
    file.close()
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Append, comm)
    file.register_field_collection(decomposition)
    assert len(file) == 1
    fill(fields, index, 1)
    file.append_frame().write()
    file.close()
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
    file.register_field_collection(decomposition, field_names=["ids"])
    assert len(file) == 2
    for frame in (1, 0):
        file.read(frame)
        np.testing.assert_array_equal(fields["ids"].s[0], index + 100000 * frame)


@pytest.mark.skipif(netCDF4 is None, reason="needs netCDF4")
def test_dimensions_are_named_and_shared(path):
    file, decomposition, fields, index = write_frames(
        path, component_names={"stress": ("voigt",)})
    file.register_coordinate(0, 0.5 * np.arange(8), units="m")
    stress = file.register_frame_variable("applied_strain", [3, 3], float)
    file.register_frame_variable("time", [], float)
    stress[...] = np.eye(3)
    file.append_frame().write(time=2.5)
    file.close()
    if comm.rank != 0:
        return
    with netCDF4.Dataset(path) as data:
        assert data.data_model == "NETCDF3_64BIT_DATA"
        assert {name: len(dimension)
                for name, dimension in data.dimensions.items()} == {
            "frame": 3, "x": 8, "y": 5, "z": 4, "i": 3, "j": 3, "quad": 2,
            "voigt": 6}
        assert data.dimensions["frame"].isunlimited()
        assert data["strain"].dimensions == (
            "frame", "i", "j", "quad", "x", "y", "z")
        assert data["stress"].dimensions == ("frame", "voigt", "x", "y", "z")
        assert data["ids"].dimensions == ("frame", "x", "y", "z")
        assert data["applied_strain"].dimensions == ("frame", "i", "j")
        assert data["time"].dimensions == ("frame",)
        assert data["x"].dimensions == ("x",)
        assert data["x"].units == "m"
        np.testing.assert_array_equal(data["x"][:], 0.5 * np.arange(8))
        np.testing.assert_array_equal(data["applied_strain"][2], np.eye(3))
        assert data["time"][2] == 2.5
        # the file holds what the fields hold, in their order
        all_index = np.arange(8 * 5 * 4).reshape(8, 5, 4)
        np.testing.assert_array_equal(data["ids"][1], all_index + 100000)
        np.testing.assert_array_equal(
            data["strain"][1, 2, 1, 1], all_index + 1000 * 15 + 100000)


def test_names_that_clash_are_refused(path):
    decomposition, fields, index = make_grid()
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    with pytest.raises(RuntimeError, match="names were given"):
        file.register_field_collection(
            decomposition, ["strain"], {"strain": ("a",)})
    with pytest.raises(RuntimeError, match="not among the fields"):
        file.register_field_collection(
            decomposition, ["strain"], {"stress": ("voigt",)})
    file.register_field_collection(decomposition, ["strain"])
    # "quad" has two entries, this axis six
    with pytest.raises(RuntimeError, match="shared by name"):
        file.register_field_collection(
            decomposition, ["stress"], {"stress": ("quad",)})
    # what fails leaves nothing behind
    file.register_field_collection(decomposition, ["stress"])
    with pytest.raises(RuntimeError, match="registered already"):
        file.register_field_collection(decomposition, ["strain"])
    with pytest.raises(RuntimeError, match="registered already"):
        file.register_frame_variable("strain", [], float)
    other = muGrid.GlobalFieldCollection((8, 5, 5))
    other.real_field("more")
    if comm.size == 1:
        with pytest.raises(RuntimeError, match="same grid"):
            file.register_field_collection(other)
    file.close()


def test_one_file_whatever_the_number_of_processes(path):
    """A file written by all processes holds what a file written by one
    process holds, for tools that know nothing of µGrid"""
    if netCDF4 is None:
        pytest.skip("needs netCDF4")
    alone = path.replace(".nc", "_alone.nc")
    write_frames(path)[0].close()
    if comm.rank == 0:
        write_frames(alone, muGrid.Communicator())[0].close()
    comm.barrier()
    if comm.rank != 0:
        return
    try:
        with netCDF4.Dataset(path) as a, netCDF4.Dataset(alone) as b:
            assert list(a.dimensions) == list(b.dimensions)
            assert list(a.variables) == list(b.variables)
            for name in a.variables:
                assert a[name].dimensions == b[name].dimensions
                assert a[name].dtype == b[name].dtype
                np.testing.assert_array_equal(a[name][:], b[name][:])
        if xarray is not None:
            with xarray.open_dataset(path) as a, \
                    xarray.open_dataset(alone) as b:
                assert a.drop_attrs().identical(b.drop_attrs())
                assert a.strain.dims == (
                    "frame", "i", "j", "quad", "x", "y", "z")
                assert a.strain.sel(frame=1, i=2, j=1, quad=1)[3, 2, 1] == \
                    (3 * 5 + 2) * 4 + 1 + 1000 * 15 + 100000
    finally:
        os.remove(alone)


def make_local(decomposition, index, reverse=False):
    """Every third pixel of the domain, with a field"""
    local = muGrid.LocalFieldCollection(3, "inclusion", {"quad": 2})
    pixels = [pixel for pixel in range(index.size)
              if index.reshape(-1)[pixel] % 3 == 0]
    for pixel in reversed(pixels) if reverse else pixels:
        local.add_pixel(pixel)
    local.initialise()
    plastic = local.real_field("plastic", (3,), "quad")
    return local, plastic, index.reshape(-1)[
        pixels[::-1] if reverse else pixels]


def local_values(plastic, where, frame):
    values = np.empty(plastic.s.shape)
    for c in range(3):
        for q in range(2):
            values[c, q] = where + 1000 * (2 * c + q) + 100000 * frame
    return values


def test_local_collections_are_gathered(path):
    decomposition, fields, index = make_grid()
    local, plastic, where = make_local(decomposition, index)
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    with pytest.raises(RuntimeError, match="global field collection"):
        file.register_field_collection(local)
    file.register_field_collection(decomposition, ["ids"])
    file.register_field_collection(local)
    for frame in range(2):
        plastic.s[...] = local_values(plastic, where, frame)
        file.append_frame().write(["plastic"])
    file.close()

    if netCDF4 is not None and comm.rank == 0:
        with netCDF4.Dataset(path) as data:
            # compression by gathering of the CF conventions
            assert data["plastic"].dimensions == (
                "frame", "i", "quad", "inclusion")
            assert data["inclusion"].dimensions == ("inclusion",)
            assert data["inclusion"].compress == "x y z"
            points = data["inclusion"][:]
            assert sorted(points) == list(range(0, 8 * 5 * 4, 3))
            np.testing.assert_array_equal(
                data["plastic"][1, 2, 1], points + 1000 * 5 + 100000)

    # in the order of the file, and in another one
    for reverse in (False, True):
        local, plastic, where = make_local(decomposition, index, reverse)
        file = muGrid.FileIONetCDF(path, "read", comm)
        file.register_field_collection(decomposition, ["ids"])
        file.register_field_collection(local)
        for frame in (1, 0):
            plastic.s[...] = -1
            file.read(frame, ["plastic"])
            np.testing.assert_array_equal(
                plastic.s, local_values(plastic, where, frame))
        file.close()
    # appending needs the order of the file
    if where.size > 1 or comm.size > 1:
        file = muGrid.FileIONetCDF(path, "append", comm)
        file.register_field_collection(decomposition, ["ids"])
        with pytest.raises(RuntimeError, match="another order"):
            file.register_field_collection(local)
        file.close()


def test_local_collection_on_some_processes_only(path):
    """Processes without pixels of the collection take part in every
    collective call, also when the pixels are read in another order"""
    decomposition = muGrid.CartesianDecomposition(
        comm, [8, 3, 2], [comm.size, 1, 1], [1, 1, 1], [1, 1, 1])
    decomposition.collection.real_field("u")
    index = np.ravel_multi_index(decomposition.icoords, (8, 3, 2)).reshape(-1)

    def make(reverse):
        local = muGrid.LocalFieldCollection(3, "phase")
        pixels = [pixel for pixel in range(index.size)
                  if index[pixel] < 20 and index[pixel] % 2 == 0]
        pixels = pixels[::-1] if reverse else pixels
        for pixel in pixels:
            local.add_pixel(pixel)
        local.initialise()
        return local, local.real_field("l", (2,)), index[pixels]

    local, field, where = make(False)
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    file.register_field_collection(decomposition)
    file.register_field_collection(local)
    field.s[:, 0] = 10 * where + np.arange(2)[:, None]
    file.append_frame().write()
    file.close()
    for reverse in (False, True):
        local, field, where = make(reverse)
        file = muGrid.FileIONetCDF(path, "read", comm)
        file.register_field_collection(decomposition)
        file.register_field_collection(local)
        field.s[...] = -1
        file.read(0)
        np.testing.assert_array_equal(
            field.s[:, 0], 10 * where + np.arange(2)[:, None])
        file.close()


def test_an_empty_selection_registers_no_field(path):
    """`field_names=[]` sets the grid and nothing else; the file of a local
    collection alone has the dimensions of the grid it was gathered from"""
    decomposition, fields, index = make_grid()
    decomposition.collection.complex_field("not for the file")
    local, plastic, where = make_local(decomposition, index)
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    file.register_field_collection(decomposition, field_names=[])
    with pytest.raises(RuntimeError, match="neither"):
        file.append_frame().write(["ids"])
    file.register_field_collection(local)
    plastic.s[...] = local_values(plastic, where, 0)
    file.write(0)
    file.close()

    if netCDF4 is not None and comm.rank == 0:
        with netCDF4.Dataset(path) as data:
            assert [data.dimensions[axis].size for axis in "xyz"] == [8, 5, 4]
            assert "ids" not in data.variables
    if comm.rank == 0:
        with open(path, "rb") as stored:
            header = stored.read(300)
        # CDF-5: length of the name, padded name, length of the dimension
        for axis, size in zip(b"xyz", (8, 5, 4)):
            assert ((1).to_bytes(8, "big") + bytes([axis, 0, 0, 0])
                    + size.to_bytes(8, "big")) in header
    plastic.s[...] = -1
    with muGrid.FileIONetCDF(path, "read", comm) as file:
        file.register_field_collection(decomposition, field_names=[])
        file.register_field_collection(local)
        file.read(0)
    np.testing.assert_array_equal(plastic.s, local_values(plastic, where, 0))


def test_a_local_collection_without_pixels_is_refused(path):
    decomposition, fields, index = make_grid()
    empty = muGrid.LocalFieldCollection(3, "empty")
    empty.initialise()
    empty.real_field("l")
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    file.register_field_collection(decomposition)
    with pytest.raises(RuntimeError, match="no pixels on any process"):
        file.register_field_collection(empty)
    # the file is usable without it
    fill(fields, index, 0)
    file.append_frame().write()
    file.close()


def test_a_local_collection_of_another_grid_is_refused(path):
    """The same pixel numbers are other pixels on another grid"""
    def register(mode, nb_grid_pts):
        decomposition, fields, index = make_grid(nb_grid_pts=nb_grid_pts)
        local, plastic, where = make_local(decomposition, index)
        plastic.s[...] = 1
        file = muGrid.FileIONetCDF(path, mode, comm)
        # no global field, whose shape would tell
        file.register_field_collection(decomposition, field_names=[])
        return file, local

    file, local = register("overwrite", (8, 12))
    file.register_field_collection(local)
    file.append_frame().write()
    file.close()
    for mode in ("read", "append"):
        for nb_grid_pts in ((12, 8), (8, 4, 3)):
            file, local = register(mode, nb_grid_pts)
            with pytest.raises(RuntimeError, match="on a grid of"):
                file.register_field_collection(local)
            file.close()
        file, local = register(mode, (8, 12))
        file.register_field_collection(local)
        file.close()


def test_shapes_without_entries_are_refused(path):
    """NetCDF would take an axis of length zero for the unlimited one"""
    decomposition, fields, index = make_grid()
    decomposition.real_field("nothing", (0,))
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    with pytest.raises(RuntimeError, match="no entries per pixel"):
        file.register_field_collection(decomposition, ["nothing"])
    for shape in ([0], [3, 0], [-1]):
        with pytest.raises(RuntimeError, match="at least one"):
            file.register_frame_variable("value", shape, np.float64)
    # the file is usable without them
    names = list(fields)
    file.register_field_collection(decomposition, names)
    file.register_frame_variable("value", [], np.float64)
    fill(fields, index, 0)
    file.append_frame().write(value=2.5)
    file.close()
    with muGrid.FileIONetCDF(path, "read", comm) as file:
        value = file.register_frame_variable("value", [], np.float64)
        file.read(0)
        assert float(value) == 2.5


def test_a_refused_frame_variable_leaves_nothing_behind(path):
    file = muGrid.FileIONetCDF(path, "overwrite", comm)
    with pytest.raises(RuntimeError, match="c5"):
        file.register_frame_variable("c5", [5], np.float64)
    file.register_frame_variable("c5", [], np.float64)
    file.append_frame().write(c5=1.5)
    file.close()
    with muGrid.FileIONetCDF(path, "read", comm) as file:
        value = file.register_frame_variable("c5", [], np.float64)
        file.read(0)
        assert float(value) == 1.5


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, bool,
                                   np.float64])
def test_attributes_without_values(path, dtype):
    with muGrid.FileIONetCDF(path, "overwrite", comm) as file:
        file.write_global_attribute("empty", np.array([], dtype=dtype))
        file.write_global_attribute("emptied", [1, 2])
        file.update_global_attribute("emptied", "emptied",
                                     np.array([], dtype=dtype))
    with muGrid.FileIONetCDF(path, "read", comm) as file:
        assert file.read_global_attribute("empty") == []
        assert file.read_global_attribute("emptied") == []


@pytest.fixture
def time_zone():
    """Set the time zone of this process; as it was afterwards"""
    before = os.environ.get("TZ")
    yield lambda name: os.environ.update(TZ=name)
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before


def test_processes_need_not_agree_on_the_time(path, time_zone):
    """The time of the last change is written when a file is closed. If some
    processes read another second from their clocks than when they created
    it, and others did not, only the former defined the attribute again and
    waited for the others forever. Here the clocks of all but the first
    process change by hours."""
    def stamps():
        """The times in a file that was created and closed"""
        time_zone("UTC")
        with muGrid.FileIONetCDF(path, "overwrite", comm) as file:
            file.write_global_attribute("title", "a test")
            file.sync()
            if comm.rank > 0:
                time_zone(f"ZONE-{comm.rank}")
        with muGrid.FileIONetCDF(path, "read", comm) as file:
            return [[file.read_global_attribute(f"{event}_{part}")
                     for part in ("date", "time")]
                    for event in ("creation", "last_modified")]

    # Only a file that the first process created and closed within the same
    # second counts: otherwise the time has changed for all of them
    for _ in range(20):
        created, modified = stamps()
        if modified == created:
            return
    pytest.fail(f"created {created}, but modified {modified}")


def test_global_attributes(path):
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Write, comm)
    written = {
        "title": "a test",
        "count": 3,
        "counts": [1, -2, 3],
        "large": [2**31 + 1],
        "huge": [2**40, -1],
        "scale": 0.5,
        "scales": [0.5, 1.5],
    }
    for name, value in written.items():
        file.write_global_attribute(name, value)
    with pytest.raises(RuntimeError, match="exists"):
        file.write_global_attribute(att_name="title", value="again")
    file.update_global_attribute(old_att_name="title", new_att_name="title",
                                 value="a test")
    assert file.read_global_attribute(att_name="title") == "a test"
    with pytest.raises(TypeError):
        file.write_global_attribute("bad", [1j])
    assert file.read_global_attribute("counts") == [1, -2, 3]
    file.close()

    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
    names = file.read_global_attribute_names()
    assert names[:2] == ["creation_date", "creation_time"]
    assert names[-len(written):] == list(written)
    stored = file.read_global_attributes()
    for name, value in written.items():
        assert stored[name] == (value if isinstance(value, (str, list))
                                else [value])
        assert file.read_global_attribute(name) == stored[name]
    assert stored["muGrid_description"] == muGrid.__version__
    with pytest.raises(RuntimeError, match="no global attribute"):
        file.read_global_attribute("nothing")
    with pytest.raises(RuntimeError, match="reading only"):
        file.write_global_attribute("more", 1)
    with pytest.raises(RuntimeError, match="reading only"):
        file.update_global_attribute("title", "title", "no")
    file.close()

    # a change of name and value, to a longer value too
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Append, comm)
    file.update_global_attribute("title", "name", "a much longer text " * 20)
    file.update_global_attribute("count", "count", [4, 5])
    with pytest.raises(RuntimeError, match="no global attribute"):
        file.update_global_attribute("title", "title", "gone")
    with pytest.raises(RuntimeError, match="exists"):
        file.update_global_attribute("name", "count", "taken")
    file.write_global_attribute("added", "while appending")
    file.close()
    with muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm) as file:
        stored = file.read_global_attributes()
        assert stored["name"] == "a much longer text " * 20
        assert stored["count"] == [4, 5]
        assert stored["added"] == "while appending"
        assert "title" not in stored


def test_types_convert_only_without_loss(path):
    fc = muGrid.GlobalFieldCollection((3, 3, 3))
    single = fc.real_field("single", dtype=np.float32)
    double = fc.real_field("double")
    values = np.random.default_rng(31415).random((3, 3, 3))
    single.p[...] = values
    double.p[...] = values
    local = comm if comm.size == 1 else muGrid.Communicator()
    if comm.rank != 0:
        return
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Overwrite, local)
    file.register_field_collection(fc)
    file.append_frame().write()
    file.close()

    # float32 into a double field is exact
    wide = muGrid.GlobalFieldCollection((3, 3, 3))
    field = wide.real_field("single")
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, local)
    file.register_field_collection(wide)
    file.read(0)
    np.testing.assert_array_equal(field.p, values.astype(np.float32))
    file.close()

    # float64 into a float32 field would round
    narrow = muGrid.GlobalFieldCollection((3, 3, 3))
    narrow.real_field("double", dtype=np.float32)
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, local)
    with pytest.raises(RuntimeError, match="stored as float64"):
        file.register_field_collection(narrow)
    # another grid
    other = muGrid.GlobalFieldCollection((4, 4, 4))
    other.real_field("double")
    with pytest.raises(RuntimeError, match=r"has shape \(1, 3, 3, 3\)"):
        file.register_field_collection(other)
    # complex numbers have no place in the file
    file.close()
    complex_fc = muGrid.GlobalFieldCollection((3, 3, 3))
    complex_fc.complex_field("psi")
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Append, local)
    with pytest.raises(RuntimeError, match="two real fields"):
        file.register_field_collection(complex_fc)
    file.close()


def test_sync_commits_frames(path):
    """A reader that opens the file while it is written sees the frames
    that were synced"""
    decomposition, fields, index = make_grid()
    writer = muGrid.FileIONetCDF(path, muGrid.OpenMode.Write, comm)
    writer.register_field_collection(decomposition)
    for k in range(3):
        fill(fields, index, k)
        writer.append_frame().write()
        writer.sync()
        comm.barrier()
        if comm.size == 1:
            reader = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
            reader.register_field_collection(decomposition)
            assert len(reader) == k + 1
            reader.close()
    writer.close()


def test_frames_keep_their_file_alive(path):
    file, decomposition, fields, index = write_frames(path)
    del file  # no frame refers to it: closed here
    reader = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
    reader.register_field_collection(decomposition)
    frame = reader[1]
    frames = iter(reader)
    del reader
    fill(fields, index, 9)
    frame.read()
    np.testing.assert_array_equal(fields["ids"].s[0], index + 100000)
    next(frames).read()
    np.testing.assert_array_equal(fields["ids"].s[0], index)


def test_frame_variables(path):
    """Quantities without grid, one value per frame: set through the view or
    as keyword arguments of write()"""
    decomposition, fields, index = make_grid()
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Overwrite, comm)
    file.register_field_collection(decomposition, ["ids"])
    gradient = file.register_frame_variable("gradient", [2, 2], np.float64)
    assert gradient.shape == (2, 2)
    file.register_frame_variable("iteration", [], np.int32)
    file.register_frame_variable("objective", [], np.float64)
    fill(fields, index, 0)
    frame = file.append_frame()
    # nothing is stored before every value is checked
    with pytest.raises(TypeError):
        frame.write(objective=7.0, iteration=np.nan)  # float into int
    with pytest.raises(ValueError):
        frame.write(objective=7.0, gradient=np.zeros(3))  # wrong shape
    with pytest.raises(RuntimeError):
        frame.write(objective=7.0, no_such_variable=1)
    with pytest.raises(RuntimeError):
        frame.write(objective=7.0, ids=1.0)  # a field
    assert float(file.frame_variable("objective")) == 0.0

    gradient[...] = np.eye(2)
    frame.write(iteration=0, objective=np.nan)
    # a value stays until it is set again; a selection writes the keywords
    file.append_frame().write(["ids"], iteration=5, objective=0.5)
    file.append_frame().write()
    file.append_frame()
    file.write(3, iteration=np.int64(9), objective=2, gradient=2 * np.eye(2))
    np.testing.assert_array_equal(file.frame_variable("gradient"),
                                  2 * np.eye(2))
    file.close()

    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
    assert len(file) == 4
    iteration = file.register_frame_variable("iteration", [], np.int32)
    objective = file.register_frame_variable("objective", [], np.float64)
    gradient = file.register_frame_variable("gradient", [2, 2], np.float64)
    assert iteration.dtype == np.int32 and iteration.shape == ()
    with pytest.raises(RuntimeError, match="shape"):
        file.register_frame_variable("ids", [], np.int32)
    for k, (it, obj, grad) in enumerate(
            [(0, np.nan, 1), (5, 0.5, None), (5, 0.5, 1), (9, 2.0, 2)]):
        file.read(k, ["iteration", "objective"]
                  + ([] if grad is None else ["gradient"]))
        assert int(iteration) == it
        np.testing.assert_equal(float(objective), obj)
        if grad is not None:
            np.testing.assert_array_equal(gradient, grad * np.eye(2))
    file.close()


def test_frame_variables_can_be_missing(path):
    """None stores the fill value, which NetCDF readers take for missing"""
    nc_fill_double = 9.969209968386869e36
    nc_fill_int = -2147483647
    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Overwrite, comm)
    file.register_frame_variable("iteration", [], np.int32)
    file.register_frame_variable("objective", [], np.float64)
    file.register_frame_variable("stress", [2, 2], np.float64)
    file.register_frame_variable("ratio", [], np.float32, fill_value=-1.0)
    with pytest.raises(ValueError):  # not a single value
        file.register_frame_variable("bad", [], np.float64,
                                     fill_value=[1.0, 2.0])
    with pytest.raises(TypeError):  # float into an integer variable
        file.register_frame_variable("bad", [], np.int32, fill_value=np.nan)
    with pytest.raises(RuntimeError, match="dtype"):
        file.register_frame_variable("bad", [], np.complex128)
    assert file.frame_variable_fill_value("objective") == nc_fill_double
    assert file.frame_variable_fill_value("iteration") == nc_fill_int
    fill_value = file.frame_variable_fill_value("ratio")
    assert fill_value.dtype == np.float32 and fill_value == -1.0
    file.append_frame().write(iteration=0, objective=None, stress=None,
                              ratio=None)
    file.append_frame().write(iteration=1, objective=0.5, stress=np.eye(2),
                              ratio=0.25)
    file.close()

    file = muGrid.FileIONetCDF(path, muGrid.OpenMode.Read, comm)
    file.register_frame_variable("objective", [], np.float64)
    file.register_frame_variable("stress", [2, 2], np.float64)
    file.register_frame_variable("ratio", [], np.float32)
    assert file.frame_variable_fill_value("objective") == nc_fill_double
    assert file.frame_variable_fill_value("ratio") == -1.0
    file.read(0)
    assert float(file.frame_variable("objective")) == nc_fill_double
    np.testing.assert_array_equal(file.frame_variable("stress"),
                                  np.full((2, 2), nc_fill_double))
    assert float(file.frame_variable("ratio")) == -1.0
    file.read(1, ["objective"])
    assert float(file.frame_variable("objective")) == 0.5
    file.close()
    if netCDF4 is not None and comm.rank == 0:
        with netCDF4.Dataset(path) as data:
            for name in ("objective", "stress", "ratio"):
                mask = np.ma.getmaskarray(data[name][:])
                assert mask[0].all() and not mask[1].any()
            assert data["ratio"]._FillValue.dtype == np.float32
            assert not np.ma.getmaskarray(data["iteration"][:]).any()


def test_fields_behind_a_state_field_are_fields(path):
    """The file does not know state fields: it holds the fields behind one
    under their names"""
    fc = muGrid.GlobalFieldCollection((3, 3))
    fc._cpp.register_real_state_field("history", 2, 1, "pixel")
    names = sorted(fc._cpp.field_names)
    assert len(names) == 3
    for number, name in enumerate(names):
        np.from_dlpack(fc._cpp.get_field(name))[...] = number + 1
    if comm.rank != 0:
        return
    local = comm if comm.size == 1 else muGrid.Communicator()
    with muGrid.FileIONetCDF(path, "overwrite", local) as file:
        file.register_field_collection(fc)
        file.append_frame().write()
    if netCDF4 is not None:
        with netCDF4.Dataset(path) as data:
            assert sorted(data.variables) == names
            for number, name in enumerate(names):
                assert (data[name][0] == number + 1).all()


def test_files_of_version_1_7_are_read():
    """Written on three processes by data/file_format_1.7_generate.py, before
    dimensions were named x, y, z, i, j"""
    if comm.size > 6:
        pytest.skip("the grid has six slabs")
    name = os.path.join(DATA, "file_format_1.7_3ranks.nc")
    decomposition = muGrid.CartesianDecomposition(
        comm, [6, 4, 5], [comm.size, 1, 1], [1, 1, 1], [1, 1, 1],
        nb_sub_pts={"quad": 2})
    fc = decomposition.collection
    u = fc.real_field("u", (3,))
    strain = fc.real_field("strain", (3, 3), "quad")
    ids = fc.int_field("ids")
    index = np.ravel_multi_index(decomposition.icoords, (6, 4, 5))
    file = muGrid.FileIONetCDF(name, muGrid.OpenMode.Read, comm)
    file.register_field_collection(decomposition)
    energy = file.register_frame_variable("energy", [2], np.float64)
    assert len(file) == 2
    assert file.read_global_attribute("note") == "old format"
    assert file.read_global_attribute("answer") == [42]
    for frame in (1, 0):
        file.read(frame)
        np.testing.assert_array_equal(ids.s[0], index + frame)
        for c in range(3):
            np.testing.assert_array_equal(u.s[c, 0], index + 0.25 * c + frame)
        np.testing.assert_array_equal(
            strain.s[2, 1, 1], index + 0.2 + 0.01 + 0.001 + frame)
        np.testing.assert_array_equal(energy, [frame + 0.5, frame + 1.5])
    local = muGrid.LocalFieldCollection(3, "phase")
    local.initialise()
    local.real_field("l", (2,))
    with pytest.raises(RuntimeError, match="1.7 and older"):
        file.register_field_collection(local)
    file.close()
