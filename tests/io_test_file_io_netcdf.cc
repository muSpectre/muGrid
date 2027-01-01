/**
 * @file   io_test_file_io_netcdf.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   01 Jan 2027
 *
 * @brief  Tests of FileIONetCDF, on one process and on several
 *
 * Copyright © 2027 Lars Pastewka
 *
 * µGrid is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation, either version 3, or (at
 * your option) any later version.
 *
 * µGrid is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with µGrid; see the file COPYING. If not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */

#include "mpi_context.hh"

#include "collection/field_collection_global.hh"
#include "collection/field_collection_local.hh"
#include "field/field_typed.hh"
#include "io/file_io_netcdf.hh"

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <memory>

namespace muGrid {
  TEST_SUITE_BEGIN("file_io_netcdf");

  namespace {
    using OpenMode = FileIONetCDF::OpenMode;
    using DataType = FileIONetCDF::DataType;

    /**
     * A grid cut into slabs along the first axis, one per process, with a
     * layer of ghosts around each. Every entry of a field is a function of
     * its place in the domain, so that a field read back is checked whatever
     * the decomposition it was written with.
     */
    struct Grid {
      explicit Grid(std::vector<Index_t> domain,
                    FieldCollection::SubPtMap_t sub_pts = {{"quad", 2}},
                    Index_t nb_ghosts = 1)
          : comm{MPIContext::get_context().comm}, domain{domain},
            nb_ghosts{nb_ghosts} {
        const Index_t size{comm.size()}, rank{comm.rank()};
        shape = domain;
        location.assign(domain.size(), 0);
        shape[0] = domain[0] / size + (rank < domain[0] % size);
        location[0] =
            rank * (domain[0] / size) + std::min(rank, domain[0] % size);
        const Dim_t dim{static_cast<Dim_t>(domain.size())};
        DynGridIndex nb_domain(dim), with_ghosts(dim), start(dim),
            ghosts(dim);
        for (Dim_t axis{0}; axis < dim; ++axis) {
          nb_domain[axis] = domain[axis];
          with_ghosts[axis] = shape[axis] + 2 * nb_ghosts;
          start[axis] = location[axis] - nb_ghosts;
          ghosts[axis] = nb_ghosts;
        }
        collection = std::make_unique<GlobalFieldCollection>(
            nb_domain, with_ghosts, start, sub_pts, ghosts, ghosts);
      }

      //! Call f(index in the buffer of one entry, index in the domain or -1
      //! for a ghost) for every pixel of the buffer
      template <class F>
      void for_pixels(F && f) const {
        std::vector<Index_t> padded_shape(3, 1), padded_location(3, 0),
            padded_domain(3, 1);
        const auto shift{3 - domain.size()};
        for (size_t axis{0}; axis < domain.size(); ++axis) {
          padded_shape[shift + axis] = shape[axis];
          padded_location[shift + axis] = location[axis];
          padded_domain[shift + axis] = domain[axis];
        }
        Index_t index{0};
        auto extent{[&](int axis) {
          return padded_shape[axis] +
                 (axis >= static_cast<int>(shift) ? 2 * nb_ghosts : 0);
        }};
        auto interior{[&](int axis, Index_t i) {
          const Index_t ghosts{axis >= static_cast<int>(shift) ? nb_ghosts
                                                                : 0};
          return i >= ghosts and i < ghosts + padded_shape[axis]
                     ? i - ghosts + padded_location[axis]
                     : Index_t{-1};
        }};
        for (Index_t i{0}; i < extent(0); ++i) {
          for (Index_t j{0}; j < extent(1); ++j) {
            for (Index_t k{0}; k < extent(2); ++k, ++index) {
              const Index_t x{interior(0, i)}, y{interior(1, j)},
                  z{interior(2, k)};
              f(index, x < 0 or y < 0 or z < 0
                           ? Index_t{-1}
                           : (x * padded_domain[1] + y) * padded_domain[2] +
                                 z);
            }
          }
        }
      }

      //! Set every entry without ghosts to its value in `frame`, and every
      //! ghost to `ghost_value`
      template <class T>
      void fill(Field & field, Index_t frame, T ghost_value = -1) const {
        T * data{dynamic_cast<TypedField<T> &>(field).data()};
        const Index_t nb_pixels{field.get_nb_buffer_pixels()};
        const Index_t nb_entries{field.get_nb_components() *
                                 field.get_nb_sub_pts()};
        for_pixels([&](Index_t index, Index_t global) {
          for (Index_t entry{0}; entry < nb_entries; ++entry) {
            data[entry * nb_pixels + index] =
                global < 0 ? ghost_value
                           : static_cast<T>(value(entry, global, frame));
          }
        });
      }

      //! Number of entries that differ from fill(field, frame, ghost_value)
      template <class T>
      Index_t nb_wrong(Field & field, Index_t frame, T ghost_value = -1) const {
        const T * data{dynamic_cast<TypedField<T> &>(field).data()};
        const Index_t nb_pixels{field.get_nb_buffer_pixels()};
        const Index_t nb_entries{field.get_nb_components() *
                                 field.get_nb_sub_pts()};
        Index_t count{0};
        for_pixels([&](Index_t index, Index_t global) {
          for (Index_t entry{0}; entry < nb_entries; ++entry) {
            count += data[entry * nb_pixels + index] !=
                     (global < 0 ? ghost_value
                                 : static_cast<T>(value(entry, global, frame)));
          }
        });
        return comm.sum(count);
      }

      static Index_t value(Index_t entry, Index_t global, Index_t frame) {
        return 100000 * frame + 1000 * entry + global;
      }

      Communicator comm;
      std::vector<Index_t> domain, shape{}, location{};
      Index_t nb_ghosts;
      std::unique_ptr<GlobalFieldCollection> collection{};
    };

    //! A file name that no other test uses, whatever runs at the same time
    std::string file_name(const std::string & test) {
      auto & comm{MPIContext::get_context().comm};
      // the process id, as the same tests run in two test suites
      int pid{static_cast<int>(getpid())};
      pid = comm.bcast(pid, 0);
      const std::string name{"file_io_" + test + "_" + std::to_string(pid) +
                             ".nc"};
      if (comm.rank() == 0) {
        std::remove(name.c_str());
      }
      comm.barrier();
      return name;
    }

    //! Remove the file of a test when the test is through
    struct Removed {
      std::string name;
      ~Removed() {
        if (MPIContext::get_context().comm.rank() == 0) {
          std::remove(name.c_str());
        }
      }
    };

    std::vector<std::string> dimensions_of(const FileIONetCDF & file,
                                           const std::string & variable) {
      const auto schema{file.get_schema()};
      const auto * found{schema.find_variable(variable)};
      REQUIRE(found != nullptr);
      return found->dimensions;
    }
  }  // namespace

  /* ---------------------------------------------------------------------- */
  TEST_CASE("fields_round_trip_without_their_ghosts") {
    const std::string name{file_name("fields")};
    const Removed removed{name};
    for (const std::vector<Index_t> & domain :
         {std::vector<Index_t>{9, 5}, std::vector<Index_t>{8, 3, 4}}) {
      const Index_t dim{static_cast<Index_t>(domain.size())};
      {
        Grid grid{domain};
        auto & fc{*grid.collection};
        auto & strain{fc.register_real_field("strain", Shape_t{dim, dim},
                                             "quad")};
        auto & stress{fc.register_real_field("stress", Shape_t{6})};
        auto & ids{fc.register_int_field("ids", Shape_t{})};
        auto & single{fc.register_field<Real32>("single", Shape_t{dim})};
        FileIONetCDF file{name, OpenMode::Overwrite, grid.comm};
        file.register_field_collection(fc, fc.list_fields(),
                                       {{"stress", {"voigt"}}});
        // ghosts take the fields through the staging buffer: the largest
        // block of this process, once
        CHECK_EQ(file.get_staging_buffer_size(),
                 sizeof(Real) * dim * dim * 2 *
                     fc.get_nb_pixels_without_ghosts());
        using Names = std::vector<std::string>;
        const Names axes{dim == 2 ? Names{"x", "y"} : Names{"x", "y", "z"}};
        auto with_axes{[&axes](Names names) {
          names.insert(names.end(), axes.begin(), axes.end());
          return names;
        }};
        CHECK_EQ(dimensions_of(file, "strain"),
                 with_axes({"frame", "i", "j", "quad"}));
        CHECK_EQ(dimensions_of(file, "stress"), with_axes({"frame", "voigt"}));
        CHECK_EQ(dimensions_of(file, "ids"), with_axes({"frame"}));
        for (Index_t frame{0}; frame < 3; ++frame) {
          grid.fill<Real>(strain, frame);
          grid.fill<Real>(stress, frame);
          grid.fill<Int>(ids, frame);
          grid.fill<Real32>(single, frame);
          if (frame < 2) {
            file.append_frame().write();
          } else {
            // a selection: "stress" keeps what nothing wrote
            file.append_frame().write({"strain", "ids"});
          }
        }
        CHECK_EQ(file.size(), 3);
        // a frame that was written can be written again, and read
        grid.fill<Int>(ids, 1);
        file.write(1, {"ids"});
        grid.fill<Int>(ids, 7, 7);
        file[-2].read({"ids"});
        CHECK_EQ(grid.nb_wrong<Int>(ids, 1, 7), 0);
        CHECK_THROWS_AS(file.write(3), FileIOError);
        CHECK_THROWS_AS(file.write(0, {"no such field"}), FileIOError);
      }
      // read into other fields, whose ghosts must stay as they are
      Grid grid{domain};
      auto & fc{*grid.collection};
      auto & strain{fc.register_real_field("strain", Shape_t{dim, dim},
                                           "quad")};
      auto & stress{fc.register_real_field("stress", Shape_t{6})};
      auto & ids{fc.register_int_field("ids", Shape_t{})};
      // a float32 variable is read into a double field exactly
      auto & single{fc.register_real_field("single", Shape_t{dim})};
      FileIONetCDF file{name, OpenMode::Read, grid.comm};
      file.register_field_collection(fc);
      CHECK_EQ(file.size(), 3);
      for (Index_t frame : {2, 0, 1}) {
        grid.fill<Real>(strain, 50, -3.);
        grid.fill<Real>(stress, 50, -3.);
        grid.fill<Int>(ids, 50, -3);
        grid.fill<Real>(single, 50, -3.);
        if (frame == 2) {
          file.read(frame, {"strain", "ids"});
        } else {
          file[frame].read();
          CHECK_EQ(grid.nb_wrong<Real>(stress, frame, -3.), 0);
          CHECK_EQ(grid.nb_wrong<Real>(single, frame, -3.), 0);
        }
        CHECK_EQ(grid.nb_wrong<Real>(strain, frame, -3.), 0);
        CHECK_EQ(grid.nb_wrong<Int>(ids, frame, -3), 0);
      }
      CHECK_THROWS_AS(file.read(3), FileIOError);
      CHECK_THROWS_AS(file.write(0), FileIOError);
      CHECK_THROWS_AS(file.append_frame(), FileIOError);
      file.close();
      CHECK_FALSE(file.is_open());
      CHECK_THROWS_AS(file.read(0), FileIOError);
      file.close();  // closing twice is fine
    }
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("fields_without_ghosts_need_no_staging") {
    const std::string name{file_name("contiguous")};
    const Removed removed{name};
    Grid grid{{8, 3}, {}, 0};
    auto & density{grid.collection->register_real_field("density", 1)};
    {
      FileIONetCDF file{name, OpenMode::Write, grid.comm};
      file.register_field_collection(*grid.collection);
      CHECK_EQ(file.get_staging_buffer_size(), 0);
      grid.fill<Real>(density, 4);
      file.append_frame().write();
      // Write does not replace a file
      CHECK_THROWS_AS(FileIONetCDF(name, OpenMode::Write, grid.comm),
                      FileIOError);
    }
    grid.fill<Real>(density, 0);
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    file.register_field_collection(*grid.collection);
    file.read(0);
    CHECK_EQ(grid.nb_wrong<Real>(density, 4), 0);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("what_does_not_fit_the_file_is_refused") {
    const std::string name{file_name("refused")};
    const Removed removed{name};
    {
      Grid grid{{8, 3}};
      grid.collection->register_real_field("u", Shape_t{2});
      FileIONetCDF file{name, OpenMode::Overwrite, grid.comm};
      file.register_field_collection(*grid.collection);
      // twice
      CHECK_THROWS_AS(file.register_field_collection(*grid.collection),
                      FileIOError);
      CHECK_THROWS_AS(file.register_frame_variable("u", {}, DataType::Int32),
                      FileIOError);
      // another grid in the same file
      Grid other{{8, 4}};
      other.collection->register_real_field("v", Shape_t{2});
      CHECK_THROWS_AS(file.register_field_collection(*other.collection),
                      FileIOError);
      // names for a field that is not registered
      CHECK_THROWS_AS(file.register_field_collection(*grid.collection, {"u"},
                                                     {{"w", {"a"}}}),
                      FileIOError);
      file.append_frame().write();
    }
    auto refuses{[&name](std::vector<Index_t> domain, auto register_field) {
      Grid grid{domain};
      register_field(*grid.collection);
      FileIONetCDF file{name, OpenMode::Read, grid.comm};
      CHECK_THROWS_AS(file.register_field_collection(*grid.collection),
                      FileIOError);
    }};
    // another grid
    refuses({8, 4}, [](auto & fc) { fc.register_real_field("u", Shape_t{2}); });
    // another number of components
    refuses({8, 3}, [](auto & fc) { fc.register_real_field("u", Shape_t{3}); });
    // a type that does not hold the values of the file
    refuses({8, 3},
            [](auto & fc) { fc.template register_field<Real32>("u", Shape_t{2}); });
    refuses({8, 3}, [](auto & fc) { fc.register_int_field("u", Shape_t{2}); });
    // a field that the file does not have
    refuses({8, 3}, [](auto & fc) { fc.register_real_field("w", Shape_t{2}); });
    // the same entries under other component axes are the same variable
    Grid grid{{8, 3}};
    grid.collection->register_real_field("u", Shape_t{2, 1});
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    CHECK_NOTHROW(file.register_field_collection(*grid.collection));
    CHECK_THROWS_AS(FileIONetCDF("no_such_file.nc", OpenMode::Read, grid.comm),
                    FileIOError);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("frames_are_appended_to_a_file") {
    const std::string name{file_name("append")};
    const Removed removed{name};
    Grid grid{{8, 3}};
    auto & u{grid.collection->register_real_field("u", Shape_t{2})};
    auto & v{grid.collection->register_real_field("v", Shape_t{})};
    {
      FileIONetCDF file{name, OpenMode::Overwrite, grid.comm};
      file.register_field_collection(*grid.collection, {"u"});
      grid.fill<Real>(u, 0);
      file.append_frame().write();
    }
    {
      FileIONetCDF file{name, OpenMode::Append, grid.comm};
      CHECK_EQ(file.size(), 1);
      // a field that the file has, and one that it gets
      file.register_field_collection(*grid.collection);
      grid.fill<Real>(u, 1);
      grid.fill<Real>(v, 1);
      file.append_frame().write();
    }
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    file.register_field_collection(*grid.collection);
    CHECK_EQ(file.size(), 2);
    grid.fill<Real>(v, 9);
    for (Index_t frame : {0, 1}) {
      grid.fill<Real>(u, 9);
      file.read(frame, {"u"});
      CHECK_EQ(grid.nb_wrong<Real>(u, frame), 0);
    }
    file.read(1, {"v"});
    CHECK_EQ(grid.nb_wrong<Real>(v, 1), 0);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("local_collections_are_gathered_and_found_again") {
    const std::string name{file_name("local")};
    const Removed removed{name};
    Grid grid{{8, 3, 2}};
    grid.collection->register_real_field("u", Shape_t{});
    const Index_t nb_pixels{grid.collection->get_nb_pixels_without_ghosts()};
    const Index_t first{grid.location[0] * 6};  // of this slab in the domain

    // every third pixel of the domain, in the order given
    auto make{[&](const std::vector<Index_t> & order, const char * tag) {
      auto local{std::make_unique<LocalFieldCollection>(
          3, "inclusion", FieldCollection::SubPtMap_t{{tag, 2}})};
      for (auto pixel : order) {
        if ((first + pixel) % 3 == 0) {
          local->add_pixel(pixel);
        }
      }
      local->initialise();
      return local;
    }};
    auto value{[&](const LocalFieldCollection & local, Index_t point,
                   Index_t entry, Index_t frame) {
      return Grid::value(entry, first + local.get_pixel_ids()[point], frame);
    }};
    std::vector<Index_t> ascending(nb_pixels), descending(nb_pixels);
    for (Index_t pixel{0}; pixel < nb_pixels; ++pixel) {
      ascending[pixel] = pixel;
      descending[pixel] = nb_pixels - 1 - pixel;
    }
    {
      auto local{make(ascending, "quad")};
      auto & plastic{dynamic_cast<TypedField<Real> &>(
          local->register_real_field("plastic", Shape_t{3}, "quad"))};
      FileIONetCDF file{name, OpenMode::Overwrite, grid.comm};
      // the grid comes first
      CHECK_THROWS_AS(file.register_field_collection(*local), FileIOError);
      file.register_field_collection(*grid.collection);
      file.register_field_collection(*local);
      CHECK_EQ(dimensions_of(file, "plastic"),
               std::vector<std::string>{"frame", "i", "quad", "inclusion"});
      CHECK_EQ(dimensions_of(file, "inclusion"),
               std::vector<std::string>{"inclusion"});
      auto other{make(ascending, "quad")};
      other->register_real_field("elastic", Shape_t{3});
      CHECK_THROWS_AS(file.register_field_collection(*other), FileIOError);
      const Index_t nb_points{local->get_nb_pixels()};
      for (Index_t frame{0}; frame < 2; ++frame) {
        for (Index_t entry{0}; entry < 6; ++entry) {
          for (Index_t point{0}; point < nb_points; ++point) {
            plastic.data()[entry * nb_points + point] =
                value(*local, point, entry, frame);
          }
        }
        file.append_frame().write({"plastic"});
      }
    }
    // read in the order of the file, which needs no staging, and in
    // another order, which does
    for (bool same_order : {true, false}) {
      auto local{make(same_order ? ascending : descending, "quad")};
      auto & plastic{dynamic_cast<TypedField<Real> &>(
          local->register_real_field("plastic", Shape_t{3}, "quad"))};
      FileIONetCDF file{name, OpenMode::Read, grid.comm};
      file.register_field_collection(*grid.collection, {"u"});
      file.register_field_collection(*local);
      const Index_t nb_points{local->get_nb_pixels()};
      CHECK_EQ(file.get_staging_buffer_size(),
               sizeof(Real) *
                   std::max(nb_pixels, same_order ? 0 : 6 * nb_points));
      for (Index_t frame : {1, 0}) {
        file.read(frame, {"plastic"});
        Index_t nb_wrong{0};
        for (Index_t entry{0}; entry < 6; ++entry) {
          for (Index_t point{0}; point < nb_points; ++point) {
            nb_wrong += plastic.data()[entry * nb_points + point] !=
                        value(*local, point, entry, frame);
          }
        }
        CHECK_EQ(grid.comm.sum(nb_wrong), 0);
      }
    }
    // other pixels than the file has
    auto fewer{std::make_unique<LocalFieldCollection>(3, "inclusion")};
    fewer->initialise();
    fewer->register_real_field("plastic", Shape_t{3});
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    file.register_field_collection(*grid.collection, {"u"});
    CHECK_THROWS_AS(file.register_field_collection(*fewer), FileIOError);
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("per_frame_variables_coordinates_and_attributes") {
    const std::string name{file_name("frame_variables")};
    const Removed removed{name};
    Grid grid{{8, 3}};
    grid.collection->register_real_field("u", Shape_t{});
    auto as{[](auto & variable, auto * type) {
      return reinterpret_cast<decltype(type)>(variable.buffer.data());
    }};
    {
      FileIONetCDF file{name, OpenMode::Overwrite, grid.comm};
      // a coordinate needs the grid
      CHECK_THROWS_AS(file.register_coordinate(0, std::vector<Real>(8)),
                      FileIOError);
      file.register_field_collection(*grid.collection);
      file.register_coordinate(1, {0., 0.5, 1.}, "m");
      CHECK_THROWS_AS(file.register_coordinate(0, {0., 1.}), FileIOError);
      auto & step{file.register_frame_variable("step", {}, DataType::Int32)};
      auto & strain{
          file.register_frame_variable("strain", {2, 2}, DataType::Float64)};
      const float nothing{-1};
      auto & ratio{file.register_frame_variable("ratio", {}, DataType::Float32,
                                                &nothing)};
      CHECK_EQ(dimensions_of(file, "strain"),
               std::vector<std::string>{"frame", "i", "j"});
      CHECK_EQ(dimensions_of(file, "y"), std::vector<std::string>{"y"});
      CHECK_THROWS_AS(file.get_frame_variable("u"), FileIOError);
      // without a fill value there is nothing to mark a missing one with
      FileIONetCDF::FrameVariable unmarked{
          DataType::Float64, {}, std::vector<char>(sizeof(Real)), {}};
      CHECK_THROWS_AS(unmarked.fill_buffer(), FileIOError);
      // a name that clashes with the dimension of its own axis: refused
      // without leaving that dimension behind
      CHECK_THROWS_AS(
          file.register_frame_variable("c5", {5}, DataType::Float64),
          FileIOError);
      CHECK(file.get_schema().find_dimension("c5") == nullptr);

      file.write_global_attribute("title", std::string{"a test"});
      file.write_global_attribute("counts", std::vector<Int>{1, 2, 3});
      file.write_global_attribute("scale", std::vector<Real>{0.5});
      CHECK_THROWS_AS(file.write_global_attribute("scale",
                                                  std::vector<Real>{1.}),
                      FileIOError);
      for (Index_t frame{0}; frame < 3; ++frame) {
        *as(step, static_cast<int *>(nullptr)) = 10 * frame;
        for (int i{0}; i < 4; ++i) {
          as(strain, static_cast<double *>(nullptr))[i] = frame + 0.25 * i;
        }
        *as(ratio, static_cast<float *>(nullptr)) = 0.5f * frame;
        if (frame == 1) {
          ratio.fill_buffer();  // missing in this frame
        }
        file.append_frame().write({"step", "strain", "ratio"});
      }
      // attributes can change after data was written, also their length
      file.update_global_attribute("title", "name",
                                   std::string{"a considerably longer text"});
      file.update_global_attribute("scale", "scale",
                                   std::vector<Real>{2., 4.});
      CHECK_THROWS_AS(file.update_global_attribute("title", "title",
                                                   std::vector<Int>{1}),
                      FileIOError);
      CHECK_THROWS_AS(file.update_global_attribute("name", "scale",
                                                   std::vector<Int>{1}),
                      FileIOError);
    }
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    CHECK_EQ(std::get<std::string>(file.read_global_attribute("name")),
             "a considerably longer text");
    CHECK_EQ(std::get<std::vector<Int>>(file.read_global_attribute("counts")),
             std::vector<Int>{1, 2, 3});
    CHECK_EQ(std::get<std::vector<Real>>(file.read_global_attribute("scale")),
             std::vector<Real>{2., 4.});
    CHECK_THROWS_AS(file.read_global_attribute("title"), FileIOError);
    const auto names{file.read_global_attribute_names()};
    CHECK_EQ(names.front(), "creation_date");
    CHECK_EQ(names.back(), "scale");
    CHECK_THROWS_AS(file.write_global_attribute("more", std::string{"no"}),
                    FileIOError);

    CHECK_THROWS_AS(file.register_frame_variable("strain", {4},
                                                 DataType::Float64),
                    FileIOError);
    CHECK_THROWS_AS(file.register_frame_variable("strain", {2, 2},
                                                 DataType::Float32),
                    FileIOError);
    CHECK_THROWS_AS(file.register_frame_variable("energy", {},
                                                 DataType::Float64),
                    FileIOError);
    // every process gets the value; a wider type is fine
    auto & step{file.register_frame_variable("step", {}, DataType::Int64)};
    auto & strain{
        file.register_frame_variable("strain", {2, 2}, DataType::Float64)};
    auto & ratio{file.register_frame_variable("ratio", {}, DataType::Float32)};
    float nothing{};
    REQUIRE_EQ(ratio.fill_value.size(), sizeof(float));
    std::memcpy(&nothing, ratio.fill_value.data(), sizeof(float));
    CHECK_EQ(nothing, -1.f);
    for (Index_t frame : {2, 1, 0}) {
      file.read(frame);
      CHECK_EQ(*as(step, static_cast<long long *>(nullptr)), 10 * frame);
      CHECK_EQ(as(strain, static_cast<double *>(nullptr))[3], frame + 0.75);
      CHECK_EQ(*as(ratio, static_cast<float *>(nullptr)),
               frame == 1 ? -1.f : 0.5f * frame);
    }
    const auto schema{file.get_schema()};
    CHECK_EQ(std::get<std::string>(*dataset::find_attribute(
                 schema.find_variable("y")->attributes, "units")),
             "m");
  }

  /* ---------------------------------------------------------------------- */
  TEST_CASE("files_of_version_1_7_are_read") {
    // written on three processes by tests/data/file_format_1.7_generate.py
    const std::string name{std::string{MUGRID_TEST_DATA_DIR} +
                           "/file_format_1.7_3ranks.nc"};
    Grid grid{{6, 4, 5}};
    if (grid.comm.size() > 6) {
      return;  // the grid has six slabs
    }
    auto & fc{*grid.collection};
    auto & ids{fc.register_int_field("ids", Shape_t{})};
    auto & u{dynamic_cast<TypedField<Real> &>(
        fc.register_real_field("u", Shape_t{3}))};
    FileIONetCDF file{name, OpenMode::Read, grid.comm};
    file.register_field_collection(fc);
    auto & energy{file.register_frame_variable("energy", {2},
                                               DataType::Float64)};
    CHECK_EQ(file.size(), 2);
    CHECK_EQ(std::get<std::string>(file.read_global_attribute("note")),
             "old format");
    for (Index_t frame : {1, 0}) {
      file.read(frame);
      // ids = index in the domain + frame; u = that + component / 4
      Index_t nb_wrong{0};
      const Index_t nb_pixels{u.get_nb_buffer_pixels()};
      grid.for_pixels([&](Index_t index, Index_t global) {
        if (global >= 0) {
          nb_wrong += dynamic_cast<TypedField<Int> &>(ids).data()[index] !=
                      global + frame;
          for (Index_t c{0}; c < 3; ++c) {
            nb_wrong += u.data()[c * nb_pixels + index] !=
                        global + frame + 0.25 * c;
          }
        }
      });
      CHECK_EQ(grid.comm.sum(nb_wrong), 0);
      double value[2];
      std::memcpy(value, energy.buffer.data(), sizeof(value));
      CHECK_EQ(value[0], frame + 0.5);
      CHECK_EQ(value[1], frame + 1.5);
    }
    // local collections of such files are not read, and say so
    LocalFieldCollection local{3, "phase"};
    local.initialise();
    local.register_real_field("l", Shape_t{2});
    CHECK_THROWS_WITH_AS(file.register_field_collection(local),
                         doctest::Contains("1.7"), FileIOError);
  }

  TEST_SUITE_END();
}  // namespace muGrid
