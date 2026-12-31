/**
 * @file   test_allocation_profiler.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   25 Jun 2026
 *
 * @brief  Tests for unified-memory detection and the allocation profiler
 *
 * Copyright © 2026 Lars Pastewka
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
 */

#include "tests.hh"

#include "collection/field_collection_global.hh"
#include "memory/allocation_profiler.hh"
#include "memory/device.hh"
#include "memory/memory_info.hh"

namespace muGrid {

    TEST_SUITE_BEGIN("allocation_profiler_test");
    namespace allocation_profiler_test {

    /* ---------------------------------------------------------------------- */
    TEST_CASE("host_is_host_accessible") {
        // Host memory is trivially dereferenceable by the host CPU.
        CHECK(Device::cpu().is_host_accessible());
    }

    /* ---------------------------------------------------------------------- */
    TEST_CASE("host_capacity_is_queryable") {
        // Best-effort, but Linux and macOS (the CI/dev platforms) report it.
#if defined(__linux__) || defined(__APPLE__)
        const auto cap{host_memory_capacity()};
        CHECK(cap.valid);
        CHECK_GT(cap.total, 0u);
#endif
    }

    /* ---------------------------------------------------------------------- */
    // Find the by-label record for `name` across all pools; null if absent.
    static const BufferReport * find_buffer(const AllocationReport & rep,
                                            const std::string & name) {
        for (const auto & pool : rep.pools) {
            for (const auto & buf : pool.buffers) {
                if (buf.label == name) {
                    return &buf;
                }
            }
        }
        return nullptr;
    }

    /* ---------------------------------------------------------------------- */
    TEST_CASE("named_host_field_is_profiled") {
        auto & prof{AllocationProfiler::instance()};
        prof.reset();
        prof.enable();

        constexpr Index_t SDim{twoD};
        constexpr Index_t len{4};
        GlobalFieldCollection fc{SDim};
        fc.set_nb_sub_pts("quad", OneQuadPt);
        fc.register_real_field("profiled-scalar", 1, "quad");
        fc.register_real_field("profiled-vector", SDim, "quad");
        fc.initialise(CcoordOps::get_cube<SDim>(len),
                      CcoordOps::get_cube<SDim>(len), {});

        const auto rep{prof.report()};

        // The format helper must always be callable without throwing.
        CHECK_NOTHROW((void)prof.format_report());

        const auto * scalar{find_buffer(rep, "profiled-scalar")};
        const auto * vector{find_buffer(rep, "profiled-vector")};
        REQUIRE(scalar != nullptr);
        REQUIRE(vector != nullptr);

        const std::size_t nb_pixels{len * len};
        const std::size_t scalar_bytes{nb_pixels * 1 * sizeof(Real)};
        const std::size_t vector_bytes{nb_pixels * SDim * sizeof(Real)};
        CHECK_EQ(scalar->peak_bytes, scalar_bytes);
        CHECK_EQ(vector->peak_bytes, vector_bytes);

        // Both host buffers live in one pool whose peak is at least their
        // combined footprint.
        REQUIRE_EQ(rep.pools.size(), 1u);
        CHECK_GE(rep.pools.front().peak, scalar_bytes + vector_bytes);
        // Whether that pool is flagged "unified" is a property of the hardware,
        // not the fields: on a unified-memory architecture (an APU such as the
        // MI300A) host and device share one physical pool, so a host field is
        // correctly filed under "unified"; on a discrete GPU (or a host-only
        // build) they are separate and the host pool is not unified. Mirror the
        // profiler's own probe (Device::gpu(0) being a host-accessible device)
        // rather than baking in the discrete-GPU case.
        const Device dev0{Device::gpu(0)};
        const bool expect_unified{dev0.is_device() && dev0.is_host_accessible()};
        CHECK_EQ(rep.pools.front().unified, expect_unified);

        prof.disable();
        prof.reset();
    }

    /* ---------------------------------------------------------------------- */
    TEST_CASE("freed_buffers_drop_live_but_keep_peak") {
        auto & prof{AllocationProfiler::instance()};
        prof.reset();
        prof.enable();
        {
            constexpr Index_t SDim{twoD};
            constexpr Index_t len{8};
            GlobalFieldCollection fc{SDim};
            fc.set_nb_sub_pts("quad", OneQuadPt);
            fc.register_real_field("transient", 1, "quad");
            fc.initialise(CcoordOps::get_cube<SDim>(len),
                          CcoordOps::get_cube<SDim>(len), {});
            const auto live{prof.report()};
            REQUIRE_EQ(live.pools.size(), 1u);
            CHECK_GT(live.pools.front().current, 0u);
        }
        // Collection destroyed: live drops to zero, peak is retained.
        const auto after{prof.report()};
        REQUIRE_EQ(after.pools.size(), 1u);
        CHECK_EQ(after.pools.front().current, 0u);
        CHECK_GT(after.pools.front().peak, 0u);
        prof.disable();
        prof.reset();
    }

    /* ---------------------------------------------------------------------- */
    // The device figures count what was requested on a device and nothing
    // else. The profiler works on the names of the spaces, so this needs no
    // GPU. On a unified-memory machine the pools cannot answer this: host and
    // device buffers share the "unified" pool there.
    // Every record names device 0: on a GPU build the report asks each
    // recorded device for its capacity, and selecting a device the machine
    // does not have leaves an error behind that fails the next device
    // allocation of the process.
    TEST_CASE("device_peak_counts_device_requests_only") {
        auto & prof{AllocationProfiler::instance()};
        const bool was_enabled{prof.is_enabled()};
        prof.reset();
        prof.enable();
        // Only the addresses matter; nothing is dereferenced
        const char handles[5]{};

        prof.record_alloc(&handles[0], "host-field", "cpu", 1000);
        CHECK_EQ(prof.report().device_current, 0u);
        CHECK_EQ(prof.report().device_peak, 0u);

        prof.record_alloc(&handles[1], "device-a", "cuda:0", 300);
        prof.record_alloc(&handles[2], "device-b", "cuda:0", 200);
        CHECK_EQ(prof.report().device_current, 500u);
        CHECK_EQ(prof.report().device_peak, 500u);

        // A host buffer in between moves neither
        prof.record_alloc(&handles[3], "host-scratch", "host", 5000);
        prof.record_free(&handles[3]);
        CHECK_EQ(prof.report().device_current, 500u);

        // The peak is that of the simultaneous total: a is freed before c
        // is allocated, so 300 + 200 + 400 is never reached
        prof.record_free(&handles[1]);
        prof.record_alloc(&handles[4], "device-c", "cuda:0", 400);
        CHECK_EQ(prof.report().device_current, 600u);
        CHECK_EQ(prof.report().device_peak, 600u);

        // Freeing lowers what is live and keeps the peak
        prof.record_free(&handles[2]);
        prof.record_free(&handles[4]);
        prof.record_free(&handles[0]);
        CHECK_EQ(prof.report().device_current, 0u);
        CHECK_EQ(prof.report().device_peak, 600u);

        // Recording the same buffer again under a name replaces its record
        prof.record_alloc(&handles[1], "<unnamed>", "cuda:0", 100);
        prof.record_alloc(&handles[1], "named", "cuda:0", 100);
        CHECK_EQ(prof.report().device_current, 100u);
        CHECK_EQ(prof.report().device_peak, 600u);

        prof.reset();
        CHECK_EQ(prof.report().device_current, 0u);
        CHECK_EQ(prof.report().device_peak, 0u);
        if (!was_enabled) {
            prof.disable();
        }
    }

    }  // namespace allocation_profiler_test
    TEST_SUITE_END();

}  // namespace muGrid
