/**
 * @file   bind_py_device.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   29 Dec 2025
 *
 * @brief  Python bindings for Device and DeviceType
 *
 * Copyright © 2024 Lars Pastewka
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
 * * Boston, MA 02111-1307, USA.
 *
 * Additional permission under GNU GPL version 3 section 7
 *
 * If you modify this Program, or any covered work, by linking or combining it
 * with proprietary FFT implementations or numerical libraries, containing parts
 * covered by the terms of those libraries' licenses, the licensors of this
 * Program grant you additional permission to convey the resulting work.
 *
 */

#include "bind_py_declarations.hh"
#include <cstdint>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "memory/allocation_profiler.hh"
#include "memory/memory_plan.hh"
#include "memory/device.hh"
#include "memory/device_alloc.hh"
#include "memory/gpu_runtime.hh"
#include "memory/memory_info.hh"

using muGrid::Device;
using muGrid::DeviceType;
using pybind11::literals::operator""_a;

namespace py = pybind11;

namespace {

    // Python-callable device allocator. The callables live in a context
    // owned by the C++ registration, which outlives every pointer it handed
    // out, so clearing or replacing the allocator cannot drop a pool block
    // (e.g. a cupy MemoryPointer) that a live field still uses. The
    // callbacks re-acquire the GIL: muGrid may allocate or free from code
    // that runs without it.
    struct PyDeviceAllocator {
        py::object allocate;
        py::object deallocate;
    };

    void * py_allocate_trampoline(void * ctx, std::size_t bytes) {
        if (!Py_IsInitialized()) {
            return nullptr;
        }
        py::gil_scoped_acquire gil{};
        try {
            return reinterpret_cast<void *>(
                static_cast<PyDeviceAllocator *>(ctx)
                    ->allocate(bytes)
                    .cast<std::uintptr_t>());
        } catch (py::error_already_set &) {
            // Out of memory (or any other failure) in the external
            // allocator; device_allocate() turns nullptr into a
            // RuntimeError.
            return nullptr;
        }
    }

    void py_deallocate_trampoline(void * ctx, void * ptr) {
        if (!Py_IsInitialized()) {
            // Interpreter is gone; the pool it would return to no longer
            // exists. Intentional leak at shutdown.
            return;
        }
        py::gil_scoped_acquire gil{};
        try {
            static_cast<PyDeviceAllocator *>(ctx)->deallocate(
                reinterpret_cast<std::uintptr_t>(ptr));
        } catch (py::error_already_set & e) {
            e.discard_as_unraisable("muGrid device deallocate hook");
        }
    }

    void py_release_trampoline(void * ctx) {
        if (!Py_IsInitialized()) {
            // Destroying the py::objects would touch a finalized
            // interpreter; leak them instead.
            return;
        }
        py::gil_scoped_acquire gil{};
        delete static_cast<PyDeviceAllocator *>(ctx);
    }

}  // namespace

void add_device_classes(py::module & mod) {
    mod.def(
        "set_device_allocator",
        [](py::object allocate, py::object deallocate) {
            muGrid::DeviceAllocator allocator{};
            allocator.allocate = py_allocate_trampoline;
            allocator.deallocate = py_deallocate_trampoline;
            allocator.release = py_release_trampoline;
            allocator.ctx = new PyDeviceAllocator{std::move(allocate),
                                                  std::move(deallocate)};
            try {
                muGrid::set_device_allocator(allocator);
            } catch (...) {
                delete static_cast<PyDeviceAllocator *>(allocator.ctx);
                throw;
            }
        },
        "allocate"_a, "deallocate"_a,
        R"pbdoc(
        Register an external device allocator for all muGrid device memory.

        ``allocate(nbytes) -> int`` must return a device pointer (as an
        integer) to at least ``nbytes`` bytes and keep the underlying
        allocation alive until ``deallocate(ptr)`` is called with the same
        integer. Both callables are kept alive until the allocator has been
        replaced or cleared *and* every pointer it returned has been freed.
        Use :func:`muGrid.use_cupy_allocator` for the common case
        of routing through cupy's memory pool, so that one allocator owns
        the GPU and muGrid allocations cannot be starved by pool caching.
        )pbdoc");
    mod.def(
        "clear_device_allocator",
        []() { muGrid::clear_device_allocator(); },
        R"pbdoc(
        Restore the default (raw cudaMalloc/hipMalloc) device allocator.

        Allocations made through a previously registered allocator are
        still freed through it, and it is kept alive until they are; only
        new allocations use the default.
        )pbdoc");
    mod.def(
        "device_allocator_is_external",
        []() { return muGrid::device_allocator_is_external(); },
        "True if an external device allocator is currently registered (via "
        "set_device_allocator/use_cupy_allocator).");

    // Expose the device allocator chokepoint itself, so an array library
    // (e.g. cupy) can be routed *through* muGrid -- the inverse of
    // use_cupy_allocator -- making muGrid the single owner of device memory
    // and recording the array library's allocations in the profiler.
    mod.def(
        "device_allocate",
        [](std::size_t nbytes, const std::string & label) -> std::uintptr_t {
            return reinterpret_cast<std::uintptr_t>(
                muGrid::device_allocate(nbytes, label.c_str()));
        },
        "nbytes"_a, "label"_a = "<external>",
        R"pbdoc(
        Allocate ``nbytes`` of device memory through muGrid's allocator and
        return the pointer as an integer. The allocation is recorded in the
        allocation profiler under ``label``. Intended for wiring an external
        array library's allocator to muGrid; ordinary code uses Fields.
        )pbdoc");
    mod.def(
        "device_deallocate",
        [](std::uintptr_t ptr) {
            muGrid::device_deallocate(reinterpret_cast<void *>(ptr));
        },
        "ptr"_a, "Free a pointer previously returned by device_allocate().");
#if defined(MUGRID_ENABLE_CUDA) || defined(MUGRID_ENABLE_HIP)
    mod.def(
        "device_synchronize",
        [](int device_id) {
            muGrid::DeviceGuard device_guard{device_id};
            GPU_STREAM_SYNCHRONIZE_DEFAULT();
        },
        "device_id"_a, py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
        Wait until the kernels that muGrid started on a device are done.

        Needed before device memory is given back that a kernel may still
        use: an external allocator (see ``set_device_allocator``) can hand it
        out again right away.
        )pbdoc");
#endif

    // --- Memory plan ------------------------------------------------------
    {
        namespace memory = muGrid::memory;
        auto sub{mod.def_submodule(
            "memory",
            "Plan and commit: every buffer of muGrid is requested while the "
            "problem is set up. After commit() a new buffer raises a "
            "MemoryError, or is recorded if not strict.")};
        auto to_list{[](const std::vector<memory::Request> & requests) {
            py::list result{};
            for (auto & request : requests) {
                py::dict entry{};
                entry["label"] = request.label;
                entry["space"] = request.space;
                entry["bytes"] = request.bytes;
                entry["recommit"] = request.recommit;
                result.append(entry);
            }
            return result;
        }};
        sub.def("commit", &memory::commit,
                "End the set-up: from now on a new buffer is refused (or "
                "recorded, if not strict).");
        sub.def("reset", &memory::reset,
                "Back to the set-up, with an empty record of late "
                "allocations.");
        sub.def("is_committed", &memory::is_committed);
        sub.def("is_strict", &memory::is_strict);
        sub.def("set_strict", &memory::set_strict, "strict"_a,
                "Whether a buffer asked for after the commit is refused "
                "(True, the default) or granted and recorded.");
        sub.def(
            "plan", [to_list]() { return to_list(memory::get_plan()); },
            "The buffers that are alive, largest first: a list of dicts "
            "with 'label', 'space' and 'bytes'.");
        sub.def("nb_bytes", &memory::get_nb_bytes, "space"_a = "cpu",
                "Bytes alive in a space ('cpu', 'cuda:0', ...).");
        sub.def(
            "late_allocations",
            [to_list]() { return to_list(memory::get_late_allocations()); },
            "The buffers asked for after the commit: inside recommit(), "
            "or while not strict.");
        sub.def("nb_heap_allocations", &memory::get_nb_heap_allocations,
                "Allocations from the heap by muGrid since the process "
                "started, or -1 unless built with "
                "MUGRID_COUNT_HEAP_ALLOCATIONS.");
        py::class_<memory::Recommit>(sub, "_Recommit")
            .def(py::init<const std::string &>(), "reason"_a);
        // Python has an exception for this
        py::register_exception_translator([](std::exception_ptr pointer) {
            try {
                if (pointer) {
                    std::rethrow_exception(pointer);
                }
            } catch (const muGrid::MemoryError & error) {
                PyErr_SetString(PyExc_MemoryError, error.what());
            }
        });
    }

    // --- Field allocation profiling --------------------------------------
    using muGrid::AllocationProfiler;
    mod.def("enable_allocation_profiling",
            []() { AllocationProfiler::instance().enable(); },
            "Start recording Field buffer allocations (setting the environment "
            "variable MUGRID_PROFILE_ALLOCATIONS=1 records from process start).");
    mod.def("disable_allocation_profiling",
            []() { AllocationProfiler::instance().disable(); },
            "Stop recording Field buffer allocations.");
    mod.def("reset_allocation_profiling",
            []() { AllocationProfiler::instance().reset(); },
            "Discard accumulated statistics and restart the measurement "
            "window.");
    mod.def("allocation_profiling_enabled",
            []() { return AllocationProfiler::instance().is_enabled(); },
            "True if Field allocation recording is currently active.");
    mod.def("format_allocation_profile",
            []() { return AllocationProfiler::instance().format_report(); },
            "Return a human-readable multi-line summary of the recorded "
            "Field memory usage per memory pool.");
    mod.def(
        "allocation_profile",
        []() {
            const auto rep{AllocationProfiler::instance().report()};
            py::dict out{};
            out["elapsed_seconds"] = rep.elapsed_seconds;
            out["device_current_bytes"] = rep.device_current;
            out["device_peak_bytes"] = rep.device_peak;
            py::dict pools{};
            for (const auto & pool : rep.pools) {
                py::dict p{};
                p["unified"] = pool.unified;
                p["current_bytes"] = pool.current;
                p["peak_bytes"] = pool.peak;
                p["average_bytes"] = pool.average;
                if (pool.capacity.valid) {
                    p["total_bytes"] = pool.capacity.total;
                    p["available_bytes"] = pool.capacity.available;
                }
                py::list buffers{};
                for (const auto & buf : pool.buffers) {
                    py::dict b{};
                    b["label"] = buf.label;
                    b["space"] = buf.space;
                    b["current_bytes"] = buf.current_bytes;
                    b["peak_bytes"] = buf.peak_bytes;
                    buffers.append(std::move(b));
                }
                p["buffers"] = std::move(buffers);
                pools[pool.name.c_str()] = std::move(p);
            }
            out["pools"] = std::move(pools);
            return out;
        },
        R"pbdoc(
        Return the recorded Field memory usage as a nested dict.

        The top level has ``elapsed_seconds``, ``device_current_bytes`` and
        ``device_peak_bytes`` (the bytes live in buffers requested on a
        device, and their high-water mark; buffers requested on the host
        never count, also where host and device share the ``"unified"``
        pool) and ``pools`` (keyed by pool
        name, e.g. ``"host"``, ``"cuda:0"`` or ``"unified"``). Each pool gives
        ``peak_bytes``, ``average_bytes`` (time-weighted), ``current_bytes``,
        the physical ``total_bytes``/``available_bytes`` of the pool when
        known, and a ``buffers`` list of per-field ``{label, space,
        current_bytes, peak_bytes}`` records.
        )pbdoc");

    // Device type enumeration
    py::enum_<DeviceType>(mod, "DeviceType",
        R"pbdoc(
        Enumeration of supported device types.

        Values match DLPack's DLDeviceType for interoperability.
        )pbdoc")
        .value("CPU", DeviceType::CPU, "CPU/host memory")
        .value("CUDA", DeviceType::CUDA, "CUDA GPU memory")
        .value("CUDAHost", DeviceType::CUDAHost, "CUDA pinned host memory")
        .value("ROCm", DeviceType::ROCm, "ROCm/HIP GPU memory")
        .value("ROCmHost", DeviceType::ROCmHost, "ROCm pinned host memory")
        .export_values();

    // Device class for specifying where fields are allocated
    py::class_<Device>(mod, "Device",
        R"pbdoc(
        Device specification for field memory allocation.

        A Device specifies where field memory should be allocated. Use the
        static factory methods to create Device instances:

        - ``Device.cpu()`` - CPU/host memory
        - ``Device.cuda(id)`` - CUDA GPU memory (with optional device ID)
        - ``Device.rocm(id)`` - ROCm/HIP GPU memory (with optional device ID)
        - ``Device.gpu(id)`` - Auto-detect GPU backend (CUDA or ROCm)
        - ``Device.from_string("rocm:1")`` - parse a device string
          (inverse of the ``device_string`` property)

        Attributes
        ----------
        is_device : bool
            True if this is a GPU device
        is_host : bool
            True if this is a host (CPU) device
        device_type : DeviceType
            The device type enumeration value
        device_id : int
            The device ID (for multi-GPU systems)
        device_string : str
            Device string representation (e.g., 'cpu', 'cuda:0')
        type_name : str
            Human-readable device type name (e.g., 'CPU', 'CUDA')

        Examples
        --------
        >>> fc = GlobalFieldCollection([64, 64], device=Device.cpu())
        >>> fc_gpu = GlobalFieldCollection([64, 64], device=Device.cuda(0))
        >>> fc_auto = GlobalFieldCollection([64, 64], device=Device.gpu())
        )pbdoc")
        .def(py::init<>(), "Create a default CPU device")
        .def(py::init<DeviceType, int>(), "device_type"_a, "device_id"_a = 0,
             "Create a device with explicit type and ID")
        .def_static("cpu", &Device::cpu, "Create a CPU device")
        .def_static("cuda", &Device::cuda, "device_id"_a = 0,
                    "Create a CUDA device with optional device ID")
        .def_static("rocm", &Device::rocm, "device_id"_a = 0,
                    "Create a ROCm device with optional device ID")
        .def_static("gpu", &Device::gpu, "device_id"_a = 0,
                    R"pbdoc(
            Create a GPU device using the default GPU backend.

            Automatically selects the available GPU backend:
            - Returns CUDA device if CUDA is available
            - Returns ROCm device if ROCm is available (and CUDA is not)
            - Returns CPU device if no GPU backend is available

            Parameters
            ----------
            device_id : int, optional
                GPU device ID (default: 0)

            Returns
            -------
            Device
                Device instance for the default GPU backend
            )pbdoc")
        .def_static("from_string", &Device::from_string, "spec"_a,
                    R"pbdoc(
            Parse a device string into a Device.

            The inverse of the :attr:`device_string` property. Accepted
            spellings are case-insensitive, each with an optional ``:<id>``
            suffix on the accelerator forms (the id defaults to 0):

            - ``"cpu"``
            - ``"cuda"`` / ``"cuda:<id>"``
            - ``"rocm"`` / ``"rocm:<id>"``
            - ``"gpu"`` / ``"gpu:<id>"`` (resolves to the compiled GPU backend)

            ``"gpu"`` is accepted as an input alias even though
            ``device_string`` never emits it (it reports the concrete backend,
            e.g. ``"rocm:0"``).

            Parameters
            ----------
            spec : str
                The device string to parse.

            Returns
            -------
            Device
                The parsed device.

            Raises
            ------
            ValueError
                If the string is not a recognized device or carries a
                malformed/out-of-range device id.
            )pbdoc")
        // Read-only properties
        .def_property_readonly("is_device", &Device::is_device,
             "True if this is a GPU device")
        .def_property_readonly("is_host", &Device::is_host,
             "True if this is a host (CPU) device")
        .def_property_readonly("device_type", &Device::get_type,
             "The device type")
        .def_property_readonly("device_id", &Device::get_device_id,
             "The device ID")
        .def_property_readonly("device_string", &Device::get_device_string,
             "Device string (e.g., 'cpu', 'cuda:0')")
        .def_property_readonly("type_name", &Device::get_type_name,
             "Device type name (e.g., 'CPU', 'CUDA')")
        .def_property_readonly("is_host_accessible", &Device::is_host_accessible,
             "True if memory on this device can be dereferenced directly by "
             "the host CPU: host and pinned-host memory, and device memory on "
             "a unified-memory / integrated device (e.g. an MI300A APU). "
             "False for discrete GPUs")
        // Special methods
        .def("__repr__", [](const Device & d) {
            return "<Device: " + d.get_device_string() + ">";
        })
        .def("__eq__", &Device::operator==)
        .def("__ne__", &Device::operator!=)
        .def("__hash__", [](const Device & d) {
            // Hash based on device type and id
            return std::hash<int>{}(static_cast<int>(d.get_type()) * 1000 +
                                    d.get_device_id());
        });
}
