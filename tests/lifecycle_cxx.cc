/**
 * @file   tests/lifecycle_cxx.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   31 Dec 2026
 *
 * @brief  Start-up and teardown of the runtime in a C++ program, one way per run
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


// The runtime is one per process and its teardown is final, so each way a
// process can start and end is a run of its own: `lifecycle_cxx <mode>`.
// A run prints "lifecycle: ..." lines, which the tests match, and exits
// with 0 only if every check before the end of main held.

#include "core/exception.hh"
#include "core/runtime.hh"
#include "mpi/communicator.hh"
#include "mpi/mpi_environment.hh"

#ifdef WITH_MPI
#include <mpi.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using muGrid::Runtime;

namespace {

    int nb_failed{0};

    void check(bool condition, const std::string & what) {
        if (!condition) {
            ++nb_failed;
            std::cout << "lifecycle: FAILED " << what << std::endl;
        }
    }

    //! What the release callbacks saw, in the order they ran
    std::vector<std::string> & released() {
        static std::vector<std::string> * names{
            new std::vector<std::string>{}};
        return *names;
    }

    Runtime::Token release_named(const std::string & name) {
        return Runtime::get().on_teardown(name, [name]() {
            released().push_back(name);
            // MPI, if it is in use, can still be called from a callback
            std::cout << "lifecycle: released " << name
                      << " mpi_usable=" << muGrid::mpi_usable() << std::endl;
        });
    }

    std::string joined() {
        std::string all{};
        for (const auto & name : released()) {
            all += (all.empty() ? "" : ",") + name;
        }
        return all;
    }

    //! Runs after the runtime's exit handler if registered before the
    //! runtime starts (exit handlers run newest first)
    void report_at_exit() {
        std::cout << "lifecycle: at exit state="
                  << muGrid::to_string(Runtime::get().get_state())
                  << " trigger=" << Runtime::get().get_teardown_trigger()
                  << " released=" << joined()
                  << " mpi_initialized=" << muGrid::mpi_initialized()
                  << " mpi_finalized=" << muGrid::mpi_finalized()
                  << std::endl;
    }

    /* ------------------------------------------------------------------ */
    //! Order, cancellation, errors and finality of the callbacks
    void callbacks() {
        auto & runtime{Runtime::get()};
        check(runtime.get_state() == Runtime::State::NotStarted,
              "not started before first use");
        release_named("first");
        check(runtime.get_state() == Runtime::State::Running,
              "running after the first registration");
        const auto cancelled{release_named("cancelled")};
        runtime.on_teardown("throws", []() {
            throw std::runtime_error("could not release");
        });
        runtime.on_teardown("registers", []() {
            released().push_back("registers");
            // Registering during teardown registers nothing
            check(release_named("too late") == 0,
                  "no registration during teardown");
        });
        release_named("last");
        runtime.cancel(cancelled);
        runtime.cancel(0);
        runtime.cancel(12345);
        check(runtime.get_nb_registered() == 4, "four callbacks registered");

        runtime.teardown();
        check(runtime.get_state() == Runtime::State::TornDown, "torn down");
        check(runtime.get_teardown_trigger() == "explicit", "trigger");
        // Newest first, the cancelled one not at all, and the one that
        // throws does not keep the older ones from running
        check(joined() == "last,registers,first", "order: " + joined());
        const auto errors{runtime.get_teardown_errors()};
        check(errors.size() == 1 && errors[0] == "throws: could not release",
              "error recorded");
        check(runtime.get_nb_registered() == 0, "nothing left");

        // Final: a second teardown does nothing, nothing can be registered
        runtime.teardown("again");
        check(runtime.get_teardown_trigger() == "explicit", "trigger kept");
        check(release_named("after") == 0, "no registration afterwards");
        check(joined() == "last,registers,first", "nothing ran twice");
    }

    /* ------------------------------------------------------------------ */
    //! A callback cancelled from inside another one does not run
    void cancel_in_teardown() {
        auto & runtime{Runtime::get()};
        const auto victim{release_named("victim")};
        runtime.on_teardown("canceller", [victim]() {
            released().push_back("canceller");
            Runtime::get().cancel(victim);
        });
        runtime.teardown();
        check(joined() == "canceller", "cancelled callback did not run");
    }

    /* ------------------------------------------------------------------ */
    //! No MPI at all: the end of main releases
    void serial() {
        std::atexit(&report_at_exit);
        release_named("resource");
        muGrid::Communicator comm{};
        check(comm.size() == 1, "serial communicator");
        check(!muGrid::mpi_initialized(), "MPI not started by serial use");
        check(!Runtime::get().is_attached_to_mpi(), "not attached");
    }

#ifdef WITH_MPI
    /* ------------------------------------------------------------------ */
    //! The application starts and stops MPI; muGrid is told at MPI_Finalize
    void application_owns_mpi() {
        std::atexit(&report_at_exit);
        int provided{0};
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_SERIALIZED, &provided);
        check(Runtime::get().get_state() == Runtime::State::NotStarted,
              "MPI_Init alone does not start the runtime");
        // Alive beyond MPI_Finalize, as an object of a Python program is
        auto * comm{new muGrid::Communicator{MPI_COMM_WORLD}};
        check(Runtime::get().is_attached_to_mpi(), "attached by communicator");
        check(!muGrid::mpi_initialized_by_mugrid(), "not muGrid's MPI");
        auto * split{new muGrid::Communicator{comm->split(0, comm->rank())}};
        release_named("resource");
        check(comm->sum(1) == comm->size(), "MPI works");
        MPI_Finalize();
        check(Runtime::get().get_state() == Runtime::State::TornDown,
              "torn down by MPI_Finalize");
        check(Runtime::get().get_teardown_trigger() == "MPI_Finalize",
              "trigger");
        check(joined() == "resource", "released at MPI_Finalize");
        // Destroyed after MPI is gone: must not touch it
        delete split;
        delete comm;
    }

    /* ------------------------------------------------------------------ */
    //! muGrid starts MPI and the program just ends
    void mugrid_owns_mpi() {
        std::atexit(&report_at_exit);
        auto comm{muGrid::Communicator::world()};
        check(muGrid::mpi_initialized_by_mugrid(), "muGrid's MPI");
        check(muGrid::mpi_thread_level() == "serialized", "thread level");
        check(Runtime::get().is_attached_to_mpi(), "attached");
        release_named("resource");
        check(comm.sum(1) == comm.size(), "MPI works");
        // No finalize: the end of main does it, after releasing
    }

    /* ------------------------------------------------------------------ */
    //! muGrid starts MPI and the program stops it explicitly, then goes on
    void explicit_finalize() {
        std::atexit(&report_at_exit);
        {
            auto comm{muGrid::Communicator::world()};
            release_named("resource");
            // Somebody else's MPI is left alone, and so is the runtime
            muGrid::finalize_mpi();
        }
        check(muGrid::mpi_finalized(), "finalised");
        check(Runtime::get().get_teardown_trigger() == "finalize_mpi",
              "trigger");
        check(joined() == "resource", "released before MPI went");
        bool thrown{false};
        try {
            muGrid::Communicator::world();
        } catch (const muGrid::RuntimeError &) {
            thrown = true;
        }
        check(thrown, "MPI cannot be started again");
        muGrid::Communicator serial_comm{};
        check(serial_comm.size() == 1, "serial work goes on");
    }

    /* ------------------------------------------------------------------ */
    //! finalize_mpi() on an MPI of the application's does nothing at all
    void finalize_leaves_foreign_mpi() {
        MPI_Init(nullptr, nullptr);
        {
            muGrid::Communicator comm{MPI_COMM_WORLD};
            release_named("resource");
            muGrid::finalize_mpi();
            check(muGrid::mpi_usable(), "MPI still running");
            check(Runtime::get().get_state() == Runtime::State::Running,
                  "runtime still running");
            check(released().empty(), "nothing released");
            check(comm.sum(1) == comm.size(), "MPI works");
        }
        MPI_Finalize();
        check(joined() == "resource", "released at MPI_Finalize");
    }

    /* ------------------------------------------------------------------ */
    //! MPI_Finalize in a static destructor, after main (as the test suites
    //! of muGrid do it)
    struct FinalizesMpi {
        ~FinalizesMpi() {
            MPI_Finalize();
            std::cout << "lifecycle: static destructor state="
                      << muGrid::to_string(Runtime::get().get_state())
                      << " trigger=" << Runtime::get().get_teardown_trigger()
                      << " released=" << joined() << std::endl;
        }
    };

    void finalize_in_static_destructor() {
        MPI_Init(nullptr, nullptr);
        static FinalizesMpi finalizer{};
        static muGrid::Communicator comm{MPI_COMM_WORLD};
        release_named("resource");
        check(comm.sum(1) == comm.size(), "MPI works");
    }

    /* ------------------------------------------------------------------ */
    //! An MPI with too low a thread level is refused, before it is used
    void thread_level_too_low() {
        MPI_Init(nullptr, nullptr);  // MPI_THREAD_SINGLE
        check(Runtime::get().get_required_thread_level() ==
                  Runtime::ThreadLevel::Single,
              "the C++ library needs no threads");
        Runtime::get().require_thread_level(Runtime::ThreadLevel::Serialized);
        Runtime::get().require_thread_level(Runtime::ThreadLevel::Single);
        check(Runtime::get().get_required_thread_level() ==
                  Runtime::ThreadLevel::Serialized,
              "the requirement only rises");
        std::string message{};
        try {
            muGrid::Communicator comm{MPI_COMM_WORLD};
        } catch (const muGrid::RuntimeError & error) {
            message = error.what();
        }
        check(message.find("thread level 'single'") != std::string::npos &&
                  message.find("at least 'serialized'") != std::string::npos,
              "communicator refused: " + message);
        message.clear();
        try {
            muGrid::Communicator::world();
        } catch (const muGrid::RuntimeError & error) {
            message = error.what();
        }
        check(message.find("at least 'serialized'") != std::string::npos,
              "world() refused: " + message);
        check(!Runtime::get().is_attached_to_mpi(), "not attached");
        MPI_Finalize();
    }

    /* ------------------------------------------------------------------ */
    //! Raising the requirement above what an MPI in use grants is refused
    void thread_level_raised_too_late() {
        MPI_Init(nullptr, nullptr);  // MPI_THREAD_SINGLE
        {
            muGrid::Communicator comm{MPI_COMM_WORLD};
            check(Runtime::get().is_attached_to_mpi(), "attached");
            bool thrown{false};
            try {
                Runtime::get().require_thread_level(
                    Runtime::ThreadLevel::Serialized);
            } catch (const muGrid::RuntimeError &) {
                thrown = true;
            }
            check(thrown, "requirement refused");
            check(Runtime::get().get_required_thread_level() ==
                      Runtime::ThreadLevel::Single,
                  "requirement unchanged");
        }
        MPI_Finalize();
    }
#endif  // WITH_MPI

}  // namespace

namespace {

    //! Cancels its registration when it goes, as an open file does
    struct Owner {
        Runtime::Token token{0};
        ~Owner() { Runtime::get().cancel(this->token); }
    };

    /* ------------------------------------------------------------------ */
    //! Cancelling a callback that holds the last reference to an object
    //! that cancels in its destructor
    void cancel_destroys_owner() {
        auto & runtime{Runtime::get()};
        Runtime::Token token{0};
        {
            auto owner{std::make_shared<Owner>()};
            owner->token = runtime.on_teardown("other", []() {});
            token = runtime.on_teardown("owner", [owner]() {});
        }
        check(runtime.get_nb_registered() == 2, "two registered");
        runtime.cancel(token);  // would not return if it deadlocked
        check(runtime.get_nb_registered() == 0, "both gone");
    }

    /* ------------------------------------------------------------------ */
    //! Teardown and cancel on a second thread wait for a callback that is
    //! running on the first
    void concurrent_teardown() {
        auto & runtime{Runtime::get()};
        std::atomic<bool> started{false}, finished{false};
        std::atomic<int> nb_run{0};
        runtime.on_teardown("first registered, runs last",
                            [&nb_run]() { ++nb_run; });
        const auto slow{runtime.on_teardown("slow", [&]() {
            started = true;
            // From the thread that tears down: returns at once
            Runtime::get().teardown("nested");
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            ++nb_run;
            finished = true;
        })};
        std::thread first{[]() { Runtime::get().teardown("explicit"); }};
        while (!started) {
            std::this_thread::yield();
        }
        std::thread canceller{[&]() {
            Runtime::get().cancel(slow);
            check(finished, "cancel returned after the callback");
        }};
        runtime.teardown("second");
        check(finished && nb_run == 2,
              "second teardown returned after all callbacks");
        check(runtime.get_teardown_trigger() == "explicit", "first trigger");
        first.join();
        canceller.join();
        check(runtime.get_teardown_errors().empty(), "no errors");
    }

#ifdef WITH_MPI
    /* ------------------------------------------------------------------ */
    //! A resource registered under the application's MPI, without any
    //! muGrid communicator, is released at its MPI_Finalize
    void register_without_communicator() {
        std::atexit(&report_at_exit);
        MPI_Init(nullptr, nullptr);
        release_named("resource");
        check(Runtime::get().is_attached_to_mpi(), "attached by registering");
        MPI_Finalize();
        check(joined() == "resource", "released at MPI_Finalize");
    }
#endif  // WITH_MPI

}  // namespace

int main(int argc, char * argv[]) {
    const std::string mode{argc > 1 ? argv[1] : ""};
    if (mode == "callbacks") {
        callbacks();
    } else if (mode == "cancel_in_teardown") {
        cancel_in_teardown();
    } else if (mode == "cancel_destroys_owner") {
        cancel_destroys_owner();
    } else if (mode == "concurrent_teardown") {
        concurrent_teardown();
    } else if (mode == "serial") {
        serial();
#ifdef WITH_MPI
    } else if (mode == "application_owns_mpi") {
        application_owns_mpi();
    } else if (mode == "register_without_communicator") {
        register_without_communicator();
    } else if (mode == "mugrid_owns_mpi") {
        mugrid_owns_mpi();
    } else if (mode == "explicit_finalize") {
        explicit_finalize();
    } else if (mode == "finalize_leaves_foreign_mpi") {
        finalize_leaves_foreign_mpi();
    } else if (mode == "finalize_in_static_destructor") {
        finalize_in_static_destructor();
    } else if (mode == "thread_level_too_low") {
        thread_level_too_low();
    } else if (mode == "thread_level_raised_too_late") {
        thread_level_raised_too_late();
#endif  // WITH_MPI
    } else {
        std::cout << "lifecycle: unknown mode '" << mode << "'" << std::endl;
        return 2;
    }
    std::cout << "lifecycle: " << mode << " checked, failed=" << nb_failed
              << std::endl;
    return nb_failed == 0 ? 0 : 1;
}
