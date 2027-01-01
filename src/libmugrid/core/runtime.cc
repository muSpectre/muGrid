/**
 * @file   core/runtime.cc
 *
 * @author Lars Pastewka <lars.pastewka@imtek.uni-freiburg.de>
 *
 * @date   31 Dec 2026
 *
 * @brief  The one owner of process-wide start-up and teardown order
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


#include "core/runtime.hh"

#include "core/environment.hh"
#include "core/exception.hh"
#include "mpi/mpi_environment.hh"

#ifdef WITH_MPI
#include <mpi.h>
#endif

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <sstream>
#include <thread>
#include <utility>

namespace muGrid {

    struct Runtime::Impl {
        struct Entry {
            Token token;
            std::string what;
            std::function<void()> release;
        };

        mutable std::mutex mutex{};
        State state{State::NotStarted};
        std::vector<Entry> entries{};
        Token next_token{1};
        std::string trigger{};
        std::vector<std::string> errors{};
        ThreadLevel required{ThreadLevel::Single};
        //! Read without the lock on the fast path of attach_mpi()
        std::atomic<bool> attached{false};
        bool exit_handler_registered{false};
        //! Teardown in progress: who runs it, which callback is running,
        //! and whether all have run. Other threads wait on `progress`.
        std::condition_variable progress{};
        std::thread::id teardown_thread{};
        Token running{0};
        bool teardown_done{false};
    };

    Runtime & Runtime::get() {
        // Never destroyed: teardown can be asked for from an exit handler
        // or from MPI_Finalize in a static destructor, after the statics
        // of this library are gone.
        static Runtime * runtime{new Runtime{}};
        return *runtime;
    }

    Runtime::Impl & Runtime::impl() const {
        static Impl * impl{new Impl{}};
        return *impl;
    }

    namespace {

        //! `std::atexit` handler: the end of `main` of a C++ program. Under
        //! Python the module's exit handler has done all of this before.
        void at_process_exit() {
            Runtime::get().teardown("atexit");
            try {
                if (environment_flag("MUGRID_MPI_FINALIZE") != 0) {
                    finalize_mpi();
                }
            } catch (...) {  // NOLINT: nothing can be done about it here
            }
        }

#ifdef WITH_MPI
        //! Delete callback of the attribute on MPI_COMM_SELF: MPI calls it
        //! at the start of MPI_Finalize, while MPI can still be used
        int at_mpi_finalize(MPI_Comm, int, void *, void *) {
            Runtime::get().teardown("MPI_Finalize");
            return MPI_SUCCESS;
        }

        Runtime::ThreadLevel thread_level_of(int mpi_level) {
            if (mpi_level == MPI_THREAD_MULTIPLE) {
                return Runtime::ThreadLevel::Multiple;
            } else if (mpi_level == MPI_THREAD_SERIALIZED) {
                return Runtime::ThreadLevel::Serialized;
            } else if (mpi_level == MPI_THREAD_FUNNELED) {
                return Runtime::ThreadLevel::Funneled;
            }
            return Runtime::ThreadLevel::Single;
        }

        //! Throws unless the running MPI grants `required`
        void check_thread_level(Runtime::ThreadLevel required) {
            int provided{MPI_THREAD_SINGLE};
            MPI_Query_thread(&provided);
            const auto granted{thread_level_of(provided)};
            if (granted < required) {
                std::stringstream error{};
                error << "MPI was initialised with thread level '"
                      << to_string(granted) << "', but muGrid needs at "
                      << "least '" << to_string(required) << "'. Initialise "
                      << "MPI with MPI_Init_thread and that level (with "
                      << "mpi4py: set mpi4py.rc.thread_level before "
                      << "importing mpi4py.MPI), or let muGrid start MPI.";
                throw RuntimeError(error.str());
            }
        }
#endif  // WITH_MPI

    }  // namespace

    Runtime::State Runtime::get_state() const {
        std::lock_guard<std::mutex> lock{this->impl().mutex};
        return this->impl().state;
    }

    void Runtime::start_locked() {
        auto & impl{this->impl()};
        if (impl.state == State::NotStarted) {
            impl.state = State::Running;
        }
        if (!impl.exit_handler_registered) {
            impl.exit_handler_registered = true;
            std::atexit(&at_process_exit);
        }
    }

    Runtime::Token Runtime::on_teardown(const std::string & what,
                                        std::function<void()> release) {
        // A resource registered while somebody else's MPI runs is released
        // at its MPI_Finalize also if no communicator was ever made
        this->attach_mpi();
        auto & impl{this->impl()};
        std::lock_guard<std::mutex> lock{impl.mutex};
        if (impl.state == State::TornDown) {
            return 0;
        }
        this->start_locked();
        const Token token{impl.next_token++};
        impl.entries.push_back({token, what, std::move(release)});
        return token;
    }

    void Runtime::cancel(Token token) {
        if (token == 0) {
            return;
        }
        auto & impl{this->impl()};
        // Destroyed after the lock is released: what the callback captured
        // may itself cancel a token when it goes
        Impl::Entry cancelled{};
        std::unique_lock<std::mutex> lock{impl.mutex};
        for (auto entry{impl.entries.begin()}; entry != impl.entries.end();
             ++entry) {
            if (entry->token == token) {
                cancelled = std::move(*entry);
                impl.entries.erase(entry);
                return;
            }
        }
        // Not waiting: teardown took it. If another thread is running it
        // right now, wait until it is through, so that the caller can free
        // what the callback uses. (The callback itself may cancel its own
        // token.)
        if (impl.teardown_thread != std::this_thread::get_id()) {
            impl.progress.wait(
                lock, [&impl, token]() { return impl.running != token; });
        }
    }

    std::size_t Runtime::get_nb_registered() const {
        std::lock_guard<std::mutex> lock{this->impl().mutex};
        return this->impl().entries.size();
    }

    void Runtime::teardown(const std::string & trigger) noexcept {
        auto & impl{this->impl()};
        {
            std::unique_lock<std::mutex> lock{impl.mutex};
            if (impl.state == State::TornDown) {
                // A callback that tears down returns at once; another
                // thread returns when everything is released, since it may
                // go on to finalise MPI
                if (impl.teardown_thread != std::this_thread::get_id()) {
                    impl.progress.wait(
                        lock, [&impl]() { return impl.teardown_done; });
                }
                return;
            }
            // First, so that a callback that registers or tears down finds
            // the runtime gone and does nothing
            impl.state = State::TornDown;
            impl.teardown_thread = std::this_thread::get_id();
            try {
                impl.trigger = trigger;
            } catch (...) {  // NOLINT: the trigger is informational
            }
        }
        while (true) {
            Impl::Entry entry{};
            {
                std::lock_guard<std::mutex> lock{impl.mutex};
                impl.running = 0;
                if (impl.entries.empty()) {
                    impl.teardown_done = true;
                    impl.progress.notify_all();
                    break;
                }
                entry = std::move(impl.entries.back());
                impl.entries.pop_back();
                impl.running = entry.token;
                impl.progress.notify_all();
            }
            // Without the lock: a callback may cancel other tokens
            std::string message{};
            bool failed{false};
            try {
                entry.release();
            } catch (const std::exception & error) {
                failed = true;
                try {
                    message = error.what();
                } catch (...) {  // NOLINT
                }
            } catch (...) {
                failed = true;
            }
            if (failed) {
                try {
                    std::lock_guard<std::mutex> lock{impl.mutex};
                    impl.errors.push_back(
                        entry.what + ": " +
                        (message.empty() ? "unknown error" : message));
                } catch (...) {  // NOLINT
                }
            }
        }
    }

    std::string Runtime::get_teardown_trigger() const {
        std::lock_guard<std::mutex> lock{this->impl().mutex};
        return this->impl().trigger;
    }

    std::vector<std::string> Runtime::get_teardown_errors() const {
        std::lock_guard<std::mutex> lock{this->impl().mutex};
        return this->impl().errors;
    }

    void Runtime::require_thread_level(ThreadLevel level) {
        auto & impl{this->impl()};
        std::lock_guard<std::mutex> lock{impl.mutex};
        if (level <= impl.required) {
            return;
        }
#ifdef WITH_MPI
        if (impl.attached.load() && mpi_initialized() && !mpi_finalized()) {
            check_thread_level(level);
        }
#endif
        impl.required = level;
    }

    Runtime::ThreadLevel Runtime::get_required_thread_level() const {
        std::lock_guard<std::mutex> lock{this->impl().mutex};
        return this->impl().required;
    }

    bool Runtime::is_attached_to_mpi() const {
        return this->impl().attached.load();
    }

    void Runtime::attach_mpi() {
#ifdef WITH_MPI
        auto & impl{this->impl()};
        if (impl.attached.load()) {
            return;
        }
        if (!mpi_initialized() || mpi_finalized()) {
            return;
        }
        std::lock_guard<std::mutex> lock{impl.mutex};
        if (impl.attached.load()) {
            return;
        }
        // Also after teardown, when there is nothing left to register for:
        // a communicator made then still calls MPI from any thread
        check_thread_level(impl.required);
        if (impl.state == State::TornDown) {
            return;
        }
        // Below 'serialized', MPI takes calls only from the thread that
        // initialised it; what follows are such calls
        int provided{MPI_THREAD_SINGLE};
        MPI_Query_thread(&provided);
        if (provided < MPI_THREAD_SERIALIZED) {
            int is_main{1};
            MPI_Is_thread_main(&is_main);
            if (!is_main) {
                std::stringstream error{};
                error << "MPI was initialised with thread level '"
                      << to_string(thread_level_of(provided)) << "', at "
                      << "which only the thread that initialised MPI may "
                      << "call it, but muGrid is first used with MPI from "
                      << "another thread. Use muGrid on that thread first, "
                      << "or initialise MPI with MPI_Init_thread and at "
                      << "least 'serialized'.";
                throw RuntimeError(error.str());
            }
        }
        int keyval{MPI_KEYVAL_INVALID};
        if (MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, &at_mpi_finalize,
                                   &keyval, nullptr) != MPI_SUCCESS ||
            MPI_Comm_set_attr(MPI_COMM_SELF, keyval, nullptr) !=
                MPI_SUCCESS) {
            throw RuntimeError(
                "could not register muGrid's teardown with MPI (an "
                "attribute on MPI_COMM_SELF)");
        }
        // The attribute keeps the keyval alive; the handle is not needed
        MPI_Comm_free_keyval(&keyval);
        this->start_locked();
        impl.attached.store(true);
#endif  // WITH_MPI
    }

    std::string to_string(Runtime::State state) {
        switch (state) {
        case Runtime::State::NotStarted:
            return "not started";
        case Runtime::State::Running:
            return "running";
        default:
            return "torn down";
        }
    }

    std::string to_string(Runtime::ThreadLevel level) {
        switch (level) {
        case Runtime::ThreadLevel::Single:
            return "single";
        case Runtime::ThreadLevel::Funneled:
            return "funneled";
        case Runtime::ThreadLevel::Serialized:
            return "serialized";
        default:
            return "multiple";
        }
    }

}  // namespace muGrid
