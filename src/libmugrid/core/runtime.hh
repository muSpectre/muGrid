/**
 * @file   core/runtime.hh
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


#ifndef SRC_LIBMUGRID_CORE_RUNTIME_HH_
#define SRC_LIBMUGRID_CORE_RUNTIME_HH_

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace muGrid {

    /**
     * The one object per process that owns the order in which muGrid's
     * process-wide resources are released.
     *
     * Resources that must be gone before MPI is (open parallel files now;
     * later the memory arena and the execution backend) register a release
     * callback here. Teardown runs the callbacks once, newest first, at
     * whichever of these comes first:
     *
     *  - the start of MPI_Finalize, whoever calls it (mpi4py at interpreter
     *    exit, the application, muGrid): MPI then deletes the attributes of
     *    MPI_COMM_SELF, and the runtime keeps one there for that purpose;
     *  - the Python module's exit handler;
     *  - the end of `main` of a C++ program (`std::atexit`), where MPI is
     *    then also finalised if muGrid started it;
     *  - an explicit `teardown()`.
     *
     * Nothing here runs at library load or at static initialisation, and
     * nothing depends on the order in which objects are destroyed at exit:
     * an object that outlives teardown finds its resource released and its
     * destructor has nothing left to do.
     *
     * The runtime starts with the first thing that needs it (the first MPI
     * communicator, the first registered callback), never at import. Once
     * torn down it stays so: serial work goes on, without the guarantee
     * that later resources are released in order.
     */
    class Runtime {
       public:
        enum class State { NotStarted, Running, TornDown };

        //! The thread levels of MPI, in MPI's order
        enum class ThreadLevel { Single, Funneled, Serialized, Multiple };

        //! Identifies a registered callback; 0 is never a valid token
        using Token = std::size_t;

        //! The runtime of this process
        static Runtime & get();

        Runtime(const Runtime &) = delete;
        Runtime & operator=(const Runtime &) = delete;

        State get_state() const;

        /**
         * Register `release` to run at teardown. Callbacks run newest
         * first, each at most once, and may themselves cancel tokens. An
         * exception from one is recorded (`get_teardown_errors`) and does
         * not keep the others from running. Returns 0, having registered
         * nothing, if the runtime is already torn down.
         */
        Token on_teardown(const std::string & what,
                          std::function<void()> release);

        //! Forget a callback (its resource was released in the ordinary
        //! way). Unknown tokens and 0 are ignored. If teardown is running
        //! the callback on another thread, returns when it is through, so
        //! that what the callback uses can be freed afterwards.
        void cancel(Token token);

        //! Number of callbacks waiting for teardown
        std::size_t get_nb_registered() const;

        /**
         * Run the callbacks and mark the runtime torn down. Does nothing
         * the second time. `trigger` says who asked, for
         * `get_teardown_trigger`.
         */
        void teardown(const std::string & trigger = "explicit") noexcept;

        //! Who triggered teardown: "MPI_Finalize", "atexit", "python",
        //! "finalize_mpi" or "explicit"; empty before teardown
        std::string get_teardown_trigger() const;

        //! What went wrong in teardown callbacks, as "what: message"
        std::vector<std::string> get_teardown_errors() const;

        /**
         * The thread level muGrid needs from MPI; calls only ever raise it.
         * The C++ library needs `Single` (it makes its MPI calls from the
         * thread it is called on); the Python binding needs `Serialized`
         * (it releases the GIL around MPI calls, which may then come from
         * any thread, one at a time). Throws if MPI is already in use with
         * a lower level than asked for.
         */
        void require_thread_level(ThreadLevel level);

        ThreadLevel get_required_thread_level() const;

        /**
         * Take note of a running MPI: check that it grants the required
         * thread level, and put the teardown attribute on MPI_COMM_SELF.
         * Called wherever muGrid first meets MPI (starting it itself, or a
         * communicator handed in). Does nothing if MPI is not running, in
         * a build without MPI, or if it has been done. Throws a
         * RuntimeError if the thread level is too low.
         */
        void attach_mpi();

        //! Whether the teardown attribute is on MPI_COMM_SELF
        bool is_attached_to_mpi() const;

       private:
        Runtime() = default;
        ~Runtime() = default;
        void start_locked();
        struct Impl;
        Impl & impl() const;
    };

    //! "not started", "running" or "torn down"
    std::string to_string(Runtime::State state);

    //! "single", "funneled", "serialized" or "multiple"
    std::string to_string(Runtime::ThreadLevel level);

}  // namespace muGrid

#endif  // SRC_LIBMUGRID_CORE_RUNTIME_HH_
