An MPI that was started by somebody else with a thread level below `MPI_THREAD_SERIALIZED` is refused by
the Python module with an error that says how to ask for it (with mpi4py: `mpi4py.rc.thread_level`),
at `import muGrid` if MPI is running by then. `FileIONetCDF.close()` on a closed file does nothing;
communicators made after `MPI_Finalize` are serial
