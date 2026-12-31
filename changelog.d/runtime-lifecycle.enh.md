A `Runtime` (`core/runtime.hh`) owns the order in which process-wide resources are released: at the
start of `MPI_Finalize`, whoever calls it (through an attribute on `MPI_COMM_SELF`), at interpreter
exit, or at the end of `main` of a C++ program, whichever comes first. NetCDF files that are still open
then are closed, also if their objects are still alive (`FileIONetCDF.is_open`, `muGrid.runtime_state()`).
A C++ program that let µGrid start MPI no longer has to call `finalize_mpi()`
