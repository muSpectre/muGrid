Open NetCDF files are closed before MPI shuts down, whoever finalizes it and in whichever order Python,
mpi4py and muGrid exit; C++ programs that let muGrid start MPI need not finalize it themselves
