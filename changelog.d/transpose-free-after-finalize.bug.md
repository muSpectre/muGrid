A distributed FFT engine that is still alive when Python exits no longer aborts the run with "MPI_Type_free()
called after MPI_FINALIZE" (exit code 14); every MPI script that kept an engine to the end ended this way
