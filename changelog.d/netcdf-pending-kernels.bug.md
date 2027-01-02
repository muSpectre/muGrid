File I/O waits for running GPU kernels before it accesses fields in unified memory;
it could store outdated values or lose what it read
