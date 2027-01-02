The Kokkos kernels of the operators are faster on a GPU: the 3D stiffness works on tiles in
shared memory, and the kernels read their input through the first-level cache
