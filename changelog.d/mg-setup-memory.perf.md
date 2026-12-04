The multigrid setup keeps no double copies of the stencils and frees its check vectors:
about 250 bytes per voxel less at the peak; its Jacobi step and casts run on contiguous buffers
