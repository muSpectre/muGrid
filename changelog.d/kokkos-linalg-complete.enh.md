All of `muGrid.linalg` and the per-mode kernels of the spectral preconditioners can run through
Kokkos (`muGrid.kokkos.set_linalg_enabled`, `MUGRID_LINALG_BACKEND=kokkos`); native is default
