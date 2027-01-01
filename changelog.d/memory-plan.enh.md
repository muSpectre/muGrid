`muGrid.memory`: every buffer is listed (`plan`), and after `commit()` a new one raises a
`MemoryError` (`recommit`, `set_strict`); kernels of an iteration no longer allocate per call
