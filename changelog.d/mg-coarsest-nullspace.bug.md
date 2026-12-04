The multigrid's coarsest solve removes the translations exactly, not by a cut-off: grids
from 1024^2 no longer stop CG ("r^T M r is not positive"), single precision keeps soft modes
