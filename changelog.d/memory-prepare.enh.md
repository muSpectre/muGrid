`muGrid.Solvers.prepare`, `Preconditioner.prepare` and `FFTEngine.prepare` make work fields and
work areas during the set-up, so that a first solve runs after `muGrid.memory.commit()`
