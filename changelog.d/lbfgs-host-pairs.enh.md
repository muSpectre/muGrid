The L-BFGS can keep its curvature pairs in host memory, for grids whose device cannot hold
them; the iterates are the same, at the cost of copying the pairs once or twice per iteration
