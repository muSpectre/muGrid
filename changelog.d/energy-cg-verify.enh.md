A solve stopped on the energy-error estimate can be checked against the true residual
before it returns (`verify=True`); a float32 solve can otherwise return up to 74 times over
the tolerance on ill-conditioned systems
