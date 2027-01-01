`FFTEngine` halves the last axis and splits real space along the first axes: `fft` is
`numpy.fft.rfftn`, Fourier fields have shape `(N0, N1, N2/2+1)`
