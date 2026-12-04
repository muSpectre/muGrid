The 3D isotropic stiffness operator on GPUs read material values past the end of their
fields when an extent was not a multiple of its tile, which could fail with an illegal address
