import numpy as np
import muGrid

# Two dimensional grid
nb_grid_pts = (11, 12, 13)
fc = muGrid.GlobalFieldCollection(nb_grid_pts, nb_sub_pts={"element": 5})

# Get a tensor-field (for example to represent the strain)
strain = fc.real_field("strain", (3, 3), "element")

# Fill the field with random numbers
strain.s[...] = np.random.rand(*((3, 3, 5) + nb_grid_pts))

# The pixel accessor `p` merges the sub-points into the last component axis.
# For a scalar per sub-point that is just the sub-point index...
density = fc.real_field("density", (), "element")
density.p[...] = np.random.rand(*((5,) + nb_grid_pts))
assert density.p.shape == density.s.shape

# ...but for the tensor above it would interleave components and sub-points,
# in an order that depends on how the buffer is laid out, and is refused
try:
    strain.p
except ValueError:
    pass
else:
    raise AssertionError("the pixel view of a tensor on sub-points is refused")
