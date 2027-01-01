import numpy as np
import muGrid

# Two dimensional grid
nb_grid_pts = (11, 12, 13)
fc = muGrid.GlobalFieldCollection(nb_grid_pts, nb_sub_pts={"element": 5})

# Get a tensor-field (for example to represent the strain)
strain = fc.real_field("strain", (3, 3), "element")

# Fill the field with random numbers
strain.s[...] = np.random.rand(*((3, 3, 5) + nb_grid_pts))

# The pixel accessor `p` yields the same field with the sub-points merged
# into the last component axis, the sub-points fastest: entry 5 * j + q of
# that axis is component j on sub-point q
strain.p[...] = np.random.rand(*((3, 3 * 5) + nb_grid_pts))
assert np.array_equal(strain.p[1, 5 * 2 + 4], strain.s[1, 2, 4])
