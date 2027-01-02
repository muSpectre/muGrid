import numpy as np
import muGrid

if not muGrid.has_netcdf:
    print("IO example is skipped: muGrid was built without NetCDF support")
    exit(0)

# Three dimensional grid
nb_grid_pts = (11, 12, 13)
fc = muGrid.GlobalFieldCollection(nb_grid_pts, nb_sub_pts={"element": 5})

# Get a tensor-field (for example to represent the strain)
strain = fc.real_field("strain", (3, 3), "element")

# Fill the field with random numbers
strain.s[...] = np.random.rand(*((3, 3, 5) + nb_grid_pts))

# Initialize a file I/O object (using string for open mode)
with muGrid.FileIONetCDF("example.nc", open_mode="overwrite") as file:
    file.register_field_collection(fc)  # Register the fields with the file
    file.append_frame().write()  # Write all fields of the collection

# The file has one variable per field, over named dimensions: "strain" has
# (frame, i, j, element, x, y, z). Any NetCDF tool reads it, for example
try:
    import xarray
except ImportError:
    print("Install xarray to see the file as labelled arrays")
else:
    with xarray.open_dataset("example.nc") as data:
        print(data.strain.dims)
        # mean over the five sub-points of the xy-component of the last frame
        print(data.strain.isel(frame=-1, i=0, j=1).mean("element").shape)
