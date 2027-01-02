import sys, numpy as np, muGrid
comm = muGrid.Communicator.world()
name = sys.argv[1]
dec = muGrid.CartesianDecomposition(comm, [6, 4, 5], [comm.size, 1, 1], [1, 1, 1], [1, 1, 1], nb_sub_pts={"quad": 2})
fc = dec.collection
u = fc.real_field("u", (3,)); s = fc.real_field("strain", (3, 3), "quad"); n = fc.int_field("ids")
x = dec.icoords
g = (x[0] * 4 + x[1]) * 5 + x[2]
loc = muGrid.LocalFieldCollection(3, "phase")
nloc = int(np.prod(dec.nb_subdomain_grid_pts))
pix = [p for p in range(nloc - 1, -1, -1) if p % 3 == 0]
for p in pix: loc.add_pixel(p)
loc.initialise()
l = loc.real_field("l", (2,))
gflat = g.reshape(-1)
f = muGrid.FileIONetCDF(name, muGrid.OpenMode.Overwrite, comm)
f.register_field_collection(fc); f.register_field_collection(loc)
f.write_global_attribute("note", "old format"); f.write_global_attribute("answer", [42]); f.write_global_attribute("scale", [0.5, 1.5])
en = f.register_frame_variable("energy", [2], np.float64)
for frame in range(2):
    n.s[0] = g + frame
    for c in range(3): u.s[c, 0] = g + 0.25 * c + frame
    for i in range(3):
        for j in range(3):
            for q in range(2): s.s[i, j, q] = g + 0.1 * i + 0.01 * j + 0.001 * q + frame
    for c in range(2): l.s[c, 0] = gflat[pix] * 10 + c + frame
    en[...] = [frame + 0.5, frame + 1.5]
    f.append_frame().write()
f.close()
