File I/O allocates one staging buffer at registration (`staging_buffer_size`), none per
frame; local collections are stored by CF gathering and read on any decomposition
