The multigrid refuses a grid whose coarsest level would exceed 4096 unknowns (100^3 stops at
25^3: a dense solve of 16 GiB) instead of attempting it; the limit is a constructor argument
