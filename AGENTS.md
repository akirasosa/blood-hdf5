# blood-hdf5

- `mise run check` passes before a commit. `blood guide` explains the language.
- Mark everything that isn't part of the API `priv`: Blood exports what has no mark.
- Never trust a number from a file. `span`, `uint` and `address` (hdf5/hdf5.blood) check offsets, and
  `plus`, `times` and `product` check sizes. After changing a reader, run `mise run fuzz`.
- h5py decides what is right, and the check compares with it. Reading back with this package doesn't
  show what the HDF5 library misses.
