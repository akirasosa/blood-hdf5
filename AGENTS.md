# blood-hdf5

- `blood check`, `blood test` and `blood lint` before a commit. `blood guide` explains the language.
- Mark everything that isn't part of the API `priv`: Blood exports what has no mark.
- Never trust a number from a file. `span`, `uint` and `address` (hdf5/hdf5.blood) check offsets, and
  `plus`, `times` and `product` check sizes. After changing a reader, run `tools/fuzz.py`.
- h5py decides what is right. After changing how files are read or written, run `tools/compare.py` or
  `tools/compare_written.py` on files from `tools/make_fixtures.py`. Reading back with this package
  doesn't show what the HDF5 library misses.
