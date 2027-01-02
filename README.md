# blood-hdf5

Reads and writes [HDF5](https://www.hdfgroup.org/solutions/hdf5/) files in pure
[Blood](https://blood-lang.org), without the C library.

```
blood pkg add github:akirasosa/blood-hdf5@v0.1.0 --name hdf5 --caps Fs
```

## Reading

```blood
fn read_example() needs { std.sys.Fs, std.sys.Stdio } fails { std.sys.IoError, hdf5.Error } {
    let bytes = std.sys.Fs.read("scan.h5")?
    let f = hdf5.File.parse(bytes)?
    for p in f.paths()? { std.sys.Stdio.eprintln(p) }

    let ds = f.dataset("/entry/images")?
    // One image of a stack. Only the chunks it touches are unpacked.
    let image = f.read_slice(ds, [5, 0, 0], [1, ds.dims[1], ds.dims[2]])?
    let pixels = image.values<u16>()?
    let unit = f.attribute("/entry/images", "unit")?.text()?
    std.sys.Stdio.eprintln("${pixels.len()} pixels in $unit")
}
```

A virtual dataset takes its values from other files. `File.read_virtual` and `File.read_virtual_slice`
read those too. Pass them the folder of the file, since the names of the other files are relative to it.

## Writing

```blood
fn write_example() needs { std.sys.Fs } fails { std.sys.IoError, hdf5.Error } {
    let w = hdf5.Writer.new()
    w.write<f64>("/run/temperature", [2, 3], [20.1, 20.4, 20.2, 19.8, 19.9, 20.0])?
    w.attribute_text("/run/temperature", "unit", "°C")?
    w.write_with<u16>("/run/image", [512, 512], Vec.filled(512 * 512, 7u16), hdf5.Storage { gzip: .Some(4), shuffle: true })?
    std.sys.Fs.write("run.h5", w.finish()?)?
}
```

The whole file is built in memory. `Storage` also sets LZF, LZ4, Zstandard or Bitshuffle, the chunk
shape, checksums, the fill value and how far a dataset can grow. `Writer.write_array` writes values of
any type, including those read from another file.

## What works

| | Reading | Writing |
|---|---|---|
| Groups; hard, soft and external links | yes | yes |
| Attributes | yes | up to 64 KB each |
| Integers and floats of up to 64 bits, `bool`, text, enums, compounds, arrays, opaque values, variable-length lists | yes | yes |
| Larger numbers, such as `long double` | as bytes | no |
| Contiguous and chunked datasets, resizable or not | yes | yes |
| gzip, shuffle, Fletcher-32 | yes | yes |
| LZF, LZ4, Zstandard, Bitshuffle | yes | yes |
| szip, N-bit, scale-offset | yes | no |
| Virtual datasets | mostly (see below) | no |
| Named datatypes | yes | no |
| Object and region references | as bytes | no |

It reads every version of the format up to HDF5 2.0, and writes files that HDF5 1.8 and later can read.
LZF, LZ4, Zstandard and Bitshuffle aren't part of the HDF5 library: it needs their plugins, which
`hdf5plugin` has for Python. h5py has LZF itself.

It can't change an existing file. It also can't read:

- Blosc, Blosc2, LZO, bzip2 and other filters that aren't in the table
- datasets whose values are in separate files that aren't HDF5
- messages shared across a file (`SOHM`), and files whose offsets aren't 8 bytes long
- groups and attributes in a compressed heap
- virtual datasets of variable-length values, with selections that aren't a regular grid, or that
  convert anything but numbers

These fail with `Error.Unsupported`. The rest of the file can still be read, except when the offsets
have another size.

## Files you don't trust

A damaged file gives an `Error`, not a crash. But a small file can be made so that reading it takes
minutes and many gigabytes, for example by using the same bytes thousands of times. Read such files in
a process with limits on time and memory.

`File.with_max_bytes` limits the size of the values that one read returns, by default to 16 GiB. The
memory used can be several times that, most of all for many short texts.

A virtual dataset can name any file on the computer, and `File.read_virtual` opens that file, as in the
HDF5 library. `File.virtual_files` lists the names in the dataset, but those files can lead to others.
So use `File.read_virtual` on such a dataset only in a process that can't open anything private.
`File.read` never opens a file. The programs in `examples` follow links and virtual datasets.

## Tests

The results below are from 30 December 2026, with Blood 0.0.28, h5py 3.16.0 and HDF5 2.0.0.

`tools/compare.py` compared every link, attribute and value with h5py, in 385 files from the test suite
of HDF5 1.14.6, 70 from PyTables 3.12.0, 9 from X-ray and electron detectors, and 11 made to cover the
format. There were no differences in what both could read.

`tools/compare_written.py` copied those files with this package and read the copies with h5py. Apart
from what the table rules out, they had the same links, attributes, types and values. One file with
1 GiB of values was left out.

`tools/fuzz.py` damaged files 30,000 times, with checksum tests switched off so that the damage reached
the rest of the code. None of them caused a crash or a hang. In another 30,000, one needed more than
3 GB of memory.

`blood test` repeats a small part of this, and CI compares generated files with h5py.

## Speed

Opening a file and reading it image by image into numbers, on one core of a 2.3 GHz Xeon:

| | blood-hdf5 | h5py |
|---|---|---|
| 3 images of 18 megapixels, Bitshuffle and LZ4 | 56 ms | 69 ms |
| 50 images of 1 megapixel, shuffle and gzip | 81 ms | 347 ms |

These are medians with the files already in memory. h5py used the wheels from PyPI, whose Bitshuffle is
built for older processors (SSE2), while Blood builds for AVX2.

## Examples

`examples/h5` is a command-line tool:

```
blood build h5.main -o h5
./h5 list scan.h5
./h5 show scan.h5 /entry/images
./h5 repack scan.h5 smaller.h5 6
./h5 repack scan.h5 faster.h5 bitshuffle-lz4
```

`examples/spots` finds diffraction spots in detector images. On the one dataset it was compared on, it
found the same spots as [DIALS](https://dials.github.io) with its default settings.

## License

MIT, except for `examples/spots`. That follows DIALS, and is under its BSD 3-Clause license
(`examples/spots/LICENSE-DIALS`).
