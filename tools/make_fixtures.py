"""Writes HDF5 files that use as much of the format as h5py can, for tools/compare.py.

usage: make_fixtures.py FOLDER [small]

`small` writes only what the package's own tests need, and beside each file a text with what h5py
reads from it. FOLDER is then hdf5/fixtures.
"""

import sys

import h5py
import hdf5plugin
import numpy as np
from compare import expected
from h5py import h5d, h5p, h5s, h5t

NUMBERS = ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f2", "f4", "f8"]
ALL = slice(0, h5s.UNLIMITED)

rng = np.random.default_rng(5)


def write_low_level(group, name, datatype, values, memory_type=None, properties=None):
    """Writes a dataset with settings that h5py's own functions don't offer."""
    space = h5s.create_simple(values.shape)
    dataset = h5d.create(group.id, name.encode(), datatype, space, properties)
    dataset.write(h5s.ALL, h5s.ALL, values, mtype=memory_type)


def types(f):
    g = f.create_group("types")
    for t in NUMBERS:
        for order in "<>":
            a = rng.integers(0, 256, 24 * int(t[1]), "u1").view(order + t).reshape(4, 6)
            g.create_dataset(f"{t}{'le' if order == '<' else 'be'}", data=a)
    g["bool"] = np.array([[True, False], [False, True]])
    g["complex"] = np.arange(6).astype("c16") * (1 - 2j)
    g.create_dataset(
        "enum", data=[0, 3, -7], dtype=h5py.enum_dtype({"A": 0, "B": 3, "C": -7}, "i2")
    )
    g["fixed"] = np.array([b"a", b"bcd", b""], "S5")
    t = h5t.FORTRAN_S1.copy()
    t.set_size(12)
    t.set_cset(h5t.CSET_UTF8)
    write_low_level(g, "utf8", t, np.array(["é".encode(), "日本語".encode(), b"x"], "S12"), t)
    g.create_dataset("vlen_text", data=["", "one", "日本語", "x" * 5000], dtype=h5py.string_dtype())
    g.create_dataset("vlen_ascii", data=[["a", "b"], ["c", "dd"]], dtype=h5py.string_dtype("ascii"))
    d = g.create_dataset("vlen", (4,), dtype=h5py.vlen_dtype("i4"))
    for i in (0, 1, 3):
        d[i] = np.arange(i * 3)
    d = g.create_dataset(
        "vlen_chunked", (30,), dtype=h5py.vlen_dtype("f8"), chunks=(7,), compression="gzip"
    )
    for i in range(0, 30, 2):
        d[i] = np.arange(i) / 3
    inner = np.dtype([("x", "<i2"), ("y", ">f4", (2, 3))])
    record = np.dtype(
        [
            ("id", "<u8"),
            ("tag", "S3"),
            ("part", inner),
            ("flag", "?"),
            ("text", h5py.string_dtype()),
        ],
        align=True,
    )
    a = np.zeros(5, record)
    a["id"] = range(5)
    a["tag"] = [b"a", b"bb", b"ccc", b"", b"e"]
    a["part"]["y"] = rng.random((5, 2, 3))
    a["text"] = ["", "t1", "é", "long" * 99, "z"]
    g["compound"] = a
    g.create_dataset("compound_chunked", data=a, chunks=(2,), compression="lzf")
    g.create_dataset("array", (2, 3), "(4,)i4")[...] = np.arange(24).reshape(2, 3, 4)
    g["opaque"] = np.array([b"\1\2\3", b"\0\0\7"], "V3")
    g["datetime"] = np.arange(4).astype("M8[s]").astype(h5py.opaque_dtype("M8[s]"))
    g["empty"] = h5py.Empty("f4")
    g["scalar"] = 42
    g["scalar_text"] = "hello"
    g["zero"] = np.zeros((0, 5), "i4")
    g["reference"] = np.array([g["scalar"].ref, g.ref], h5py.ref_dtype)
    g["region"] = np.array([g["i4le"].regionref[1:3, 2:4]], h5py.regionref_dtype)
    f["named"] = np.dtype([("a", "i4"), ("b", h5py.string_dtype())])
    f["named"].attrs["note"] = 1
    g.create_dataset(
        "uses_named", data=np.array([(1, "x"), (2, "yy")], f["named"].dtype), dtype=f["named"]
    )
    g["uses_named"].attrs.create("also", np.array((7, "q"), f["named"].dtype), dtype=f["named"])
    odd = h5t.STD_I32BE.copy()
    odd.set_precision(17)
    odd.set_offset(5)
    write_low_level(g, "odd_int", odd, np.arange(-6, 6, dtype="i4"))
    odd = h5t.IEEE_F32LE.copy()
    odd.set_fields(26, 20, 6, 4, 16)
    odd.set_offset(4)
    odd.set_precision(23)
    odd.set_ebias(31)
    write_low_level(g, "odd_float", odd, np.linspace(-3, 9, 12, dtype="f4"))
    write_low_level(g, "bits", h5t.STD_B16LE, np.arange(5, dtype="u2"), h5t.STD_B16LE)


def storage(f):
    g = f.create_group("storage")
    a = (rng.random((37, 29)) * 1000).astype("i4")
    c = h5p.create(h5p.DATASET_CREATE)
    c.set_layout(h5d.COMPACT)
    write_low_level(g, "compact", h5t.STD_I32LE, a[:9], properties=c)
    g["contiguous"] = a
    g.create_dataset("chunked", data=a, chunks=(10, 7))
    g.create_dataset("unwritten", (50, 5), "i2", fillvalue=-3)
    g.create_dataset("unwritten_chunked", (50, 5), "f4", chunks=(9, 2), fillvalue=1.5)
    d = g.create_dataset("sparse", (100, 90), "u2", chunks=(8, 8), fillvalue=77, compression="gzip")
    d[50:60, 11:30] = 5
    d = g.create_dataset("grown", (5, 9), "i8", chunks=(3, 4), maxshape=(None, 40))
    d[...] = 1
    d.resize((23, 31))
    d[20:, 20:] = 9
    d.resize((21, 25))
    d = g.create_dataset("both", (5, 9), "i4", chunks=(3, 4), maxshape=(None, None), fillvalue=6)
    d[...] = 1
    d.resize((23, 31))
    d[20:, 20:] = 9
    g.create_dataset("deep", data=np.arange(6000).reshape(3, 4, 5, 100), chunks=(2, 3, 2, 30))
    g.create_dataset("fill_text", (3,), h5py.string_dtype(), fillvalue="none")
    g.create_dataset("many_chunks", data=np.arange(5000, dtype="u2"), chunks=(3,), maxshape=(None,))


def filters(f, small):
    g = f.create_group("filters")
    base = np.cumsum(rng.integers(-3, 4, 41 * 53)).reshape(41, 53)
    dtypes = ["u1", "i2", ">i2", "i4", ">i4", "i8", "f4", "f8"]
    if small:
        base = base[:21, :21]
        dtypes = ["u1", ">i2", "i4", "f8"]
    plugins = {
        "lz4": hdf5plugin.LZ4(nbytes=700),
        "zstd": hdf5plugin.Zstd(),
        "bitshuffle": hdf5plugin.Bitshuffle(cname="none"),
        "bitshuffle_lz4": hdf5plugin.Bitshuffle(nelems=64),
        "bitshuffle_zstd": hdf5plugin.Bitshuffle(cname="zstd"),
    }
    plain = {
        "gzip": {"compression": "gzip", "compression_opts": 9},
        "lzf": {"compression": "lzf"},
        "shuffle": {"shuffle": True},
        "fletcher32": {"fletcher32": True},
        "all": {"compression": "gzip", "shuffle": True, "fletcher32": True},
        "lzf_shuffle": {"compression": "lzf", "shuffle": True},
    }
    for t in dtypes:
        a = base.astype(t)
        n = t.replace(">", "be_")
        for name, options in {**plain, **plugins}.items():
            g.create_dataset(f"{name}_{n}", data=a, chunks=(20, 17), **options)
        for ppb, mode in ((8, "nn"), (16, "ec"), (32, "nn")):
            g.create_dataset(
                f"szip_{mode}{ppb}_{n}",
                data=a,
                chunks=(20, 17 if small else 34),
                compression="szip",
                compression_opts=(mode, ppb),
            )
        count = 512 if small else 4096
        noise = rng.integers(0, 256, count * np.dtype(t).itemsize, "u1").view(t)
        g.create_dataset(
            f"szip_noise_{n}",
            data=noise.reshape(-1, 64),
            chunks=(8 if small else 32, 64),
            compression="szip",
            compression_opts=("nn", 16),
        )
        z = np.zeros((200, 100), t)
        z[3, 50:60] = 5
        z[150] = 9
        g.create_dataset(
            f"szip_zeros_{n}",
            data=z,
            chunks=(200, 100),
            compression="szip",
            compression_opts=("nn", 8),
        )
        for so in (0, 9) if "f" not in t else (2, 4):
            g.create_dataset(f"scaleoffset{so}_{n}", data=a, chunks=(20, 17), scaleoffset=so)
            d = g.create_dataset(
                f"scaleoffset{so}_fill_{n}",
                a.shape,
                t,
                chunks=(20, 17),
                scaleoffset=so,
                fillvalue=3,
            )
            d[:18, 5:] = a[:18, 5:]
    g.create_dataset(
        "noise", data=rng.integers(0, 1 << 60, (30, 30)), chunks=(30, 30), compression="lzf"
    )

    def nbit(name, t, a, mem=None):
        c = h5p.create(h5p.DATASET_CREATE)
        c.set_chunk((7,))
        c.set_filter(5, 0, ())
        write_low_level(g, name, t, a, mem, c)

    for size in (h5t.STD_I32LE, h5t.STD_I32BE):
        t = size.copy()
        t.set_precision(17)
        t.set_offset(5)
        nbit("nbit_" + ("le" if size == h5t.STD_I32LE else "be"), t, np.arange(-10, 10, dtype="i4"))
    inner = h5t.STD_U16LE.copy()
    inner.set_precision(11)
    t = h5t.create(h5t.COMPOUND, 24)
    t.insert(b"a", 0, h5t.STD_I32BE)
    t.insert(b"b", 6, inner)
    t.insert(b"c", 10, h5t.array_create(inner, (3,)))
    t.insert(b"d", 16, h5t.FORTRAN_S1.copy())
    a = np.zeros(20, [("a", "i4"), ("b", "u2"), ("c", "u2", 3), ("d", "S1")])
    a["a"] = range(-9, 11)
    a["b"] = range(20)
    a["c"] = rng.integers(0, 2000, (20, 3))
    a["d"] = b"k"
    nbit("nbit_compound", t, a)


def groups(f, many):
    g = f.create_group("groups")
    for i in range(many):
        g.create_group(f"n{i:04}")["leaf"] = i
    g["soft"] = h5py.SoftLink("/types/i4le")
    g["relative"] = h5py.SoftLink("n0001/leaf")
    g["dangling"] = h5py.SoftLink("/nowhere")
    g["external"] = h5py.ExternalLink("other.h5", "/x/y")
    g["hard"] = g["n0002"]
    g["n0002"]["loop"] = g
    g["日本語"] = 1
    g.create_group("empty")
    o = f.create_group("ordered", track_order=True)
    for n in ["zebra", "apple", "mango"]:
        o[n] = len(n)
        o.attrs[n] = n
    a = f.create_group("attributes").attrs
    a["text"] = "héllo"
    a["texts"] = ["a", "bb"]
    a["bytes"] = np.bytes_("raw")
    a["number"] = 3.5
    a["grid"] = np.arange(12).reshape(3, 4)
    a["empty"] = h5py.Empty("i4")
    a["flag"] = True
    b = f.create_group("attributes/many").attrs
    for i in range(many):
        b[f"a{i:03}"] = np.arange(i % 7)


def make(path, many=60, small=False, **options):
    with h5py.File(path, "w", **options) as f:
        types(f)
        storage(f)
        filters(f, small)
        groups(f, many)
        # The oldest format has no room for an attribute of this size.
        if "libver" in options:
            f["attributes"].attrs["large"] = np.arange(20000.0)


def sources(folder):
    """The files that the virtual datasets take their values from."""
    for i in range(4):
        with h5py.File(f"{folder}/part{i}.h5", "w") as p:
            p.create_dataset(
                "data",
                data=(np.arange(40) + 100 * i).reshape(5, 8) * 1000,
                dtype=("<i4", ">i8")[i % 2],
                chunks=(2, 3),
            )
            p.create_dataset(
                "grown", data=np.full((3 + i, 8), i), maxshape=(None, 8), chunks=(2, 8)
            )
            p["100%b"] = p["grown"]


def source(file, name="data"):
    return h5py.VirtualSource(file, name, (5, 8))


def growing_source(file, name):
    return h5py.VirtualSource(file, name, (3, 8), maxshape=(None, 8))


def virtual(folder):
    with h5py.File(f"{folder}/virtual.h5", "w", libver="latest") as f:
        f["same"] = np.arange(60).reshape(6, 10)
        v = h5py.VirtualLayout((5, 5, 8), "<i4")
        for i in range(5):
            v[i] = source(f"part{i}.h5")
        f.create_virtual_dataset("stack", v, fillvalue=-1)
        v = h5py.VirtualLayout((5, 5, 8), "<u2")
        for i in range(4):
            v[i] = source(f"part{i}.h5")
        f.create_virtual_dataset("narrow", v)
        v = h5py.VirtualLayout((20, 4), "<f4")
        for i in range(4):
            v[i::4] = source(f"part{i}.h5")[:, ::2]
        f.create_virtual_dataset("woven", v)
        link = h5py.VirtualLayout((5, 8), "i8")
        link[:] = source("lists.h5", "linked")
        f.create_virtual_dataset("through_link", link)
        v = h5py.VirtualLayout((5, 8), "i8")
        v[:] = source("/moved/away/part1.h5")
        f.create_virtual_dataset("moved", v)
        v = h5py.VirtualLayout((8, 6), "i4", (None, None))
        v[ALL, 0:3] = growing_source("part2.h5", "grown")[ALL, 0:3]
        v[7, 3:6] = source("part0.h5")[0, 0:3]
        f.create_virtual_dataset("mixed", v)


def lists(folder):
    """Virtual datasets in the older format, which lists the blocks of a selection one by one."""
    with h5py.File(f"{folder}/lists.h5", "w") as f:
        v = h5py.VirtualLayout((10, 8), "<i8")
        for i in range(2):
            v[i::2] = source(f"part{i}.h5")
        f.create_virtual_dataset("woven", v)
        v = h5py.VirtualLayout((6, 6), "<f4")
        v[::2, 1::3] = source("part1.h5")[1:4, 2:4]
        f.create_virtual_dataset("both_ways", v, fillvalue=-2)
        f["linked"] = h5py.ExternalLink("part1.h5", "/data")
        v = h5py.VirtualLayout((3, 10), "i8")
        v[:] = h5py.VirtualSource(".", "same", (6, 10))[1::2]
        f.create_virtual_dataset("itself", v)
        v = h5py.VirtualLayout((3, 8), "i8", (None, 8))
        v[ALL, :] = growing_source("part2.h5", "100%%b")[ALL, :]
        f.create_virtual_dataset("grows", v)
        v = h5py.VirtualLayout((1, 5, 8), "i4", (None, 5, 8))
        v[ALL, :, :] = source("part%b.h5")
        f.create_virtual_dataset("counted", v)


def main():
    folder, small = sys.argv[1], sys.argv[2:] == ["small"]
    if small:
        make(f"{folder}/old.h5", many=20, small=True)
        make(f"{folder}/new.h5", many=20, small=True, libver="latest")
    else:
        make(f"{folder}/earliest.h5")
        make(f"{folder}/latest.h5", libver="latest")
        make(f"{folder}/v110.h5", libver=("v110", "v110"))
        make(f"{folder}/v18.h5", libver=("v108", "v108"), many=700)
        make(f"{folder}/userblock.h5", userblock_size=1024, many=3)
    sources(folder)
    virtual(folder)
    lists(folder)
    if not small:
        return
    for name in ["old", "new", "virtual", "lists"]:
        # The same lines as `h5 digest` prints.
        lines = [
            "\t".join(part for part in [*key, value] if part)
            for key, value in expected(f"{folder}/{name}.h5").items()
            if not value.startswith("h5py: ")
        ]
        with open(f"{folder}/{name}.txt", "w") as f:
            f.write("\n".join(sorted(lines)) + "\n")


if __name__ == "__main__":
    main()
