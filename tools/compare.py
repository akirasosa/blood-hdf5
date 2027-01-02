"""Compares what this package reads from HDF5 files with what h5py reads.

usage: compare.py [--strict] H5 FILE...

H5 is the built `examples/h5` program. Every link, attribute and dataset is compared, and the
datasets' values byte by byte. With `--strict`, it is also a failure if H5 doesn't support
something. Needs h5py, hdf5plugin and numpy.
"""

import collections
import ctypes
import os
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import hdf5plugin  # noqa: F401 (importing it registers its filters)
import numpy as np
from h5py import h5l, h5o, h5s, h5t  # ty: ignore[missing-module-member] (compiled, without types)

MAX_BYTES = 1 << 28


def as_text(name):
    if isinstance(name, str):
        name = name.encode("utf-8", "surrogateescape")
    return name.decode("utf-8", "replace")


def flat(t, buf, places):
    """The bytes that `flat` in examples/h5/main.blood gives, made from HDF5's form in memory.

    `places` says where in `buf` each element of type `t` starts.
    """
    size = t.get_size()
    if isinstance(t, h5t.TypeArrayID):
        item = t.get_super()
        return flat(item, buf, split(places, size, item.get_size()))
    if isinstance(t, h5t.TypeCompoundID):
        # All values of the first field, then all of the second, and so on.
        fields = [(t.get_member_type(i), t.get_member_offset(i)) for i in range(t.get_nmembers())]
        return b"".join(flat(field, buf, shift(places, offset)) for field, offset in fields)
    if isinstance(t, h5t.TypeStringID):
        return b"".join(flat_text(t, buf, at) for at in places)
    if isinstance(t, h5t.TypeVlenID):
        return b"".join(flat_list(t.get_super(), buf, at) for at in places)
    if t.get_class() == h5t.REFERENCE and size == 64:
        return b""  # The library turns the newer kind of reference into pointers.
    if isinstance(places, range) and places.step == size:
        return bytes(buf[places.start : places.stop])
    return b"".join(bytes(buf[at : at + size]) for at in places)


def split(places, size, part):
    """Where the parts of elements start: a range if the elements are next to each other."""
    if isinstance(places, range) and places.step == size:
        return range(places.start, places.stop, part)
    return [at + i for at in places for i in range(0, size, part)]


def shift(places, offset):
    if isinstance(places, range):
        return range(places.start + offset, places.stop + offset, places.step)
    return [at + offset for at in places]


def flat_text(t, buf, at):
    if t.is_variable_str():
        pointer = int.from_bytes(buf[at : at + 8], "little")
        value = ctypes.string_at(pointer) if pointer else b""
    else:
        value = bytes(buf[at : at + t.get_size()])
        padding = t.get_strpad()
        if padding == h5t.STR_NULLTERM:
            value = value.split(b"\0")[0]
        elif padding == h5t.STR_NULLPAD:
            value = value.rstrip(b"\0")
        else:
            value = value.rstrip(b" ")
    return len(value).to_bytes(4, "little") + value


def flat_list(item, buf, at):
    count = int.from_bytes(buf[at : at + 8], "little")
    pointer = int.from_bytes(buf[at + 8 : at + 16], "little")
    values = ctypes.string_at(pointer, count * item.get_size()) if count else b""
    length = count * int(np.prod(array_dims(item)))
    return length.to_bytes(4, "little") + flat(item, values, range(0, len(values), item.get_size()))


def array_dims(t):
    """The dimensions that array types add to the values."""
    dims = []
    while isinstance(t, h5t.TypeArrayID):
        dims += t.get_array_dims()
        t = t.get_super()
    return dims


def describe(item):
    """The shape and checksum of a dataset or attribute, as `h5 digest` prints them."""
    space, t = item.get_space(), item.get_type()
    if space.get_simple_extent_type() == h5s.NULL:
        return "empty"
    shape = space.get_simple_extent_dims()
    n = int(np.prod(shape, dtype=object))
    if n * t.get_size() > MAX_BYTES:
        raise ValueError("too large to compare")
    raw = np.zeros(n, f"V{t.get_size()}")
    if n and isinstance(item, h5py.h5a.AttrID):
        item.read(raw.reshape(shape), mtype=t)
    elif n:
        item.read(h5s.ALL, h5s.ALL, raw.reshape(shape), mtype=t)
    values = flat(t, memoryview(raw).cast("B") if n else b"", range(0, raw.nbytes, t.get_size()))
    return f"{[*shape, *array_dims(t)]}\t{zlib.crc32(values)}"


def describe_or_error(item):
    try:
        return describe(item)
    except Exception as e:  # h5py raises many kinds for data that it can't read.
        return f"h5py: {str(e)[:90]}"


def expected(file):
    """What h5py finds: {(kind, path, name): description}."""
    out = {}
    with h5py.File(file, "r") as f:
        seen = set()
        todo = [("", f.id)]
        while todo:
            prefix, item = todo.pop()
            path = prefix or "/"
            address = h5o.get_info(item).addr
            if address in seen:
                continue
            seen.add(address)
            for i in range(h5py.h5a.get_num_attrs(item)):
                attribute = h5py.h5a.open(item, index=i)
                out["attribute", path, as_text(attribute.name)] = describe_or_error(attribute)
            if isinstance(item, h5py.h5d.DatasetID):
                out["dataset", path, ""] = describe_or_error(item)
            if not isinstance(item, h5py.h5g.GroupID):
                continue
            for name in sorted(item, reverse=True):
                kind = item.links.get_info(name).type
                out["link", path, as_text(name) + link_target(item, name, kind)] = ""
                if kind == h5l.TYPE_HARD:
                    try:
                        child = h5o.open(item, name)
                    except Exception:  # A damaged object. The link to it was compared.
                        continue
                    todo.append((f"{prefix}/{as_text(name)}", child))
    return out


def link_target(group, name, kind):
    if kind == h5l.TYPE_HARD:
        return ""
    if kind == h5l.TYPE_SOFT:
        return f" -> {as_text(group.links.get_val(name))}"
    if kind == h5l.TYPE_EXTERNAL:
        file, path = group.links.get_val(name)
        return f" -> {as_text(file)}:{as_text(path)}"
    return f" -> link of kind {kind}"


def actual(tool, file):
    """What this package finds, in the same form, and its errors by path."""
    p = subprocess.run([tool, "digest", file], check=False, capture_output=True, timeout=120)
    if p.returncode not in (0, 1):
        raise RuntimeError(f"h5 crashed on {file}: {p.stderr.decode(errors='replace')}")
    if p.returncode:
        return None, p.stderr.decode().strip()
    out, errors = {}, {}
    for line in p.stdout.decode().split("\n")[:-1]:
        kind, path, rest = line.split("\t", 2)
        if kind == "link":
            out[kind, path, rest] = ""
        elif kind == "attribute":
            name, value = rest.split("\t", 1)
            out[kind, path, name] = value
        elif kind == "dataset":
            out[kind, path, ""] = rest
        else:
            errors[path] = rest
    return out, errors


def compare(name, want, got, errors, total):
    for key, value in want.items():
        kind, path, item = key
        why = errors.get(f"{path}@{item}") or errors.get(path)
        if got.get(key) == value:
            total[f"{kind}s same"] += 1
        elif value.startswith("h5py: "):
            total[f"{kind}s h5py can't read"] += 1
        elif why and key not in got:
            total[f"{kind}s not supported"] += 1
            print("not supported:", name, *key, why)
        else:
            total["different"] += 1
            print("DIFFERENT:", name, *key, "h5py", value, "h5", got.get(key))
    for key in got.keys() - want.keys():
        total["different"] += 1
        print("NOT IN H5PY:", name, *key)


def main():
    arguments = sys.argv[1:]
    strict = arguments[0] == "--strict"
    tool, *files = arguments[strict:]
    total = collections.Counter()
    # h5py isn't safe to use from several threads, so only `h5` runs ahead.
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(actual, tool, file) for file in files]
        for file, job in zip(files, jobs, strict=True):
            name = os.path.basename(file)
            got, errors = job.result()
            try:
                want = expected(file)
            except Exception:  # Damaged files are part of HDF5's own tests.
                total["files h5py refuses"] += 1
                continue
            if got is None:
                total["files refused"] += 1
                print("refused:", errors)
                continue
            total["files"] += 1
            compare(name, want, got, errors, total)
    print(dict(total))
    unsupported = total["files refused"] + sum(
        n for what, n in total.items() if what.endswith("not supported")
    )
    return 1 if total["different"] or (strict and unsupported) else 0


if __name__ == "__main__":
    sys.exit(main())
