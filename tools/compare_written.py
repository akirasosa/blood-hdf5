"""Checks files that this package writes, by reading them with h5py.

usage: compare_written.py [--strict] H5 FILE...

H5 is the built `examples/h5` program. It copies each file without compression and with each kind.
h5py must find the same links, attributes, types and values in the copies, except for what H5 says
that it left out. With `--strict`, it is also a failure if H5 can't copy a file. Needs what
compare.py needs.
"""

import collections
import os
import re
import subprocess
import sys
import tempfile

import h5py
import hdf5plugin  # noqa: F401 (h5py reads the other filters once it is imported)
import numpy as np
from compare import expected
from h5py import h5o, h5t  # ty: ignore[missing-module-member] (compiled, without types)

# Datasets that would be larger than this, in bytes, aren't made larger.
MAX_GROWN = 1 << 22

# What the last argument of `h5 repack` can be: nothing, a gzip level or a name.
HOW = ["", "4", "lzf", "lz4", "zstd", "bitshuffle", "bitshuffle-lz4", "bitshuffle-zstd"]


def details(file):
    """What `expected` doesn't show: types, fill values, limits of growth and numbers of links."""
    out = {}

    def visit(name):
        try:
            item = f[name]
        except Exception:  # h5py can't open objects of some types.
            return
        out[name, "links"] = h5o.get_info(item.id).rc
        for a in item.attrs:
            try:
                attribute = h5py.h5a.open(item.id, a.encode("utf-8", "surrogateescape"))
                out[name, f"type of @{a}"] = attribute.get_type().copy()
            except Exception:
                continue  # `expected` has reported it.
        if not isinstance(item, h5py.Dataset):
            return
        t = item.id.get_type()
        out[name, "type"] = t.copy()
        # The dimensions of an array type become dimensions of the copy.
        if isinstance(t, h5t.TypeArrayID):
            return
        if not item.is_virtual:
            out[name, "maxshape"] = item.maxshape
        try:
            if not item.dtype.hasobject:
                out[name, "fill value"] = bytes(item.fillvalue)
        except Exception:
            return  # NumPy has no such type.

    with h5py.File(file, "r") as f:
        visit("/")
        try:
            f.visit(visit)
        except Exception:
            return out  # h5py stops at the first damaged object.
    return out


def item_type(t):
    while isinstance(t, h5t.TypeArrayID):
        t = t.get_super()
    return t


def same_type(a, b):
    a, b = item_type(a), item_type(b)
    if a.equal(b):
        return True
    if a.get_class() != b.get_class():
        return False
    if isinstance(a, h5t.TypeCompoundID):
        return (
            a.get_size() == b.get_size()
            and a.get_nmembers() == b.get_nmembers()
            and all(same_field(a, b, i) for i in range(a.get_nmembers()))
        )
    if isinstance(a, h5t.TypeVlenID):
        return same_type(a.get_super(), b.get_super())
    # The copies always say that text is UTF-8 or ASCII, which some files leave out.
    return isinstance(a, h5t.TypeStringID) and a.is_variable_str() and b.is_variable_str()


def same_field(a, b, i):
    if a.get_member_name(i) != b.get_member_name(i):
        return False
    if a.get_member_offset(i) != b.get_member_offset(i):
        return False
    a, b = a.get_member_type(i), b.get_member_type(i)
    if isinstance(a, h5t.TypeArrayID) and a.get_array_dims() != b.get_array_dims():
        return False
    return same_type(a, b)


def wrongly_filled(file):
    """Datasets whose new elements aren't the fill value after they are made larger, and how many
    datasets were tried.

    HDF5 doesn't fill the unused part of a chunk then, so this shows what the file has there.
    """
    wrong, tried = [], []

    def visit(name, item):
        if not isinstance(item, h5py.Dataset) or None not in (item.maxshape or ()):
            return
        try:
            if item.dtype.hasobject:
                return
            item[()]
        except OSError, TypeError:
            return  # h5py can't read this type.
        old = item.shape
        new = [
            n + chunk if limit is None else n
            for n, chunk, limit in zip(old, item.chunks, item.maxshape, strict=True)
        ]
        if np.prod(new, dtype=float) * item.dtype.itemsize > MAX_GROWN:
            return
        item.resize(new)
        tried.append(name)
        added = np.ones(new, bool)
        added[tuple(slice(n) for n in old)] = False
        fill = np.asarray(item.fillvalue, item.dtype).tolist()
        if any(repr(value) != repr(fill) for value in item[()][added].tolist()):
            wrong.append(name)

    with h5py.File(file, "r+") as f:
        f.visititems(visit)
    return wrong, len(tried)


def left_out(stderr):
    """The paths that `h5 repack` didn't copy, with its reasons."""
    out = {}
    for line in stderr.decode().split("\n"):
        # A path can hold ": " too.
        reason = "(?:fill value|named datatype|link of kind|Error|not |no |io).*"
        if m := re.match(f"h5: left out (.*?): ({reason})", line):
            out[m[1]] = m[2]
    return out


def is_missing(key, missing):
    """Whether something wasn't copied, because it or what holds it was left out."""
    kind, path, item = key
    names = {path, *(path[:i] for i, c in enumerate(path) if c == "/" and i > 0)}
    if kind == "attribute":
        names.add(f"{path}@{item}")
    if kind == "link":
        names.add(f"{path.rstrip('/')}/{item.split(' -> ')[0]}")
    return not names.isdisjoint(missing)


def compare(name, file, copy, missing, want, total):
    def report(what, *where):
        total["different"] += 1
        print("DIFFERENT:", what, name, *where)

    no_fill = {path for path, reason in missing.items() if reason == "fill value"}
    missing = missing.keys() - no_fill
    got = expected(copy)
    for key, value in want.items():
        kind = key[0]
        if got.get(key) == value:
            total[f"{kind}s same"] += 1
        elif is_missing(key, missing):
            total[f"{kind}s left out"] += 1
        elif value.startswith("h5py: "):
            total[f"{kind}s h5py can't read"] += 1
        else:
            report(kind, *key[1:], value, got.get(key))
    for key in got.keys() - want.keys():
        report("only in the copy", *key)
    before, after = details(file), details(copy)
    for (path, what), value in after.items():
        if (path, what) not in before or (what == "fill value" and f"/{path}" in no_fill):
            continue
        old = before[path, what]
        if same_type(old, value) if what.startswith("type") else old == value:
            total["details same"] += 1
        else:
            report(what, path, old, value)
    wrong, tried = wrongly_filled(copy)
    total["datasets grown"] += tried
    for path in wrong:
        report("after growing", path)


def main():
    arguments = sys.argv[1:]
    strict = arguments[0] == "--strict"
    tool, *files = arguments[strict:]
    total = collections.Counter()
    for file in files:
        name = os.path.basename(file)
        try:
            want = expected(file)
        except Exception:  # Damaged files are part of HDF5's own tests.
            total["files h5py refuses"] += 1
            continue
        for how in HOW:
            with tempfile.TemporaryDirectory() as folder:
                copy = os.path.join(folder, name)
                command = [tool, "repack", file, copy, *([how] if how else [])]
                p = subprocess.run(command, check=False, capture_output=True, timeout=120)
                if p.returncode not in (0, 1):
                    raise RuntimeError(f"h5 crashed on {file}: {p.stderr.decode(errors='replace')}")
                if not os.path.exists(copy):
                    total["files refused"] += 1
                    continue
                total["copies"] += 1
                compare(name, file, copy, left_out(p.stderr), want, total)
    print(dict(total))
    return 1 if total["different"] or (strict and total["files refused"]) else 0


if __name__ == "__main__":
    sys.exit(main())
