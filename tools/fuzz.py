"""Damages HDF5 files and looks for crashes and hangs.

usage: fuzz.py H5 FIRST LAST FILE...   (`mise run fuzz` builds H5 as said below, and runs this)

H5 is the built `examples/h5` program. Each number from FIRST up to LAST makes one damaged copy of a
file, which H5 then has to read and to copy. Failing with a message is fine.

Build H5 with a smaller `DEFAULT_MAX_BYTES` (hdf5/hdf5.blood), since damaged sizes can be huge, and
with the check in `verify` (hdf5/checksum.blood) switched off, to get past the checksums of newer
files.
"""

import collections
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

TIMEOUT = 20

# Values that are likely to go wrong as a size or an address.
WORDS = [
    b"\xff" * 8,
    b"\0" * 8,
    b"\1" + b"\0" * 7,
    b"\xff" * 4 + b"\0" * 4,
    b"\0" * 7 + b"\x80",
    b"\xf0" + b"\xff" * 7,
]

SIGNATURES = (
    b"TREE SNOD HEAP GCOL OHDR OCHK FRHP FHDB FHIB BTHD BTIN BTLF FAHD FADB EAHD EAIB EASB EADB"
).split()


def find_structures(data):
    places = []
    for signature in SIGNATURES:
        at = data.find(signature)
        while at >= 0:
            places.append(at)
            at = data.find(signature, at + 1)
    return places


def damage(rng, data, places):
    if rng.random() < 0.05:
        del data[rng.randrange(len(data)) :]
        return
    if rng.random() < 0.05:
        # Names that nothing ends before the file does.
        start = rng.choice(places or [0]) + rng.randrange(300)
        end = start + rng.randrange(200)
        data[start:end] = data[start:end].replace(b"\0", b"\1")
        del data[end:]
        return
    for _ in range(rng.choice([1, 1, 2, 5, 30])):
        # Mostly near the start of a structure, where sizes and addresses are.
        if places and rng.random() < 0.8:
            at = min(rng.choice(places) + rng.randrange(120), len(data) - 1)
        else:
            at = rng.randrange(len(data))
        width = min(rng.choice([1, 1, 2, 4, 8]), len(data) - at)
        word = rng.choice([*WORDS, *[rng.randbytes(8)] * 3, len(data).to_bytes(8, "little")])
        data[at : at + width] = word[:width]


def run(command):
    try:
        p = subprocess.run(command, check=False, capture_output=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return "hang", ""
    # A file can claim to hold more than fits in memory. HDF5 itself tries to read it too.
    if b"out_of_memory" in p.stderr:
        return "out of memory", ""
    return p.returncode, p.stderr[:300].decode(errors="replace")


def main():
    tool, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    files = []
    for name in sys.argv[4:]:
        with open(name, "rb") as f:
            data = f.read()
        files.append((os.path.basename(name), data, find_structures(data)))
    outcomes = collections.Counter()
    failed = False
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor() as pool:

        def try_seed(seed):
            rng = random.Random(seed)
            name, original, places = rng.choice(files)
            data = bytearray(original)
            damage(rng, data, places)
            path = os.path.join(folder, str(seed))
            copy = f"{path}.copy"
            with open(path, "wb") as f:
                f.write(data)
            results = [run([tool, "digest", path]), run([tool, "repack", path, copy])]
            os.remove(path)
            if os.path.exists(copy):
                os.remove(copy)
            return seed, name, results

        for seed, name, results in pool.map(try_seed, range(first, last)):
            for code, message in results:
                outcomes[code] += 1
                if code not in (0, 1, "out of memory"):
                    failed = True
                    print(seed, name, code, message)
    print(dict(outcomes))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
