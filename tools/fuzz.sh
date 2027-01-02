# Damages the fixtures and reads them: mise run fuzz. Works on a copy, as it switches the checksum tests off, which
# would stop most damage early. See fuzz.py.
set -euo pipefail
cd "$(dirname "$0")/.."
copy=$(mktemp -d)
trap 'rm -rf "$copy"' EXIT
git ls-files -z --cached --others --exclude-standard | tar --null -T - -cf - | tar -xf - -C "$copy"
cd "$copy"
# "-i.bak" is the spelling that both GNU and macOS take.
sed -i.bak 's/if uint(d, at + size, 4)? != lookup3(body).to_u64()/if uint(d, at + size, 4)? == 1 \&\& lookup3(body) == 2/' hdf5/checksum.blood
sed -i.bak 's/1 << 34/1 << 26/' hdf5/hdf5.blood
for f in hdf5/checksum.blood hdf5/hdf5.blood; do
    if cmp -s "$f" "$f.bak"; then echo "$f didn't change"; exit 1; fi
done
blood build h5.main -o h5-unchecked
uv run --locked python tools/fuzz.py ./h5-unchecked 0 3000 hdf5/fixtures/*.h5
