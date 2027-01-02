# What every change passes: mise run check
set -euo pipefail
cd "$(dirname "$0")/.."
blood check --all-errors
# It succeeds with advice left, so what it says is read.
said=$(blood lint 2>&1) || { echo "$said"; exit 1; }
echo "$said"
[[ $said == *"ok: 0 lint findings"* ]]
blood test
blood build h5.main -o h5
files=$(mktemp -d)
trap 'rm -rf "$files"' EXIT
uv run --locked python tools/make_fixtures.py "$files"
uv run --locked python tools/compare.py --strict ./h5 "$files"/*.h5
uv run --locked python tools/compare_written.py --strict ./h5 "$files"/*.h5
