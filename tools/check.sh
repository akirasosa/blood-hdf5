# What every change passes: mise run check
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --locked --quiet
uv run ruff format --check
uv run ruff check
uv run ty check
blood check --all-errors
# It succeeds with advice left, so what it says is read.
said=$(blood lint 2>&1) || { echo "$said"; exit 1; }
echo "$said"
# The bash of macOS goes on after a failed [[ ]] unless told otherwise.
[[ $said == *"ok: 0 lint findings"* ]] || exit 1
blood test
blood build h5.main -o h5
files=$(mktemp -d)
trap 'rm -rf "$files"' EXIT
uv run python tools/make_fixtures.py "$files"
uv run python tools/compare.py --strict ./h5 "$files"/*.h5
uv run python tools/compare_written.py --strict ./h5 "$files"/*.h5
