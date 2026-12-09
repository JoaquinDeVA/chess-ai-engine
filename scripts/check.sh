#!/usr/bin/env bash
# Repite en local los jobs del CI (.github/workflows/ci.yml).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate

echo "== lint-python"
ruff check .
ruff format --check .

echo "== rust"
(cd rust && cargo fmt --check \
  && cargo clippy --all-targets --features python -- -D warnings \
  && cargo test --release)

echo "== core-freshness"
shopt -s nullglob
core_so=(src/chess_engine/_core*.so)
shopt -u nullglob
if [ "${#core_so[@]}" -eq 0 ]; then
  echo "ERROR: no compiled chess_engine._core*.so found in src/chess_engine/." >&2
  echo 'Rebuild with: pip install -e ".[ml,data,dev]"' >&2
  exit 1
fi
stale=$(find rust/src rust/Cargo.toml -type f -newer "${core_so[0]}")
if [ -n "$stale" ]; then
  echo "ERROR: ${core_so[0]} is older than Rust sources:" >&2
  echo "$stale" >&2
  echo 'Rebuild with: pip install -e ".[ml,data,dev]"' >&2
  exit 1
fi

echo "== python-tests"
pytest -m "not slow"

echo "== docs"
pytest --noconftest tests/test_docs.py
