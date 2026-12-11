#!/usr/bin/env bash
# Full local check (mirror of CI). Run from any directory.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bin uci
./target/release/uci schema >/dev/null
./target/release/uci bench 1 | grep -q "total nodes 1174612"

python3 scripts/check_docs.py

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
cat > "$tmp" <<'JSON'
{"username": "JdVA-CI", "count": {"all": 10, "win": 5, "draw": 2, "loss": 3, "rated": 8},
 "perfs": {"bullet": {"games": 0, "rating": 1500, "prog": 0, "prov": true},
           "blitz": {"games": 6, "rating": 2150, "prog": 12, "prov": false},
           "rapid": {"games": 4, "rating": 1800, "prog": -3, "prov": true}}}
JSON
python3 scripts/update_lichess_stats.py --dry-run --input "$tmp" | grep -q '"badge": "2150"'
echo "check OK"
