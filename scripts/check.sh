#!/usr/bin/env bash
# Comprobación completa local (espejo de CI). Ejecutar desde cualquier sitio.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release --bin uci
./target/release/uci schema >/dev/null
./target/release/uci bench 1 | grep -q "total nodes 58087"

python3 - <<'PY'
import glob, os, re, sys
files = [f for f in ["README.md", "CHANGELOG.md", *sorted(glob.glob("docs/*.md"))] if os.path.exists(f)]
private = re.compile(r"(guia|\.planes|\.computo|\.agents)/")
bad = []
for f in files:
    text = open(f, encoding="utf-8").read()
    for m in private.finditer(text):
        bad.append(f"{f}: private path {m.group(0)}")
    for m in re.finditer(r"\[[^\]]*\]\(([^)\s]+)", text):
        t = m.group(1).split("#")[0]
        if not t or re.match(r"^[a-z][a-z0-9+.-]*:", t):
            continue
        if not os.path.exists(os.path.join(os.path.dirname(f), t)):
            bad.append(f"{f}: broken link {t}")
print("\n".join(bad) or "docs OK")
sys.exit(1 if bad else 0)
PY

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
