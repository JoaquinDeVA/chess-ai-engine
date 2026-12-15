#!/usr/bin/env python3
"""Refresh Lichess bot statistics (JSON + README block). Standard library only."""

import argparse
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone

BEGIN = "<!-- BEGIN LICHESS STATS -->"
END = "<!-- END LICHESS STATS -->"
MODES = ("bullet", "blitz", "rapid", "classical")


def fetch(user):
    req = urllib.request.Request(
        f"https://lichess.org/api/user/{user}",
        headers={"User-Agent": "chess-ai-engine-stats-updater", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            sys.exit("error: Lichess rate limit (HTTP 429); retry later")
        sys.exit(f"error: Lichess returned HTTP {e.code} for user {user}")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        sys.exit(f"error: could not fetch Lichess data: {e}")


def build_stats(data, user):
    perfs = {}
    for mode in MODES:
        p = data.get("perfs", {}).get(mode, {})
        games = int(p.get("games", 0))
        rating = p.get("rating")
        prov = bool(p.get("prov", False))
        if games == 0 or rating is None:
            badge = "—"
        else:
            badge = f"{rating}?" if prov else str(rating)
        perfs[mode] = {
            "rating": rating,
            "games": games,
            "prog": p.get("prog", 0),
            "prov": prov,
            "badge": badge,
        }
    c = data.get("count", {})
    name = data.get("username", user)
    return {
        "username": name,
        "url": f"https://lichess.org/@/{name}",
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {k: int(c.get(k, 0)) for k in ("all", "win", "draw", "loss", "rated")},
        "perfs": perfs,
    }


def trend(prog, games):
    if games == 0:
        return "—"
    return f"{prog:+d}" if prog else "0"


def render_table(s):
    lines = [
        "| Time control | Rating | Games | Recent trend |",
        "|---|---:|---:|---:|",
    ]
    for mode in MODES:
        p = s["perfs"][mode]
        if p["games"] == 0:
            continue
        lines.append(
            f"| {mode.capitalize()} | {p['badge']} | {p['games']} | {trend(p['prog'], p['games'])} |"
        )
    c = s["counts"]
    lines += [
        "",
        f"*Updated {s['updated_at'][:10]} · {c['win']}W / {c['draw']}D / {c['loss']}L "
        f"in {c['all']} games · [{s['username']} on Lichess]({s['url']})*",
    ]
    return "\n".join(lines)


def atomic_write(path, text):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def update_readme(path, table):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    i, j = text.find(BEGIN), text.find(END)
    if i < 0 or j < i:
        sys.exit(f"error: markers {BEGIN} / {END} not found in {path}")
    new = text[: i + len(BEGIN)] + "\n" + table + "\n" + text[j:]
    if new != text:
        atomic_write(path, new)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", default="JdVA-CI")
    ap.add_argument("--stats", default="docs/lichess_stats.json")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--input", help="local API JSON file (offline, for tests)")
    ap.add_argument("--dry-run", action="store_true", help="print output without writing")
    a = ap.parse_args()

    if a.input:
        with open(a.input, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = fetch(a.user)
    stats = build_stats(data, a.user)
    js = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    table = render_table(stats)

    if a.dry_run:
        print(js)
        print(table)
        return
    atomic_write(a.stats, js)
    update_readme(a.readme, table)


if __name__ == "__main__":
    main()
