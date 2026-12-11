#!/usr/bin/env python3
"""Validate public documentation, links, anchors, SVGs and version sync."""

import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

PRIVATE_RE = re.compile(r"(guia|\.planes|\.computo|\.agents)/")
MONOREPO_RE = re.compile(r"\b(rust/(src|bench|tests)/|scripts/bench/|src/chess_lab/)")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)")
HTML_SRC_RE = re.compile(r"""(?:src|srcset)=["']([^"']+)["']""")
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*:")


def slugify(heading: str) -> str:
    """GitHub-compatible heading anchor slug."""
    s = heading.strip().lower()
    s = re.sub(r"[`*_~]", "", s)
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s


def collect_headings(path: str) -> set[str]:
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^#{1,6}\s+(.*)$", line)
            if not m:
                continue
            slug = slugify(m.group(1))
            n = counts.get(slug, 0)
            counts[slug] = n + 1
            anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


def check_markdown(files: list[str]) -> list[str]:
    errors: list[str] = []
    headings = {os.path.normpath(f): collect_headings(f) for f in files}

    for f in files:
        with open(f, encoding="utf-8") as fh:
            text = fh.read()

        for m in PRIVATE_RE.finditer(text):
            errors.append(f"{f}: private path '{m.group(0)}'")
        for m in MONOREPO_RE.finditer(text):
            errors.append(f"{f}: stale monorepo path '{m.group(0)}'")

        for m in LINK_RE.finditer(text):
            url = m.group(1)
            if SCHEME_RE.match(url):
                continue
            path_part, _, frag = url.partition("#")
            target = (
                os.path.normpath(os.path.join(os.path.dirname(f), path_part))
                if path_part
                else os.path.normpath(f)
            )
            if not os.path.exists(target):
                errors.append(f"{f}: broken link '{url}'")
            elif frag and target in headings and frag not in headings[target]:
                errors.append(f"{f}: broken anchor '{url}'")

        for m in HTML_SRC_RE.finditer(text):
            src = m.group(1)
            if SCHEME_RE.match(src):
                continue
            target = os.path.normpath(os.path.join(os.path.dirname(f), src))
            if not os.path.exists(target):
                errors.append(f"{f}: broken asset '{src}'")

    return errors


def check_svgs() -> list[str]:
    errors: list[str] = []
    svgs = sorted(glob.glob("docs/img/*.svg"))
    parsed: dict[str, ET.Element] = {}

    for path in svgs:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as exc:
            errors.append(f"{path}: invalid XML ({exc})")
            continue
        parsed[path] = root

        ns = "{http://www.w3.org/2000/svg}"
        if root.find(f"{ns}title") is None or root.find(f"{ns}desc") is None:
            errors.append(f"{path}: missing <title> or <desc>")

        style_el = root.find(f"{ns}style")
        style = style_el.text if style_el is not None and style_el.text else ""
        defined = set(re.findall(r"\.([a-zA-Z0-9_-]+)\s*\{", style))
        used: set[str] = set()
        for el in root.iter():
            for cls in el.attrib.get("class", "").split():
                used.add(cls)
        unused = sorted(defined - used)
        if unused:
            errors.append(f"{path}: unused CSS classes {unused}")

    for path in list(parsed):
        if not path.endswith("-dark.svg"):
            continue
        light = path.removesuffix("-dark.svg") + "-light.svg"
        if light not in parsed:
            errors.append(f"{path}: missing matching '{light}'")
            continue
        d, l = parsed[path], parsed[light]
        if d.attrib.get("viewBox") != l.attrib.get("viewBox"):
            errors.append(f"{path}: viewBox differs from '{light}'")
        dt = [e.text for e in d.iter() if e.tag.endswith("text")]
        lt = [e.text for e in l.iter() if e.tag.endswith("text")]
        if dt != lt:
            errors.append(f"{path}: text labels differ from '{light}'")

    return errors


def check_sync() -> list[str]:
    errors: list[str] = []
    with open("Cargo.toml", encoding="utf-8") as f:
        m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.MULTILINE)
    if not m:
        return ["Cargo.toml: version not found"]
    version = m.group(1)

    with open("README.md", encoding="utf-8") as f:
        readme = f.read()
    if f"v{version}" not in readme and version not in readme:
        errors.append(f"README.md: version '{version}' from Cargo.toml not mentioned")
    for marker in ("<!-- BEGIN LICHESS STATS -->", "<!-- END LICHESS STATS -->"):
        if marker not in readme:
            errors.append(f"README.md: missing marker '{marker}'")
    return errors


def main() -> int:
    files = [
        f
        for f in ["README.md", "CHANGELOG.md", *sorted(glob.glob("docs/*.md"))]
        if os.path.exists(f)
    ]
    errors = check_markdown(files) + check_svgs() + check_sync()
    if errors:
        print("\n".join(errors))
        return 1
    print(f"docs OK ({len(files)} markdown files, {len(glob.glob('docs/img/*.svg'))} SVGs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
