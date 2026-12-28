#!/usr/bin/env python3
"""Fold the isolated device crates into the root workspace.

Each device crate was authored standalone with an empty `[workspace]` table so
it could build without its siblings. This script removes that table and adds
the crate to the root member list, in a stable order.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CRATES = ROOT / "crates"
MANIFEST = ROOT / "Cargo.toml"

ORDER = [
    "model",
    "plugin-api",
    "dsp",
    "engine",
    "format",
    "rack",
    "editor",
    "visual",
    "perform",
    "utility",
    "vocal",
    "devices-synth",
    "devices-drums",
    "devices-extra",
    "effects-dynamics",
    "effects-time",
    "effects-mod",
    "effects-space",
    "effects-dist",
    "effects-eq",
    "app",
]


def strip_workspace_table(text: str) -> str:
    out = []
    skipping = False
    for line in text.splitlines(keepends=True):
        if line.strip() == "[workspace]":
            skipping = True
            continue
        if skipping:
            if line.strip().startswith("["):
                skipping = False
            else:
                continue
        out.append(line)
    # collapse runs of blank lines left behind
    text = "".join(out)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text


def main() -> int:
    only = set(sys.argv[1:])
    present = []
    for d in sorted(CRATES.iterdir()):
        m = d / "Cargo.toml"
        if not m.is_file():
            continue
        if only and d.name not in only:
            continue
        present.append(d.name)
        src = m.read_text()
        if "[workspace]" in src:
            m.write_text(strip_workspace_table(src))
            print(f"unlinked  crates/{d.name}")

    # keep already-integrated members that we are not touching this run
    manifest = MANIFEST.read_text()
    existing = set()
    start = manifest.index("members = [")
    end = manifest.index("]", start)
    for line in manifest[start:end].splitlines():
        line = line.strip().strip(",").strip('"')
        if line.startswith("crates/"):
            existing.add(line.split("/", 1)[1])

    present = sorted(set(present) | existing,
                     key=lambda n: (ORDER.index(n) if n in ORDER else 999, n))

    body = "\n".join(f'    "crates/{n}",' for n in present)
    start = manifest.index("members = [")
    end = manifest.index("]", start)
    manifest = manifest[:start] + f"members = [\n{body}\n" + manifest[end:]
    MANIFEST.write_text(manifest)

    print(f"\nworkspace now has {len(present)} members:")
    for n in present:
        print(f"  crates/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
