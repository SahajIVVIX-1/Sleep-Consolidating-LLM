"""Assemble README.md from docs/README.template.md by inlining docs/tables/<name>.md for every {{table:name}} marker.

Run scripts/make_readme_assets.py first (it regenerates docs/figures and docs/tables from results/).
Fails loudly if a marker has no table or a referenced figure is missing, so the README cannot silently go stale.
Usage: python scripts/build_readme.py
"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tpl = (root / "docs/README.template.md").read_text(encoding="utf-8")
missing = []


def fill(m):
    f = root / "docs/tables" / f"{m.group(1)}.md"
    if not f.exists():
        missing.append(f"table {m.group(1)}")
        return m.group(0)
    return f.read_text(encoding="utf-8").strip()


out = re.sub(r"\{\{table:([A-Za-z0-9_]+)\}\}", fill, tpl)
if "{{" in out:
    missing.append("unresolved marker(s): " + ", ".join(re.findall(r"\{\{[^}]*\}\}", out)))
for img in re.findall(r'src="(docs/figures/[^"]+)"', out):
    if not (root / img).exists():
        missing.append(f"figure {img}")
if missing:
    sys.exit("README build failed, missing: " + ", ".join(missing))
(root / "README.md").write_text(out, encoding="utf-8", newline="\n")  # LF on every OS
print(f"wrote README.md ({len(out.splitlines())} lines, {len(re.findall('docs/figures/', out))} figure references)")
