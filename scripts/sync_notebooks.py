#!/usr/bin/env python3
"""Keep the notebooks in step with the library.

A notebook either is self-contained, with a cell starting with ``%%writefile llmscope.py`` (or ``%%writefile
mclens.py``) that holds a copy of the library from ``src/``, or installs the library with ``pip install git+https://github.com/...``
(the MC-Lens notebooks); the second kind is only checked for syntax. Edit the
libraries in ``src/`` only, then run:

    python scripts/sync_notebooks.py            # copy the library into the notebooks
    python scripts/sync_notebooks.py --check    # change nothing; exit 1 if a notebook is stale or a cell won't parse

Standard library only.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = {name: ROOT / "src" / name for name in ("llmscope.py", "mclens.py")}
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def as_lines(text: str) -> list[str]:
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def syntax_errors(notebook: dict) -> list[str]:
    errors = []
    for number, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or source.startswith("%%"):
            continue
        code = "\n".join(line for line in source.split("\n") if not line.lstrip().startswith(("!", "%")))
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"cell {number}: {exc}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="verify only; do not write")
    args = parser.parse_args()

    wanted = {}
    for name, path in LIBRARIES.items():
        library = path.read_text(encoding="utf-8").rstrip("\n")
        ast.parse(library)
        wanted[f"%%writefile {name}"] = f"%%writefile {name}\n{library}"
    if not NOTEBOOKS:
        print("no notebooks found")
        return 1

    failed = False
    for path in NOTEBOOKS:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        found, stale_names, bad = [], [], False
        for marker, text in wanted.items():
            cells = [c for c in notebook["cells"] if "".join(c["source"]).split("\n", 1)[0] == marker]
            if len(cells) > 1:
                print(f"{path.name}: more than one '{marker}' cell")
                bad = True
            elif cells:
                found.append(marker.split()[-1])
                if "".join(cells[0]["source"]) != text:
                    stale_names.append(marker.split()[-1])
                    if not args.check:
                        cells[0]["source"] = as_lines(text)
        if not found:
            installs = any("git+https://github.com" in "".join(c["source"]) for c in notebook["cells"])
            if not installs:
                print(f"{path.name}: neither a '%%writefile <library>' cell for {', '.join(LIBRARIES)} nor a pip install from GitHub")
                bad = True
            else:
                found.append("(installs from GitHub)")
        if bad:
            failed = True
            continue
        stale = bool(stale_names)
        if stale and not args.check:
            path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        errors = syntax_errors(notebook)
        state = ("STALE" if args.check else "updated") if stale else "up to date"
        print(f"{path.name}: {', '.join(found)} {state}; {len(errors)} syntax error(s)")
        for error in errors:
            print("   ", error)
        failed = failed or bool(errors) or (stale and args.check)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
