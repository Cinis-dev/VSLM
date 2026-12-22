"""Keep README.md, INSTRUCTIONS.md and VSLM_Colab.ipynb in sync with colab/cell*.py.

Usage:
    python colab/build_docs.py          # rewrite the generated parts of the docs + notebook
    python colab/build_docs.py --check  # only verify they are up to date (exit code 1 if not)

The cell sources in colab/cellN_*.py are the single source of truth:
  * between the markers <!-- CELLn:START --> and <!-- CELLn:END --> in README.md / INSTRUCTIONS.md
    the code block is replaced by the matching cell file;
  * VSLM_Colab.ipynb is generated from the same files (5 code cells).
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CELLS = [
    ("1", "cell1_update.py", "Cell 1: Download / update the code (run first)"),
    ("2", "cell2_train.py", "Cell 2: Train (change STEPS, then run)"),
    ("3", "cell3_test.py", "Cell 3: Test the model with prompts and sampling"),
    ("4", "cell4_reset.py", "Cell 4: Full reset (deletes everything except the cells)"),
    ("5", "cell5_export.py", "Cell 5: Make a .model file from a .checkpoint file"),
]
DOCS = ["README.md", "INSTRUCTIONS.md"]
NOTEBOOK = "VSLM_Colab.ipynb"


def read_cell(fname):
    with open(os.path.join(HERE, fname), "r", encoding="utf-8") as f:
        return f.read().rstrip() + "\n"


def inject(text, cid, code):
    start, end = f"<!-- CELL{cid}:START -->", f"<!-- CELL{cid}:END -->"
    pat = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    block = f"{start}\n```python\n{code.rstrip()}\n```\n{end}"
    new, n = pat.subn(lambda m: block, text)
    if n != 1:
        raise SystemExit(f"expected exactly one {start} .. {end} block, found {n}")
    return new


def make_notebook(cells):
    intro = ("# VSLM-1 - Very Small Looping Model (Colab notebook)\n\n"
             "1. Set the runtime to GPU: **Runtime > Change runtime type > T4 GPU > Save**.\n"
             "2. Run the cells in this order: **Cell 1** (download code) -> **Cell 2** (train; edit "
             "`STEPS` at the top) -> **Cell 5** (turn the .checkpoint into a .model) -> **Cell 3** "
             "(test prompts and sampling).\n"
             "3. **Cell 4** is a full reset: it deletes the code, scratch data and the Drive folder "
             "(checkpoint + .model). Run it only when you want to wipe everything and start over, "
             "then run Cell 1 again.\n"
             "4. Download `vslm.model` from Google Drive (`MyDrive/vslm/`) and chat with it locally "
             "using the `running engine` folder.")
    nb_cells = [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)}]
    for cid, fname, title in CELLS:
        code = cells[cid]
        nb_cells.append({"cell_type": "markdown", "metadata": {},
                         "source": [f"## {title}\n", "\n", f"Source: `colab/{fname}`"]})
        nb_cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                         "source": code.splitlines(keepends=True)})
    nb = {"cells": nb_cells,
          "metadata": {"colab": {"provenance": [], "toc_visible": True},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def build():
    cells = {cid: read_cell(fname) for cid, fname, _ in CELLS}
    out = {}
    for doc in DOCS:
        path = os.path.join(ROOT, doc)
        if not os.path.exists(path):
            raise SystemExit(f"{doc} is missing")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for cid, code in cells.items():
            text = inject(text, cid, code)
        out[path] = text
    out[os.path.join(ROOT, NOTEBOOK)] = make_notebook(cells)
    return out


def main():
    check = "--check" in sys.argv[1:]
    stale = []
    for path, text in build().items():
        old = None
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                old = f.read()
        if old != text:
            stale.append(os.path.relpath(path, ROOT))
            if not check:
                with open(path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)
    if check:
        if stale:
            print("OUT OF DATE (run `python colab/build_docs.py`):", ", ".join(stale))
            sys.exit(1)
        print("docs and notebook are up to date")
    else:
        print("updated:", ", ".join(stale) if stale else "nothing (already up to date)")


if __name__ == "__main__":
    main()
