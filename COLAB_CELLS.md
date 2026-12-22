# Colab cells moved

The Colab cells are now maintained in one place and kept in sync automatically:

- [`README.md`](README.md) - overview and all 5 cells
- [`INSTRUCTIONS.md`](INSTRUCTIONS.md) - step-by-step walkthrough and all 5 cells
- [`VSLM_Colab.ipynb`](VSLM_Colab.ipynb) - ready-to-open Colab notebook
- `colab/cell1_update.py` ... `colab/cell5_export.py` - the cell sources

Open the notebook directly:
**https://colab.research.google.com/github/Cinis-dev/VSLM/blob/main/VSLM_Colab.ipynb**

The old 4-cell version that used to be in this file is replaced by the new 5-cell workflow
(1 update, 2 train by `STEPS`, 3 test prompts + sampling, 4 full reset, 5 `.checkpoint` -> `.model`).
If you edit a cell, edit `colab/cellN_*.py` and run `python colab/build_docs.py` to regenerate the docs
and the notebook (`python colab/build_docs.py --check` verifies nothing is out of date).
