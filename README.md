# VSLM-1 - Very Small Looping Model

A language model written from scratch in PyTorch (no llama.cpp, no HuggingFace transformers). Its layers are **looped**: a stack of 17 layers (about 250M unique parameters) is run **exactly twice** with the same weights, so it computes like 34 layers. It is trained on web text, then fine-tuned to answer in broken-but-understandable alien-friend speech (no articles, no contractions, "very very good", questions end with ", question?").

## Files
| File | What it is |
|---|---|
| `vslm_core.py` | the looping transformer + hand-written persona data |
| `vslm2.py` | rewrites normal answers into VSLM-1 speech, loads real Q&A data |
| `vslm_engine.py` | the engine: `auto`, `prep`, `train`, `sft`, `export`, `test`, `run`, `info`, `selftest` |
| `COLAB_CELLS.md` | the four Colab cells: update, train, test, clean |

## File types
- `.checkpoint`: full training state (weights, optimizer, data position). Continue training with `--stage train --resume --ckpt X.checkpoint`, or just rerun the Colab training cell.
- `.model`: fp16 weights + tokenizer in one file. Turn a checkpoint into one with `--stage export`; run it with `--stage run --model X.model` or `--stage test`.

## Quick commands
```bash
python vslm_engine.py --stage selftest                       # offline tiny end-to-end test
python vslm_engine.py --stage auto --size 250m --total_tokens 3e8 --persist /path/to/safe/folder
python vslm_engine.py --stage test --model vslm.model --prompts "hello||who are you"
python vslm_engine.py --stage export --ckpt vslm.checkpoint --out_model base.model
python vslm_engine.py --stage info --file vslm.checkpoint
```
See `COLAB_CELLS.md` for the Colab workflow.
