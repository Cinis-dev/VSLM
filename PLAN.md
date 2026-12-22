# PLAN.md - Train VSLM-1 on a Colab T4

> **OUTDATED - kept for history only.** This document describes the first prototype (`vslm1.py`, a
> character-level model trained on synthetic text). It is not the current workflow. The current model
> and workflow are described in [`README.md`](README.md) and [`INSTRUCTIONS.md`](INSTRUCTIONS.md), and
> the engine is `vslm_engine.py` (`--stage auto`). The "no llama.cpp/GGUF/HuggingFace transformers,
> keep layers looped" rules still apply.

You are an AI agent. Follow these steps in order. The Colab CLI (`colab`) is available.

## What VSLM-1 is
VSLM-1 = **Very Small Looping Model**. A tiny character-level transformer written from scratch in PyTorch (no llama.cpp, no HuggingFace). A small stack of layers is **run twice** (same weights, used again, with a learned "loop embedding" for pass 1 / pass 2). It is trained on a synthetic dataset to talk in broken-but-understandable alien-friend speech (no contractions, repeated words like "good good good", questions end with ", question?").

Everything lives in one file: `vslm1.py` (data generator, tokenizer, model, training, chat). It has not been run yet, so expect to fix small bugs.

## Rules
- Do NOT use llama.cpp, GGUF, or HuggingFace transformers. Plain PyTorch only (it is preinstalled on Colab).
- Do NOT change the idea of the model: layers must stay looped (`--loops 2`).
- Release every Colab session you create (`colab stop`), even on failure.
- If login/auth is needed, stop and ask the user to complete it. Do not retry allocation or auth failures in a loop; report the exact error.
- Print progress with flush (the script already does). Use `--timeout 0` for long steps.

## Steps

1. Unzip this archive and `cd` into the folder.
2. Check `colab version` and `colab sessions`. Reuse an existing session only if it is yours.
3. Smoke test on CPU/any machine is optional. Preferred: test on the GPU in step 5.
4. Create the session:
   ```bash
   colab new -s vslm --gpu T4
   echo 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))' | colab exec -s vslm
   ```
5. Quick test (should take under a minute). If it errors, fix `vslm1.py` locally and rerun:
   Upload the script and run it on the VM with shell escapes:
   ```bash
   colab upload -s vslm vslm1.py /content/vslm1.py
   echo '!python /content/vslm1.py --preset base --steps 100 --batch 64 --n 5000 --out /content/smoke.pt' | colab exec -s vslm --timeout 0
   ```
6. Full training (about 5000 steps, roughly 10-20 minutes on a T4):
   ```bash
   echo '!python /content/vslm1.py --preset base --steps 5000 --out /content/vslm1.pt' | colab exec -s vslm --timeout 0
   ```
   Expected: val loss drops well below 0.5 and the printed sample replies sound like the style above.
7. Check the sample replies at the end of the log. If they are garbled, raise `--steps` (e.g. 6000) or `--n` (e.g. 80000) and train again. If they are good, continue.
8. Download the checkpoint and confirm it exists locally:
   ```bash
   colab download -s vslm /content/vslm1.pt ./vslm1.pt
   ls -lh vslm1.pt
   ```
9. Stop the session: `colab stop -s vslm`, then check `colab sessions` is empty of your sessions.
10. Tell the user: where `vslm1.pt` is, the final val loss, a few sample replies, and how to chat:
    ```bash
    pip install torch
    python vslm1.py --chat --out vslm1.pt
    ```

## Model size (user wants MORE than 3M)
Use `--preset` (default is `base`, about 25M unique params, 16 layers deep of compute through looping):
- `small` ~3M, `base` ~25M, `large` ~57M, `xl` ~150M (all fit a T4; `xl` is slow, about 3-4x slower than `base`).
Steps 6 and 7 should use `--preset base` first. If it works and the user wants bigger, retrain with `--preset large` or `xl`. If you hit CUDA out-of-memory, lower `--batch`.
Other flags: `--steps` (3000), `--batch`, `--n` examples (60000), `--d`, `--layers`, `--heads`, `--loops` (keep 2), `--lr`, `--out`. Explicit flags override the preset.
Bigger models need more steps: use `--steps 5000` for `base`, `--steps 8000` for `large`/`xl`.

## Known limits (tell the user honestly)
- It is character-level and trained only on the built-in synthetic topics (greetings, feelings, simple science, small math, jokes). It will answer unknown topics badly. Extend the dictionaries at the top of `vslm1.py` to teach it more.
- Style is inspired by the alien character speech pattern, but all training text is original and synthetic.
