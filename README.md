# VSLM-1 - Very Small Looping Model

A small **looping large language model** (LLM) written from scratch in PyTorch (no llama.cpp, no GGUF,
no HuggingFace transformers). Its layers are **looped**: a stack of 17 layers (about 250M unique
parameters) is run **exactly twice** with the same weights, so it computes like a 34-layer model while
storing only half of those weights. It is pretrained on web text (FineWeb-Edu) and then fine-tuned
into a small chat model. The project is about building and training a compact looped LLM end to end:
data prep, training, checkpoints, export and local chat.

- **Train on Google Colab** by pasting ONE cell (Cell 1). It downloads the code and opens a menu:
  train, test, make a `.model`, delete a run, clean up.
- **Every training run has a name** you choose when you start it. Its checkpoint is saved on **Google Drive**
  (`My Drive/vslm/<name>/`) and **each save replaces the previous one**, so Drive always holds exactly one
  checkpoint per run. The name and the save date are stored inside the checkpoint file.
- **Chat on your own computer** with the [`running engine`](running%20engine/README.md) folder or the
  [`windows app`](windows%20app/README.md) (Tauri): drop in the folder containing your `.model` file and
  just talk to it.

---

## Quick start on Google Colab

1. Open a blank notebook: **https://colab.research.google.com/#create=true**
2. **Set the runtime to a GPU:** `Runtime` -> `Change runtime type` -> `T4 GPU` -> `Save`.
3. Paste the code of **Cell 1** (further down) into the first cell and run it. That is all you have to
   paste: it downloads the newest code and shows a menu where you type a number (allow the Google Drive
   pop-up when it appears):

   | Menu | What it does |
   |---|---|
   | `1` | Train. Lists your saved runs by name (with step and save date) and a last option **Start a NEW training**. A new run asks for its **name** once, then size and tokens per parameter (15-22). When it finishes or you stop it: `Continue training? (y/n)`, then `How many more steps?` |
   | `2` | Test prompts on a run. Uses its `.model`, **otherwise its checkpoint**, so you can test before any `.model` exists. |
   | `3` | Make a `.model` file from a run's checkpoint (saved on Drive as `<name>.model`). |
   | `4` | Delete a run from Google Drive (asks you to type its name). |
   | `5` | Clean the temporary token shards on this machine. |

4. Starting a training (menu `1`): if checkpoints already exist you see a list like

   ```
   1. looper-v1   step 1200   saved 2026-12-26 14:03 UTC   (in progress)
   2. tiny-test   step 20     saved 2026-12-25 09:10 UTC   (finished/stopped)
   3. Start a NEW training
   ```

   Pick a number to continue that run, or the last option for a new one (it then asks for the name).
5. When training ends and you answer `n` to `Continue training?`, it makes the chat model and saves it on
   Drive as **`<name>.model`** (`My Drive/vslm/<name>.model`).
6. Download the `.model` from Google Drive and chat with it locally using the
   [`windows app`](windows%20app/README.md) or the [`running engine`](running%20engine/README.md) folder.

> **If Colab disconnects:** the checkpoint on Drive is at most `SAVE_EVERY` steps old (default 50, about
> 10-15 minutes). Open Cell 1 again, choose menu `1` and pick your run: it continues from the last save.

**Why the menu?** Colab does not let code create new notebook cells, so one cell with a menu is the way
to "paste one cell and have everything". The notebook `VSLM_Colab.ipynb` and Cells 2-5 below are
optional: the same actions as separate cells with settings you edit in code. If you use them, set
`AUTO_MENU = False` in Cell 1.
Step-by-step details: [`INSTRUCTIONS.md`](INSTRUCTIONS.md).

> First time? In menu `1` start a new training named e.g. `smoke-test` with size `tiny` and `20` steps:
> a few minutes to check the whole pipeline works. Replies from the tiny model are gibberish; it only
> proves the pipeline runs. Delete it afterwards with menu `4`.

---

## What the cells do (Cell 1 is enough; 2-5 are optional)

### Cell 1 - The only cell you need (download + menu)

- Clones `https://github.com/Cinis-dev/VSLM.git` to `/content/vslm` the first time, or force-updates
  the existing copy to the newest `main` on later runs. Google Drive is mounted later, by the menu, when you
  train / test / export.
- Self-repairing: a leftover/broken `/content/vslm` folder is replaced, clones go into a temporary
  folder first, and if `git` still fails it falls back to downloading `main` as a `.zip` over HTTPS.
- Installs `tokenizers` and `datasets` (PyTorch is already on Colab).
- Opens the menu (`AUTO_MENU = True`). All the logic is in `colab/vslm_colab.py`, which this cell downloads,
  so later improvements arrive just by running Cell 1 again; you never have to re-paste anything.

<!-- CELL1:START -->
```python
# =============================================================================
# CELL 1 - THE ONLY CELL YOU NEED: downloads the code, then opens a menu (train / test / .model / Drive / reset)
# =============================================================================
# Every training run has a name you choose. Its checkpoint is kept on Google Drive (My Drive/vslm/<name>/), and each
# save replaces the previous one. Only temporary token shards stay on the Colab disk.
AUTO_MENU = True     # True = open the menu below.  False = only download the code (then use cells 2-5 if you added them)

REPO_URL = "https://github.com/Cinis-dev/VSLM.git"   # <- your repository
BRANCH = "main"
CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"

import os
import shutil
import subprocess
import sys

# 0) Make sure the working directory still exists: Cell 4 can delete /content/vslm while the
#    notebook is "in" it, which makes git/pip fail with "Unable to read current working directory".
for _d in (CONTENT, os.path.dirname(CONTENT) or "/", "/", os.path.expanduser("~")):
    try:
        os.chdir(_d)
        break
    except OSError:
        continue

# 1) Download the newest code (or update the existing copy)
def _rmtree(path):
    def _force(func, p, _exc):
        try:                       # read-only files (e.g. .git objects): make writable and retry
            os.chmod(p, 0o777)
            func(p)
        except OSError:
            pass
    try:
        shutil.rmtree(path, onexc=_force)
    except TypeError:              # Python < 3.12
        shutil.rmtree(path, onerror=_force)


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        if p.stdout.strip():
            print(p.stdout.strip())
        if p.stderr.strip():
            print(p.stderr.strip())
        raise RuntimeError(f"`{' '.join(cmd)}` exited with code {p.returncode}")
    return p.stdout


def _clear_repo_dir():
    if os.path.isdir(REPO_DIR) and not os.path.islink(REPO_DIR):
        _rmtree(REPO_DIR)
    elif os.path.exists(REPO_DIR) or os.path.islink(REPO_DIR):
        os.remove(REPO_DIR)


def _zip_fallback(reason):
    """If git cannot clone/update, download the branch as a .zip over plain HTTPS instead."""
    import io
    import urllib.request
    import zipfile
    base = REPO_URL[:-4] if REPO_URL.endswith(".git") else REPO_URL
    url = base.rstrip("/") + f"/archive/refs/heads/{BRANCH}.zip"
    print(f"git failed ({reason}) -> downloading {url} instead ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "vslm-colab"})
    data = urllib.request.urlopen(req, timeout=180).read()
    zf = zipfile.ZipFile(io.BytesIO(data))
    prefix = zf.namelist()[0].split("/")[0] + "/"
    _clear_repo_dir()
    os.makedirs(REPO_DIR)
    for name in zf.namelist():
        if not name.startswith(prefix) or name.endswith("/"):
            continue
        dst = os.path.join(REPO_DIR, name[len(prefix):].replace("/", os.sep))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(zf.read(name))
    try:                           # remember which commit was downloaded (a zip has no .git)
        import json
        api = "https://api.github.com/repos/" + base.split("github.com/")[-1].strip("/") + f"/commits/{BRANCH}"
        r = urllib.request.Request(api, headers={"User-Agent": "vslm-colab", "Accept": "application/vnd.github+json"})
        sha = json.load(urllib.request.urlopen(r, timeout=30))["sha"][:7]
        with open(os.path.join(REPO_DIR, ".vslm_commit"), "w", encoding="utf-8") as f:
            f.write(sha)
    except Exception:
        pass


def _fresh_install():
    _clear_repo_dir()
    tmp = f"{CONTENT}/vslm_clone_tmp"
    if os.path.isdir(tmp):
        _rmtree(tmp)
    elif os.path.exists(tmp):
        os.remove(tmp)
    print("Cloning", REPO_URL, f"(branch {BRANCH}) ...", flush=True)
    try:
        _run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, tmp])
        os.replace(tmp, REPO_DIR)  # only move into place after a complete, successful clone
    except Exception as e:
        if os.path.isdir(tmp):
            _rmtree(tmp)
        _zip_fallback(e)


if os.path.exists(os.path.join(REPO_DIR, ".git")):
    print("Updating existing checkout in", REPO_DIR, "...", flush=True)
    try:
        _run(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", BRANCH])
        _run(["git", "-C", REPO_DIR, "reset", "--hard", "FETCH_HEAD"])
    except Exception as e:
        print(f"could not update the existing checkout ({e}) -> downloading a fresh copy", flush=True)
        _fresh_install()
elif os.path.exists(REPO_DIR) or os.path.islink(REPO_DIR):
    print("Found", REPO_DIR, "but it is not a git checkout (leftover from an earlier run) -> replacing it", flush=True)
    _fresh_install()
else:
    _fresh_install()

# 2) Install the two extra libraries the engine needs (torch is already on Colab)
_run([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets"])

os.chdir(REPO_DIR)
commit_file = os.path.join(REPO_DIR, ".vslm_commit")
if os.path.exists(os.path.join(REPO_DIR, ".git")):
    commit = subprocess.check_output(["git", "-C", REPO_DIR, "log", "-1", "--oneline"], text=True).strip()
elif os.path.isfile(commit_file):
    commit = open(commit_file, encoding="utf-8").read().strip() + " (main, downloaded as zip)"
else:
    commit = "main (downloaded as zip)"
print("Code ready in", REPO_DIR, "| latest commit:", commit)

# 3) Open the menu (the logic lives in colab/vslm_colab.py, so future updates arrive with this cell's download)
sys.path.insert(0, os.path.join(REPO_DIR, "colab"))
import importlib
import vslm_colab
importlib.reload(vslm_colab)
if AUTO_MENU:
    vslm_colab.menu()
```
<!-- CELL1:END -->

### Cell 2 (optional) - Train with settings you edit in code (same as menu `1`; it still asks which run)

### How long it trains: tokens per parameter

You choose **15 to 22 training tokens per parameter** (default 20) when you start a new run of a real size.
The trainer turns that into a step count and downloads/prepares exactly that much data
(`parameters x tokens/parameter`, plus a small margin). Numbers for a T4:

| Size | Unique parameters | At 20 tokens/param | Estimated T4 time |
|---|---|---|---|
| `250m` | ~247M | ~4.9B tokens (~75,000 steps) | ~286 hours (about 12 days) at the ~4,800 tokens/s seen in a real log |
| `100m` | ~110M | ~2.2B tokens | much shorter, measure the `tok/s` in your own run |
| `tiny` | - | plain step count (smoke test) | minutes |

The 250M run is therefore a **very long** job: it is fully resumable (pick the run again in menu `1`; at most
`SAVE_EVERY` steps are lost), but plan for many Colab sessions, or choose `100m`. If the plan needs more than
about 8.5B tokens a new run automatically uses the larger FineWeb-Edu `sample-100BT` config instead of
`sample-10BT`; an existing run never switches dataset. When a run has reached its budget you can still raise it
(up to 22 tokens per parameter) after `Continue training? y`. `tiny` runs and runs made before this option keep
using a plain `STEPS` count.

`TOKENS_PER_PARAM` sets that budget for new real-size runs (`STEPS` is only used for `tiny` and old runs).
Training is resumable.

```python
STEPS = 1000
```

What happens when you run it:

- **Data prep runs in the background** next to training: it streams FineWeb-Edu, trains the tokenizer
  on a subset of documents and writes token shards; consumed shards are deleted so local disk stays small.
  The first shard is small (about 2M tokens) so training starts sooner, while the rest is encoded alongside
  training. `[prep]` lines show tokenizer/shard progress every few seconds.
- **Training** prints a step line (loss, learning rate, tokens/second, elapsed time, ETA and the countdown
  to the next sample) at least every ~25 seconds and every 10 steps, plus validation loss every 500 steps.
  On CUDA it automatically tries a larger micro-batch when the GPU has enough memory (same tokens/step,
  falls back automatically on out-of-memory). With `COMPILE = True` it also tries `torch.compile` once at
  startup for faster steps (if compiling fails it prints a warning and continues without it).
- **Sampling while training:** a `TRAINING SAMPLE` block is printed right after step 1, then every
  `SAMPLE_EVERY` steps and at the last step. It shows your `SAMPLE_PROMPT` and what the model currently
  continues it with (up to 80 new tokens, does not affect training). During the fine-tuning at the end
  it prints a `CHAT SAMPLE` block (`you> ...` / `VSLM-1> ...`) for the same prompt, also right after SFT
  step 1 and then every `SAMPLE_EVERY` steps. Set `SAMPLE_EVERY = 0` to turn samples off.
- **Autosave:** the checkpoint is saved every `SAVE_EVERY` steps to `My Drive/vslm/<name>/autosave/vslm.checkpoint`. It is written to the fast local disk first and copied to Drive in the background (atomic replace), so training does not wait for Drive and the older checkpoint is replaced, never piled up. The run name and the save date are stored inside it. When training finishes, you press Stop, or `MAX_HOURS` is reached, the end state is saved as **`vslm.finished`** and the autosave is deleted. It prints
  a `=== CHECKPOINT ... ===` block, `checkpoint written locally ...`, then `checkpoint copied to ...` when the copy to Drive is done. A save that gets interrupted mid-write is
  never corrupted (atomic write).
- **When the budget is reached (or you press Stop):** it asks `Continue training? (y/n)`. After a stop, `y` simply
  continues the plan; after finishing, `y` asks for a higher tokens-per-parameter total (max 22). `n` fine-tunes the model for chat, writes `vslm.model` (chat-ready, about 0.5 GB)
  and saves it on Drive as `<name>.model`.
- **Run it again:** if the checkpoint already reached its budget, it does nothing (unless fine-tuning has
  not finished yet). If you raise the budget, it resumes exactly where it stopped.
- **Stopping early:** press Stop, or set `MAX_HOURS` (e.g. `10`) to save and stop cleanly after that
  many hours. Run Cell 1 + Cell 2 again in a new session to continue.

Knobs at the top (only `TOKENS_PER_PARAM` normally matters):

| Setting | Default | Meaning |
|---|---|---|
| `TOKENS_PER_PARAM` | `20` | Training tokens per parameter, 15-22 (see above). Decides the steps and the amount of data. |
| `STEPS` | `1000` | Only for `SIZE = "tiny"` and old runs: total optimizer steps. |
| `SAVE_EVERY` | `50` | Save the checkpoint to Drive every N steps (about 10-15 min on a T4); it replaces the previous one. |
| `SAMPLE_EVERY` | `20` | Print a sample right after step 1, then every N training steps (`0` = off). Also printed at the last step and during fine-tuning. |
| `SAMPLE_PROMPT` | `"Once upon a time"` | Prompt for those samples: pretraining continues it as text, fine-tuning answers it as a chat message. |
| `MAX_HOURS` | `0` | `0` = no limit; e.g. `10` = save and stop cleanly after 10 hours. |
| `SIZE` | `"250m"` | `"250m"` (default), `"100m"` (faster, ~110M params), `"tiny"` (pipeline smoke test only). |
| `COMPILE` | `False` | Opt-in `torch.compile`. It can make steps faster, but the first compile can take many minutes on Colab's 2 CPU cores (the cell prints `[alive]` lines meanwhile). Falls back to normal training if it fails. |
| `SFT_WHEN` | `"finished"` | `"finished"` = fine-tune + write `vslm.model` when the budget is reached; `"always"` = after every session; `"never"` = raw model only (`vslm_raw.model`). |

Rough T4 timing (250M size, 65536 tokens per step): about 13.5 seconds per step (~4,800 tokens/s in a real log),
plus about 30 minutes for the fine-tuning at the end.
The speed-ups (bigger micro-batch when memory allows, data prep at
lower CPU priority, smaller first shard, optional `torch.compile`) can make this quicker; watch the `tok/s`,
`TFLOPs` and `eta` printed in your own run. You can split it over as many
Colab sessions as you like: pick your run in menu `1` to continue.

<!-- CELL2:START -->
```python
# =============================================================================
# CELL 2 (optional) - TRAIN with settings you edit here.  The menu in cell 1 does the same with questions.
# =============================================================================
TOKENS_PER_PARAM = 20 # <-- how long to train: 15-22 training tokens per parameter (the right amount of data is downloaded).
#                        For "250m" that is ~4-5B tokens = many days on a T4 (resumable!). "100m" is much quicker.
STEPS = 1000          # only used for SIZE = "tiny" (smoke test) and for old runs made before TOKENS_PER_PARAM existed
SAVE_EVERY = 50       # save the checkpoint to Google Drive every N steps (~10-15 min on a T4); it replaces the previous one
SAMPLE_EVERY = 20     # print a text sample after step 1, then every N steps (0 = off)
SAMPLE_PROMPT = "Once upon a time"
MAX_HOURS = 0         # 0 = no limit; e.g. 10 = save and stop cleanly after 10 hours
SIZE = "250m"         # "250m" (default) | "100m" (faster) | "tiny" (smoke test only)
COMPILE = False       # True = try torch.compile (first compile can take many minutes on Colab)
SFT_WHEN = "finished" # "finished" = chat fine-tune after you answer n to 'continue training?' | "never" = raw only

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.train(steps=STEPS, save_every=SAVE_EVERY, sample_every=SAMPLE_EVERY, sample_prompt=SAMPLE_PROMPT,
        max_hours=MAX_HOURS, size=SIZE, compile=COMPILE, sft_when=SFT_WHEN, tokens_per_param=TOKENS_PER_PARAM)
```
<!-- CELL2:END -->

### Cell 3 (optional) - Test prompts and sampling (same as menu `2`)

Loads `vslm.model` (or, if there is none yet, the newest checkpoint) and answers the prompts in `PROMPTS` (several different answers per
prompt), then optionally lets you type your own prompts interactively.

Edit the settings at the top:

| Setting | Default | Meaning |
|---|---|---|
| `PROMPTS` | 9 example questions | List of prompts to ask. |
| `TEMPERATURE` | `0.7` | `0` = greedy (always the most likely token, same answer every time); `0.7` = balanced; `1.0+` = wilder/more random. |
| `TOP_K` | `40` | Sample only from the K most likely next tokens (`0` = off). |
| `TOP_P` | `0.95` | Nucleus sampling: keep the most likely tokens whose total probability reaches `TOP_P` (`1` = off). |
| `REPEAT_PENALTY` | `1.1` | `> 1` discourages repeating tokens from the last 64 (`1` = off). |
| `MAX_NEW_TOKENS` | `160` | Maximum length of one answer in tokens. |
| `SAMPLES_PER_PROMPT` | `2` | How many different answers to show for each prompt. |
| `SEED` | `1337` | Seed for repeatable sampling; change it for different answers. |
| `INTERACTIVE` | `False` | `True` = after the prompts keep typing your own questions. |

How sampling works: at every token the model gives probabilities for all 32768 tokens. `REPEAT_PENALTY`
first lowers the scores of recently used tokens, then `TEMPERATURE` reshapes how sharp the
distribution is, `TOP_K` and `TOP_P` cut off the unlikely tail, and one token is drawn from what is
left. `BOT`/`USER`/`PAD` are never generated. `TEMPERATURE = 0` skips the draw and always takes the
best token.

<!-- CELL3:START -->
```python
# =============================================================================
# CELL 3 (optional) - TEST: multiple prompts + sampling. Works with the .model, or the checkpoint if no .model yet.
# =============================================================================
PROMPTS = [
    "hello",
    "who are you",
    "how do you think",
    "what is the capital of France?",
    "what is photosynthesis",
    "give me three tips for sleeping better",
    "i am sad",
    "tell me a joke",
    "what is 7 times 6",
]
TEMPERATURE = 0.7        # 0 = greedy (always the most likely token); 0.7 = balanced; 1.0+ = wilder
TOP_K = 40               # sample only from the K most likely tokens (0 = off)
TOP_P = 0.95             # nucleus: keep the most likely tokens whose total probability reaches TOP_P (1 = off)
REPEAT_PENALTY = 1.1     # > 1 discourages repeating recent tokens (1 = off)
MAX_NEW_TOKENS = 160     # maximum length of one answer
SAMPLES_PER_PROMPT = 2   # how many different answers to show for every prompt
SEED = 1337              # seed for repeatable sampling; change it for different answers
INTERACTIVE = False      # True = after the prompts, keep typing your own questions

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.test(prompts=PROMPTS, temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P, repeat_penalty=REPEAT_PENALTY,
       max_new_tokens=MAX_NEW_TOKENS, samples_per_prompt=SAMPLES_PER_PROMPT, seed=SEED, interactive=INTERACTIVE)
```
<!-- CELL3:END -->

### Cell 4 (optional) - Clean up (menu `5`, plus options)

Deletes the temporary data on this machine: `/content/vslm_data` (token shards, tokenizer, validation data)
and, with `DELETE_CODE = True`, the downloaded code (run Cell 1 afterwards to get it again).

- `DELETE_DRIVE = False` (default): your runs and models in `My Drive/vslm/` are kept.
- `DELETE_DRIVE = True`: also deletes the **whole** `My Drive/vslm` folder (all runs and models).
- To delete a single run use menu `4`.

> **Warning:** `DELETE_DRIVE = True` permanently deletes every run and model.

<!-- CELL4:START -->
```python
# =============================================================================
# CELL 4 (optional) - CLEAN UP (deletes temporary data on this machine; your runs on Google Drive are kept)
# =============================================================================
DELETE_CODE = True       # also delete the downloaded code (run cell 1 afterwards to get the newest)
DELETE_DRIVE = False     # True = ALSO delete the whole My Drive/vslm folder (ALL runs and models!). Needs Drive mounted.

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.reset(delete_code=DELETE_CODE, delete_drive=DELETE_DRIVE)
print("Run cell 1 to download the newest code and start again.")
```
<!-- CELL4:END -->

### Cell 5 (optional) - Make a `.model` file from a checkpoint (same as menu `3`)

Exports a run's checkpoint into a standalone `.model` file (fp16 weights + tokenizer embedded, about
0.5 GB) and saves it on Drive as `<name>.model`.

- `CKPT_FILE = "auto"`: picks `vslm_sft.finished` (chat-tuned) if it exists, otherwise
  `vslm.finished` (raw pretrained, saved as `vslm_raw.model` with a note).
- `OUT_FILE = "auto"`: `vslm.model` for the chat-tuned checkpoint, `vslm_raw.model` for the raw one.
  You can also set a concrete file name, e.g. `"my_model.model"`.

You do not need Cell 5 after a normal finished training run (it already writes `vslm.model`). It is
useful when you stopped training early and want to try the current state, or want to re-export by
hand.

<!-- CELL5:START -->
```python
# =============================================================================
# CELL 5 (optional) - MAKE A .model FILE FROM A CHECKPOINT (saved on Google Drive as <name>.model)
# =============================================================================
CKPT_FILE = "auto"   # "auto" = the chat-tuned checkpoint if it exists, else the newest pretraining checkpoint (raw)
OUT_FILE = "auto"    # "auto" = vslm.model (chat-tuned) or vslm_raw.model (raw); or a name like "my_model.model"

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.export(ckpt_file=CKPT_FILE, out_name=OUT_FILE)
```
<!-- CELL5:END -->

---

## Files on Google Drive (`My Drive/vslm/`)

`My Drive/vslm/<name>.model` is the chat-ready model of a run (download this one). Everything of a run is in
its folder `My Drive/vslm/<name>/`:

| File | Size (250M) | What it is |
|---|---|---|
| `vslm.model` | ~0.5 GB | **Chat-ready model**: fp16 weights + config + tokenizer in one file. Download this one. |
| `vslm.finished` | ~3 GB | End state of training (finished or stopped): weights + optimizer + data position + tokenizer. Used to resume training. |
| `autosave/vslm.checkpoint` | ~3 GB | Mid-training save (name + date inside). Every save replaces it; removed when `vslm.finished` is written. |
| `vslm.finished.json` | tiny | Sidecar with step, config and data position (readable without loading the big file). |
| `vslm_sft.finished` | ~1 GB | Fine-tuned (chat) state. Input for Cell 5. |
| `vslm_raw.model` | ~0.5 GB | Raw pretrained model without fine-tuning (only when SFT did not run). |
| `sft_done.json` | tiny | Marker: fine-tuning for this step is already done (so re-running Cell 2 skips it). |
| `tok.json`, `val.npy` | small | Tokenizer + validation data. Must stay next to the checkpoint to resume pretraining. |

Keep about **10 GB free** on Google Drive per run for the 250M model (the checkpoint is replaced through a
temporary copy while saving, and the finished checkpoint, the SFT checkpoint and the model coexist).

File types:

- **`.checkpoint` / `.finished`** - full training state (with the run name and save date inside), used to CONTINUE training. Big. `.checkpoint` = mid-training save, `.finished` = the end state when training finished or was stopped. Not loaded by the chat app.
- **`.model`** - inference file used by the test menu, `--stage run` and `running engine/chat.py`.

The local Colab folder `/content/vslm_data` only holds token shards and is rebuilt automatically; it is
safe to lose (menu `5` cleans it).

---

## Chat locally: `running engine/` and `windows app/`

Both need Python 3.10+ with `torch` and `tokenizers` (`python -m pip install torch tokenizers`).

**Option A - `windows app/` (Tauri desktop app for Windows):**

1. Download `<name>.model` from Google Drive (`My Drive/vslm/`) into any folder.
2. Open **VSLM-1** from the Start Menu (or run the installer
   `windows app/src-tauri/target/release/bundle/nsis/VSLM-1_0.1.0_x64-setup.exe`, or
   `windows app/src-tauri/target/release/vslm-app.exe`).
3. Drag & drop the folder with the `.model` file onto the window, or use **Choose folder…** /
   **Choose .model file…** / paste the path and press **Use path**.
4. The app copies the `.model` into its own folder (`%LOCALAPPDATA%\com.cinis.vslm\models\`), loads
   it and opens the chat. Temperature and max tokens are under the chat.

Full details: [`windows app/README.md`](windows%20app/README.md).

**Option B - `running engine/` (console chat, any OS):**

1. Download `<name>.model` from Google Drive (`My Drive/vslm/`).
2. Put it in any folder on your computer.
3. Open the `running engine` folder and double-click **`run_chat.bat`** (Windows) or run
   `./run_chat.sh` / `python chat.py` in a terminal.
4. It asks `Model folder or .model file:` - type or drag-and-drop the folder containing your `.model`
   file (or the file itself) and press Enter.
5. Chat. Commands inside the chat: `/temp`, `/top_k`, `/top_p`, `/rep`, `/max`, `/seed`, `/stats`,
   `/settings`, `/help`, `/exit`.

Full details: [`running engine/README.md`](running%20engine/README.md).

---

## Repository files

| File | What it is |
|---|---|
| `vslm_core.py` | The looping transformer (`VSLM`), KV cache, hand-written chat fine-tuning data. |
| `vslm2.py` | Chat fine-tuning data: loads real Q&A data and applies the answer-style rewrite (`rockyfy`, see Notes and limits). |
| `vslm_engine.py` | The engine: `auto`, `prep`, `train`, `sft`, `export`, `test`, `run`, `info`, `selftest`. |
| `running engine/` | Local chat app for `.model` files (`chat.py`, `run_chat.bat`, `run_chat.sh`, README). |
| `windows app/` | Tauri 2 Windows desktop app: drag/drop a folder, copies the `.model` into the app folder, chats in a window (`ui/`, `src-tauri/`, README). |
| `colab/cell1_update.py` ... `cell5_export.py` | Source of the 5 Colab cells (single source of truth for README, INSTRUCTIONS and the notebook). |
| `colab/vslm_colab.py` | The menu and all Colab actions (named runs, train, test, export, delete, clean up). Cell 1 downloads and runs it. |
| `colab/build_docs.py` | Regenerates the cell blocks in README.md/INSTRUCTIONS.md and `VSLM_Colab.ipynb`; `--check` verifies they are in sync. |
| `VSLM_Colab.ipynb` | Ready-to-open Colab notebook containing the 5 cells. |
| `INSTRUCTIONS.md` | Step-by-step walkthrough of the whole Colab workflow. |
| `vslm1.py` | Older standalone character-level experiment (kept for reference). |

Engine CLI (after `python vslm_engine.py --stage selftest` you can run these anywhere):

```bash
python vslm_engine.py --stage selftest                       # offline tiny end-to-end test (no network)
python vslm_engine.py --stage auto --size 250m --tokens_per_param 20 --persist /path/to/folder   # or --steps N
python vslm_engine.py --stage test --model vslm.model --prompts "hello||who are you"
python vslm_engine.py --stage run  --model vslm.model        # chat in the terminal
python vslm_engine.py --stage export --ckpt vslm.finished --out_model base.model
python vslm_engine.py --stage info --file vslm.finished
python vslm_engine.py --help
```

Local/custom dataset: add `--dataset json --data_files path/to/file.jsonl` (a `text` field per line)
to `auto` or `prep`; `--persona_only` makes SFT skip the HuggingFace Q&A download (offline tests).
`--tokens_per_param X` (clamped to 15-22) sets `--steps` and the amount of data; `--dataset_name auto` (default) picks `sample-10BT`, or `sample-100BT` for plans above ~8.5B tokens. Old `--total_tokens` still works when `--steps 0` is used.
Training samples from the terminal: add `--sampleevery 25 --sampleprompt "Once upon a time"` to
`auto`, `train` or `sft`; it prints a sample right after step 1 and then every N steps, showing what
the model generates for that prompt (text continuation during pretraining, chat answer during SFT).
Sampling settings come from `--temp`, `--top_k`, `--top_p`, `--rep`, `--max_new` (samples during
training use at most 80 new tokens). Add `--compile` on CUDA to try `torch.compile`. Prep size/margin
and startup knobs: `--shard_tokens` (default 10M), `--first_shard_tokens` (default 2M), `--tok_docs`
(default 20000).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Notebook link gives 404 | The change is not on `main` yet: use a blank Colab notebook (`https://colab.research.google.com/#create=true`) and paste the cells, or open `VSLM_Colab.ipynb` from the branch on GitHub. |
| Cell 1 fails in `git clone` (exit code 128) or `Unable to read current working directory` | Replace Cell 1 with the current version from this README and run it again: it resets a deleted working directory to `/content`, replaces any leftover/broken `/content/vslm` folder, and falls back to a zip download if git fails. |
| `Could not mount Google Drive` / `not writable` | Checkpoints are stored on Drive, so it must be mounted: run the menu item again and allow the pop-up (use the Google account that owns the Drive). |
| Training says `nothing to train` | The checkpoint already reached its budget. Answer `y` to `Continue training?` to raise it (max 22 tokens per parameter). |
| Cell 2 seems stuck / no sample yet | Cell 2 streams the trainer's output live. You should see a `=== CHECK ===` block (GPU, disk), then `[prep]` lines (tokenizer + first shard, ~5-10 min), then `step ...` lines (loss, tok/s, TFLOPs, GPU %, VRAM, `next sample` / `next checkpoint` countdowns), a text sample right after step 1, and a `CHECKPOINT` block every `SAVE_EVERY` steps. If nothing new prints for 45 s you get an `[alive] <phase> ...` line with VRAM. The same output is saved to `train.log` next to the checkpoint. High VRAM (about 10 GB on a T4) is normal: the trainer picks a bigger micro-batch when memory allows. |
| Session died / Colab disconnected | Run Cell 1, choose menu `1` and pick your run in the list: it continues from the last save on Drive (at most `SAVE_EVERY` steps old). |
| `No training run found on Google Drive yet` | Train first (menu `1`). Tests and `.model` export only use existing runs. |
| Test: no `.model` yet | It tests straight from the run's checkpoint, nothing to do. |
| `RESUMING` fails about missing `tok.json` / `val.npy` | Those two files must stay in the run's folder on Drive next to the checkpoint. If they are lost, delete the run (menu `4`) and start a new one. |
| Drive full / Colab out of disk | Keep ~10 GB free on Drive per 250M run (delete old runs with menu `4`); clean the Colab disk with menu `5`. |
| Want to test without wasting GPU time | Start a `tiny` run with `20` steps (menu `1`, or `SIZE = "tiny"` and `STEPS = 20` in Cell 2); it runs the whole pipeline (prep, train, resume, SFT, export) in a few minutes. |

---

## Notes and limits

- The model is small (about 250M unique parameters), so expect simple answers and mistakes. It answers
  one message at a time and does not remember earlier turns.
- The fine-tuning step in the current code still rewrites its training answers into a simplified,
  article-free style (`rockyfy` in `vslm2.py`), so the chat model will still talk that way. Pretraining
  and the architecture do not depend on it; to get plain English, the fine-tuning data code has to be
  changed (not done yet).
- The timing numbers for a T4 (originally about 16 s/step, fine-tuning about 30 min) are rough
  estimates; with `COMPILE = True` and the automatic larger micro-batch it can be faster. Watch the
  printed `tok/s` and `eta` lines for your own run.
- Training only needs a Colab GPU; chatting locally runs on the CPU (the 250M model needs roughly
  1.5-2 GB of free RAM).
