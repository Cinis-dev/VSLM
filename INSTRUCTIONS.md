# VSLM-1 - Step-by-step instructions (Google Colab + local chat)

VSLM-1 is a small looping large language model (LLM) built from scratch: its layer stack is run exactly
twice with shared weights. This file walks you through everything from zero to chatting with your model
on your own computer. Every cell below is a plain Python cell: copy the whole cell into a Colab code cell and run it.

## Open Colab

Open a blank notebook: **https://colab.research.google.com/#create=true**

**Set the GPU:** in Colab menu `Runtime` -> `Change runtime type` -> Hardware accelerator **T4 GPU** ->
`Save`.

## The only thing you paste: Cell 1

Cell 1 downloads the code and opens a text **menu**. You type a number:

| Menu | What it does |
|---|---|
| `1` | Train. Lists your saved runs by name (with step and save date) and a last option **Start a NEW training**. A new run asks for its name once, then size and tokens per parameter (15-22). When it finishes or you stop it: `Continue training? (y/n)`, then `How many more steps?` |
| `2` | Test prompts on a run - uses its `.model`, or its checkpoint if there is no `.model` yet |
| `3` | Make a `.model` from a run's checkpoint (saved on Drive as `<name>.model`) |
| `4` | Delete a run from Google Drive (type its name to confirm) |
| `5` | Clean the temporary token shards on this machine |

**Names and checkpoints.** Every training run has a name you choose when you start it. Its checkpoint is
kept on Google Drive in `My Drive/vslm/<name>/`, and every save **replaces the previous one**, so Drive
holds exactly one checkpoint per run. The run name and the save date are stored inside the checkpoint file.
When you start training and checkpoints exist, you get a list such as:

```
1. looper-v1   step 1200   saved 2026-12-26 14:03 UTC   (in progress)
2. tiny-test   step 20     saved 2026-12-25 09:10 UTC   (finished/stopped)
3. Start a NEW training
```

Pick a number to continue that run, or the last one to start a new training. Google Drive must be mounted:
allow the pop-up when it appears. Only temporary token shards stay on the Colab disk.

Colab cannot create notebook cells from code, which is why one menu cell does everything. Cells 2-5
further down are optional: the same actions as separate cells with settings you edit in code (set
`AUTO_MENU = False` in Cell 1 if you use them).

---

## Step 1 - Cell 1: download the code and open the menu

Copy-paste this cell and run it. Do this at the start of every Colab session. It is safe to re-run:
it first switches back to `/content` if the notebook's working directory was deleted, a leftover/broken
`/content/vslm` folder is replaced automatically, and if `git` fails it downloads the `main` branch as a
`.zip` instead.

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

What you should see: `Cloning ...`
(first time) or `Updating existing checkout in /content/vslm ...` (later), and finally something like:

```
Code ready in /content/vslm | latest commit: 1234567 ...
```

and then the menu. Type `1` to train. Everything below describes what menu `1` does; Cell 2 is the same
thing with settings in code.

---

## Step 2 - Train (menu `1`, or optional Cell 2)

In the menu it asks which run to continue (or the name for a new one, plus its model size) and the total
training length. The optional Cell 2 has the same settings in code: **the line you normally change is `TOKENS_PER_PARAM`**.

**How long it trains: tokens per parameter.**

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

What happens next (keep the tab open - Colab stops idle or closed sessions):

1. If there is no checkpoint yet, it prints `NEW RUN` and starts data preparation in the
   background (streaming FineWeb-Edu, training the tokenizer on a subset of documents, writing token
   shards). Lines starting with `[prep]` show tokenizer / shard progress every few seconds while
   training waits for the first shard. The first shard is small (about 2M tokens) so training starts
   sooner; later shards are encoded in the background while training runs.
2. Training prints a step line at least every ~25 seconds and every 10 steps, for example
   `step 10/1000  loss 6.123  lr 1.20e-05  3950 tok/s  elapsed 0.3m  eta 4.4h  next sample step 25 (~0.2m)`,
   and `VAL loss` every 500 steps. On a CUDA GPU it may first print an `auto batch:` line (larger
   micro-batch, same tokens/step; falls back automatically if the GPU runs out of memory) and, with
   `COMPILE = True`, `torch.compile: compiling ...` followed by `torch.compile ready in ...` (if compiling
   is not supported it prints a warning and training continues normally).
3. A sample block is printed right after step 1, then every `SAMPLE_EVERY` steps (default 25) and at
   the last step, so you can see how training is going, for example:
   ```
   ===== TRAINING SAMPLE  [train step 25/1000]  (temp 0.7, top_k 40, top_p 0.95, rep 1.1, max_new 80, 0.8s) =====
   prompt: Once upon a time
   sample: there was a little girl who lived ...
   ===============================================================
   ```
   The step lines include a countdown like `next sample step 100 (~0.8m)`. During the fine-tuning at
   the end the same prompt is answered as a chat message instead: `===== CHAT SAMPLE  [sft step 1/2500] =====`
   with `you> ...` / `VSLM-1> ...` (also right after SFT step 1, then every `SAMPLE_EVERY` steps).
   Samples are diagnostics: they use up to 80 new tokens and do not change training. Set
   `SAMPLE_EVERY = 0` to turn them off.
4. Every `SAVE_EVERY` steps (and when you press Stop, hit `MAX_HOURS`, or finish) it prints
   a `=== CHECKPOINT at step N ... ===` block, then `checkpoint written locally ...` and, a bit later,
   `checkpoint copied to ...` - the checkpoint is written to the fast local disk, then copied to Drive in the
   background, replacing the previous one. The whole output is also saved as `train.log` in the run's folder.
5. When the token budget is reached (or you press Stop) the end state is saved as `vslm.finished` (autosaves live in
   the `autosave` folder and are removed). It then asks `Continue training? (y/n)`. After a stop, `y` continues the
   plan; after finishing, `y` asks for a higher tokens-per-parameter total (max 22); `n` runs the fine-tuning (SFT), writes the `.model` and saves it on Drive as
   `<name>.model`.

Starting training again later:

- **Checkpoint already at its budget and fine-tuning done:** prints `nothing to do` and exits.
- **You raised the budget** (e.g. from 20 to 22 tokens per parameter): prints `RESUMING from ...`, continues from the
  saved step and trains up to the new total, then fine-tunes again and overwrites `vslm.model`.
- **You stopped early / the session died:** run Cell 1, choose menu `1` and pick your run. It
  continues from the last checkpoint on Drive. You lose at most the work since the last save.
- **You want to stop cleanly:** press the cell's Stop button (it asks the trainer to save first), or
  set `MAX_HOURS = 10` before running so it saves and stops by itself before the Colab time limit.

Optional settings (leave the defaults unless you need them):

- `SIZE = "tiny"` with `STEPS = 20` (a plain step count) - quick end-to-end smoke test (gibberish output, checks the
  pipeline). Use `SIZE = "100m"` for faster real training, `"250m"` is the real model.
- `SFT_WHEN = "always"` - fine-tune at the end of every session (costs extra time each session);
  `"never"` - skip fine-tuning, only `vslm_raw.model` is written.
- `SAVE_EVERY` / `MAX_HOURS` - how often to autosave and when to stop cleanly.
- `SAMPLE_EVERY` / `SAMPLE_PROMPT` - a sample is always printed right after step 1, then every N training
  steps (`SAMPLE_EVERY = 0` turns samples off). During pretraining it continues the prompt as plain text
  (`TRAINING SAMPLE`); during fine-tuning it answers it as a chat message (`CHAT SAMPLE`).
- `COMPILE = True` - opt-in: let `torch.compile` optimize the model on the GPU. The first compile can take
  many minutes on Colab (you will see `[alive]` lines). If it fails or is unsupported, training continues
  without it. Default is `False`.

Rough T4 timing: about 13.5 seconds per step for the 250M model (~4,800 tokens/s in a real log),
fine-tuning about 30 minutes. The automatic larger micro-batch (when memory allows) and `COMPILE = True`
can make training faster; watch the printed `tok/s` and `eta` in the log for your actual run.

---

## Step 3 - Make a `.model` from a checkpoint (menu `3`, or optional Cell 5)

Training already writes `vslm.model` when you answer `n` to `Continue training?`. Use this when:

- you stopped training early and want a `.model` of the current state, or
- you chose `SFT_WHEN = "never"` and want a `.model` from the raw checkpoint, or
- you want to export a specific checkpoint yourself.

The `.model` is saved on Drive as `<name>.model`; menu `3` first asks which run.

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

With the defaults (`CKPT_FILE = "auto"`, `OUT_FILE = "auto"`):

- `vslm_sft.finished` exists -> writes `vslm.model` in the run's folder (chat-tuned) and `<name>.model` next to the folders.
- only `vslm.finished` (or the autosave) exists -> writes `vslm_raw.model` and tells you it is the raw
  model, not chat-tuned.

You should see `Converting ... -> ...`, then `exported ... (XXX MB, fp16, tokenizer embedded)` and
`Done: ...`.

---

## Step 4 - Test prompts (menu `2`, or optional Cell 3)

The menu uses the default prompts and sampling settings. Cell 3 lets you edit them. Both ask which run
to test and use its `.model` if it exists and **otherwise its newest checkpoint**, so you can test before any `.model`
exists. Each prompt gets `SAMPLES_PER_PROMPT` different answers.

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

What the sampling settings do (edit them at the top of the cell):

- `TEMPERATURE`: `0` = greedy (always the most likely token, deterministic). `0.7` = balanced default.
  `1.0`+ = more random/wilder.
- `TOP_K`: only draw from the K most likely next tokens (`0` disables).
- `TOP_P`: nucleus sampling - keep the most likely tokens until their probabilities add up to `TOP_P`
  (`1` disables).
- `REPEAT_PENALTY`: values above 1 push down tokens that already appeared recently (`1` disables).
- `MAX_NEW_TOKENS`: maximum answer length.
- `SEED`: same seed + same settings = same answers; change it or change the temperature for variety.
- `INTERACTIVE = True`: after the prompt list, keep typing your own questions.

Each answer is printed as `VSLM-1> ... [seconds]`. If there is neither a `.model` nor a checkpoint, it
tells you to train first.

---

## Step 5 - Chat on your own computer

Both options need Python 3.10+ with `torch` and `tokenizers` (`python -m pip install torch tokenizers`).

### Option A - Windows app (`windows app/`, Tauri)

1. In Google Drive open `My Drive/vslm/` and download **`<name>.model`** (about 0.5 GB) into any folder,
   e.g. `C:\Users\You\vslm_model\`.
2. Open **VSLM-1** from the Start Menu. If it is not installed yet, run
   `windows app/src-tauri/target/release/bundle/nsis/VSLM-1_0.1.0_x64-setup.exe` (or the portable
   `windows app/src-tauri/target/release/vslm-app.exe`).
3. Drag & drop the folder that contains `vslm.model` onto the window, or click **Choose folder…** /
   **Choose .model file…**, or paste the folder / file path and click **Use path**.
4. The app copies the `.model` file into its own folder
   (`%LOCALAPPDATA%\com.cinis.vslm\models\`), loads it automatically and opens the chat.
   If the folder has several `.model` files it shows buttons to pick one.
5. Type a message and press Enter (or **Send**). Temperature and max tokens are under the chat.
   Installed models can be loaded again or deleted from the **Installed** dropdown.

Details: `windows app/README.md`.

### Option B - Console chat (`running engine/`, any OS)

1. Download **`<name>.model`** into any folder on your computer.
2. Open the `running engine` folder from this repository:
   - **Windows:** double-click `run_chat.bat` (installs `torch` and `tokenizers` if they are missing).
   - **Any system / terminal:** `cd "running engine"` then `python chat.py` (or `./run_chat.sh`).
3. When it asks `Model folder or .model file:` type or drag-and-drop the folder that contains the
   `.model` file (or the file path itself) and press Enter. If the folder has several `.model` files
   it lets you choose one.
4. Type a message after `you>` and press Enter. Inside the chat you can change sampling live with
   `/temp 0.7`, `/top_k 40`, `/top_p 0.95`, `/rep 1.1`, `/max 160`, `/seed 42`, see `/settings` or
   `/stats`, list `/help`, and leave with `/exit`.

Details: `running engine/README.md`.

---

## Deleting and cleaning up (menu `4` / `5`, or optional Cell 4)

Optional Cell 4 (menu `5` does the same cleaning without editing code):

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

- Menu `4` deletes one run from Google Drive (checkpoints, tokenizer, model); you must type the run's name.
- Menu `5` (and Cell 4) removes the temporary token shards on this machine (`/content/vslm_data`). Cell 4
  can also delete the downloaded code (`DELETE_CODE`, run Cell 1 afterwards) and, with
  `DELETE_DRIVE = True`, the **whole** `My Drive/vslm` folder.
- **Careful:** deleting from Drive is permanent. Download your `.model` first if you want to keep it.

---

## Quick checklist

- [ ] Colab runtime is set to T4 GPU.
- [ ] Ran Cell 1 (`Code ready in /content/vslm`, menu appears) and allowed the Google Drive pop-up.
- [ ] Menu `1`: started a new training with a name, trained until `TRAINING ... FINISHED`, answered `n`.
- [ ] `My Drive/vslm/<name>.model` exists on Drive.
- [ ] Menu `2`: got answers to the test prompts.
- [ ] Downloaded the `.model`, added its folder to the Windows app (or started `running engine`) and chatted.
