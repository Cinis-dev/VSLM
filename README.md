# VSLM-1 - Very Small Looping Model

A small **looping large language model** (LLM) written from scratch in PyTorch (no llama.cpp, no GGUF,
no HuggingFace transformers). Its layers are **looped**: a stack of 17 layers (about 250M unique
parameters) is run **exactly twice** with the same weights, so it computes like a 34-layer model while
storing only half of those weights. It is pretrained on web text (FineWeb-Edu) and then fine-tuned
into a small chat model. The project is about building and training a compact looped LLM end to end:
data prep, training, checkpoints, export and local chat.

- **Train on Google Colab** with 5 copy-paste cells (or the ready-made notebook).
- **Chat on your own computer** with the [`running engine`](running%20engine/README.md) folder or the
  [`windows app`](windows%20app/README.md) (Tauri): drop in the folder containing your `.model` file and
  just talk to it.

---

## Quick start on Google Colab

**Option A - open the ready-made notebook** (all 5 cells are already inside):

> **https://colab.research.google.com/github/Cinis-dev/VSLM/blob/main/VSLM_Colab.ipynb**

**Option B - blank notebook, copy-paste the cells from below:**

> **https://colab.research.google.com/#create=true**

> If the notebook link is not available yet, the change is not merged into `main` yet: either open the
> notebook from the branch, or use Option B and paste the cells below.

Then:

1. **Set the runtime to a GPU:** `Runtime` -> `Change runtime type` -> `T4 GPU` -> `Save`.
2. Run **Cell 1** (downloads the code and mounts Google Drive). Run it at the start of every session.
3. Run **Cell 2** (training). For normal use the ONLY thing you edit is `STEPS` at the top. It saves
   `.checkpoint` files to Google Drive automatically and can be stopped and resumed any time.
4. When training finishes, **Cell 5** turns the `.checkpoint` into a chat-ready `.model` file (Cell 2
   already does this automatically when `STEPS` is reached; Cell 5 is for when you stopped early or
   want to export a checkpoint by hand).
5. Run **Cell 3** to test prompts and sampling settings.
6. Download `vslm.model` from Google Drive (`MyDrive/vslm/`) and chat with it locally using the
   [`windows app`](windows%20app/README.md) or the [`running engine`](running%20engine/README.md) folder.
7. **Cell 4** is a full reset: it deletes *everything* this project created (code, scratch data and the
   Drive folder with checkpoints and model) except the notebook cells themselves. Use it only when you
   want to wipe everything and start from zero, then run Cell 1 again.

**Recommended run order: 1 -> 2 -> 5 -> 3.** Cell 4 only when you want a fresh start. The cell
numbers are the order you asked for; Cell 4 is deliberately the "wipe everything" cell and is not part
of the normal flow. Step-by-step details: [`INSTRUCTIONS.md`](INSTRUCTIONS.md).

> First time? Check that everything works with `SIZE = "tiny"` and `STEPS = 20` in Cell 2 (a few
> minutes) before starting the real 250M run. Replies from the tiny model are gibberish; it only proves
> the whole pipeline runs.

---

## What the 5 cells do

### Cell 1 - Download / update the code

- Mounts Google Drive at `/content/drive`.
- Clones `https://github.com/Cinis-dev/VSLM.git` to `/content/vslm` the first time, or force-updates
  the existing copy to the newest `main` on later runs.
- Self-repairing: a leftover/broken `/content/vslm` folder is replaced, clones go into a temporary
  folder first, and if `git` still fails it prints the git error and falls back to downloading the
  `main` branch as a `.zip` over HTTPS.
- If the notebook's working directory was deleted (e.g. after Cell 4 removed `/content/vslm` while
  the notebook was inside it) it first switches back to `/content`, which fixes git/pip errors like
  `Unable to read current working directory`.
- Installs `tokenizers` and `datasets` (PyTorch is already on Colab).

<!-- CELL1:START -->
```python
# =============================================================================
# CELL 1 - DOWNLOAD / UPDATE THE CODE   (run this first, every session)
# =============================================================================
REPO_URL = "https://github.com/Cinis-dev/VSLM.git"   # <- your repository
BRANCH = "main"
CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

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

# 1) Mount Google Drive (checkpoints and .model files live in DRIVE_DIR)
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Not running in Colab: skipping Google Drive mount.")


# 2) Download the newest code (or update the existing copy)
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

# 3) Install the two extra libraries the engine needs (torch is already on Colab)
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
```
<!-- CELL1:END -->

### Cell 2 - Train (edit `STEPS` only)

`STEPS` is the **total number of training steps** you want. Training is resumable, so raising `STEPS`
later continues from the saved checkpoint instead of starting over.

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
- **Autosave:** the mid-training autosave (`autosave/vslm.checkpoint` on Drive) is written every `SAVE_EVERY` steps. When training finishes, you press Stop, or `MAX_HOURS` is reached, the end state is saved as **`vslm.finished`** and the autosave is deleted. It prints
  a `=== CHECKPOINT ... ===` block, `checkpoint written locally ...`, then `checkpoint SAFE on Drive ...`. A save that gets interrupted mid-write is
  never corrupted (atomic write).
- **When `STEPS` is reached:** it fine-tunes the model for chat and writes
  `vslm.model` (chat-ready, about 0.5 GB) to Google Drive, then prints `DONE`.
- **Run it again:** if the checkpoint is already at `STEPS`, it does nothing (unless fine-tuning has
  not finished yet). If you raise `STEPS`, it resumes exactly where it stopped.
- **Stopping early:** press Stop, or set `MAX_HOURS` (e.g. `10`) to save and stop cleanly after that
  many hours. Run Cell 1 + Cell 2 again in a new session to continue.

Knobs at the top (only `STEPS` normally needs editing):

| Setting | Default | Meaning |
|---|---|---|
| `STEPS` | `1000` | Total optimizer steps to train. Raise it later to train longer. |
| `SAVE_EVERY` | `50` | Autosave `autosave/vslm.checkpoint` to Drive every N steps (about 10-15 min on a T4). It is written to fast local disk first and copied to Drive in the background, so training does not wait for Drive. |
| `SAMPLE_EVERY` | `20` | Print a sample right after step 1, then every N training steps (`0` = off). Also printed at the last step and during fine-tuning. |
| `SAMPLE_PROMPT` | `"Once upon a time"` | Prompt for those samples: pretraining continues it as text, fine-tuning answers it as a chat message. |
| `MAX_HOURS` | `0` | `0` = no limit; e.g. `10` = save and stop cleanly after 10 hours. |
| `SIZE` | `"250m"` | `"250m"` (default), `"100m"` (faster, ~110M params), `"tiny"` (pipeline smoke test only). |
| `COMPILE` | `False` | Opt-in `torch.compile`. It can make steps faster, but the first compile can take many minutes on Colab's 2 CPU cores (the cell prints `[alive]` lines meanwhile). Falls back to normal training if it fails. |
| `SFT_WHEN` | `"finished"` | `"finished"` = fine-tune + write `vslm.model` when `STEPS` is reached; `"always"` = after every session; `"never"` = raw model only (`vslm_raw.model`). |

Rough T4 timing (estimate, 250M size, 65536 tokens per step): originally about 16 seconds per step
(1000 steps about 4.5 hours of pure training), plus about 30 minutes for the fine-tuning at the end.
The speed-ups (bigger micro-batch when memory allows, checkpoint copy to Drive in the background, data prep at
lower CPU priority, smaller first shard, optional `torch.compile`) can make this quicker; watch the `tok/s`,
`TFLOPs` and `eta` printed in your own run. You can split it over as many
Colab sessions as you like; progress is kept on Drive.

<!-- CELL2:START -->
```python
# =============================================================================
# CELL 2 - TRAIN   (change STEPS below, then run this cell)
# =============================================================================
STEPS = 1000          # <-- CHANGE ME: total training steps. Resumable: raise it later to train longer.
#                        Rough T4 speed: ~12-20 s per step (65536 tokens). 1000 steps = roughly 4-5 hours.
#                        Saved progress is kept on Drive, so you can split it over many Colab sessions.

SAVE_EVERY = 50       # autosave a .checkpoint (Drive folder 'autosave') every N steps (~10-15 min on a T4).
#                        When training finishes or you stop it, the end state is saved as vslm.finished.
SAMPLE_EVERY = 20     # print a sample right after step 1, then every N steps (0 = off)
SAMPLE_PROMPT = "Once upon a time"   # prompt for that sample (fine-tuning answers it as a chat message instead)
MAX_HOURS = 0         # 0 = no time limit; e.g. 10 = save & stop cleanly after 10 hours
SIZE = "250m"         # "250m" (default) | "100m" (faster) | "tiny" (smoke test only)
COMPILE = False       # True = try torch.compile (can be faster, but the FIRST compile may take many minutes on Colab)
SFT_WHEN = "finished" # "finished" = fine-tune + write vslm.model when STEPS is reached | "never" = raw only

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
SCRATCH_DIR = f"{CONTENT}/vslm_data"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import json
import os
import shutil
import signal
import subprocess
import sys

def run_live(cmd):
    """Run a command and show its output LIVE in this cell (Colab does not forward a child's output by itself).
    Stop button: asks the child to save and exit, and keeps showing its output until it is done."""
    import codecs
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONUNBUFFERED="1"))
    fd, dec, hits = proc.stdout.fileno(), codecs.getincrementaldecoder("utf-8")(errors="replace"), 0
    while True:
        try:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            sys.stdout.write(dec.decode(chunk))
            sys.stdout.flush()
        except KeyboardInterrupt:
            hits += 1
            if hits == 1:
                print("\n>>> Stop pressed: asking it to finish safely (a trainer saves its .checkpoint first). "
                      "Press Stop again to force-kill.", flush=True)
                proc.send_signal(signal.SIGINT)
            else:
                print("\n>>> Force-killing.", flush=True)
                proc.kill()
    sys.stdout.write(dec.decode(b"", final=True))
    sys.stdout.flush()
    return proc.wait()


os.chdir(REPO_DIR)

# ---- quick check of the machine, so problems show up now and not after an hour
print("=== CHECK ===")
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print("GPU        :", gpu or "NONE FOUND -> Runtime > Change runtime type > T4 GPU, then run cell 1 again")
print("Local disk : %.0f GB free" % (shutil.disk_usage(CONTENT).free / 1e9))
if not os.path.isdir(f"{CONTENT}/drive/MyDrive"):
    print("Google Drive is NOT mounted -> run cell 1 first (it mounts Drive).")
else:
    os.makedirs(DRIVE_DIR, exist_ok=True)
    try:
        open(os.path.join(DRIVE_DIR, ".write_test"), "w").write("ok")
        os.remove(os.path.join(DRIVE_DIR, ".write_test"))
        print("Drive      : OK, checkpoints go to", DRIVE_DIR, "(full log: train.log in the same folder)")
    except OSError as e:
        print("Drive      : NOT writable:", e)
print("Plan       : %d steps, checkpoint every %d, sample every %d, torch.compile %s\n"
      % (STEPS, SAVE_EVERY, SAMPLE_EVERY, "ON" if COMPILE else "off"))
print("What you will see: first the data prep (tokenizer + first shard, ~5-10 min), then 'step ...' lines with")
print("loss / speed / VRAM, a text sample after step 1, and a CHECKPOINT line every %d steps. If nothing new" % SAVE_EVERY)
print("prints for 45 s you get an '[alive] ...' line, so silence never means 'stuck'.\n")

extra = ["--compile"] if COMPILE else []


def engine_cmd(steps, sft_when):
    return [sys.executable, "-u", "vslm_engine.py", "--stage", "auto",
            "--persist", DRIVE_DIR, "--datadir", SCRATCH_DIR,
            "--size", SIZE, "--steps", str(steps), "--save_every", str(SAVE_EVERY),
            "--sampleevery", str(SAMPLE_EVERY), "--sampleprompt", SAMPLE_PROMPT] + extra + [
            "--max_hours", str(MAX_HOURS), "--sft_when", sft_when]


def saved_step():
    """Step of the newest saved checkpoint on Drive (None = nothing saved yet)."""
    best = None
    for name in ("autosave/vslm.checkpoint", "vslm.finished", "vslm.checkpoint"):
        try:
            with open(os.path.join(DRIVE_DIR, name + ".json")) as f:
                st = int(json.load(f)["data"]["step"])
            best = st if best is None else max(best, st)
        except (OSError, ValueError, KeyError):
            pass
    return best


def ask(question):
    try:
        return input(question).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "n"


# "finished" = the chat fine-tuning is postponed until you answer N below (so it does not run on every extension)
sft_now = "defer" if SFT_WHEN == "finished" else SFT_WHEN
target = STEPS
while True:
    cmd = engine_cmd(target, sft_now)
    print("Running:", " ".join(cmd), "\n", flush=True)
    rc = run_live(cmd)
    if rc != 0:
        print(f"\nTraining process exited with code {rc}. Scroll up for the error (or read train.log on Drive).")
        break
    seen = saved_step()
    if seen is None:
        break
    done = seen >= target
    print("\n" + "=" * 70)
    print(("TRAINING FINISHED at step %d." % seen) if done else
          ("TRAINING STOPPED at step %d of %d." % (seen, target)))
    print("Your checkpoint: %s/vslm.finished" % DRIVE_DIR)
    print("=" * 70)
    if ask("Continue training? (y/n): ") not in ("y", "yes"):
        if done and SFT_WHEN == "finished":
            print("\nOK. Now making the chat model (fine-tuning) ...\n", flush=True)
            rc = run_live(engine_cmd(seen, "finished"))
        elif not done:
            print("\nOK. Run this cell again any time to continue from the saved checkpoint.")
        break
    default = 0 if done else target - seen
    while True:
        raw = ask("How many more steps? " + (f"(Enter = {default}, up to the planned {target}) " if default else ""))
        raw = raw or (str(default) if default else "")
        if raw.isdigit() and int(raw) > 0:
            break
        print("Please type a whole number of steps, for example 500.")
    target = seen + int(raw)
    print(f"\nContinuing from step {seen} to step {target}.\n", flush=True)
```
<!-- CELL2:END -->

### Cell 3 - Test prompts and sampling

Loads `vslm.model` from Drive and answers the prompts in `PROMPTS` (several different answers per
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
| `MODEL_FILE` | `"vslm.model"` | File in `MyDrive/vslm/` (or an absolute path). |

How sampling works: at every token the model gives probabilities for all 32768 tokens. `REPEAT_PENALTY`
first lowers the scores of recently used tokens, then `TEMPERATURE` reshapes how sharp the
distribution is, `TOP_K` and `TOP_P` cut off the unlikely tail, and one token is drawn from what is
left. `BOT`/`USER`/`PAD` are never generated. `TEMPERATURE = 0` skips the draw and always takes the
best token.

<!-- CELL3:START -->
```python
# =============================================================================
# CELL 3 - TEST THE MODEL: multiple prompts + sampling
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
MODEL_FILE = "vslm.model"  # file inside DRIVE_DIR (or an absolute path)

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import os
import signal
import subprocess
import sys

def run_live(cmd):
    """Run a command and show its output LIVE in this cell (Colab does not forward a child's output by itself).
    Stop button: asks the child to save and exit, and keeps showing its output until it is done."""
    import codecs
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONUNBUFFERED="1"))
    fd, dec, hits = proc.stdout.fileno(), codecs.getincrementaldecoder("utf-8")(errors="replace"), 0
    while True:
        try:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            sys.stdout.write(dec.decode(chunk))
            sys.stdout.flush()
        except KeyboardInterrupt:
            hits += 1
            if hits == 1:
                print("\n>>> Stop pressed: asking it to finish safely (a trainer saves its .checkpoint first). "
                      "Press Stop again to force-kill.", flush=True)
                proc.send_signal(signal.SIGINT)
            else:
                print("\n>>> Force-killing.", flush=True)
                proc.kill()
    sys.stdout.write(dec.decode(b"", final=True))
    sys.stdout.flush()
    return proc.wait()

os.chdir(REPO_DIR)
model_path = MODEL_FILE if os.path.isabs(MODEL_FILE) else os.path.join(DRIVE_DIR, MODEL_FILE)
cmd = [sys.executable, "vslm_engine.py", "--stage", "test", "--model", model_path,
       "--prompts", "||".join(PROMPTS),
       "--temp", str(TEMPERATURE), "--top_k", str(TOP_K), "--top_p", str(TOP_P),
       "--rep", str(REPEAT_PENALTY), "--max_new", str(MAX_NEW_TOKENS),
       "--samples", str(SAMPLES_PER_PROMPT), "--seed", str(SEED)]
if INTERACTIVE:
    cmd.append("--interactive")
print("Testing", model_path, "\n", flush=True)
rc = run_live(cmd)
if rc != 0:
    print("\nTest failed. Did you run cell 1 (mounts Drive and downloads the code) and cell 2 until it finished?")
    print("If training is not finished yet, cell 5 can export a .model from the saved checkpoint.")
```
<!-- CELL3:END -->

### Cell 4 - Full reset

Deletes **everything** this project created - the downloaded code (`/content/vslm`), the scratch data
(`/content/vslm_data`: token shards, tokenizer, validation data) **and** the Google Drive folder
(`MyDrive/vslm` with checkpoints + model, and `MyDrive/vslm_test`) - so only the notebook cells
remain. After it, run Cell 1 to download the code fresh and Cell 2 to train from zero.

- `KEEP_DRIVE = False` (default): complete fresh start, Drive artifacts are deleted too.
- `KEEP_DRIVE = True`: keep your checkpoint and `.model` on Drive, delete only the files on the Colab
  machine.

> **Warning:** with `KEEP_DRIVE = False` your checkpoint and trained model on Google Drive are gone
> for good. Download `vslm.model` first if you want to keep it.

<!-- CELL4:START -->
```python
# =============================================================================
# CELL 4 - FULL RESET   (deletes EVERYTHING this project created, the cells stay)
# =============================================================================
# After this cell: run cell 1 again -> fresh code, cell 2 -> training from zero.
# WARNING: with KEEP_DRIVE=False this also deletes your checkpoint and .model on Google Drive!
KEEP_DRIVE = False       # False = delete the Drive folder too (complete fresh start)
                         # True  = keep Drive (checkpoint + model), delete only the Colab machine's files

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"          # downloaded code
SCRATCH_DIR = f"{CONTENT}/vslm_data"  # token shards, tokenizer, validation data
DRIVE_DIRS = [f"{CONTENT}/drive/MyDrive/vslm", f"{CONTENT}/drive/MyDrive/vslm_test"]

import os
import shutil

# Leave any folder we are about to delete first: otherwise the notebook's working directory points
# at a deleted folder and the next Cell 1 fails in git/pip with "Unable to read current working directory".
for _d in (CONTENT, os.path.dirname(CONTENT) or "/", "/", os.path.expanduser("~")):
    try:
        os.chdir(_d)
        break
    except OSError:
        continue


def _force_remove(func, path, _exc):
    try:                       # read-only files (e.g. .git objects on Windows): make writable and retry
        os.chmod(path, 0o777)
        func(path)
    except OSError:
        pass


def wipe(path):
    if os.path.isdir(path) and not os.path.islink(path):
        try:
            shutil.rmtree(path, onexc=_force_remove)
        except TypeError:      # Python < 3.12
            shutil.rmtree(path, onerror=_force_remove)
        print("deleted:" if not os.path.exists(path) else "could not fully delete:", path)
    elif os.path.exists(path):
        os.remove(path)
        print("deleted:", path)
    else:
        print("already gone:", path)


for p in (REPO_DIR, SCRATCH_DIR):
    wipe(p)
if KEEP_DRIVE:
    print("KEEP_DRIVE=True: kept", ", ".join(DRIVE_DIRS))
else:
    for p in DRIVE_DIRS:
        wipe(p)

print("\nReset done. The notebook cells are untouched.")
print("Run cell 1 to download the newest code and start again.")
```
<!-- CELL4:END -->

### Cell 5 - Make a `.model` file from a `.checkpoint` file

Exports a `.checkpoint` into a standalone `.model` file (fp16 weights + tokenizer embedded, about
0.5 GB). The tokenizer is stored inside new checkpoints, so the `.checkpoint` alone is enough.

- `CKPT_FILE = "auto"`: picks `vslm_sft.finished` (chat-tuned) if it exists, otherwise
  `vslm.finished` (raw pretrained, saved as `vslm_raw.model` with a note).
- `OUT_FILE = "auto"`: `vslm.model` for the chat-tuned checkpoint, `vslm_raw.model` for the raw one.
  You can also set a concrete file name, e.g. `"my_model.model"`.

You do not need Cell 5 after a normal finished Cell 2 run (it already writes `vslm.model`). It is
useful when you stopped training early and want to try the current state, or want to re-export by
hand.

<!-- CELL5:START -->
```python
# =============================================================================
# CELL 5 - MAKE A .model FILE FROM A .checkpoint FILE
# =============================================================================
CKPT_FILE = "auto"   # "auto" = vslm_sft.finished if it exists (chat-tuned), else the newest pretraining checkpoint (raw)
OUT_FILE = "auto"    # "auto" = vslm.model for the chat-tuned checkpoint, vslm_raw.model for the raw one
                     # (you can also put a file name like "my_model.model")

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import os
import signal
import subprocess
import sys

def run_live(cmd):
    """Run a command and show its output LIVE in this cell (Colab does not forward a child's output by itself).
    Stop button: asks the child to save and exit, and keeps showing its output until it is done."""
    import codecs
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONUNBUFFERED="1"))
    fd, dec, hits = proc.stdout.fileno(), codecs.getincrementaldecoder("utf-8")(errors="replace"), 0
    while True:
        try:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            sys.stdout.write(dec.decode(chunk))
            sys.stdout.flush()
        except KeyboardInterrupt:
            hits += 1
            if hits == 1:
                print("\n>>> Stop pressed: asking it to finish safely (a trainer saves its .checkpoint first). "
                      "Press Stop again to force-kill.", flush=True)
                proc.send_signal(signal.SIGINT)
            else:
                print("\n>>> Force-killing.", flush=True)
                proc.kill()
    sys.stdout.write(dec.decode(b"", final=True))
    sys.stdout.flush()
    return proc.wait()

os.chdir(REPO_DIR)
sft_ckpt = os.path.join(DRIVE_DIR, "vslm_sft.finished")
if not os.path.exists(sft_ckpt):
    sft_ckpt = os.path.join(DRIVE_DIR, "vslm_sft.checkpoint")       # older runs
raw_ckpt = os.path.join(DRIVE_DIR, "vslm.finished")
for _alt in ("autosave/vslm.checkpoint", "vslm.checkpoint"):          # mid-training autosave / older runs
    if not os.path.exists(raw_ckpt) and os.path.exists(os.path.join(DRIVE_DIR, _alt)):
        raw_ckpt = os.path.join(DRIVE_DIR, _alt)

if CKPT_FILE == "auto":
    if os.path.exists(sft_ckpt):
        ckpt, out = sft_ckpt, os.path.join(DRIVE_DIR, "vslm.model")
    elif os.path.exists(raw_ckpt):
        ckpt, out = raw_ckpt, os.path.join(DRIVE_DIR, "vslm_raw.model")
        print("NOTE: no vslm_sft.finished yet, so this exports the RAW pretrained checkpoint (not")
        print("      chat-tuned). Saved as vslm_raw.model. Let cell 2 finish to get chat-tuned vslm.model.\n")
    else:
        ckpt = None
        print(f"No checkpoint found in {DRIVE_DIR}. Run cell 2 (training) first.")
else:
    ckpt = CKPT_FILE if os.path.isabs(CKPT_FILE) else os.path.join(DRIVE_DIR, CKPT_FILE)
    if OUT_FILE == "auto":
        out = os.path.join(DRIVE_DIR, "vslm.model" if "sft" in os.path.basename(ckpt) else "vslm_raw.model")
    else:
        out = OUT_FILE if os.path.isabs(OUT_FILE) else os.path.join(DRIVE_DIR, OUT_FILE)

if ckpt is not None:
    if not os.path.exists(ckpt):
        print("Checkpoint not found:", ckpt, "- run cell 2 first, or check CKPT_FILE.")
    else:
        cmd = [sys.executable, "vslm_engine.py", "--stage", "export", "--ckpt", ckpt, "--out_model", out,
               "--tok", os.path.join(DRIVE_DIR, "tok.json")]  # only used for old checkpoints without embedded tokenizer
        print("Converting", ckpt, "->", out, "\n", flush=True)
        rc = run_live(cmd)
        if rc == 0:
            print(f"\nDone: {out} ({os.path.getsize(out) / 1e6:.0f} MB).")
            print("Download it from Google Drive and open it with the `running engine` chat app.")
        else:
            print("\nExport failed. Did you run cell 1 (downloads the code and mounts Drive)?")
```
<!-- CELL5:END -->

---

## Files on Google Drive (`MyDrive/vslm/`)

| File | Size (250M) | What it is |
|---|---|---|
| `vslm.model` | ~0.5 GB | **Chat-ready model**: fp16 weights + config + tokenizer in one file. Download this one. |
| `vslm.finished` | ~3 GB | End state of training (finished or stopped): weights + optimizer + data position + tokenizer. Used to resume training. |
| `autosave/vslm.checkpoint` | ~3 GB | Mid-training autosave; removed when `vslm.finished` is written. |
| `vslm.finished.json` | tiny | Sidecar with step, config and data position (readable without loading the big file). |
| `vslm_sft.finished` | ~1 GB | Fine-tuned (chat) state. Input for Cell 5. |
| `vslm_raw.model` | ~0.5 GB | Raw pretrained model without fine-tuning (only when SFT did not run). |
| `sft_done.json` | tiny | Marker: fine-tuning for this step is already done (so re-running Cell 2 skips it). |
| `tok.json`, `val.npy` | small | Tokenizer + validation data. Must stay next to the checkpoint to resume pretraining. |

Keep about **10 GB free** on Google Drive for the 250M model (a checkpoint is written to a temporary
copy while saving, and the old checkpoint, the SFT checkpoint and the model coexist).

File types:

- **`.checkpoint`** - full training state, used to CONTINUE training. Big. Not loaded by the chat app.
- **`.model`** - inference file used by Cell 3, `--stage run` and `running engine/chat.py`.

The local Colab folder `/content/vslm_data` only holds token shards and is rebuilt automatically; it is
safe to lose and is what Cell 4 cleans.

---

## Chat locally: `running engine/` and `windows app/`

Both need Python 3.10+ with `torch` and `tokenizers` (`python -m pip install torch tokenizers`).

**Option A - `windows app/` (Tauri desktop app for Windows):**

1. Download `vslm.model` from Google Drive (`MyDrive/vslm/`) into any folder.
2. Open **VSLM-1** from the Start Menu (or run the installer
   `windows app/src-tauri/target/release/bundle/nsis/VSLM-1_0.1.0_x64-setup.exe`, or
   `windows app/src-tauri/target/release/vslm-app.exe`).
3. Drag & drop the folder with the `.model` file onto the window, or use **Choose folder…** /
   **Choose .model file…** / paste the path and press **Use path**.
4. The app copies the `.model` into its own folder (`%LOCALAPPDATA%\com.cinis.vslm\models\`), loads
   it and opens the chat. Temperature and max tokens are under the chat.

Full details: [`windows app/README.md`](windows%20app/README.md).

**Option B - `running engine/` (console chat, any OS):**

1. Download `vslm.model` from Google Drive (`MyDrive/vslm/`).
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
| `colab/build_docs.py` | Regenerates the cell blocks in README.md/INSTRUCTIONS.md and `VSLM_Colab.ipynb`; `--check` verifies they are in sync. |
| `VSLM_Colab.ipynb` | Ready-to-open Colab notebook containing the 5 cells. |
| `INSTRUCTIONS.md` | Step-by-step walkthrough of the whole Colab workflow. |
| `vslm1.py` | Older standalone character-level experiment (kept for reference). |

Engine CLI (after `python vslm_engine.py --stage selftest` you can run these anywhere):

```bash
python vslm_engine.py --stage selftest                       # offline tiny end-to-end test (no network)
python vslm_engine.py --stage auto --size 250m --steps 1000 --persist /path/to/folder
python vslm_engine.py --stage test --model vslm.model --prompts "hello||who are you"
python vslm_engine.py --stage run  --model vslm.model        # chat in the terminal
python vslm_engine.py --stage export --ckpt vslm.finished --out_model base.model
python vslm_engine.py --stage info --file vslm.finished
python vslm_engine.py --help
```

Local/custom dataset: add `--dataset json --data_files path/to/file.jsonl` (a `text` field per line)
to `auto` or `prep`; `--persona_only` makes SFT skip the HuggingFace Q&A download (offline tests).
Old `--total_tokens` still works when `--steps 0` is used.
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
| Cell 1 fails in `git clone` (exit code 128) or `Unable to read current working directory` | Replace Cell 1 (and Cell 4) with the current versions from this README/notebook and run Cell 1 again: it resets a deleted working directory to `/content`, replaces any leftover/broken `/content/vslm` folder, and falls back to a zip download if git fails. Cell 4 now leaves deleted folders before wiping them. |
| `Google Drive is not mounted` | Run Cell 1 first (it mounts Drive), then Cell 2 again. |
| Cell 2 says `nothing to train` | The checkpoint already reached `STEPS`. Raise `STEPS` to train further. |
| Cell 2 seems stuck / no sample yet | Cell 2 streams the trainer's output live. You should see a `=== CHECK ===` block (GPU, disk, Drive), then `[prep]` lines (tokenizer + first shard, ~5-10 min), then `step ...` lines (loss, tok/s, TFLOPs, GPU %, VRAM, `next sample` / `next checkpoint` countdowns), a text sample right after step 1, and a `CHECKPOINT` block every `SAVE_EVERY` steps. If nothing new prints for 45 s you get an `[alive] <phase> ...` line with VRAM. The same output is saved to `train.log` next to the checkpoint on Drive. High VRAM (about 10 GB on a T4) is normal: the trainer picks a bigger micro-batch when memory allows. |
| Session died / Colab disconnected | Nothing is lost beyond the work since the last autosave. Run Cell 1 and Cell 2 again: it resumes from Drive. Lower `SAVE_EVERY` or set `MAX_HOURS` to lose less. |
| `No checkpoint found` in Cell 5 | Run Cell 2 first, or check `CKPT_FILE`. Cell 5 only converts existing checkpoints. |
| Cell 3 says the model file is missing | Finish Cell 2, or run Cell 5 to export the current checkpoint first. |
| `RESUMING` fails about missing `tok.json` / `val.npy` | Those two files must stay next to the checkpoint on Drive. If they are lost, run Cell 4 (full reset) and start over. |
| Colab out of disk / Drive full | Free Drive space (keep ~10 GB for the 250M model) or run Cell 4 to wipe everything and start clean. |
| Want to test without wasting GPU time | Set `SIZE = "tiny"` and `STEPS = 20` in Cell 2; it runs the whole pipeline (prep, train, resume, SFT, export) in a few minutes. |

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
