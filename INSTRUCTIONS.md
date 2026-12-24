# VSLM-1 - Step-by-step instructions (Google Colab + local chat)

VSLM-1 is a small looping large language model (LLM) built from scratch: its layer stack is run exactly
twice with shared weights. This file walks you through everything from zero to chatting with your model
on your own computer. Every cell below is a plain Python cell: copy the whole cell into a Colab code cell and run it.

## Open Colab

**Option A - the ready notebook** (contains all 5 cells already):

**https://colab.research.google.com/github/Cinis-dev/VSLM/blob/main/VSLM_Colab.ipynb**

**Option B - start from a blank notebook and paste the cells from this file:**

**https://colab.research.google.com/#create=true**

> If the notebook link shows 404, the notebook is not on `main` yet - use Option B, or open
> `VSLM_Colab.ipynb` from the branch on GitHub.

**Set the GPU:** in Colab menu `Runtime` -> `Change runtime type` -> Hardware accelerator **T4 GPU** ->
`Save`.

## The order to run the cells

| Step | Cell | What it does | When |
|---|---|---|---|
| 1 | **Cell 1** | Mount Google Drive, download/update the code in `/content/vslm`, install libraries | Start of every session |
| 2 | **Cell 2** | Train (edit `STEPS` only). Autosaves `.checkpoint` to Drive; when `STEPS` is reached, fine-tunes and writes `vslm.model` | Every training session |
| 3 | **Cell 5** | Convert a `.checkpoint` into a `.model` file | Only if you stopped early or want to export by hand |
| 4 | **Cell 3** | Test prompts + sampling settings | After `vslm.model` exists |
| 5 | **Cell 4** | Full reset: deletes code, scratch data and Drive artifacts (cells stay) | Only when you want to start completely over |

So the normal flow is **1 -> 2 -> 5 (optional) -> 3**, and **4 only to start over** (then Cell 1 again).
Everything that must survive lives on Google Drive in `/content/drive/MyDrive/vslm/`.

---

## Step 1 - Cell 1: download / update the code

Copy-paste this cell and run it. Do this at the start of every Colab session. It is safe to re-run:
it first switches back to `/content` if the notebook's working directory was deleted (fixes
`Unable to read current working directory`), a leftover/broken `/content/vslm` folder is replaced
automatically, and if `git` fails the cell prints the git error and downloads the `main` branch as a
`.zip` instead (so it no longer stops with `CalledProcessError ... exit status 128`).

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

What you should see: a Google Drive authorization prompt the first time (allow it), then `Cloning ...`
(first time) or `Updating existing checkout in /content/vslm ...` (later), and finally something like:

```
Code ready in /content/vslm | latest commit: 1234567 ...
```

---

## Step 2 - Cell 2: train

Copy-paste this cell. **The only line you normally change is `STEPS`** (total training steps).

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

What happens next (keep the tab open - Colab stops idle or closed sessions):

1. If there is no checkpoint on Drive yet, it prints `NEW RUN` and starts data preparation in the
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
   `checkpoint SAFE on Drive ...` - that is the `.checkpoint` written to Google Drive (copied in the
   background so training keeps running). The whole output is also saved to `train.log` on Drive.
5. When step `STEPS` is reached (or you press Stop) the end state is saved as `vslm.finished` (autosaves live in
   the `autosave` folder and are removed). The cell then asks `Continue training? (y/n)`. `y` asks `How many more
   steps?` and trains on; `n` runs the fine-tuning (SFT), writes `vslm.model` and prints `DONE. Files in ...`.

Re-running Cell 2 later:

- **Checkpoint already at `STEPS` and fine-tuning done:** prints `nothing to do` and exits.
- **You raised `STEPS`** (e.g. from 1000 to 1500): prints `RESUMING from ...`, continues from the saved
  step and trains up to the new `STEPS`, then fine-tunes again and overwrites `vslm.model`.
- **You stopped early / the session died:** just run Cell 1 and Cell 2 again in a new session. It
  continues from the last saved checkpoint. You lose at most the work since the last save.
- **You want to stop cleanly:** press the cell's Stop button (it asks the trainer to save first), or
  set `MAX_HOURS = 10` before running so it saves and stops by itself before the Colab time limit.

Optional settings (leave the defaults unless you need them):

- `SIZE = "tiny"` with `STEPS = 20` - quick end-to-end smoke test (gibberish output, checks the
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

Rough T4 timing: originally about 16 seconds per step for the 250M model (1000 steps about 4.5 hours),
fine-tuning about 30 minutes. The automatic larger micro-batch (when memory allows) and `COMPILE = True`
can make training faster; watch the printed `tok/s` and `eta` in the log for your actual run.

---

## Step 3 - Cell 5: make a `.model` file from a `.checkpoint` (optional)

Cell 2 already writes `vslm.model` when it finishes. Run Cell 5 when:

- you stopped training early and want to test the current state, or
- you changed `SFT_WHEN = "never"` and want a `.model` from the raw checkpoint, or
- you want to export a specific checkpoint yourself.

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

With the defaults (`CKPT_FILE = "auto"`, `OUT_FILE = "auto"`):

- `vslm_sft.finished` exists -> writes `MyDrive/vslm/vslm.model` (chat-tuned).
- only `vslm.finished` (or the autosave) exists -> writes `MyDrive/vslm/vslm_raw.model` and tells you it is the raw
  model, not chat-tuned.

You should see `Converting ... -> ...`, then `exported ... (XXX MB, fp16, tokenizer embedded)` and
`Done: ...`.

---

## Step 4 - Cell 3: test prompts and sampling

Copy-paste and run. It loads `/content/drive/MyDrive/vslm/vslm.model` and answers every prompt in
`PROMPTS` with `SAMPLES_PER_PROMPT` different samples each.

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
- `MODEL_FILE`: set `"vslm_raw.model"` to test the raw pretrained model instead.

Each answer is printed as `VSLM-1> ... [seconds]`. If the file is missing, the cell reminds you to
finish Cell 2 or run Cell 5 first.

---

## Step 5 - Chat on your own computer

Both options need Python 3.10+ with `torch` and `tokenizers` (`python -m pip install torch tokenizers`).

### Option A - Windows app (`windows app/`, Tauri)

1. In Google Drive open `MyDrive/vslm/` and download **`vslm.model`** (about 0.5 GB) into any folder,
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

1. Download **`vslm.model`** into any folder on your computer.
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

## Starting over - Cell 4: full reset

Run this only when you want to erase everything and start from zero.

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

- It deletes `/content/vslm` (code), `/content/vslm_data` (token shards, tokenizer copy, validation
  data) and - unless `KEEP_DRIVE = True` - `MyDrive/vslm` (checkpoint, fine-tuned checkpoint, model)
  and `MyDrive/vslm_test`.
- The notebook cells are Python code in the notebook, so they stay untouched.
- After Cell 4, run **Cell 1** (fresh download of the code), then **Cell 2** (training from zero).
- With `KEEP_DRIVE = True` your checkpoint and `vslm.model` on Drive stay safe and Cell 2 resumes from
  them after the fresh Cell 1.
- **Careful:** `KEEP_DRIVE = False` permanently deletes your trained model on Drive. Download
  `vslm.model` first if you want to keep it.

---

## Quick checklist

- [ ] Colab runtime is set to T4 GPU.
- [ ] Ran Cell 1 (`Code ready in /content/vslm`).
- [ ] Set `STEPS` in Cell 2 and ran it until `DONE` (or stopped and it saved a checkpoint).
- [ ] `vslm.model` exists in `MyDrive/vslm/` (Cell 2 wrote it, or Cell 5 exported it).
- [ ] Ran Cell 3 and got answers.
- [ ] Downloaded `vslm.model`, added its folder to the Windows app (or started `running engine`) and chatted.
- [ ] Use Cell 4 only if you want a complete fresh start (then Cell 1 again).
