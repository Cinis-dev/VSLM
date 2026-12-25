"""VSLM-1 Colab helper: everything the notebook cells do, as plain functions plus a text menu.

Cell 1 downloads the repository and calls menu(); cells 2-5 are optional shortcuts that call the same
functions with settings you can edit. Everything is stored on the Colab machine's own disk
(STATE_DIR); Google Drive is only used when you ask for it (save a .model / back up the training state).
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
STATE_DIR = f"{CONTENT}/vslm_state"      # checkpoints, tokenizer, .model files (this machine's disk)
SCRATCH_DIR = f"{CONTENT}/vslm_data"     # token shards (can be re-made)
DRIVE_ROOT = f"{CONTENT}/drive/MyDrive"
DRIVE_FOLDER = "vslm"                    # folder inside MyDrive used for saved models / backups

DEFAULT_PROMPTS = [
    "hello", "who are you", "how do you think", "what is the capital of France?", "what is photosynthesis",
    "give me three tips for sleeping better", "i am sad", "tell me a joke", "what is 7 times 6",
]


# ----------------------------------------------------------------------------- small helpers
def run_live(cmd):
    """Run a command and show its output LIVE in the cell (Colab does not forward a child's output by itself).
    Stop button: asks the child to save and exit, and keeps showing its output until it is done."""
    import codecs
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONUNBUFFERED="1"), cwd=REPO_DIR)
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
                print("\n>>> Stop pressed: asking it to finish safely (training saves its checkpoint first). "
                      "Press Stop again to force-kill.", flush=True)
                proc.send_signal(signal.SIGINT)
            else:
                print("\n>>> Force-killing.", flush=True)
                proc.kill()
    sys.stdout.write(dec.decode(b"", final=True))
    sys.stdout.flush()
    return proc.wait()


def ask(question):
    """input() that returns None when there is nobody to answer (Stop pressed / no stdin)."""
    try:
        return input(question).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def yes(question):
    a = ask(question)
    return a is not None and a.lower() in ("y", "yes")


def sanitize_name(name, ext=".model"):
    """File name typed by the user -> safe name without the extension (we add it ourselves)."""
    name = re.sub(r"[^\w.\- ]", "_", (name or "").strip())
    while name.lower().endswith(ext.lower()):
        name = name[:-len(ext)]
    return name.strip(" .") or "vslm"


def _json_step(path):
    try:
        with open(path + ".json", encoding="utf-8") as f:
            return int(json.load(f)["data"]["step"])
    except (OSError, ValueError, KeyError):
        return None


def checkpoints():
    """[(path, step)] of the training checkpoints in STATE_DIR, newest first."""
    out = []
    for name in ("autosave/vslm.checkpoint", "vslm.finished", "vslm.checkpoint"):
        p = os.path.join(STATE_DIR, name)
        st = _json_step(p) if os.path.exists(p) else None
        if st is not None:
            out.append((p, st))
    return sorted(out, key=lambda t: -t[1])


def saved_step():
    c = checkpoints()
    return c[0][1] if c else None


def find_model():
    for name in ("vslm.model", "vslm_raw.model"):
        p = os.path.join(STATE_DIR, name)
        if os.path.exists(p):
            return p
    return None


def preflight():
    print("=== CHECK ===")
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    print("GPU        :", gpu or "NONE FOUND -> Runtime > Change runtime type > T4 GPU")
    os.makedirs(STATE_DIR, exist_ok=True)
    print("Local disk : %.0f GB free" % (shutil.disk_usage(STATE_DIR).free / 1e9))
    print("Saved in   :", STATE_DIR, "(this Colab machine's disk; lost if the runtime is recycled -> use 'Save to Drive')")


# ----------------------------------------------------------------------------- Google Drive (only on request)
def mount_drive():
    if os.path.isdir(DRIVE_ROOT):
        return True
    try:
        from google.colab import drive
        drive.mount(f"{CONTENT}/drive")
    except Exception as e:                       # not in Colab, or the user refused the pop-up
        print(f"Could not mount Google Drive ({type(e).__name__}: {e}).")
    return os.path.isdir(DRIVE_ROOT)


def _drive_dir():
    d = os.path.join(DRIVE_ROOT, DRIVE_FOLDER)
    os.makedirs(d, exist_ok=True)
    return d


def _copy_atomic(src, dst):
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    if os.path.getsize(tmp) != os.path.getsize(src):
        raise OSError("the copy is incomplete")
    os.replace(tmp, dst)


def drive_save_model(path=None):
    """Ask for a name and copy a .model file to Google Drive (the .model extension is added automatically)."""
    path = path or find_model()
    if not path or not os.path.exists(path):
        print("There is no .model file yet. Finish training (menu 1) or make one (menu 3) first.")
        return None
    print(f"Model file: {path} ({os.path.getsize(path) / 1e6:.0f} MB)")
    if not mount_drive():
        print("Drive is not available, so the model stays on this Colab machine only.")
        return None
    while True:
        name = ask("Name for the file on Drive (.model is added automatically) [vslm]: ")
        if name is None:
            print("Not saved.")
            return None
        dst = os.path.join(_drive_dir(), sanitize_name(name, ".model") + ".model")
        if os.path.exists(dst) and not yes(f"{os.path.basename(dst)} already exists on Drive. Overwrite? (y/n): "):
            continue
        break
    try:
        _copy_atomic(path, dst)
    except OSError as e:
        print(f"Saving to Drive FAILED: {e}")
        return None
    print(f"Saved to Google Drive: My Drive/{DRIVE_FOLDER}/{os.path.basename(dst)}")
    return dst


def offer_drive_save(path=None):
    path = path or find_model()
    if not path:
        return
    if yes("\nSave the .model file to Google Drive? (y/n): "):
        drive_save_model(path)
    else:
        print(f"OK. {path} stays on this Colab machine only (it disappears when the runtime is recycled).")


def backup_state():
    """Copy the whole training state (checkpoint, tokenizer, ...) to Drive so training can be resumed later."""
    if not os.path.isdir(STATE_DIR) or not checkpoints():
        print("There is no training state to back up yet.")
        return
    if not mount_drive():
        return
    name = ask("Name for this backup [vslm]: ")
    if name is None:
        return
    dst = os.path.join(_drive_dir(), sanitize_name(name, "_state") + "_state")
    if os.path.exists(dst) and not yes(f"{os.path.basename(dst)} already exists on Drive. Overwrite? (y/n): "):
        return
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    print("Copying (a few GB, can take several minutes) ...", flush=True)
    try:
        shutil.copytree(STATE_DIR, tmp, ignore=shutil.ignore_patterns("*.tmp", "*.local"))
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
    except OSError as e:
        print(f"Backup FAILED: {e}")
        return
    print(f"Backed up to Google Drive: My Drive/{DRIVE_FOLDER}/{os.path.basename(dst)}")


def restore_state():
    """Copy a backup from Drive back to this machine (after a disconnect), then training can resume."""
    if not mount_drive():
        return
    base = _drive_dir()
    found = sorted(d for d in os.listdir(base) if d.endswith("_state") and os.path.isdir(os.path.join(base, d)))
    if not found:
        print("No backups found in My Drive/%s." % DRIVE_FOLDER)
        return
    for i, d in enumerate(found, 1):
        print(f"  {i}. {d}")
    pick = ask("Number to restore: ")
    if not pick or not pick.isdigit() or not 1 <= int(pick) <= len(found):
        print("Cancelled.")
        return
    if checkpoints() and not yes("This replaces the training state on this machine. Continue? (y/n): "):
        return
    shutil.rmtree(STATE_DIR, ignore_errors=True)
    shutil.copytree(os.path.join(base, found[int(pick) - 1]), STATE_DIR)
    print(f"Restored. Saved step on this machine: {saved_step()}")


# ----------------------------------------------------------------------------- training
def train(steps=None, save_every=50, sample_every=20, sample_prompt="Once upon a time", max_hours=0,
          size="250m", compile=False, sft_when="finished"):
    """Train / resume, then ask 'continue training?' until you say no. Fine-tunes + writes vslm.model at the end."""
    preflight()
    cur = saved_step()
    if steps is None and cur is None:
        sz = ask("Model size: 250m (real), 100m (faster) or tiny (quick test, gibberish) [250m]: ")
        if sz is None:
            return
        size = sz.lower() if sz.lower() in ("250m", "100m", "tiny") else size
    if steps is None:
        raw = ask(f"Total training steps{f' (already at step {cur})' if cur else ''} [1000]: ")
        if raw is None:
            return
        steps = int(raw) if raw.isdigit() and int(raw) > 0 else 1000
    print("\nWhat you will see: data prep (tokenizer + first shard, ~5-10 min), then 'step ...' lines with loss / speed /")
    print("VRAM, a text sample after step 1, and a CHECKPOINT line every %d steps. '[alive] ...' lines mean it is" % save_every)
    print("busy, not stuck. Press Stop to save and exit; the saved state resumes next time.\n")
    extra = ["--compile"] if compile else []

    def cmd(n, sft):
        return [sys.executable, "-u", "vslm_engine.py", "--stage", "auto", "--persist", STATE_DIR,
                "--datadir", SCRATCH_DIR, "--size", size, "--steps", str(n), "--save_every", str(save_every),
                "--sampleevery", str(sample_every), "--sampleprompt", sample_prompt] + extra + [
                "--max_hours", str(max_hours), "--sft_when", sft]

    sft_now = "defer" if sft_when == "finished" else sft_when   # fine-tune once, after the last 'continue?'
    target = steps
    while True:
        c = cmd(target, sft_now)
        print("Running:", " ".join(c), "\n", flush=True)
        rc = run_live(c)
        if rc != 0:
            print(f"\nTraining process exited with code {rc}. Scroll up for the error (or read {STATE_DIR}/train.log).")
            return
        seen = saved_step()
        if seen is None:
            return
        done = seen >= target
        print("\n" + "=" * 70)
        print(("TRAINING FINISHED at step %d." % seen) if done else ("TRAINING STOPPED at step %d of %d." % (seen, target)))
        print("Your checkpoint: %s/vslm.finished" % STATE_DIR)
        print("=" * 70)
        if not yes("Continue training? (y/n): "):
            if done and sft_when == "finished":
                print("\nOK. Now making the chat model (fine-tuning) ...\n", flush=True)
                if run_live(cmd(seen, "finished")) != 0:
                    return
            elif not done:
                print("\nOK. Start training again any time to continue from the saved checkpoint.")
                return
            break
        default = 0 if done else target - seen
        while True:
            raw = ask("How many more steps? " + (f"(Enter = {default}, up to the planned {target}) " if default else ""))
            if raw is None:
                return
            raw = raw or (str(default) if default else "")
            if raw.isdigit() and int(raw) > 0:
                break
            print("Please type a whole number of steps, for example 500.")
        target = seen + int(raw)
        print(f"\nContinuing from step {seen} to step {target}.\n", flush=True)
    offer_drive_save()


# ----------------------------------------------------------------------------- test / export / reset
def test(prompts=None, temperature=0.7, top_k=40, top_p=0.95, repeat_penalty=1.1, max_new_tokens=160,
         samples_per_prompt=2, seed=1337, interactive=False, model_file=None):
    """Answer prompts with the .model if there is one, otherwise straight from the newest checkpoint."""
    prompts = prompts or DEFAULT_PROMPTS
    model = model_file or find_model()
    cmd = [sys.executable, "vslm_engine.py", "--stage", "test", "--prompts", "||".join(prompts),
           "--temp", str(temperature), "--top_k", str(top_k), "--top_p", str(top_p), "--rep", str(repeat_penalty),
           "--max_new", str(max_new_tokens), "--samples", str(samples_per_prompt), "--seed", str(seed),
           "--tok", os.path.join(STATE_DIR, "tok.json")]
    if model:
        cmd += ["--model", model]
        print("Testing", model, "\n", flush=True)
    else:
        sft = os.path.join(STATE_DIR, "vslm_sft.finished")
        ck = sft if os.path.exists(sft) else (checkpoints()[0][0] if checkpoints() else None)
        if ck is None:
            print("Nothing to test yet: there is no .model and no checkpoint. Train first (menu 1).")
            return
        cmd += ["--model", os.path.join(STATE_DIR, "none.model"), "--test_ckpt", ck]
        print("No .model yet, so testing straight from the checkpoint", ck, "\n", flush=True)
    if interactive:
        cmd.append("--interactive")
    if run_live(cmd) != 0:
        print("\nTest failed. Scroll up for the error.")


def export(ckpt_file="auto", out_name="auto"):
    """Turn a checkpoint into a .model file, then offer to save it to Drive."""
    sft = os.path.join(STATE_DIR, "vslm_sft.finished")
    if ckpt_file == "auto":
        if os.path.exists(sft):
            ckpt, out = sft, os.path.join(STATE_DIR, "vslm.model")
        elif checkpoints():
            ckpt, out = checkpoints()[0][0], os.path.join(STATE_DIR, "vslm_raw.model")
            print("NOTE: no chat-tuned checkpoint yet, so this exports the RAW pretrained one as vslm_raw.model.\n")
        else:
            print("No checkpoint found. Train first (menu 1).")
            return
    else:
        ckpt = ckpt_file if os.path.isabs(ckpt_file) else os.path.join(STATE_DIR, ckpt_file)
        out = os.path.join(STATE_DIR, "vslm.model" if "sft" in os.path.basename(ckpt) else "vslm_raw.model")
    if out_name != "auto":
        out = out_name if os.path.isabs(out_name) else os.path.join(STATE_DIR, out_name)
    if not os.path.exists(ckpt):
        print("Checkpoint not found:", ckpt)
        return
    print("Converting", ckpt, "->", out, "\n", flush=True)
    rc = run_live([sys.executable, "vslm_engine.py", "--stage", "export", "--ckpt", ckpt, "--out_model", out,
                   "--tok", os.path.join(STATE_DIR, "tok.json")])
    if rc != 0:
        print("\nExport failed. Scroll up for the error.")
        return
    print(f"\nDone: {out} ({os.path.getsize(out) / 1e6:.0f} MB).")
    offer_drive_save(out)


def reset(delete_code=False, delete_drive=False):
    """Delete the training state and scratch data (and optionally the downloaded code / the Drive folder)."""
    for _d in (CONTENT, "/"):                    # never stand inside a folder we are about to delete
        try:
            os.chdir(_d)
            break
        except OSError:
            pass
    targets = [STATE_DIR, SCRATCH_DIR] + ([REPO_DIR] if delete_code else [])
    if delete_drive:
        targets.append(os.path.join(DRIVE_ROOT, DRIVE_FOLDER))
    for p in targets:
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
            print("deleted:", p)
        else:
            print("already gone:", p)
    print("\nReset done.")


# ----------------------------------------------------------------------------- the menu (cell 1)
MENU = """
==================== VSLM-1 menu ====================
  1  Train (or continue training)
  2  Test prompts (uses the .model, or the checkpoint if there is no .model yet)
  3  Make a .model file from the checkpoint (then offers to save it to Google Drive)
  4  Save the .model to Google Drive (you choose the name)
  5  Back up / restore the training state on Google Drive (protects against a Colab disconnect)
  6  Reset: delete all training progress on this machine
  0  Quit the menu
"""


def menu():
    os.chdir(REPO_DIR)
    while True:
        cur, mdl = saved_step(), find_model()
        print(MENU)
        print(f"  saved training step: {cur if cur is not None else 'none'}   |   .model: "
              f"{os.path.basename(mdl) if mdl else 'none'}")
        choice = ask("Choose 0-6: ")
        if choice is None or choice in ("0", "q", "quit", "exit"):
            print("Menu closed. Run this cell again to open it. (Your files stay until the Colab runtime is recycled.)")
            return
        try:
            if choice == "1":
                train()
            elif choice == "2":
                test()
            elif choice == "3":
                export()
            elif choice == "4":
                drive_save_model()
            elif choice == "5":
                sub = ask("b = back up to Drive, r = restore from Drive: ")
                if sub and sub.lower().startswith("b"):
                    backup_state()
                elif sub and sub.lower().startswith("r"):
                    restore_state()
            elif choice == "6":
                if yes("Delete ALL training progress and the .model on this machine? (y/n): "):
                    reset()
            else:
                print("Please type a number from 0 to 6.")
        except KeyboardInterrupt:
            print("\nBack to the menu.")
        os.chdir(REPO_DIR)
