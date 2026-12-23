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
