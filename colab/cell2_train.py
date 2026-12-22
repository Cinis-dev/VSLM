# =============================================================================
# CELL 2 - TRAIN   (change STEPS below, then run this cell)
# =============================================================================
STEPS = 1000          # <-- CHANGE ME: total training steps. Resumable: raise it later to train longer.
#                        Rough T4 speed: ~10-16 s per step (65536 tokens), depending on COMPILE.
#                        Saved progress is kept on Drive, so you can split it over many Colab sessions.

SAVE_EVERY = 100      # auto-save the .checkpoint to Google Drive every N steps
SAMPLE_EVERY = 25     # print a sample right after step 1, then every N steps (0 = off)
SAMPLE_PROMPT = "Once upon a time"   # prompt for that sample (fine-tuning answers it as a chat message instead)
MAX_HOURS = 0         # 0 = no time limit; e.g. 10 = save & stop cleanly after 10 hours
SIZE = "250m"         # "250m" (default) | "100m" (faster) | "tiny" (smoke test only)
COMPILE = True        # let torch.compile optimize the model on the GPU (one-time compile, falls back if needed)
SFT_WHEN = "finished" # "finished" = fine-tune + write vslm.model when STEPS is reached | "never" = raw only

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
SCRATCH_DIR = f"{CONTENT}/vslm_data"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import os
import signal
import subprocess
import sys

os.chdir(REPO_DIR)
extra = ["--compile"] if COMPILE else []
cmd = [sys.executable, "-u", "vslm_engine.py", "--stage", "auto",
       "--persist", DRIVE_DIR, "--datadir", SCRATCH_DIR,
       "--size", SIZE, "--steps", str(STEPS), "--save_every", str(SAVE_EVERY),
       "--sampleevery", str(SAMPLE_EVERY), "--sampleprompt", SAMPLE_PROMPT] + extra + [
       "--max_hours", str(MAX_HOURS), "--sft_when", SFT_WHEN]
print("Running:", " ".join(cmd), "\n", flush=True)
proc = subprocess.Popen(cmd)
try:
    rc = proc.wait()
except KeyboardInterrupt:
    print("\nStop pressed: asking the trainer to save its .checkpoint ...", flush=True)
    proc.send_signal(signal.SIGINT)
    try:
        rc = proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()
if rc != 0:
    print(f"\nTraining process exited with code {rc}. Scroll up for the error.")
