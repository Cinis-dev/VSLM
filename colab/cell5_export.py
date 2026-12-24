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
