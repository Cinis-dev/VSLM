# =============================================================================
# CELL 5 - MAKE A .model FILE FROM A .checkpoint FILE
# =============================================================================
CKPT_FILE = "auto"   # "auto" = vslm_sft.checkpoint if it exists (chat-tuned), else vslm.checkpoint (raw)
OUT_FILE = "auto"    # "auto" = vslm.model for the chat-tuned checkpoint, vslm_raw.model for the raw one
                     # (you can also put a file name like "my_model.model")

CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import os
import subprocess
import sys

os.chdir(REPO_DIR)
sft_ckpt = os.path.join(DRIVE_DIR, "vslm_sft.checkpoint")
raw_ckpt = os.path.join(DRIVE_DIR, "vslm.checkpoint")

if CKPT_FILE == "auto":
    if os.path.exists(sft_ckpt):
        ckpt, out = sft_ckpt, os.path.join(DRIVE_DIR, "vslm.model")
    elif os.path.exists(raw_ckpt):
        ckpt, out = raw_ckpt, os.path.join(DRIVE_DIR, "vslm_raw.model")
        print("NOTE: no vslm_sft.checkpoint yet, so this exports the RAW pretrained checkpoint (not")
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
        rc = subprocess.call(cmd)
        if rc == 0:
            print(f"\nDone: {out} ({os.path.getsize(out) / 1e6:.0f} MB).")
            print("Download it from Google Drive and open it with the `running engine` chat app.")
        else:
            print("\nExport failed. Did you run cell 1 (downloads the code and mounts Drive)?")
