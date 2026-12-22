# =============================================================================
# CELL 1 - DOWNLOAD / UPDATE THE CODE   (run this first, every session)
# =============================================================================
REPO_URL = "https://github.com/Cinis-dev/VSLM.git"   # <- your repository
CONTENT = "/content"
REPO_DIR = f"{CONTENT}/vslm"
DRIVE_DIR = f"{CONTENT}/drive/MyDrive/vslm"

import os
import subprocess
import sys

# 1) Mount Google Drive (checkpoints and .model files live in DRIVE_DIR)
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Not running in Colab: skipping Google Drive mount.")

# 2) Download the newest code (or update the existing copy)
if os.path.isdir(os.path.join(REPO_DIR, ".git")):
    print("Updating existing checkout in", REPO_DIR, "...")
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "--depth", "1", "origin", "main"], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", "FETCH_HEAD"], check=True)
else:
    print("Cloning", REPO_URL, "...")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", "main", REPO_URL, REPO_DIR], check=True)

# 3) Install the two extra libraries the engine needs (torch is already on Colab)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers", "datasets"], check=True)

os.chdir(REPO_DIR)
commit = subprocess.check_output(["git", "-C", REPO_DIR, "log", "-1", "--oneline"], text=True).strip()
print("Code ready in", REPO_DIR, "| latest commit:", commit)
