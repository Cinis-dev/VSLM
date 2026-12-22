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
