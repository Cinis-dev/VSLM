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
