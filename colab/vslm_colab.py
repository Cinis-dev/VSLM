"""VSLM-1 Colab helper: everything the notebook cells do, as plain functions plus a text menu.

Cell 1 downloads the repository and calls menu(); cells 2-5 are optional shortcuts that call the same
functions. Every training run has a NAME you choose when you start it. Its checkpoint lives on Google Drive
in  My Drive/vslm/<name>/  and is replaced by every new save (the older one is removed), so Drive always
holds exactly one checkpoint per run. Only the token shards (re-creatable) stay on the Colab disk.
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
SCRATCH_DIR = f"{CONTENT}/vslm_data"     # token shards (can be re-made)
DRIVE_ROOT = f"{CONTENT}/drive/MyDrive"
DRIVE_FOLDER = "vslm"                    # My Drive/vslm/<run name>/...  and  My Drive/vslm/<run name>.model

TPP_MIN, TPP_MAX, TPP_DEFAULT = 15.0, 22.0, 20.0     # training tokens per parameter (the engine enforces it too)
PARAMS = {"250m": 247e6, "100m": 110e6}              # approximate unique parameters per size
T4_TOKENS_PER_SEC = {"250m": 4800}                   # seen in a real T4 log; only used for the time estimate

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


def sanitize_name(name, ext=""):
    """Name typed by the user -> safe file/folder name (without the extension; we add it ourselves)."""
    name = re.sub(r"[^\w.\- ]", "_", (name or "").strip())
    while ext and name.lower().endswith(ext.lower()):
        name = name[:-len(ext)]
    return name.strip(" .") or "vslm"


def fmt_date(iso):
    """'2026-12-26T14:03:07Z' -> '2026-12-26 14:03 UTC' (unknown -> 'unknown date')."""
    return (iso[:16].replace("T", " ") + " UTC") if iso else "unknown date"


def preflight():
    print("=== CHECK ===")
    gpu = ""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    print("GPU        :", gpu or "NONE FOUND -> Runtime > Change runtime type > T4 GPU")
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    print("Local disk : %.0f GB free (token shards only)" % (shutil.disk_usage(SCRATCH_DIR).free / 1e9))


# ----------------------------------------------------------------------------- Google Drive + runs
def mount_drive():
    """Training checkpoints live on Drive, so this is needed for train / test / export."""
    if not os.path.isdir(DRIVE_ROOT):
        try:
            from google.colab import drive
            drive.mount(f"{CONTENT}/drive")
        except Exception as e:                   # not in Colab, or the user refused the pop-up
            print(f"Could not mount Google Drive ({type(e).__name__}: {e}).")
    if not os.path.isdir(DRIVE_ROOT):
        print("Google Drive is needed to store the checkpoints. Run again and allow the Drive pop-up.")
        return False
    try:
        os.makedirs(base_dir(), exist_ok=True)
        probe = os.path.join(base_dir(), ".write_test")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
    except OSError as e:
        print(f"Google Drive is not writable: {e}")
        return False
    return True


def base_dir():
    return os.path.join(DRIVE_ROOT, DRIVE_FOLDER)


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _checkpoints_in(d):
    """[(path, step, sidecar)] of the training checkpoints inside a run folder, furthest-along first."""
    out = []
    for rel in ("autosave/vslm.checkpoint", "vslm.finished", "vslm.checkpoint"):
        p = os.path.join(d, rel)
        j = _read_json(p + ".json") if os.path.exists(p) else None
        try:
            out.append((p, int(j["data"]["step"]), j))
        except (TypeError, KeyError, ValueError):
            pass
    return sorted(out, key=lambda t: -t[1])


def scan_runs():
    """All training runs found on Drive: [{name, dir, step, saved_at, finished, ckpt}], newest save first."""
    base, runs = base_dir(), []
    if not os.path.isdir(base):
        return runs
    dirs = [os.path.join(base, d) for d in sorted(os.listdir(base)) if os.path.isdir(os.path.join(base, d))]
    for d in dirs + [base]:                       # the base folder itself: older runs saved before names existed
        cks = _checkpoints_in(d)
        if not cks:
            continue
        path, step, j = cks[0]
        meta = (j or {}).get("meta", {})
        runs.append(dict(name=meta.get("name") or ("vslm (old run)" if d == base else os.path.basename(d)),
                         dir=d, step=step, saved_at=meta.get("saved_at"), ckpt=path,
                         finished=path.endswith(".finished"), tpp=meta.get("tpp"), size=meta.get("size"),
                         planned=meta.get("total_steps_plan")))
    return sorted(runs, key=lambda r: r["saved_at"] or "", reverse=True)


def describe(r):
    state = "finished/stopped" if r["finished"] else "in progress"
    return f"{r['name']}   step {r['step']}   saved {fmt_date(r['saved_at'])}   ({state})"


def choose_run(title, allow_new=False):
    """Show the runs on Drive. Returns a run dict, "new" (when allow_new and chosen), or None."""
    runs = scan_runs()
    if not runs:
        if allow_new:
            return "new"
        print("No training run found on Google Drive yet. Start one with menu 1.")
        return None
    print(f"\n{title}")
    for i, r in enumerate(runs, 1):
        print(f"  {i}. {describe(r)}")
    if allow_new:
        print(f"  {len(runs) + 1}. Start a NEW training")
    elif len(runs) == 1:
        print("  (only one run, using it)")
        return runs[0]
    while True:
        raw = ask("Number: ")
        if raw is None:
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(runs):
            return runs[int(raw) - 1]
        if allow_new and raw.isdigit() and int(raw) == len(runs) + 1:
            return "new"
        print("Please type one of the numbers above.")


def ask_new_name():
    """Name for a new training run (asked once, when the run starts)."""
    while True:
        raw = ask("Name for this training (e.g. looper-v1): ")
        if raw is None:
            return None
        name = sanitize_name(raw)
        if os.path.exists(os.path.join(base_dir(), name)):
            print(f"A run called '{name}' already exists on Drive. Pick another name.")
            continue
        if name != raw:
            print(f"Using the name '{name}'.")
        return name


def model_path(run):
    for p in (os.path.join(run["dir"], "vslm.model"), os.path.join(run["dir"], "vslm_raw.model")):
        if os.path.exists(p):
            return p
    return None


def publish_model(run, src):
    """Copy the run's .model next to the run folders as <name>.model (easy to find and download)."""
    name = sanitize_name(run["name"])
    dst = os.path.join(base_dir(), name + ".model")
    tmp = dst + ".tmp"
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except OSError as e:
        print(f"Could not copy the model to {dst}: {e}")
        return None
    print(f"Model saved on Google Drive: My Drive/{DRIVE_FOLDER}/{name}.model  ({os.path.getsize(dst) / 1e6:.0f} MB)")
    return dst


# ----------------------------------------------------------------------------- training
def _hours(tokens, size):
    rate = T4_TOKENS_PER_SEC.get(size)
    return f"about {tokens / rate / 3600:.0f} hours (~{tokens / rate / 86400:.1f} days) of T4 time at ~{rate} tokens/s" if rate else \
        "a long time (much faster than 250m, but measure it in your own run)"


def ask_tpp(size):
    """Tokens per parameter for a new run (15-22). Explains what it costs."""
    params = PARAMS.get(size, 247e6)
    while True:
        raw = ask(f"Training tokens per parameter, {TPP_MIN:g}-{TPP_MAX:g} [{TPP_DEFAULT:g}]: ")
        if raw is None:
            return None
        try:
            tpp = float(raw) if raw else TPP_DEFAULT
        except ValueError:
            tpp = 0
        if TPP_MIN <= tpp <= TPP_MAX:
            break
        print(f"Please type a number from {TPP_MIN:g} to {TPP_MAX:g}.")
    tokens = params * tpp
    print(f"\n-> about {tokens / 1e9:.1f}B training tokens; the right amount of data is downloaded for it.")
    print(f"   That is {_hours(tokens, size)}.")
    print("   Training is resumable: you can stop any time and continue later, even in another Colab session.")
    return tpp


def train(steps=None, save_every=50, sample_every=20, sample_prompt="Once upon a time", max_hours=0,
          size="250m", compile=False, sft_when="finished", tokens_per_param=None):
    """Pick a run to continue (or start a new named one), train, then ask 'continue training?' until you say no.
    Real sizes train for 15-22 tokens per parameter (the data is sized to match); `tiny` uses a plain step count."""
    if not mount_drive():
        return
    preflight()
    run = choose_run("Training runs on Google Drive - continue one, or start a new one:", allow_new=True)
    if run is None:
        return
    plan = None                                   # {"tpp": x} or {"steps": n}
    if run == "new":
        name = ask_new_name()
        if name is None:
            return
        sz = ask("Model size: 250m (real), 100m (faster) or tiny (quick test, gibberish) [250m]: ")
        if sz is None:
            return
        size = sz.lower() if sz.lower() in ("250m", "100m", "tiny") else size
        if size == "tiny":
            raw = ask("Total training steps [20]: ") if steps is None else str(steps)
            if raw is None:
                return
            plan = {"steps": int(raw) if raw.isdigit() and int(raw) > 0 else 20}
        else:
            tpp = tokens_per_param if tokens_per_param else ask_tpp(size)
            if tpp is None:
                return
            plan = {"tpp": min(max(float(tpp), TPP_MIN), TPP_MAX)}
        run = dict(name=name, dir=os.path.join(base_dir(), name), step=None, size=size)
        print(f"\nNew training '{name}'. Its checkpoint will be kept in My Drive/{DRIVE_FOLDER}/{name}/ "
              f"(each save replaces the previous one).")
    else:
        size = run.get("size") or size
        print(f"\nContinuing '{run['name']}' from step {run['step']}.")
        if run.get("tpp"):
            plan = {"tpp": float(run["tpp"])}
            print(f"Plan: {plan['tpp']:g} tokens per parameter.")
        else:                                     # old runs and tiny tests: a plain total step count
            raw = ask(f"Total training steps (already at step {run['step']}) [1000]: ") if steps is None else str(steps)
            if raw is None:
                return
            plan = {"steps": int(raw) if raw.isdigit() and int(raw) > 0 else 1000}
    persist = run["dir"]
    os.makedirs(persist, exist_ok=True)

    def latest():
        """(step, planned_steps) of the newest checkpoint in the run folder."""
        c = _checkpoints_in(persist)
        if not c:
            return None, None
        j = c[0][2] or {}
        return c[0][1], (j.get("meta") or {}).get("total_steps_plan")

    print("\nWhat you will see: data prep (tokenizer + first shard, ~5-10 min), then 'step ...' lines with loss / speed /")
    print("VRAM, a text sample after step 1, and a CHECKPOINT line every %d steps (saved to Drive in the background," % save_every)
    print("replacing the previous one). '[alive] ...' lines mean it is busy, not stuck. Press Stop to save and exit.\n")
    extra = ["--compile"] if compile else []

    def cmd(pl, sft):
        amount = ["--tokens_per_param", str(pl["tpp"])] if "tpp" in pl else ["--steps", str(pl["steps"])]
        return [sys.executable, "-u", "vslm_engine.py", "--stage", "auto", "--persist", persist,
                "--datadir", SCRATCH_DIR, "--size", size, "--run_name", run["name"]] + amount + [
                "--save_every", str(save_every), "--sampleevery", str(sample_every),
                "--sampleprompt", sample_prompt] + extra + ["--max_hours", str(max_hours), "--sft_when", sft]

    sft_now = "defer" if sft_when == "finished" else sft_when   # fine-tune once, after the last 'continue?'
    while True:
        c = cmd(plan, sft_now)
        print("Running:", " ".join(c), "\n", flush=True)
        rc = run_live(c)
        if rc != 0:
            print(f"\nTraining process exited with code {rc}. Scroll up for the error (or read {persist}/train.log).")
            return
        seen, planned = latest()
        if seen is None:
            return
        if "steps" in plan:
            planned = plan["steps"]
        done = planned is not None and seen >= planned
        print("\n" + "=" * 70)
        print(("TRAINING '%s' FINISHED at step %d." % (run["name"], seen)) if done else
              ("TRAINING '%s' STOPPED at step %d of %s." % (run["name"], seen, planned or "?")))
        print("Your checkpoint: %s" % persist)
        print("=" * 70)
        more = yes("Continue training? (y/n): ")
        if more and "tpp" in plan and not done:
            print(f"\nContinuing the same plan ({plan['tpp']:g} tokens per parameter).\n", flush=True)
            continue
        if more and "tpp" in plan:                # finished the budget: allow raising it, up to the 22 limit
            if plan["tpp"] >= TPP_MAX - 1e-9:
                print(f"This run already has the maximum of {TPP_MAX:g} tokens per parameter, so there is nothing "
                      f"more to train.")
                more = False
            else:
                while True:
                    raw = ask(f"New total tokens per parameter (now {plan['tpp']:g}, max {TPP_MAX:g}): ")
                    if raw is None:
                        more = False
                        break
                    try:
                        v = float(raw)
                    except ValueError:
                        v = 0
                    if plan["tpp"] < v <= TPP_MAX:
                        plan = {"tpp": v}
                        break
                    print(f"Please type a number above {plan['tpp']:g} and up to {TPP_MAX:g}.")
                if more:
                    print(f"\nContinuing up to {plan['tpp']:g} tokens per parameter.\n", flush=True)
                    continue
        elif more:                                # plain step plans (tiny / old runs)
            default = 0 if done else planned - seen
            while True:
                raw = ask("How many more steps? " + (f"(Enter = {default}, up to the planned {planned}) " if default else ""))
                if raw is None:
                    return
                raw = raw or (str(default) if default else "")
                if raw.isdigit() and int(raw) > 0:
                    break
                print("Please type a whole number of steps, for example 500.")
            plan = {"steps": seen + int(raw)}
            print(f"\nContinuing from step {seen} to step {plan['steps']}.\n", flush=True)
            continue
        if done and sft_when == "finished":
            print("\nOK. Now making the chat model (fine-tuning) ...\n", flush=True)
            fin = dict(plan) if "tpp" in plan else {"steps": seen}
            if run_live(cmd(fin, "finished")) != 0:
                return
        elif not done:
            print("\nOK. Start training again any time and pick this run to continue.")
            return
        break
    src = model_path(run)
    if src:
        publish_model(run, src)


# ----------------------------------------------------------------------------- test / export / delete
def test(prompts=None, temperature=0.7, top_k=40, top_p=0.95, repeat_penalty=1.1, max_new_tokens=160,
         samples_per_prompt=2, seed=1337, interactive=False):
    """Answer prompts with the chosen run's .model if there is one, otherwise straight from its checkpoint."""
    if not mount_drive():
        return
    run = choose_run("Which run do you want to test?")
    if run is None:
        return
    prompts = prompts or DEFAULT_PROMPTS
    cmd = [sys.executable, "vslm_engine.py", "--stage", "test", "--prompts", "||".join(prompts),
           "--temp", str(temperature), "--top_k", str(top_k), "--top_p", str(top_p), "--rep", str(repeat_penalty),
           "--max_new", str(max_new_tokens), "--samples", str(samples_per_prompt), "--seed", str(seed),
           "--tok", os.path.join(run["dir"], "tok.json")]
    model = model_path(run)
    if model:
        cmd += ["--model", model]
        print("Testing", model, "\n", flush=True)
    else:
        sft = os.path.join(run["dir"], "vslm_sft.finished")
        ck = sft if os.path.exists(sft) else run["ckpt"]
        cmd += ["--model", os.path.join(run["dir"], "none.model"), "--test_ckpt", ck]
        print("No .model yet, so testing straight from the checkpoint", ck, "\n", flush=True)
    if interactive:
        cmd.append("--interactive")
    if run_live(cmd) != 0:
        print("\nTest failed. Scroll up for the error.")


def export(ckpt_file="auto", out_name="auto"):
    """Turn a run's checkpoint into a .model file (saved as <name>.model on Drive)."""
    if not mount_drive():
        return
    run = choose_run("Which run do you want to turn into a .model file?")
    if run is None:
        return
    d = run["dir"]
    sft = os.path.join(d, "vslm_sft.finished")
    if ckpt_file == "auto":
        if os.path.exists(sft):
            ckpt, out = sft, os.path.join(d, "vslm.model")
        else:
            ckpt, out = run["ckpt"], os.path.join(d, "vslm_raw.model")
            print("NOTE: no chat-tuned checkpoint yet, so this exports the RAW pretrained one.\n")
    else:
        ckpt = ckpt_file if os.path.isabs(ckpt_file) else os.path.join(d, ckpt_file)
        out = os.path.join(d, "vslm.model" if "sft" in os.path.basename(ckpt) else "vslm_raw.model")
    if out_name != "auto":
        out = out_name if os.path.isabs(out_name) else os.path.join(d, out_name)
    if not os.path.exists(ckpt):
        print("Checkpoint not found:", ckpt)
        return
    print("Converting", ckpt, "->", out, "\n", flush=True)
    rc = run_live([sys.executable, "vslm_engine.py", "--stage", "export", "--ckpt", ckpt, "--out_model", out,
                   "--tok", os.path.join(d, "tok.json")])
    if rc != 0:
        print("\nExport failed. Scroll up for the error.")
        return
    print(f"\nDone: {out} ({os.path.getsize(out) / 1e6:.0f} MB).")
    publish_model(run, out)


def delete_run():
    """Delete one training run (checkpoint, tokenizer, model) from Google Drive."""
    if not mount_drive():
        return
    run = choose_run("Which run do you want to DELETE from Google Drive?")
    if run is None:
        return
    typed = ask(f"This permanently deletes everything of '{run['name']}'. Type its name to confirm: ")
    if typed != run["name"]:
        print("Cancelled.")
        return
    if run["dir"] == base_dir():                  # an old run stored directly in My Drive/vslm
        for f in os.listdir(run["dir"]):
            p = os.path.join(run["dir"], f)
            if os.path.isfile(p) and f.startswith(("vslm", "tok", "val", "sft_done", "train.log")):
                os.remove(p)
        shutil.rmtree(os.path.join(run["dir"], "autosave"), ignore_errors=True)
    else:
        shutil.rmtree(run["dir"], ignore_errors=True)
    pub = os.path.join(base_dir(), sanitize_name(run["name"]) + ".model")
    if os.path.exists(pub) and yes(f"Also delete {os.path.basename(pub)}? (y/n): "):
        os.remove(pub)
    print("Deleted.")


def reset(delete_code=False, delete_drive=False):
    """Delete the local scratch data (and optionally the downloaded code / the whole Drive folder)."""
    for _d in (CONTENT, "/"):                    # never stand inside a folder we are about to delete
        try:
            os.chdir(_d)
            break
        except OSError:
            pass
    targets = [SCRATCH_DIR] + ([REPO_DIR] if delete_code else [])
    if delete_drive:
        targets.append(base_dir())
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
  1  Train: continue a saved run, or start a new named one
  2  Test prompts (uses the .model, or the checkpoint if there is no .model yet)
  3  Make a .model file from a run's checkpoint (saved on Google Drive as <name>.model)
  4  Delete a training run from Google Drive
  5  Clean the temporary data on this machine (token shards; your runs on Drive are untouched)
  0  Quit the menu
"""


def menu():
    os.chdir(REPO_DIR)
    while True:
        print(MENU)
        choice = ask("Choose 0-5: ")
        if choice is None or choice in ("0", "q", "quit", "exit"):
            print("Menu closed. Run this cell again to open it. (Your checkpoints stay on Google Drive.)")
            return
        try:
            if choice == "1":
                train()
            elif choice == "2":
                test()
            elif choice == "3":
                export()
            elif choice == "4":
                delete_run()
            elif choice == "5":
                if yes("Delete the temporary token shards on this machine? (y/n): "):
                    reset()
            else:
                print("Please type a number from 0 to 5.")
        except KeyboardInterrupt:
            print("\nBack to the menu.")
        os.chdir(REPO_DIR)
