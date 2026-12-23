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
    print("If training is not finished yet, cell 5 can export a .model from the current .checkpoint.")
