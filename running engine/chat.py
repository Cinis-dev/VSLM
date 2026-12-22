"""
VSLM-1 - running engine (local chat with a .model file)
-------------------------------------------------------
Self-contained: needs only Python 3.9+, PyTorch and `tokenizers`. It does NOT need the training code.

Run it (or double-click run_chat.bat on Windows):
    python chat.py
It asks for the folder where your .model file is located (or the full path to the .model file),
loads it and lets you chat with the model.

Optional flags:
    python chat.py --model path\to\vslm.model     skip the folder question
    python chat.py --device cpu|cuda|auto         default: auto (cuda if available)
    python chat.py --temp 0.7 --top-k 40 --top-p 0.95 --rep 1.1 --max-new 160

Inside the chat: /help shows all commands (/temp, /top_k, /top_p, /rep, /max, /seed, /stats, /exit).
"""
import argparse
import os
import sys
import time

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed. Run:  python -m pip install torch tokenizers")
    sys.exit(1)
try:
    from tokenizers import Tokenizer
except ImportError:
    print("The `tokenizers` package is not installed. Run:  python -m pip install torch tokenizers")
    sys.exit(1)

PAD, EOS, USER, BOT = 0, 1, 2, 3


# ----------------------------------------------------------------------------
# The model (same weights/layout as vslm_core.py, plus a KV cache for fast chat)
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x, cache=None, pos=0):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v)]
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # cache = [k_buf, v_buf], preallocated [1, heads, block, head_dim]
            cache[0][:, :, pos:pos + T] = k
            cache[1][:, :, pos:pos + T] = v
            k = cache[0][:, :, :pos + T]
            v = cache[1][:, :, :pos + T]
            a = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class VSLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.block, self.loops = int(cfg["block"]), int(cfg["loops"])
        self.d, self.heads = int(cfg["d"]), int(cfg["heads"])
        self.tok = nn.Embedding(int(cfg["vocab"]), self.d)
        self.pos = nn.Embedding(self.block, self.d)
        self.loop_emb = nn.Embedding(self.loops, self.d)
        self.blocks = nn.ModuleList([Block(self.d, self.heads) for _ in range(int(cfg["layers"]))])
        self.ln_f = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d, int(cfg["vocab"]), bias=False)
        self.head.weight = self.tok.weight          # tied embeddings

    def make_cache(self, device, dtype):
        hd = self.d // self.heads
        z = lambda: torch.zeros(1, self.heads, self.block, hd, device=device, dtype=dtype)
        return [[[z(), z()] for _ in self.blocks] for _ in range(self.loops)]

    def forward(self, idx, cache=None, pos_offset=0):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(pos_offset, pos_offset + T, device=idx.device))
        for i in range(self.loops):                  # the loop: same layers, used again
            x = x + self.loop_emb.weight[i]
            for j, blk in enumerate(self.blocks):
                x = blk(x, None if cache is None else cache[i][j], pos_offset)
        return self.head(self.ln_f(x))


def count_unique(cfg):
    d, L, V = int(cfg["d"]), int(cfg["layers"]), int(cfg["vocab"])
    return 12 * d * d * L + V * d


def load_model_file(path, device):
    """Load a .model file (fp16 weights + config + tokenizer embedded in one file)."""
    m = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(m, dict) or m.get("format") != "vslm-model":
        raise ValueError("not a VSLM-1 .model file (it has no 'vslm-model' format header)")
    cfg = m["cfg"]
    model = VSLM(cfg)
    state = {k: v.float() for k, v in m["state"].items()}
    state["head.weight"] = state["tok.weight"]      # head is tied, not stored separately
    model.load_state_dict(state)
    model.to(device).eval()
    tok = Tokenizer.from_str(m["tokenizer"])
    meta = {k: v for k, v in m.items() if k not in ("state", "tokenizer")}
    return model, tok, meta


# ----------------------------------------------------------------------------
# Sampling (same rules as the engine: repetition penalty, top-k, top-p, temperature)
# ----------------------------------------------------------------------------
def pick_next(logits, ids, temp=0.7, top_k=40, top_p=0.95, rep=1.1, ban=(PAD,)):
    l = logits.float().clone()
    if rep and rep != 1.0 and ids:
        recent = torch.tensor(sorted(set(ids[-64:])), dtype=torch.long, device=l.device)
        s = l[recent]
        l[recent] = torch.where(s > 0, s / rep, s * rep)
    for b in ban:
        l[b] = -float("inf")
    if temp is not None and temp <= 1e-5:
        return int(torch.argmax(l).item())
    l = l / max(temp, 1e-4)
    if top_k and 0 < top_k < l.numel():
        v, _ = torch.topk(l, top_k)
        l[l < v[-1]] = -float("inf")
    if top_p and 0 < top_p < 1.0:
        sp, si = torch.sort(F.softmax(l, dim=-1), descending=True)
        keep = (torch.cumsum(sp, dim=-1) - sp) < top_p
        l[si[~keep]] = -float("inf")
    return int(torch.multinomial(F.softmax(l, dim=-1), 1).item())


@torch.no_grad()
def generate(model, tok, text, device, max_new=160, temp=0.7, top_k=40, top_p=0.95, rep=1.1, seed=None):
    if seed is not None:
        torch.manual_seed(int(seed))
    model.eval()
    q = tok.encode(text).ids
    block = model.block
    if len(q) > block - 1:                           # prompt too long: keep the most recent part
        q = q[-(block - 1):]
    ids = [USER] + q + [BOT]
    w = next(model.parameters())
    cache = model.make_cache(w.device, w.dtype)
    logits = model(torch.tensor([ids], device=w.device), cache=cache, pos_offset=0)
    cur = logits[0, -1]
    out = []
    for _ in range(max(0, int(max_new))):
        nxt = pick_next(cur, ids, temp=temp, top_k=top_k, top_p=top_p, rep=rep, ban=(PAD, USER, BOT))
        if nxt == EOS:
            break
        out.append(nxt)
        ids.append(nxt)
        pos = len(ids) - 1                           # position slot of the token just added
        if pos >= block:                             # context window full
            break
        logits = model(torch.tensor([[nxt]], device=w.device), cache=cache, pos_offset=pos)
        cur = logits[0, -1]
    return tok.decode(out), len(out)


# ----------------------------------------------------------------------------
# Finding + loading the .model file
# ----------------------------------------------------------------------------
def find_models(path):
    if os.path.isfile(path):
        return [path] if path.lower().endswith(".model") else []
    if os.path.isdir(path):
        return sorted(os.path.join(path, f) for f in os.listdir(path)
                      if f.lower().endswith(".model") and os.path.isfile(os.path.join(path, f)))
    return []


def pick_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            print("CUDA was requested but is not available: using CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ask_for_model(device):
    """Ask the user for a folder (or .model file path) until a model loads successfully."""
    print("=" * 66)
    print("  VSLM-1  -  running engine (local chat)")
    print("=" * 66)
    print("Enter the FOLDER where your .model file is located, or the full path")
    print("to the .model file itself. Examples:")
    print(r"   C:\Users\You\Downloads\vslm        C:\Users\You\Downloads\vslm\vslm.model")
    print("   /home/you/models                  (drag and drop works too)")
    print("Type q to quit.")
    while True:
        try:
            raw = input("\nModel folder or .model file: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return None
        raw = raw.strip().strip('"').strip("'").strip()
        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit", "/exit"):
            print("Bye.")
            return None
        path = os.path.abspath(os.path.expanduser(os.path.expandvars(raw)))
        if not os.path.exists(path):
            print("  Path not found:", path)
            print("  Check the path (or drag the folder into this window) and try again.")
            continue
        cands = find_models(path)
        if not cands:
            if os.path.isfile(path):
                print("  That file is not a .model file:", os.path.basename(path))
            else:
                names = sorted(os.listdir(path))[:8]
                print("  No .model file in that folder. It contains:", ", ".join(names) if names else "(nothing)")
                print("  Did you download vslm.model from Google Drive (MyDrive/vslm) into it?")
            continue
        chosen = cands[0]
        if len(cands) > 1:
            print("  Several .model files found:")
            for i, c in enumerate(cands, 1):
                size = os.path.getsize(c) / 1e6
                print(f"    [{i}] {os.path.basename(c)}  ({size:.0f} MB)")
            while True:
                try:
                    sel = input(f"  Choose 1-{len(cands)} [Enter = 1]: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nBye.")
                    return None
                if not sel:
                    break
                if sel.isdigit() and 1 <= int(sel) <= len(cands):
                    chosen = cands[int(sel) - 1]
                    break
                print("  Please type a number from the list.")
        print("  Loading", chosen, "...", flush=True)
        try:
            t0 = time.time()
            model, tok, meta = load_model_file(chosen, device)
        except KeyboardInterrupt:
            print("\nBye.")
            return None
        except Exception as e:
            print(f"  Could not load that .model file: {type(e).__name__}: {e}")
            print("  Try another file or re-download it from Google Drive.")
            continue
        return model, tok, meta, chosen, time.time() - t0


def resolve_cli_model(path_arg, device):
    path = os.path.abspath(os.path.expanduser(os.path.expandvars(path_arg)))
    cands = find_models(path)
    if not cands:
        print("No .model file found at:", path)
        print("Give the folder that contains the .model file, or the full path to the .model file.")
        return None
    chosen = cands[0]
    try:
        t0 = time.time()
        model, tok, meta = load_model_file(chosen, device)
    except Exception as e:
        print(f"Could not load {chosen}: {type(e).__name__}: {e}")
        return None
    return model, tok, meta, chosen, time.time() - t0


# ----------------------------------------------------------------------------
# Chat loop
# ----------------------------------------------------------------------------
HELP = """Commands:
  /help                 show this help
  /settings             show the current sampling settings
  /temp X               temperature: 0 = greedy (most likely tokens), 0.7 = balanced, 1.0+ = wilder
  /top_k N              sample only from the N most likely tokens (0 = off)
  /top_p X              nucleus sampling: keep tokens until total probability X (1 = off)
  /rep X                repetition penalty, >1 repeats less (1 = off)
  /max N                maximum answer length in tokens
  /seed N               fixed random seed (same question -> same answer); /seed off = random again
  /stats                toggle the tokens/second readout
  /exit                 quit (also /quit or Ctrl+C)"""


def handle_command(line, st):
    parts = line.split()
    cmd = parts[0].lower()
    if cmd in ("/exit", "/quit"):
        return "exit"
    if cmd in ("/help", "/h", "/?"):
        print(HELP)
        return None
    if cmd == "/settings":
        print(f"temperature={st['temp']}  top_k={st['top_k']}  top_p={st['top_p']}  repeat_penalty={st['rep']}  "
              f"max_new={st['max_new']}  seed={st['seed'] if st['seed'] is not None else 'random'}")
        return None
    if cmd == "/stats":
        st["stats"] = not st["stats"]
        print("stats", "on" if st["stats"] else "off")
        return None
    keys = {"/temp": "temp", "/top_k": "top_k", "/top_p": "top_p", "/rep": "rep", "/max": "max_new", "/seed": "seed"}
    if cmd not in keys:
        print("Unknown command. Type /help for the list.")
        return None
    if len(parts) != 2:
        print("Usage: see /help")
        return None
    val = parts[1]
    try:
        if cmd == "/temp":
            v = float(val)
            if not 0.0 <= v <= 5.0:
                raise ValueError
            st["temp"] = v
        elif cmd == "/top_k":
            v = int(val)
            if v < 0:
                raise ValueError
            st["top_k"] = v
        elif cmd == "/top_p":
            v = float(val)
            if not 0.0 < v <= 1.0:
                raise ValueError
            st["top_p"] = v
        elif cmd == "/rep":
            v = float(val)
            if not 0.0 < v <= 5.0:
                raise ValueError
            st["rep"] = v
        elif cmd == "/max":
            v = int(val)
            if v < 1:
                raise ValueError
            st["max_new"] = v
        elif cmd == "/seed":
            if val.lower() in ("off", "random", "none", "-1"):
                st["seed"] = None
            else:
                st["seed"] = int(val)
        else:
            print("Unknown command. Type /help for the list.")
            return None
    except ValueError:
        print("Invalid value. Type /help for usage.")
        return None
    key = keys[cmd]
    print(f"OK: {cmd[1:]} = {st[key] if st[key] is not None else 'random'}")
    return None


def chat(model, tok, meta, path, load_time, device, defaults):
    cfg = meta.get("cfg", {})
    mm = meta.get("meta", {})
    chat_tuned = mm.get("stage") == "sft" or bool(mm.get("sft_steps"))
    kind = "chat-tuned" if chat_tuned else "raw pretrained (not fine-tuned yet: answers will be rough)"
    n_params = count_unique(cfg)
    params_txt = f"{n_params / 1e6:.1f}M" if n_params < 99.5e6 else f"{n_params / 1e6:.0f}M"
    print("\n" + "-" * 66)
    print(f"Loaded {os.path.basename(path)} in {load_time:.1f}s")
    print(f"  ~{params_txt} unique params | layers looped x{cfg.get('loops')} | "
          f"context {cfg.get('block')} tokens | device: {str(device).upper()} | {kind}")
    print("Type a message and press Enter. /help lists commands, /exit quits.")
    print("-" * 66 + "\n")
    st = dict(defaults)
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line.startswith("/"):
            if handle_command(line, st) == "exit":
                print("Bye.")
                break
            continue
        t0 = time.time()
        try:
            text, ntok = generate(model, tok, line, device, max_new=st["max_new"], temp=st["temp"],
                                  top_k=st["top_k"], top_p=st["top_p"], rep=st["rep"], seed=st["seed"])
        except KeyboardInterrupt:
            print("\n(generation stopped)\n")
            continue
        dt = time.time() - t0
        ans = text.strip()
        print(f"VSLM-1> {ans if ans else '(empty answer)'}")
        if st["stats"]:
            print(f"        [{ntok} tokens, {dt:.1f}s, {ntok / max(dt, 1e-9):.1f} tok/s]")
        print(flush=True)


def main():
    ap = argparse.ArgumentParser(description="VSLM-1 local chat: load a .model file and talk to it.")
    ap.add_argument("--model", default=None, help="folder containing the .model file, or path to the .model file")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rep", type=float, default=1.1)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--seed", type=int, default=None, help="fixed seed for repeatable answers (default: random)")
    ap.add_argument("--stats", action="store_true", help="show tokens/second after each answer")
    args = ap.parse_args()
    device = pick_device(args.device)
    defaults = dict(temp=args.temp, top_k=args.top_k, top_p=args.top_p, rep=args.rep, max_new=args.max_new,
                    seed=args.seed, stats=args.stats)
    if args.model:
        res = resolve_cli_model(args.model, device)
        if res is None:
            return 1
    else:
        res = ask_for_model(device)
        if res is None:
            return 0
    chat(*res, device=device, defaults=defaults)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nBye.")
        sys.exit(0)
