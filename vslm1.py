"""
VSLM-1  -  Very Small Looping Model
-----------------------------------
A tiny character-level transformer written from scratch in PyTorch (no llama.cpp,
no HuggingFace). Its layers are LOOPED: the same stack of weights is run twice
(a "loop embedding" tells the model which pass it is on). Trained on REAL text
data (character-level language modeling), not canned templates.

Train (on a Colab T4):
    python vslm1.py --data /content/mytext.txt --preset base --steps 5000

Chat locally afterwards (CPU is fine, the model is tiny):
    python vslm1.py --chat --out vslm1.pt
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 2. Character tokenizer (tiny, no external libraries)
# ----------------------------------------------------------------------------
PAD, EOS = 0, 1


class CharTok:
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {c: i + 2 for i, c in enumerate(chars)}
        self.itos = {i + 2: c for i, c in enumerate(chars)}

    @property
    def size(self):
        return len(self.chars) + 2

    def enc(self, s):
        sp = self.stoi.get(" ", 2)
        return [self.stoi.get(c, sp) for c in s]

    def dec(self, ids):
        return "".join(self.itos.get(i, "") for i in ids)


def load_text(path):
    p = Path(path)
    if p.exists():
        return p.read_text(encoding="utf-8")
    raise FileNotFoundError(f"Data file not found: {path}")


def build_dataset(text, tok, block):
    """Split raw text into overlapping training windows for char-level LM."""
    ids = tok.enc(text)
    xs, ys = [], []
    step = max(1, block // 2)
    for i in range(0, len(ids) - block, step):
        chunk = ids[i : i + block + 1]
        if len(chunk) < block + 1:
            break
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    # capture the tail end
    if len(ids) > block and (len(ids) - block) % step != 0:
        tail = ids[-(block + 1) :]
        xs.append(tail[:-1])
        ys.append(tail[1:])
    if not xs:
        # text shorter than block — pad once
        chunk = ids + [PAD] * (block + 1 - len(ids))
        xs.append(chunk[:-1])
        ys.append(chunk[1:])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


# ----------------------------------------------------------------------------
# 3. The model: a small transformer stack that is run LOOPS times
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(drop)
        self.p = drop

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v)]
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class VSLM(nn.Module):
    def __init__(self, vocab, block, d=256, layers=4, heads=4, loops=2, drop=0.1):
        super().__init__()
        self.block, self.loops = block, loops
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.loop_emb = nn.Embedding(loops, d)  # "which pass am I on?"
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self._init)
        self.head.weight = self.tok.weight  # tie input/output embeddings

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for i in range(self.loops):          # <- the loop: same weights, used again
            x = x + self.loop_emb.weight[i]
            for blk in self.blocks:
                x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-100)
        return logits, loss


@torch.no_grad()
def reply(model, tok, text, device, max_new=300, temp=0.8, top_k=40, top_p=0.9):
    """Continue `text` with sampled characters using top-k + nucleus sampling."""
    model.eval()
    ids = tok.enc(text)
    start = len(ids)
    for _ in range(max_new):
        x = torch.tensor([ids[-model.block:]], device=device)
        logits, _ = model(x)
        l = logits[0, -1].float() / max(temp, 1e-4)
        l[0] = -float("inf")  # never emit PAD

        # top-k filter
        v, _ = torch.topk(l, min(top_k, l.size(-1)))
        l[l < v[-1]] = -float("inf")

        # nucleus (top-p) filter
        probs = F.softmax(l, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        nucleus_mask = cumsum > top_p
        # keep first token that crosses the threshold
        nucleus_mask[..., 1:] = nucleus_mask[..., :-1].clone()
        nucleus_mask[..., 0] = False
        sorted_l = l[sorted_idx]
        sorted_l[nucleus_mask] = -float("inf")
        l[sorted_idx] = sorted_l

        nxt = torch.multinomial(F.softmax(l, dim=-1), 1).item()
        if nxt == EOS:
            break
        ids.append(nxt)
    return tok.dec(ids[start:])


def save(path, model, tok, cfg):
    torch.save({"state": model.state_dict(), "chars": tok.chars, "cfg": cfg}, path)


def load(path, device):
    ck = torch.load(path, map_location=device)
    tok = CharTok(ck["chars"])
    c = ck["cfg"]
    model = VSLM(tok.size, c["block"], c["d"], c["layers"], c["heads"], c["loops"], 0.0).to(device)
    model.load_state_dict(ck["state"])
    return model, tok


# ----------------------------------------------------------------------------
# 4. Train / chat
# ----------------------------------------------------------------------------
PRESETS = {
    "small": dict(d=256, layers=4, heads=4, lr=2e-3, batch=128),     # ~3M
    "base":  dict(d=512, layers=8, heads=8, lr=1e-3, batch=128),     # ~25M
    "large": dict(d=768, layers=8, heads=12, lr=6e-4, batch=96),     # ~57M
    "xl":    dict(d=1024, layers=12, heads=16, lr=4e-4, batch=64),   # ~150M
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to real text file to train on")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--preset", choices=list(PRESETS), default="xl",
                    help="small ~3M | base ~25M | large ~57M | xl ~150M unique params")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--loops", type=int, default=2, help="how many times the layers are reused")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default="vslm1.pt")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    for k, v in PRESETS[args.preset].items():   # explicit flags win over the preset
        if getattr(args, k) is None:
            setattr(args, k, v)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.chat:
        model, tok = load(args.out, device)
        print("VSLM-1 online. Type 'quit' to stop.")
        while True:
            s = input("you> ").strip()
            if s.lower() in ("quit", "exit"):
                break
            print("VSLM-1>", reply(model, tok, s, device))
        return

    text = load_text(args.data)
    chars = sorted(set(text))
    tok = CharTok(chars)
    block = min(384, max(64, len(text) // 50))
    X, Y = build_dataset(text, tok, block)
    X, Y = X.to(device), Y.to(device)
    nval = max(128, len(X) // 10)
    Xv, Yv, X, Y = X[:nval], Y[:nval], X[nval:], Y[nval:]

    cfg = dict(block=block, d=args.d, layers=args.layers, heads=args.heads, loops=args.loops)
    model = VSLM(tok.size, block, args.d, args.layers, args.heads, args.loops).to(device)
    uniq = sum(p.numel() for p in model.parameters())
    print(f"device={device}  vocab={tok.size}  block={block}  examples={len(X)}  chars={len(chars)}")
    print(f"unique params: {uniq/1e6:.2f}M  | layers reused x{args.loops} "
          f"(= {args.layers*args.loops} layers deep of compute)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warm = min(100, args.steps // 10 + 1)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        p = (s - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    t0 = time.time()
    for step in range(args.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ix = torch.randint(0, len(X), (args.batch,), device=device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(X[ix], Y[ix])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                _, vl = model(Xv, Yv)
            print(f"step {step:5d}  train {loss.item():.4f}  val {vl.item():.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 999:
            save(args.out, model, tok, cfg)

    save(args.out, model, tok, cfg)
    print(f"\nsaved -> {args.out}\n--- samples ---")
    for q in ["hello", "the sun", "i am", "what is", "once upon", "the earth"]:
        print(f"you> {q}\nVSLM-1> {reply(model, tok, q, device)}\n", flush=True)


if __name__ == "__main__":
    main()
