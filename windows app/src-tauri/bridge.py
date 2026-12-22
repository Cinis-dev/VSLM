"""
VSLM-1 chat bridge for the Windows app (src-tauri/bridge.py)
-----------------------------------------------------------
The Tauri app starts this as:   python -u bridge.py --model C:\\...\\vslm.model
It loads the .model file once, prints one JSON "ready" line on stdout, then answers JSON lines:

  app  -> bridge : {"cmd": "chat", "text": "hello", "temp": 0.7, "top_k": 40, "top_p": 0.95,
                    "rep": 1.1, "max_new": 160, "seed": null}
  bridge -> app  : {"type": "reply", "text": "...", "tokens": 12, "seconds": 0.8}
  app  -> bridge : {"cmd": "quit"}

Errors are sent as {"type": "error", "error": "..."} (nothing but JSON is written to stdout).
Needs only Python 3.9+, PyTorch and `tokenizers` - same model + sampling code as `running engine/chat.py`.
"""
import argparse
import json
import os
import sys
import time


def emit(obj):
    try:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


PAD, EOS, USER, BOT = 0, 1, 2, 3


def main():
    ap = argparse.ArgumentParser(description="VSLM-1 chat bridge (JSON lines on stdin/stdout)")
    ap.add_argument("--model", required=True, help="path to the .model file")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()

    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from tokenizers import Tokenizer
    except Exception as e:
        emit({"type": "error", "error": f"Python packages are missing ({type(e).__name__}: {e}). "
                                        f"Run: python -m pip install torch tokenizers"})
        return 1

    # ------------------------------------------------------------------ model (same as running engine/chat.py)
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
            self.head.weight = self.tok.weight

        def make_cache(self, device, dtype):
            hd = self.d // self.heads
            z = lambda: torch.zeros(1, self.heads, self.block, hd, device=device, dtype=dtype)
            return [[[z(), z()] for _ in self.blocks] for _ in range(self.loops)]

        def forward(self, idx, cache=None, pos_offset=0):
            T = idx.shape[1]
            x = self.tok(idx) + self.pos(torch.arange(pos_offset, pos_offset + T, device=idx.device))
            for i in range(self.loops):
                x = x + self.loop_emb.weight[i]
                for j, blk in enumerate(self.blocks):
                    x = blk(x, None if cache is None else cache[i][j], pos_offset)
            return self.head(self.ln_f(x))

    def count_unique(cfg):
        d, L, V = int(cfg["d"]), int(cfg["layers"]), int(cfg["vocab"])
        return 12 * d * d * L + V * d

    def load_model_file(path, device):
        m = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(m, dict) or m.get("format") != "vslm-model":
            raise ValueError("not a VSLM-1 .model file (it has no 'vslm-model' format header)")
        cfg = m["cfg"]
        model = VSLM(cfg)
        state = {k: v.float() for k, v in m["state"].items()}
        state["head.weight"] = state["tok.weight"]
        model.load_state_dict(state)
        model.to(device).eval()
        tok = Tokenizer.from_str(m["tokenizer"])
        meta = {k: v for k, v in m.items() if k not in ("state", "tokenizer")}
        return model, tok, meta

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
        if len(q) > block - 1:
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
            pos = len(ids) - 1
            if pos >= block:
                break
            logits = model(torch.tensor([[nxt]], device=w.device), cache=cache, pos_offset=pos)
            cur = logits[0, -1]
        return tok.decode(out), len(out)

    # ------------------------------------------------------------------ load + serve JSON lines
    def pick_device(name):
        if name == "cpu" or not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device("cuda")

    device = pick_device(args.device)
    t0 = time.time()
    try:
        model, tok, meta = load_model_file(args.model, device)
    except Exception as e:
        emit({"type": "error", "error": f"Could not load {os.path.basename(args.model)}: {type(e).__name__}: {e}"})
        return 1

    cfg = meta.get("cfg", {})
    mm = meta.get("meta", {})
    chat_tuned = mm.get("stage") == "sft" or bool(mm.get("sft_steps"))
    emit({"type": "ready", "name": os.path.basename(args.model),
          "params_m": round(count_unique(cfg) / 1e6, 1), "loops": int(cfg.get("loops", 0)),
          "block": int(cfg.get("block", 0)), "chat_tuned": bool(chat_tuned),
          "device": str(device), "load_seconds": round(time.time() - t0, 1)})

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception:
            emit({"type": "error", "error": "bad request (not JSON)"})
            continue
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd != "chat":
            emit({"type": "error", "error": f"unknown command: {cmd}"})
            continue
        text = str(req.get("text", "")).strip()
        if not text:
            emit({"type": "error", "error": "empty message"})
            continue
        try:
            tt = time.time()
            out, ntok = generate(
                model, tok, text, device,
                max_new=int(clamp(int(req.get("max_new", 160)), 1, 2048)),
                temp=float(clamp(float(req.get("temp", 0.7)), 0.0, 5.0)),
                top_k=max(0, min(100000, int(req.get("top_k", 40)))),
                top_p=float(clamp(float(req.get("top_p", 0.95)), 0.05, 1.0)),
                rep=float(clamp(float(req.get("rep", 1.1)), 0.1, 5.0)),
                seed=req.get("seed"))
            emit({"type": "reply", "text": out.strip(), "tokens": int(ntok),
                  "seconds": round(time.time() - tt, 2)})
        except Exception as e:
            emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
