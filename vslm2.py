"""
VSLM-1 v2  -  Very Small Looping Model that can actually talk
-------------------------------------------------------------
Stage 1  PRETRAIN : learn English from real text (TinyStories) with a BPE tokenizer.
Stage 2  SFT      : learn to answer questions, in VSLM-1 speech. The answers come from real
                    instruction datasets (alpaca-cleaned, dolly) and are rewritten by rules
                    (no articles, no contractions, "very very", ", question?", "Amaze!"),
                    mixed with the hand-written persona pairs from vslm_core.py.

Model code (looping transformer, layers reused `--loops` times) is imported from vslm_core.py.

Usage (on the Colab VM, files in /content):
    python vslm2.py --stage all --preset base          # prep + pretrain + sft
    python vslm2.py --stage sft --preset base          # redo only stage 2 (needs pre.pt + tok.json)
    python vslm2.py --stage chat                       # talk to it
Needs: torch, tokenizers, datasets   (pip install tokenizers datasets)
"""
import argparse
import math
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vslm_core import VSLM, PRESETS, make_pair, noise

PAD, EOS, USER, BOT = 0, 1, 2, 3
BLOCK = 256
VOCAB = 8192

# ----------------------------------------------------------------------------
# Rocky-style rewriting of normal English
# ----------------------------------------------------------------------------
CONTR = {"don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "can not",
         "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
         "weren't": "were not", "it's": "it is", "that's": "that is", "i'm": "I am",
         "you're": "you are", "they're": "they are", "we're": "we are", "i've": "I have",
         "you've": "you have", "we've": "we have", "i'll": "I will", "you'll": "you will",
         "let's": "let us", "there's": "there is", "what's": "what is", "he's": "he is",
         "she's": "she is", "couldn't": "could not", "wouldn't": "would not",
         "shouldn't": "should not", "hasn't": "has not", "haven't": "have not"}
CONTR_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTR) + r")\b", re.I)
ART_RE = re.compile(r"\b(a|an|the)\s+", re.I)
BAD = ("```", "{", "}", "http", "www.", "<", ">", "=", "#", "\\", "|", "_")


def _expand(m):
    w = CONTR[m.group(0).lower()]
    return w[0].upper() + w[1:] if m.group(0)[0].isupper() else w


def rockyfy(text):
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    if any(b in text for b in BAD) or "\n-" in text or "\n1." in text:
        return None
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        if len(out) >= 3:
            break
        if len(s.split()) > 22:
            if not out:
                return None
            break
        s = CONTR_RE.sub(_expand, s)
        if random.random() < 0.85:
            s = ART_RE.sub("", s)
        s = re.sub(r"\bvery (\w+)", r"very very \1", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        s = s[0].upper() + s[1:]
        if random.random() < 0.5:
            s = re.sub(r"^It is\b", "Is", s)
        if s.endswith("?"):
            s = s[:-1] + ", question?"
        out.append(s)
    if not out:
        return None
    r = " ".join(out)
    if random.random() < 0.25:
        r += " " + random.choice(["Is good.", "Amaze!", "Good good good.", "Understand, question?"])
    return r


def load_chat_pairs():
    from datasets import load_dataset
    pairs = []
    try:
        for r in load_dataset("yahma/alpaca-cleaned", split="train"):
            if not r["input"].strip():
                pairs.append((r["instruction"].strip(), r["output"].strip()))
    except Exception as e:
        print("alpaca-cleaned failed:", e)
    try:
        for r in load_dataset("databricks/databricks-dolly-15k", split="train"):
            if not r["context"].strip():
                pairs.append((r["instruction"].strip(), r["response"].strip()))
    except Exception as e:
        print("dolly failed:", e)
    random.shuffle(pairs)
    out = []
    for q, a in pairs:
        if len(q.split()) > 40:
            continue
        r = rockyfy(a)
        if r:
            out.append((q, r))
    print(f"rocky-fied chat pairs: {len(out)} (from {len(pairs)})", flush=True)
    return out


# ----------------------------------------------------------------------------
# Tokenizer (BPE, trained here)
# ----------------------------------------------------------------------------
def train_tokenizer(texts, path="tok.json"):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<pad>", "<eos>", "<user>", "<bot>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    tok.save(path)
    return tok


def load_tokenizer(path="tok.json"):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


# ----------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------
def run_training(model, get_batch, get_val, steps, lr, device, tag, ckpt, cfg, tokpath="tok.json"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warm = min(200, steps // 10 + 1)

    def lr_at(s):
        if s < warm:
            return lr * (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    t0 = time.time()
    for step in range(steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            _, loss = model(x.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 100 == 0 or step == steps - 1:
            vx, vy = get_val()
            model.eval()
            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                _, vl = model(vx.to(device), vy.to(device))
            print(f"[{tag}] step {step:5d}/{steps}  train {loss.item():.3f}  val {vl.item():.3f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 999:
            save_ckpt(ckpt, model, cfg)
    save_ckpt(ckpt, model, cfg)


def save_ckpt(path, model, cfg):
    torch.save({"state": model.state_dict(), "cfg": cfg}, path)


def build_model(cfg, device, drop=0.05):
    return VSLM(VOCAB, BLOCK, cfg["d"], cfg["layers"], cfg["heads"], cfg["loops"], drop).to(device)


@torch.no_grad()
def generate(model, tok, text, device, max_new=160, temp=0.7, top_k=40, raw=False):
    model.eval()
    ids = tok.encode(text).ids if raw else [USER] + tok.encode(text).ids + [BOT]
    start = len(ids)
    for _ in range(max_new):
        x = torch.tensor([ids[-BLOCK:]], device=device)
        logits, _ = model(x)
        l = logits[0, -1].float() / max(temp, 1e-4)
        l[PAD] = -float("inf")
        v, _ = torch.topk(l, top_k)
        l[l < v[-1]] = -float("inf")
        nxt = torch.multinomial(F.softmax(l, dim=-1), 1).item()
        if nxt == EOS:
            break
        ids.append(nxt)
    return tok.decode(ids[start:])


# ----------------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------------
def stage_prep(args):
    from datasets import load_dataset
    print("loading TinyStories ...", flush=True)
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    stories = []
    for i, r in enumerate(ds):
        if i >= args.stories:
            break
        stories.append(r["text"].strip())
    print(f"stories: {len(stories)}", flush=True)
    chat = load_chat_pairs()
    corpus = stories[:60000] + [q + " " + a for q, a in chat[:30000]]
    print("training BPE tokenizer ...", flush=True)
    tok = train_tokenizer(corpus)
    flat = []
    for i in range(0, len(stories), 2000):
        for enc in tok.encode_batch(stories[i:i + 2000]):
            flat.append(np.array(enc.ids + [EOS], dtype=np.uint16))
    arr = np.concatenate(flat)
    np.save("pre.npy", arr)
    print(f"pretrain tokens: {len(arr)/1e6:.1f}M", flush=True)
    return tok


def stage_pretrain(args, device, cfg):
    tok = load_tokenizer()
    arr = torch.from_numpy(np.load("pre.npy").astype(np.int64))
    nval = 200_000
    val, tr = arr[:nval], arr[nval:]

    def batch(src, bs):
        ix = torch.randint(0, len(src) - BLOCK - 1, (bs,))
        x = torch.stack([src[i:i + BLOCK] for i in ix])
        y = torch.stack([src[i + 1:i + BLOCK + 1] for i in ix])
        return x, y

    model = build_model(cfg, device)
    n = sum(p.numel() for p in model.parameters())
    print(f"unique params {n/1e6:.1f}M, loops x{cfg['loops']}", flush=True)
    run_training(model, lambda: batch(tr, args.batch), lambda: batch(val, 32),
                 args.pre_steps, args.lr, device, "pretrain", "pre.pt", cfg)
    print("story sample:", generate(model, tok, "Once upon a time", device, raw=True, max_new=120), flush=True)
    return model, tok


def stage_sft(args, device, cfg, model=None, tok=None):
    tok = tok or load_tokenizer()
    if model is None:
        model = build_model(cfg, device)
        model.load_state_dict(torch.load("pre.pt", map_location=device)["state"])
    pairs = load_chat_pairs()[:args.sft_pairs]
    for _ in range(args.persona):
        h, r = make_pair()
        pairs.append((noise(h), r))
    random.shuffle(pairs)
    qs = tok.encode_batch([q for q, _ in pairs])
    ans = tok.encode_batch([a for _, a in pairs])
    X, Y = [], []
    for q, a in zip(qs, ans):
        p = [USER] + q.ids + [BOT]
        t = a.ids + [EOS]
        ids = (p + t)[:BLOCK + 1]
        lab = ([-100] * len(p) + t)[:BLOCK + 1]
        pad = BLOCK + 1 - len(ids)
        ids += [PAD] * pad
        lab += [-100] * pad
        X.append(ids[:-1])
        Y.append(lab[1:])
    X, Y = torch.tensor(X), torch.tensor(Y)
    nval = 256
    Xv, Yv, X, Y = X[:nval], Y[:nval], X[nval:], Y[nval:]
    print(f"sft examples: {len(X)}", flush=True)

    def batch():
        ix = torch.randint(0, len(X), (args.batch,))
        return X[ix], Y[ix]

    run_training(model, batch, lambda: (Xv, Yv), args.sft_steps, args.lr * 0.3, device,
                 "sft", "vslm2.pt", cfg)
    return model, tok


def demo(model, tok, device):
    print("\n--- samples ---")
    for q in ["hello", "who are you", "how do you think", "what is the capital of France?",
              "give me three tips for sleeping better", "what is photosynthesis", "i am sad"]:
        print(f"you> {q}\nVSLM-1> {generate(model, tok, q, device)}\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prep", "pretrain", "sft", "chat"], default="all")
    ap.add_argument("--preset", choices=list(PRESETS), default="base")
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--stories", type=int, default=300000, help="TinyStories to use (~200 tokens each)")
    ap.add_argument("--pre_steps", type=int, default=6000, help="16k tokens per step at batch 64")
    ap.add_argument("--sft_steps", type=int, default=3000)
    ap.add_argument("--sft_pairs", type=int, default=45000)
    ap.add_argument("--persona", type=int, default=12000, help="hand-written persona pairs mixed in")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    p = PRESETS[args.preset]
    args.lr = args.lr or p["lr"]
    cfg = dict(d=p["d"], layers=p["layers"], heads=p["heads"], loops=args.loops)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("device", device, cfg, flush=True)

    if args.stage == "chat":
        tok = load_tokenizer()
        model = build_model(cfg, device, 0.0)
        ck = torch.load("vslm2.pt", map_location=device)
        model.load_state_dict(ck["state"])
        print("VSLM-1 online. Type quit to stop.")
        while True:
            s = input("you> ").strip()
            if s.lower() in ("quit", "exit"):
                break
            print("VSLM-1>", generate(model, tok, s, device))
        return

    model = tok = None
    if args.stage in ("all", "prep"):
        tok = stage_prep(args)
    if args.stage in ("all", "pretrain"):
        model, tok = stage_pretrain(args, device, cfg)
    if args.stage in ("all", "sft"):
        model, tok = stage_sft(args, device, cfg, model, tok)
        demo(model, tok, device)
        print("saved vslm2.pt and tok.json  (download both)")


if __name__ == "__main__":
    main()
