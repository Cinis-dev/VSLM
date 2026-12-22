"""
VSLM-1 engine  -  ~250M unique params, LOOPED (layers reused twice), up to 5.5B training tokens
------------------------------------------------------------------------------------------
Streaming, resumable pipeline for a huge run:

  prep   : streams a web-text dataset (default FineWeb-Edu sample-10BT), trains a 32k BPE tokenizer,
           tokenizes into uint16 shards (shard_0000.npy, ...). Run it IN THE BACKGROUND, next to train.
           Consumed shards are deleted by train, so disk stays small.
  train  : pretrains the looped transformer, single pass over the shards, 1 time. Saves a resumable
           checkpoint (model + optimizer + data position). LR = warmup, constant, then linear decay over
           the last 15% of --total_tokens (so you can pick the end point late).
  sft    : fine-tunes on real Q&A whose answers are rewritten into VSLM-1 speech (rockyfy) + persona pairs.
  auto   : ONE command for Colab: prep in background + train/resume + sft + write .model, everything that must
           survive lives in --persist (Google Drive). Safe to run again and again: it resumes.
  test   : loads a .model and answers prompts (defaults, --prompts "a||b", or --interactive).
  selftest: offline tiny end-to-end test (train, resume, sft, export, run). Prints SELFTEST PASSED.
  export : turns a .checkpoint into a .model.
  run    : chats with a .model (one file, tokenizer included).
  info   : prints what is inside a .checkpoint or .model.

File formats (both are torch files with a "format" header, loaded with weights_only=True):
  .checkpoint  full training state: fp32 weights + optimizer + data position + config. Used to CONTINUE training
               (--stage train --resume --ckpt X.checkpoint). Big (about 3 GB at 250M). Written atomically.
  .model       inference file: fp16 weights + config + the tokenizer embedded. About 0.5 GB. Run with --stage run.

Model code (the loop: same layers run --loops times) comes from vslm_core.py; the speech rewriting from vslm2.py.
Needs: torch, tokenizers, datasets, numpy.
"""
import argparse
import glob
import json
import math
import os
import random
import signal
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vslm_core import VSLM, make_pair, noise
from vslm2 import load_chat_pairs

PAD, EOS, USER, BOT = 0, 1, 2, 3
SIZES = {
    "250m": dict(d=1024, layers=17, heads=16),   # ~247M unique params at vocab 32768, 34 layers of compute
    "100m": dict(d=768, layers=12, heads=12),    # ~110M
    "tiny": dict(d=128, layers=2, heads=4),      # smoke test only
}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def count_unique(cfg):
    d, L, V = cfg["d"], cfg["layers"], cfg["vocab"]
    return 12 * d * d * L + V * d


def build_model(cfg, device, drop=0.0):
    m = VSLM(cfg["vocab"], cfg["block"], cfg["d"], cfg["layers"], cfg["heads"], cfg["loops"], drop).to(device)
    # residual-branch init scaled by depth of compute (layers x loops), important for deep/looped nets
    s = 0.02 / math.sqrt(2 * cfg["layers"] * cfg["loops"])
    for n, p in m.named_parameters():
        if n.endswith("proj.weight") or n.endswith("fc2.weight"):
            nn.init.normal_(p, std=s)
    return m


def amp_setup(device):
    if device != "cuda":
        return None, None, False
    if torch.cuda.get_device_capability()[0] >= 8:      # A100 / L4 / H100: bf16, no scaler needed
        return torch.bfloat16, None, True
    return torch.float16, torch.amp.GradScaler("cuda"), True   # T4: fp16 + loss scaling


def opt_step(opt, scaler, model):
    if scaler:
        scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if scaler:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)


def make_opt(model, lr, device, wd=0.1):
    dec = [p for p in model.parameters() if p.dim() >= 2]
    nod = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": dec, "weight_decay": wd}, {"params": nod, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=(device == "cuda"))


def load_tok(path="tok.json"):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


CKPT_FMT, MODEL_FMT = "vslm-checkpoint", "vslm-model"


def load_file(path, device, fmt):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    ck = torch.load(path, map_location=device, weights_only=True)
    got = ck.get("format") if isinstance(ck, dict) else type(ck).__name__
    if got != fmt:
        raise SystemExit(f"{path}: expected a '{fmt}' file but it is '{got}'")
    return ck


def export_model(ck, out, tok_path):
    obj = {"format": MODEL_FMT, "version": 1, "cfg": ck["cfg"],
           "tokenizer": open(tok_path).read(),
           "state": {k: v.half() for k, v in ck["state"].items() if k != "head.weight"},  # head is tied
           "meta": dict(ck.get("meta", {}))}
    atomic_save(obj, out)
    print(f"exported {out}  ({os.path.getsize(out)/1e6:.0f} MB, fp16, tokenizer embedded)", flush=True)


def load_model_file(path, device):
    from tokenizers import Tokenizer
    m = load_file(path, device, MODEL_FMT)
    model = build_model(m["cfg"], device)
    st = {k: v.float() for k, v in m["state"].items()}
    st["head.weight"] = st["tok.weight"]
    model.load_state_dict(st)
    model.eval()
    return model, Tokenizer.from_str(m["tokenizer"]), m


# ----------------------------------------------------------------------------
# PREP: stream -> tokenizer -> shards
# ----------------------------------------------------------------------------
def doc_batches(ds, n=1000):
    buf = []
    for r in ds:
        buf.append(r["text"])
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def stage_prep(args):
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    def open_stream():
        return load_dataset(args.dataset, name=args.dataset_name or None, split="train", streaming=True)

    if not os.path.exists("tok.json"):
        print("training tokenizer ...", flush=True)
        texts = []
        for i, r in enumerate(open_stream()):
            if i >= args.tok_docs:
                break
            texts.append(r["text"])
        chat = load_chat_pairs()[:20000]
        texts += [q + " " + a for q, a in chat]
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=["<pad>", "<eos>", "<user>", "<bot>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator(texts, tr)
        tok.save("tok.json")
        del texts
    tok = load_tok()

    ds = open_stream()
    if args.start_doc > 0:
        ds = ds.skip(args.start_doc)
    docs = args.start_doc
    shard = args.start_shard
    info = json.load(open("shards.json")) if os.path.exists("shards.json") else {}

    def encode(texts):
        return [np.array(e.ids + [EOS], dtype=np.uint16) for e in tok.encode_batch(texts)]

    it = doc_batches(ds)
    if args.start_doc == 0 and not os.path.exists("val.npy"):
        vbuf, vt = [], 0
        for texts in it:
            docs += len(texts)
            arrs = encode(texts)
            vbuf += arrs
            vt += sum(len(a) for a in arrs)
            if vt >= args.val_tokens:
                break
        np.save("val.npy", np.concatenate(vbuf))
        print(f"val.npy: {vt/1e6:.2f}M tokens", flush=True)
    elif not os.path.exists("val.npy"):
        raise SystemExit("val.npy missing: upload the original val.npy before resuming prep")

    t0 = time.time()
    done_tokens = 0
    buf, bt = [], 0
    shard_doc0 = docs
    for texts in it:
        docs += len(texts)
        arrs = encode(texts)
        buf += arrs
        bt += sum(len(a) for a in arrs)
        if bt >= args.shard_tokens:
            while len(glob.glob("shard_*.done")) >= args.max_ahead:   # do not run far ahead of train
                time.sleep(20)
            name = f"shard_{shard:04d}"
            np.save(name + ".tmp.npy", np.concatenate(buf))
            os.replace(name + ".tmp.npy", name + ".npy")
            info[str(shard)] = shard_doc0
            json.dump(info, open("shards.json", "w"))
            open(name + ".done", "w").close()
            done_tokens += bt
            print(f"{name}: {bt/1e6:.1f}M tokens, docs {docs}, {done_tokens/1e6:.0f}M tok total, "
                  f"{done_tokens/(time.time()-t0)/1e6:.2f}M tok/s", flush=True)
            shard += 1
            buf, bt = [], 0
            shard_doc0 = docs
            if shard * args.shard_tokens >= args.target_tokens:
                break
    open("prep_done.txt", "w").write(str(shard))
    print("prep finished, shards:", shard, flush=True)


# ----------------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------------
class Shards:
    """Single pass over shards in order; random chunk order inside a shard. Position is resumable."""

    def __init__(self, block, shard, offset):
        self.block, self.shard, self.offset = block, shard, offset
        self.ok = self._load()

    def _load(self):
        name = f"shard_{self.shard:04d}"
        while not os.path.exists(name + ".done"):
            if os.path.exists("prep_done.txt") and self.shard >= int(open("prep_done.txt").read()):
                return False
            print(f"waiting for {name} ...", flush=True)
            time.sleep(30)
        self.a = np.load(name + ".npy")
        n = (len(self.a) - 1) // self.block
        self.perm = np.random.RandomState(self.shard).permutation(n)
        return True

    def next(self, bs):
        rows = []
        for _ in range(bs):
            if self.offset >= len(self.perm):
                old = f"shard_{self.shard:04d}"
                for ext in (".npy", ".done"):
                    if os.path.exists(old + ext):
                        os.remove(old + ext)
                self.shard += 1
                self.offset = 0
                if not self._load():
                    self.ok = False
                    return None
            i = int(self.perm[self.offset]) * self.block
            self.offset += 1
            rows.append(self.a[i:i + self.block + 1])
        t = torch.from_numpy(np.stack(rows).astype(np.int64))
        return t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate(model, val, block, micro, device, dtype, amp, n_chunks=16):
    model.eval()
    n = min(n_chunks, (len(val) - 1) // block)
    tot, cnt = 0.0, 0
    for s in range(0, n, micro):
        rows = [val[i * block:i * block + block + 1] for i in range(s, min(n, s + micro))]
        t = torch.from_numpy(np.stack(rows).astype(np.int64)).to(device)
        with torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
            _, l = model(t[:, :-1], t[:, 1:])
        tot += l.item() * len(rows)
        cnt += len(rows)
    model.train()
    return tot / max(cnt, 1)


def stage_train(args, device):
    dtype, scaler, amp = amp_setup(device)
    ck = None
    if args.resume:
        ck = load_file(args.ckpt, device, CKPT_FMT)
        if ck.get("stage") != "pretrain":
            raise SystemExit(f"{args.ckpt} is a '{ck.get('stage')}' checkpoint, not a pretrain one")
        cfg = ck["cfg"]                      # the checkpoint decides the architecture
        args.block = cfg["block"]
    else:
        if os.path.exists(args.ckpt):
            raise SystemExit(f"{args.ckpt} already exists. Use --resume to continue it, or pick another --ckpt.")
        cfg = dict(SIZES[args.size], vocab=args.vocab, block=args.block, loops=args.loops)
    model = build_model(cfg, device)
    opt = make_opt(model, args.lr, device)
    state = dict(step=0, shard=args.start_shard, offset=0)
    if ck:
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        state = ck["data"]
        print(f"resumed from {args.ckpt}: step {state['step']}, shard {state['shard']}, "
              f"offset {state['offset']}, {ck['meta'].get('tokens_seen', 0)/1e6:.0f}M tokens seen", flush=True)
        del ck
    print(f"size={args.size} unique params ~{count_unique(cfg)/1e6:.0f}M (actual "
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M), loops x{args.loops}, "
          f"block {args.block}, dtype {dtype}", flush=True)

    tps = args.micro * args.accum * args.block
    total_steps = int(args.total_tokens // tps)
    warm = min(500, max(1, total_steps // 10))
    decay_start = int(total_steps * 0.85)

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        if s < decay_start:
            return args.lr
        p = (s - decay_start) / max(1, total_steps - decay_start)
        return args.lr * (1 - 0.9 * min(1.0, p))

    val = np.load("val.npy")
    reader = Shards(args.block, state["shard"], state["offset"])
    info_path = "shards.json"
    t0, t_log, tok_log = time.time(), time.time(), 0
    stop = {"flag": False}                    # Ctrl-C / kill / Colab shutdown => save a checkpoint and exit
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *a: stop.__setitem__("flag", True))
    model.train()
    step = state["step"]
    print(f"tokens/step {tps}, total steps {total_steps} ({args.total_tokens/1e9:.2f}B tokens)", flush=True)

    def save():
        info = json.load(open(info_path)) if os.path.exists(info_path) else {}
        data = dict(step=step, shard=reader.shard, offset=reader.offset,
                    docs_at_shard_start=info.get(str(reader.shard)))
        atomic_save({"format": CKPT_FMT, "version": 1, "stage": "pretrain", "cfg": cfg,
                     "state": model.state_dict(), "opt": opt.state_dict(), "data": data,
                     "meta": dict(steps=step, tokens_seen=step * tps, total_tokens_plan=args.total_tokens)},
                    args.ckpt)
        json.dump(dict(stage="pretrain", cfg=cfg, data=data,            # small sidecar: readable without loading 3 GB
                       meta=dict(steps=step, tokens_seen=step * tps, total_tokens_plan=args.total_tokens)),
                  open(args.ckpt + ".json", "w"))
        print(f"checkpoint saved: step {step}, shard {reader.shard}, offset {reader.offset}, "
              f"resume prep from doc {data['docs_at_shard_start']} shard {reader.shard}", flush=True)

    while step < total_steps and reader.ok and not stop["flag"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss_sum = 0.0
        for _ in range(args.accum):
            b = reader.next(args.micro)
            if b is None:
                break
            x, y = b[0].to(device), b[1].to(device)
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                _, loss = model(x, y)
            loss = loss / args.accum
            (scaler.scale(loss) if scaler else loss).backward()
            loss_sum += loss.item()
        opt_step(opt, scaler, model)
        step += 1
        tok_log += tps
        if step % 20 == 0 or step == 1:
            dt = time.time() - t_log
            rate = tok_log / dt
            eta_h = (total_steps - step) * tps / max(rate, 1) / 3600
            print(f"step {step}/{total_steps}  loss {loss_sum:.3f}  lr {lr_at(step):.2e}  "
                  f"{rate:.0f} tok/s  eta {eta_h:.1f}h", flush=True)
            t_log, tok_log = time.time(), 0
        if args.bench and step >= args.bench:
            print(f"BENCH: {rate:.0f} tokens/s on this GPU. 5.5B tokens would take "
                  f"{5.5e9/rate/3600:.0f} hours.", flush=True)
            return "bench"
        if step % 500 == 0:
            print(f"step {step}  VAL loss {evaluate(model, val, args.block, args.micro, device, dtype, amp):.3f}",
                  flush=True)
        if step % args.save_every == 0:
            save()
        if args.max_hours and (time.time() - t0) > args.max_hours * 3600:
            print("max_hours reached, saving and stopping (resume later with --resume)", flush=True)
            save()
            return "time"
    save()
    print(f"stopped by signal, checkpoint saved: continue with --resume --ckpt {args.ckpt}" if stop["flag"]
          else f"training finished. Next: --stage sft, or --stage export --ckpt {args.ckpt}", flush=True)
    return "stopped" if stop["flag"] else "finished"


# ----------------------------------------------------------------------------
# SFT + chat
# ----------------------------------------------------------------------------
def penalized_sample(model, ids, device, temp, top_k, rep):
    x = torch.tensor([ids[-model.block:]], device=device)
    logits, _ = model(x)
    l = logits[0, -1].float()
    recent = torch.tensor(list(set(ids[-64:])), device=device)
    s = l[recent]
    l[recent] = torch.where(s > 0, s / rep, s * rep)
    l = l / max(temp, 1e-4)
    l[PAD] = -float("inf")
    v, _ = torch.topk(l, top_k)
    l[l < v[-1]] = -float("inf")
    return torch.multinomial(F.softmax(l, dim=-1), 1).item()


@torch.no_grad()
def generate(model, tok, text, device, max_new=160, temp=0.7, top_k=40, rep=1.1, raw=False):
    model.eval()
    ids = tok.encode(text).ids if raw else [USER] + tok.encode(text).ids + [BOT]
    start = len(ids)
    for _ in range(max_new):
        nxt = penalized_sample(model, ids, device, temp, top_k, rep)
        if nxt == EOS:
            break
        ids.append(nxt)
    return tok.decode(ids[start:])


def stage_sft(args, device):
    dtype, scaler, amp = amp_setup(device)
    tok = load_tok(args.tok)
    ck = load_file(args.ckpt, device, CKPT_FMT)        # a pretrain OR an earlier sft checkpoint
    cfg = ck["cfg"]
    model = build_model(cfg, device, drop=0.05)
    model.load_state_dict(ck["state"])
    print("story sample:", generate(model, tok, "Once upon a time", device, raw=True, max_new=80), flush=True)

    pairs = [] if args.persona_only else load_chat_pairs()[:args.sft_pairs]
    for _ in range(args.persona):
        h, r = make_pair()
        pairs.append((noise(h), r))
    random.shuffle(pairs)
    qs = tok.encode_batch([q for q, _ in pairs])
    ans = tok.encode_batch([a for _, a in pairs])
    ex = []
    for q, a in zip(qs, ans):
        p = [USER] + q.ids + [BOT]
        t = a.ids + [EOS]
        ex.append(((p + t)[:cfg["block"] + 1], ([-100] * len(p) + t)[:cfg["block"] + 1]))
    val, ex = ex[:128], ex[128:]
    print(f"sft examples: {len(ex)}", flush=True)

    def batch(src, bs):
        rows = random.sample(src, bs)
        n = max(len(r[0]) for r in rows)
        X = torch.tensor([r[0] + [PAD] * (n - len(r[0])) for r in rows])
        Y = torch.tensor([r[1] + [-100] * (n - len(r[1])) for r in rows])
        return X[:, :-1].to(device), Y[:, 1:].to(device)

    opt = make_opt(model, args.sft_lr, device, wd=0.01)
    warm = 50
    model.train()
    t0 = time.time()
    for step in range(args.sft_steps):
        lr = args.sft_lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.sft_steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = 0.0
        for _ in range(args.accum):
            x, y = batch(ex, args.micro)
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                _, loss = model(x, y)
            loss = loss / args.accum
            (scaler.scale(loss) if scaler else loss).backward()
            tot += loss.item()
        opt_step(opt, scaler, model)
        if step % 50 == 0 or step == args.sft_steps - 1:
            model.eval()
            with torch.no_grad(), torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                vx, vy = batch(val, min(16, len(val)))
                _, vl = model(vx, vy)
            model.train()
            print(f"[sft] step {step}/{args.sft_steps}  train {tot:.3f}  val {vl.item():.3f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
    meta = dict(ck.get("meta", {}), sft_steps=args.sft_steps, sft_pairs=len(ex))
    out = {"format": CKPT_FMT, "version": 1, "stage": "sft", "cfg": cfg,
           "state": model.state_dict(), "meta": meta}
    atomic_save(out, args.out_ckpt)
    export_model(out, args.out_model, args.tok)
    print("\n--- samples ---")
    for q in ["hello", "who are you", "how do you think", "what is the capital of France?",
              "give me three tips for sleeping better", "what is photosynthesis", "i am sad"]:
        print(f"you> {q}\nVSLM-1> {generate(model, tok, q, device)}\n", flush=True)
    print(f"saved {args.out_ckpt} (to continue sft later) and {args.out_model} (to run). "
          f"Keep tok.json too if you plan to resume pretraining.")


DEFAULT_PROMPTS = ["hello", "who are you", "how do you think", "what is the capital of France?",
                   "what is photosynthesis", "give me three tips for sleeping better", "i am sad",
                   "tell me a joke", "what is 7 times 6"]


def stage_test(args, device):
    """Colab cell 3: load a .model and answer prompts (a default set, --prompts 'a||b', or --interactive)."""
    model, tok, m = load_model_file(args.model, device)
    print(f"loaded {args.model}: ~{count_unique(m['cfg'])/1e6:.0f}M unique params, layers looped "
          f"x{m['cfg']['loops']}, {m.get('meta', {}).get('tokens_seen', 0)/1e6:.0f}M tokens seen\n", flush=True)
    prompts = [p.strip() for p in args.prompts.split("||") if p.strip()] if args.prompts else DEFAULT_PROMPTS
    for q in prompts:
        print(f"you> {q}\nVSLM-1> {generate(model, tok, q, device, temp=args.temp)}\n", flush=True)
    if args.interactive:
        print("Interactive: type a prompt, empty line to stop.")
        while True:
            s = input("you> ").strip()
            if not s or s.lower() in ("quit", "exit"):
                break
            print("VSLM-1>", generate(model, tok, s, device, temp=args.temp), flush=True)


def stage_auto(args, device):
    """Colab cell 2: one command. Starts/resumes data prep + training, keeps everything important on
    --persist (Google Drive), then fine-tunes and writes vslm.model there when training is finished."""
    import shutil
    import subprocess
    import sys
    P = os.path.abspath(args.persist)
    if P.startswith("/content/drive/") and not os.path.isdir("/content/drive/MyDrive"):
        raise SystemExit("Google Drive is not mounted. Run drive.mount('/content/drive') first (Colab cell 1).")
    D = os.path.abspath(args.datadir)
    os.makedirs(P, exist_ok=True)
    os.makedirs(D, exist_ok=True)
    script = os.path.abspath(__file__)
    os.chdir(D)
    ckpt = os.path.join(P, "vslm.checkpoint")
    side = ckpt + ".json"
    for f in glob.glob("shard_*") + ["prep_done.txt", "shards.json", "prep.log"]:   # stale local data: re-prepare
        if os.path.exists(f):
            os.remove(f)

    resume = os.path.exists(ckpt)
    start_doc, start_shard, status = 0, 0, None
    if resume:
        if not os.path.exists(side):
            raise SystemExit(f"{ckpt} exists but {side} is missing, so the data position is unknown. "
                             f"Delete {ckpt} to start over.")
        sc = json.load(open(side))
        start_shard, start_doc = sc["data"]["shard"], sc["data"]["docs_at_shard_start"]
        if start_doc is None:
            raise SystemExit("checkpoint has no data position (docs_at_shard_start). Delete it to start over.")
        for f in ("tok.json", "val.npy"):
            if not os.path.exists(os.path.join(P, f)):
                raise SystemExit(f"{f} is missing in {P}; it must stay next to the checkpoint.")
            shutil.copy(os.path.join(P, f), f)
        seen = sc["meta"]["tokens_seen"]
        print(f"RESUMING from {ckpt}: {seen/1e6:.0f}M tokens seen, step {sc['data']['step']}", flush=True)
        if seen >= args.total_tokens * 0.999:
            print("Checkpoint already reached --total_tokens (raise it to train further). Going to fine-tune.", flush=True)
            status = "finished"
    else:
        print("NEW RUN (no checkpoint in the persist folder).", flush=True)
        for f in ("tok.json", "val.npy"):
            for path in (f, os.path.join(P, f)):
                if os.path.exists(path):
                    os.remove(path)

    if status is None:
        cmd = [sys.executable, script, "--stage", "prep", "--vocab", str(args.vocab),
               "--dataset", args.dataset, "--dataset_name", args.dataset_name,
               "--target_tokens", str(args.total_tokens * 1.05), "--shard_tokens", str(args.shard_tokens),
               "--val_tokens", str(args.val_tokens), "--tok_docs", str(args.tok_docs),
               "--start_doc", str(start_doc), "--start_shard", str(start_shard)]
        proc = subprocess.Popen(cmd, stdout=open("prep.log", "a"), stderr=subprocess.STDOUT)
        try:
            first = f"shard_{start_shard:04d}.done"
            while not os.path.exists(first):
                if proc.poll() is not None:
                    print(open("prep.log").read()[-3000:])
                    raise SystemExit("data prep failed, see the log above")
                time.sleep(10)
            for f in ("tok.json", "val.npy"):
                shutil.copy(f, os.path.join(P, f))
            a = argparse.Namespace(**vars(args))
            a.ckpt, a.resume, a.start_shard, a.tok = ckpt, resume, start_shard, "tok.json"
            status = stage_train(a, device)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
        if device == "cuda":
            torch.cuda.empty_cache()

    tok = os.path.join(P, "tok.json")
    if status == "stopped":
        print("Stopped. Run the training cell again to continue; nothing is lost.")
        return
    if status == "finished" and args.sft_when != "never" or status == "time" and args.sft_when == "always":
        s = argparse.Namespace(**vars(args))
        s.ckpt, s.tok = ckpt, tok
        s.out_ckpt, s.out_model = os.path.join(P, "vslm_sft.checkpoint"), os.path.join(P, "vslm.model")
        stage_sft(s, device)
        print(f"\nDONE. Test it with the test cell. Files in {P}: vslm.model, vslm.checkpoint (pretrain, to continue), "
              f"vslm_sft.checkpoint.")
    else:
        export_model(load_file(ckpt, "cpu", CKPT_FMT), os.path.join(P, "vslm_raw.model"), tok)
        print(f"\n{'Training finished' if status == 'finished' else 'Session time ran out'}. Everything is saved in "
              f"{P}. {'Raise --total_tokens and run this cell again to train further.' if status == 'finished' else 'Run this cell again to continue.'} "
              f"(vslm_raw.model is only the pretrained story model, not chat-tuned. Use --sft_when always to "
              f"get a chat-tuned vslm.model after every session.)")


def stage_selftest(args, device):
    """Offline test of train -> resume -> sft -> export -> run on a tiny model, no network. ~1 minute on CPU."""
    import shutil
    import tempfile
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    home, tmp = os.getcwd(), tempfile.mkdtemp(prefix="vslm_selftest_")
    os.chdir(tmp)
    try:
        random.seed(0)
        texts = []
        for _ in range(4000):
            h, r = make_pair()
            texts.append(h + " " + r)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(texts, trainers.BpeTrainer(
            vocab_size=1000, special_tokens=["<pad>", "<eos>", "<user>", "<bot>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        tok.save("tok.json")
        allt = np.concatenate([np.array(e.ids + [EOS], dtype=np.uint16) for e in tok.encode_batch(texts)])
        np.save("val.npy", allt[:8000])
        body = allt[8000:]
        shards = [body[i:i + 40000] for i in range(0, len(body), 40000) if len(body[i:i + 40000]) > 2000]
        for i, s in enumerate(shards):
            np.save(f"shard_{i:04d}.npy", s)
            open(f"shard_{i:04d}.done", "w").close()
        open("prep_done.txt", "w").write(str(len(shards)))
        print(f"selftest data: {len(allt)} tokens, {len(shards)} shards", flush=True)

        b = argparse.Namespace(**vars(args))
        b.size, b.vocab, b.block, b.loops = "tiny", tok.get_vocab_size(), 64, 2
        b.micro, b.accum, b.lr, b.save_every, b.bench, b.max_hours = 4, 2, 1e-3, 10, 0, 0
        b.total_tokens, b.ckpt, b.resume, b.start_shard, b.tok = 64 * 8 * 30, "t.checkpoint", False, 0, "tok.json"

        assert stage_train(b, device) == "finished"
        assert os.path.exists("t.checkpoint") and os.path.exists("t.checkpoint.json")
        try:
            stage_train(b, device)
            raise AssertionError("training overwrote an existing checkpoint without --resume")
        except SystemExit:
            print("ok: refuses to overwrite an existing checkpoint", flush=True)
        b.resume, b.total_tokens = True, 64 * 8 * 60
        assert stage_train(b, device) == "finished"
        ck = load_file("t.checkpoint", device, CKPT_FMT)
        assert ck["meta"]["steps"] == 60 and ck["data"]["step"] == 60, ck["meta"]
        print("ok: resume continued from step 30 to step 60", flush=True)
        del ck

        s = argparse.Namespace(**vars(b))
        s.ckpt, s.persona_only, s.sft_steps, s.sft_pairs, s.persona = "t.checkpoint", True, 10, 0, 400
        s.micro, s.accum, s.out_ckpt, s.out_model = 4, 1, "t_sft.checkpoint", "t.model"
        stage_sft(s, device)

        model, tk, m = load_model_file("t.model", device)
        assert m["cfg"]["loops"] == 2 and model.loops == 2
        out = generate(model, tk, "hello", device, max_new=20)
        assert isinstance(out, str)
        ref = build_model(m["cfg"], device)
        ref.load_state_dict(load_file("t_sft.checkpoint", device, CKPT_FMT)["state"])
        ref.eval()
        x = torch.tensor([[USER, 5, 6, 7, BOT]], device=device)
        with torch.no_grad():
            assert torch.allclose(model(x)[0], ref(x)[0], atol=0.3), ".model and .checkpoint disagree"
        print("ok: .model matches its .checkpoint; reply:", repr(out[:60]), flush=True)
        a = argparse.Namespace(**vars(args))
        a.file = "t.model"
        stage_info(a, device)
        print("SELFTEST PASSED", flush=True)
    finally:
        os.chdir(home)
        shutil.rmtree(tmp, ignore_errors=True)


def stage_export(args, device):
    ck = load_file(args.ckpt, device, CKPT_FMT)
    export_model(ck, args.out_model, args.tok)


def stage_info(args, device):
    if os.path.exists(args.file + ".json"):          # checkpoint sidecar: no need to load gigabytes
        print(f"{args.file} ({os.path.getsize(args.file)/1e6:.0f} MB) sidecar:", json.load(open(args.file + ".json")))
        return
    f = torch.load(args.file, map_location="cpu", weights_only=True)
    print("format :", f.get("format"), " version:", f.get("version"), " stage:", f.get("stage"))
    cfg = f.get("cfg", {})
    print("config :", cfg, f"(~{count_unique(cfg)/1e6:.0f}M unique params)" if cfg else "")
    print("meta   :", f.get("meta"))
    if "data" in f:
        print("data   :", f["data"])
    print("size   :", f"{os.path.getsize(args.file)/1e6:.0f} MB")


def stage_run(args, device):
    model, tok, m = load_model_file(args.model, device)
    print(f"VSLM-1 loaded from {args.model}: ~{count_unique(m['cfg'])/1e6:.0f}M unique params, "
          f"layers looped x{m['cfg']['loops']}, meta {m.get('meta')}")
    print("VSLM-1 online. Type quit to stop.")
    while True:
        s = input("you> ").strip()
        if s.lower() in ("quit", "exit"):
            break
        print("VSLM-1>", generate(model, tok, s, device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["auto", "prep", "train", "sft", "export", "test", "run", "info", "selftest"],
                    required=True)
    ap.add_argument("--persist", default="/content/drive/MyDrive/vslm",
                    help="auto: folder that survives (Google Drive): checkpoint, tokenizer, val.npy, .model")
    ap.add_argument("--datadir", default="/content/vslm_data", help="auto: local scratch for token shards")
    ap.add_argument("--sft_when", choices=["finished", "always", "never"], default="finished",
                    help="auto: fine-tune + write vslm.model when training finished / after every session / never")
    ap.add_argument("--persona_only", action="store_true", help="sft: skip the HuggingFace Q&A data (offline test)")
    ap.add_argument("--prompts", default="", help="test: prompts separated by ||")
    ap.add_argument("--interactive", action="store_true", help="test: then keep asking for prompts")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--tok", default="tok.json", help="tokenizer file (embedded into .model on export)")
    ap.add_argument("--out_ckpt", default="vslm_sft.checkpoint", help="sft: where the sft checkpoint goes")
    ap.add_argument("--out_model", default="vslm.model", help="sft/export: the .model file to write")
    ap.add_argument("--model", default="vslm.model", help="run: the .model file to chat with")
    ap.add_argument("--file", default="vslm.checkpoint", help="info: a .checkpoint or .model file")
    ap.add_argument("--size", choices=list(SIZES), default="250m")
    ap.add_argument("--loops", type=int, default=2, help="times the layers are reused (keep 2)")
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--block", type=int, default=512)
    # data
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--dataset_name", default="sample-10BT")
    ap.add_argument("--target_tokens", type=float, default=5.5e9, help="prep stops after this many tokens")
    ap.add_argument("--shard_tokens", type=int, default=50_000_000)
    ap.add_argument("--val_tokens", type=int, default=300_000)
    ap.add_argument("--tok_docs", type=int, default=60000)
    ap.add_argument("--max_ahead", type=int, default=6, help="prep waits when this many shards are unread")
    ap.add_argument("--start_doc", type=int, default=0, help="prep: resume the stream at this doc")
    ap.add_argument("--start_shard", type=int, default=0)
    # train
    ap.add_argument("--total_tokens", type=float, default=5.5e9, help="LR schedule length; set what you can afford")
    ap.add_argument("--micro", type=int, default=4, help="micro-batch (raise on A100/H100)")
    ap.add_argument("--accum", type=int, default=32, help="grad accumulation; tokens/step = micro*accum*block")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt", default="vslm.checkpoint", help="train: save path (and resume source); sft/export: input")
    ap.add_argument("--resume", action="store_true", help="continue training from --ckpt")
    ap.add_argument("--save_every", type=int, default=300)
    ap.add_argument("--max_hours", type=float, default=0)
    ap.add_argument("--bench", type=int, default=0, help="run N steps, print tokens/s, exit")
    # sft
    ap.add_argument("--sft_steps", type=int, default=2500)
    ap.add_argument("--sft_pairs", type=int, default=45000)
    ap.add_argument("--persona", type=int, default=12000)
    ap.add_argument("--sft_lr", type=float, default=4e-5)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    {"prep": lambda: stage_prep(args), "train": lambda: stage_train(args, device),
     "sft": lambda: stage_sft(args, device), "export": lambda: stage_export(args, device),
     "run": lambda: stage_run(args, device), "info": lambda: stage_info(args, device),
     "auto": lambda: stage_auto(args, device), "test": lambda: stage_test(args, device),
     "selftest": lambda: stage_selftest(args, device)}[args.stage]()


if __name__ == "__main__":
    main()
