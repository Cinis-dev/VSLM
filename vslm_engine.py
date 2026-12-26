"""
VSLM-1 engine  -  ~250M unique params, LOOPED (layers reused twice), streaming web-text training
------------------------------------------------------------------------------------------------
Stages:
  prep   : streams a web-text dataset (default FineWeb-Edu sample-10BT), trains a 32k BPE tokenizer,
           tokenizes into uint16 shards (shard_0000.npy, ...). Runs IN THE BACKGROUND next to train.
           The first shard is small (--first_shard_tokens) so training starts quickly; consumed shards
           are deleted by train, so the local disk stays small.
  train  : pretrains the looped transformer, single pass over the shards. Saves a resumable
           .checkpoint (model + optimizer + data position + tokenizer). Target length is either
           --steps N (total optimizer steps, resumable; raise N later to train further) or
           --total_tokens (steps derived from the token budget). LR = warmup, constant, then linear
           decay over the last 15% of the target steps. --sampleevery N --sampleprompt "..." prints a
           sample right after step 1 and then every N steps to show how training is going (plain text
           continuation in pretraining, chat answer during SFT). On CUDA it can use a larger
           micro-batch automatically (same tokens/step), falls back on out-of-memory, and --compile
           enables torch.compile when it works.
  sft    : fine-tunes on real Q&A whose answers are rewritten into VSLM-1 speech (rockyfy) + persona pairs.
  auto   : ONE command for Colab: prep in background + train/resume + sft + write .model; everything
           that must survive lives in --persist (default /content/vslm_state on the Colab disk). Safe to run again and again: it resumes.
  test   : loads a .model (or, with --test_ckpt, a checkpoint) and answers prompts (defaults, --prompts "a||b", or --interactive) with the
           sampling settings --temp --top_k --top_p --rep --max_new --samples.
  run    : chats with a .model in the terminal.
  export : turns a .checkpoint into a .model (the tokenizer is embedded in new checkpoints).
  info   : prints what is inside a .checkpoint or .model.
  selftest: offline tiny end-to-end test (train, resume, sft, export, sampling, cache). Prints SELFTEST PASSED.

File formats (both are torch files with a "format" header, loaded with weights_only=True):
  .checkpoint  full training state: fp32 weights + optimizer + data position + config (+ tokenizer). Used
               to CONTINUE training (--stage train --resume --ckpt X.checkpoint) or to export a .model.
               Big (about 3 GB at 250M). Written atomically. A small X.checkpoint.json sidecar next to it
               holds the step/config/data position, readable without loading gigabytes.
  .model       inference file: fp16 weights + config + the tokenizer embedded. About 0.5 GB. Run with
               --stage run --model X.model, --stage test, or the local `running engine/chat.py`.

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
import sys
import threading
import time
import traceback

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
CKPT_FMT, MODEL_FMT = "vslm-checkpoint", "vslm-model"

DEFAULT_PROMPTS = ["hello", "who are you", "how do you think", "what is the capital of France?",
                   "what is photosynthesis", "give me three tips for sleeping better", "i am sad",
                   "tell me a joke", "what is 7 times 6"]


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


TPP_MIN, TPP_MAX = 15.0, 22.0                     # allowed training tokens per (unique) parameter
BIG_DATASET_LIMIT = 8.5e9                         # sample-10BT holds ~10B tokens; ask for more -> sample-100BT


def count_params(cfg):
    """Unique trainable parameters (the tied embedding is counted once; the looped layers once)."""
    m = build_model(cfg, "cpu")
    n = sum(p.numel() for p in m.parameters())
    del m
    return n


def apply_token_budget(args, cfg):
    """--tokens_per_param X (clamped to 15..22): sets args.steps so that steps x tokens/step = X x parameters.
    Returns {params, tpp} for the checkpoint metadata, or None when the budget is not used."""
    want = float(getattr(args, "tokens_per_param", 0) or 0)
    if want <= 0:
        return None
    tpp = min(max(want, TPP_MIN), TPP_MAX)
    if tpp != want:
        print(f"NOTE: {want:g} tokens per parameter is outside {TPP_MIN:g}-{TPP_MAX:g}; using {tpp:g}.", flush=True)
    params = count_params(cfg)
    tps = args.micro * args.accum * cfg["block"]
    steps = max(1, math.ceil(params * tpp / tps))
    args.steps = steps
    print(f"TOKEN BUDGET: {params / 1e6:.0f}M parameters x {tpp:g} tokens/parameter = {params * tpp / 1e9:.2f}B tokens "
          f"= {steps} steps of {tps} tokens (this much data is downloaded and prepared)", flush=True)
    return dict(params=params, tpp=tpp)


def total_steps_of(args, block):
    """Total pretraining steps: --steps N if given (> 0), otherwise derived from --total_tokens."""
    if getattr(args, "steps", 0) and args.steps > 0:
        return int(args.steps)
    return max(1, int(args.total_tokens // (args.micro * args.accum * block)))


def is_sample_step(step, total_steps, sample_every):
    """True when a training sample should be printed: right after step 1, every sample_every steps, and at the end."""
    return sample_every > 0 and (step == 1 or step % sample_every == 0 or step == total_steps)


def next_sample_step(step, total_steps, sample_every):
    """Smallest step > step at which a training sample will be printed (None if no more samples)."""
    if sample_every <= 0 or step >= total_steps:
        return None
    cands = [total_steps]
    if step < 1:
        cands.append(1)
    nxt = (step // sample_every + 1) * sample_every
    if nxt > step:
        cands.append(nxt)
    return min(cands)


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


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def load_tok(path="tok.json"):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ----------------------------------------------------------------------------
# live visibility + faster checkpointing helpers (used by cell 2 / stage auto)
# ----------------------------------------------------------------------------
class _Tee:
    """Wraps stdout/stderr: everything still goes to the screen, and a copy is appended to a log file
    (on Drive in cell 2). Remembers when something was last printed so the heartbeat knows when it is quiet."""

    def __init__(self, stream, path=None):
        self._s, self._lock, self.last = stream, threading.Lock(), time.time()
        self._f = None
        if path:
            try:
                self._f = open(path, "a", encoding="utf-8", errors="replace", buffering=1)
            except OSError:
                self._f = None

    def write(self, s):
        with self._lock:
            n = self._s.write(s)
            if s:
                self.last = time.time()
            if self._f and s:
                try:
                    self._f.write(s.replace("\r", "\n") if "\r" in s else s)
                except (OSError, ValueError):
                    self._f = None
            return n

    def flush(self):
        try:
            self._s.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._s, name)


def vram_str():
    """e.g. 'VRAM 9.8/15.0 GiB reserved (7.1 in use, peak 9.2)' - or '' without a CUDA GPU."""
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return ""
        g = 2.0 ** 30
        total = torch.cuda.get_device_properties(0).total_memory / g
        return (f"VRAM {torch.cuda.memory_reserved() / g:.1f}/{total:.1f} GiB reserved "
                f"({torch.cuda.memory_allocated() / g:.1f} in use, peak {torch.cuda.max_memory_allocated() / g:.1f})")
    except Exception:
        return ""


def gpu_util():
    try:
        return int(torch.cuda.utilization())
    except Exception:
        return None


PEAK_TFLOPS = (("H100", 989.0), ("A100", 312.0), ("L4", 121.0), ("T4", 65.0))   # dense fp16/bf16 tensor cores


def flops_per_token(cfg):
    """Training FLOPs per token (fwd+bwd = 6 x matmul params, plus attention scores)."""
    d, L, loops, V, T = cfg["d"], cfg["layers"], cfg["loops"], cfg["vocab"], cfg["block"]
    return 6 * (12 * d * d * L * loops + V * d) + 12 * L * loops * T * d


def gpu_peak_tflops():
    try:
        name = torch.cuda.get_device_name(0)
    except Exception:
        return None, ""
    for key, val in PEAK_TFLOPS:
        if key in name:
            return val, name
    return None, name


class Heartbeat(threading.Thread):
    """Prints '[alive] <phase> ...' whenever nothing else was printed for a while, so a long silent phase
    (tokenizer, first shard, torch.compile, saving) never looks like a hang."""

    def __init__(self, tee, quiet=45.0, poll=5.0):
        super().__init__(daemon=True)
        self.tee, self.quiet, self.poll = tee, quiet, poll
        self.phase, self.t_phase = "starting", time.time()
        self._stop_evt = threading.Event()

    def set_phase(self, phase):
        self.phase, self.t_phase = phase, time.time()

    def run(self):
        while not self._stop_evt.wait(self.poll):
            if time.time() - self.tee.last >= self.quiet:
                extra = vram_str()
                print(f"[alive] {self.phase} - {(time.time() - self.t_phase) / 60:.1f} min in this phase"
                      f"{'  ' + extra if extra else ''}", flush=True)

    def stop(self):
        self._stop_evt.set()


_HB = {"hb": None}


def set_phase(phase):
    if _HB["hb"] is not None:
        _HB["hb"].set_phase(phase)


def install_visibility(log_path=None, quiet=45.0):
    """Tee stdout/stderr to a log file and start the heartbeat. Safe to call once per process."""
    if _HB["hb"] is not None:
        return _HB["hb"]
    out = _Tee(sys.stdout, log_path)
    sys.stdout = out
    sys.stderr = _Tee(sys.stderr, None)
    hb = Heartbeat(out, quiet)
    hb.start()
    _HB["hb"] = hb
    if log_path:
        print(f"[log] a copy of this output is saved to {log_path}", flush=True)
    return hb


class AsyncSaver:
    """Checkpoints are written to fast local disk first (seconds), then copied to the slow destination
    (Google Drive) by a background thread, so training is not blocked by Drive. The destination is replaced
    atomically, and the sidecar .json is only written after the copy succeeded."""

    def __init__(self, local_dir, force_async=False):
        self.local_dir, self.thread, self.error, self.force_async = local_dir, None, None, force_async

    def wait(self):
        if self.thread is not None:
            if self.thread.is_alive():
                print("waiting for the previous checkpoint copy to finish ...", flush=True)
            self.thread.join()
            self.thread = None
        if self.error:
            print(f"WARNING: the last checkpoint copy FAILED: {self.error}. The next save will try again.", flush=True)
            self.error = None
            return False
        return True

    @staticmethod
    def _same_fs(a, b):
        try:
            return os.stat(a).st_dev == os.stat(b).st_dev
        except OSError:
            return False

    def save(self, obj, path, sidecar_path, sidecar, label=""):
        self.wait()
        path = os.path.abspath(path)
        dest_dir = os.path.dirname(path) or "."
        t0 = time.time()
        if not self.force_async and self._same_fs(dest_dir, self.local_dir):
            atomic_save(obj, path)
            write_json(sidecar_path, sidecar)
            print(f"checkpoint saved {label}({os.path.getsize(path) / 2**30:.2f} GiB in {time.time() - t0:.0f}s): {path}",
                  flush=True)
            return
        os.makedirs(self.local_dir, exist_ok=True)
        local = os.path.join(self.local_dir, os.path.basename(path) + ".local")
        torch.save(obj, local)
        size = os.path.getsize(local)
        print(f"checkpoint written locally {label}({size / 2**30:.2f} GiB in {time.time() - t0:.0f}s); "
              f"copying to {dest_dir} in the background - training continues", flush=True)

        def work():
            import shutil
            t1, tmp = time.time(), path + ".tmp"
            try:
                shutil.copyfile(local, tmp)
                os.replace(tmp, path)
                write_json(sidecar_path, sidecar)
                print(f"checkpoint copied to {dest_dir} {label}({size / 2**30:.2f} GiB, copy took {time.time() - t1:.0f}s): {path}",
                      flush=True)
            except Exception as e:                      # keep the local copy so nothing is lost
                self.error = f"{type(e).__name__}: {e} (local copy kept at {local})"
                return
            finally:
                if os.path.exists(tmp):
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
            try:
                os.remove(local)
            except OSError:
                pass

        self.thread = threading.Thread(target=work, name="ckpt-copy")
        self.thread.start()


def load_file(path, device, fmt):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found")
    ck = torch.load(path, map_location=device, weights_only=True)
    got = ck.get("format") if isinstance(ck, dict) else type(ck).__name__
    if got != fmt:
        raise SystemExit(f"{path}: expected a '{fmt}' file but it is '{got}'")
    return ck


def export_model(ck, out, tok_path=None):
    """Write a chat-ready .model (fp16 weights + tokenizer) from a loaded .checkpoint dict."""
    tok_json = ck.get("tokenizer")
    if not tok_json:
        if tok_path and os.path.exists(tok_path):
            tok_json = read_text(tok_path)
        else:
            raise SystemExit("cannot export: the checkpoint has no embedded tokenizer and --tok was not found")
    obj = {"format": MODEL_FMT, "version": 1, "cfg": ck["cfg"], "tokenizer": tok_json,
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


def load_checkpoint_for_test(path, device, tok_path=None):
    """Load weights + tokenizer straight from a .checkpoint/.finished file (no .model needed)."""
    from tokenizers import Tokenizer
    ck = load_file(path, "cpu", CKPT_FMT)           # the optimizer state stays on the CPU
    tok_json = ck.get("tokenizer") or (read_text(tok_path) if tok_path and os.path.exists(tok_path) else None)
    if not tok_json:
        raise SystemExit(f"{path} has no embedded tokenizer and --tok was not found")
    model = build_model(ck["cfg"], device)
    st = {k: v.float() for k, v in ck["state"].items()}
    st["head.weight"] = st["tok.weight"]
    model.load_state_dict(st)
    model.eval()
    meta = dict(ck.get("meta", {}))
    meta.setdefault("stage", ck.get("stage"))
    return model, Tokenizer.from_str(tok_json), {"cfg": ck["cfg"], "meta": meta}


# ----------------------------------------------------------------------------
# PREP: stream -> tokenizer -> shards
# ----------------------------------------------------------------------------
def doc_batches(ds, n=256):
    buf = []
    for r in ds:
        buf.append(r["text"])
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def stage_prep(args):
    """Wrapper: if prep crashes it leaves prep_failed.txt so a waiting trainer does not hang."""
    if os.path.exists("prep_failed.txt"):
        os.remove("prep_failed.txt")
    try:
        _stage_prep(args)
    except BaseException:
        with open("prep_failed.txt", "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise


def _stage_prep(args):
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    def open_stream():
        kw = dict(split="train", streaming=True)
        if args.dataset_name and not args.data_files:
            kw["name"] = args.dataset_name
        if args.data_files:
            kw["data_files"] = args.data_files
        return load_dataset(args.dataset, **kw)

    if not os.path.exists("tok.json"):
        print("training tokenizer ...", flush=True)
        texts = []
        for i, r in enumerate(open_stream()):
            if i >= args.tok_docs:
                break
            texts.append(r["text"])
            if i and i % 2000 == 0:
                print(f"tokenizer data: {i}/{args.tok_docs} docs", flush=True)
        for _ in range(5000):              # persona / chat style text (no extra dataset download needed)
            h, r = make_pair()
            texts.append(noise(h) + " " + r)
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
    info = json.loads(read_text("shards.json")) if os.path.exists("shards.json") else {}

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
        raise SystemExit("val.npy missing: it must be copied next to the checkpoint before resuming prep")

    t0 = time.time()
    done_tokens = 0
    buf, bt = [], 0
    shard_doc0 = docs
    target = args.target_tokens
    first_limit = min(args.shard_tokens, int(getattr(args, "first_shard_tokens", args.shard_tokens) or args.shard_tokens))
    reached = False
    last_report = time.time()

    def write_shard():
        nonlocal shard, buf, bt, shard_doc0, done_tokens
        while len(glob.glob("shard_*.done")) >= args.max_ahead:   # do not run far ahead of train
            time.sleep(5)
        name = f"shard_{shard:04d}"
        np.save(name + ".tmp.npy", np.concatenate(buf))
        os.replace(name + ".tmp.npy", name + ".npy")
        info[str(shard)] = shard_doc0
        write_json("shards.json", info)
        open(name + ".done", "w").close()
        done_tokens += bt
        print(f"{name}: {bt/1e6:.1f}M tokens, docs {docs}, {done_tokens/1e6:.0f}M tok this run, "
              f"{done_tokens/max(time.time()-t0, 1e-9)/1e6:.2f}M tok/s", flush=True)
        shard += 1
        buf, bt = [], 0
        shard_doc0 = docs

    for texts in it:
        docs += len(texts)
        arrs = encode(texts)
        buf += arrs
        bt += sum(len(a) for a in arrs)
        limit = first_limit if shard == 0 else args.shard_tokens
        if bt >= limit:
            write_shard()
            if shard * args.shard_tokens >= target:
                reached = True
                break
            last_report = time.time()
        elif time.time() - last_report >= 10:
            print(f"shard_{shard:04d}: encoding {bt/1e6:.1f}M/{limit/1e6:.1f}M tokens ...", flush=True)
            last_report = time.time()
    if not reached and buf:
        write_shard()
    with open("prep_done.txt", "w", encoding="utf-8") as f:
        f.write(str(shard))
    print("prep finished, shards:", shard, flush=True)


# ----------------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------------
class Shards:
    """Resumable sequential reader over shard_XXXX.npy files (random chunk order inside a shard).
    Position = (shard, offset). It never advances past the last available shard: when no further
    shard is coming (prep finished / failed / stopped), ok becomes False and the position stays
    valid for a later resume."""

    def __init__(self, block, shard, offset, stop=None):
        self.block, self.shard, self.offset, self.stop = block, shard, offset, stop
        self.a = self.perm = None
        self.ok = self._load(shard)

    def _wait_ready(self, shard):
        name = f"shard_{shard:04d}"
        while not os.path.exists(name + ".done"):
            if self.stop is not None and self.stop["flag"]:
                return False
            if os.path.exists("prep_failed.txt"):
                print("data prep failed, training stops here:\n" + read_text("prep_failed.txt")[-2000:], flush=True)
                return False
            if os.path.exists("prep_done.txt") and shard >= int(read_text("prep_done.txt").strip() or 0):
                return False
            msg = f"waiting for {name} (data prep is still encoding shards) ..."
            if os.path.exists("prep.log"):
                lines = [l for l in read_text("prep.log").splitlines() if l.strip()]
                if lines:
                    msg += f"\n  [prep] {lines[-1]}"
            print(msg, flush=True)
            time.sleep(5)
        return True

    def _load(self, shard):
        if not self._wait_ready(shard):
            return False
        self.a = np.load(f"shard_{shard:04d}.npy")
        n = (len(self.a) - 1) // self.block
        self.perm = np.random.RandomState(shard).permutation(n)
        return True

    def _advance(self):
        nxt = self.shard + 1
        if not self._wait_ready(nxt):
            return False
        for ext in (".npy", ".done"):          # consumed shard: free the local disk
            p = f"shard_{self.shard:04d}{ext}"
            if os.path.exists(p):
                os.remove(p)
        self.shard, self.offset = nxt, 0
        return self._load(nxt)

    def next(self, bs):
        while self.offset + bs > len(self.perm):   # do not cross shard boundaries inside one batch
            if not self._advance():
                self.ok = False
                return None
        rows = []
        for _ in range(bs):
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
    ck, ck_meta = None, {}
    if args.resume:
        ck = load_file(getattr(args, "resume_from", None) or args.ckpt, device, CKPT_FMT)
        if ck.get("stage") != "pretrain":
            raise SystemExit(f"{args.ckpt} is a '{ck.get('stage')}' checkpoint, not a pretrain one")
        cfg = ck["cfg"]                      # the checkpoint decides the architecture
        ck_meta = ck.get("meta", {})
        args.block = cfg["block"]
    else:
        if os.path.exists(args.ckpt):
            raise SystemExit(f"{args.ckpt} already exists. Use --resume to continue it, or pick another --ckpt.")
        cfg = dict(SIZES[args.size], vocab=args.vocab, block=args.block, loops=args.loops)
    model = build_model(cfg, device)
    opt = make_opt(model, args.lr, device)
    # Bigger micro-batches use the GPU better without changing tokens/step (same step/LR/data semantics).
    # If the larger batch does not fit, the training loop catches CUDA OOM and halves it back automatically.
    if device == "cuda" and args.micro == 4 and args.accum >= 8 and args.accum % 2 == 0:
        try:
            free_mem, _ = torch.cuda.mem_get_info()
            if free_mem > 11 * 2**30:
                print(f"auto batch: micro {args.micro} x accum {args.accum} -> micro 8 x accum {args.accum // 2} "
                      f"(same tokens/step)", flush=True)
                args.micro, args.accum = 8, args.accum // 2
        except Exception:
            pass
    state = dict(step=0, shard=args.start_shard, offset=0)
    if ck:
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        state = ck["data"]
        print(f"resumed from {getattr(args, 'resume_from', None) or args.ckpt}: step {state['step']}, shard {state['shard']}, "
              f"offset {state['offset']}, {ck_meta.get('tokens_seen', 0)/1e6:.1f}M tokens seen", flush=True)
        del ck
    tps = args.micro * args.accum * cfg["block"]
    total_steps = total_steps_of(args, cfg["block"])
    total_tokens = total_steps * tps
    # keep the original warmup length when STEPS is raised later, so the LR does not re-warm
    warm = int(ck_meta.get("warmup_steps", min(500, max(1, total_steps // 10))))
    decay_start = int(total_steps * 0.85)
    save_every = max(1, int(args.save_every))
    tok_text = read_text(args.tok) if args.tok and os.path.exists(args.tok) else None
    sample_every = max(0, int(getattr(args, "sampleevery", 0) or 0))
    sample_prompt = (getattr(args, "sampleprompt", "") or "").strip() or "Once upon a time"
    tok_s = None
    if sample_every:
        if tok_text:
            from tokenizers import Tokenizer
            tok_s = Tokenizer.from_str(tok_text)
        else:
            print(f"WARNING: --sampleevery is set but tokenizer {args.tok!r} was not found, so samples are off "
                  f"(use --tok tok.json)", flush=True)
            sample_every = 0
    print(f"size={args.size} unique params ~{count_unique(cfg)/1e6:.0f}M (actual "
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M), loops x{cfg['loops']}, "
          f"block {cfg['block']}, dtype {dtype}, tokens/step {tps}", flush=True)
    print(f"total steps {total_steps} ({total_tokens/1e9:.2f}B tokens), already at step {state['step']}, "
          f"warmup {warm}, checkpoint every {save_every} steps", flush=True)
    if sample_every:
        print(f"text samples: right after step 1, then every {sample_every} steps (and at the last step); "
              f"prompt {sample_prompt!r} -> continuation (max {max(1, min(int(args.max_new), 80))} new tokens)",
              flush=True)

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        if s < decay_start:
            return args.lr
        p = (s - decay_start) / max(1, total_steps - decay_start)
        return args.lr * (1 - 0.9 * min(1.0, p))

    val = np.load("val.npy")
    stop = {"flag": False}                    # Ctrl-C / kill / Colab stop => save a checkpoint and exit
    reader = Shards(cfg["block"], state["shard"], state["offset"], stop)
    info_path = "shards.json"
    t0, t_log, tok_log, tok_total = time.time(), time.time(), 0, 0
    saved_pos = None
    saver = AsyncSaver(os.getcwd())             # fast local write, then a background copy to Drive
    model.train()
    step = int(state["step"])

    final = getattr(args, "final_ckpt", None)       # cell 2: autosaves go to --ckpt, the end state to --final_ckpt

    def save(final_path=None):
        nonlocal saved_pos
        info = json.loads(read_text(info_path)) if os.path.exists(info_path) else {}
        data = dict(step=step, shard=reader.shard, offset=reader.offset,
                    docs_at_shard_start=info.get(str(reader.shard)))
        meta = dict(steps=step, tokens_seen=step * tps, total_steps_plan=total_steps,
                    total_tokens_plan=total_tokens, warmup_steps=warm, size=ck_meta.get("size", args.size),
                    stage="pretrain", name=args.run_name or ck_meta.get("name") or "vslm",
                    dataset_name=ck_meta.get("dataset_name") or getattr(args, "dataset_name", None),
                    **{k: v for k, v in (getattr(args, "token_plan", None) or {}).items()
                       if k in ("params", "tpp")},
                    saved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))   # shown in the run list
        obj = {"format": CKPT_FMT, "version": 1, "stage": "pretrain", "cfg": cfg,
               "state": model.state_dict(), "opt": opt.state_dict(), "data": data, "meta": meta}
        if tok_text:
            obj["tokenizer"] = tok_text
        target = final_path or args.ckpt
        print(f"\n=== {'FINAL ' if final_path else ''}CHECKPOINT at step {step} (shard {reader.shard}, "
              f"offset {reader.offset}) -> {target} ===", flush=True)
        set_phase(f"saving checkpoint at step {step}")
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        saver.save(obj, target, target + ".json", dict(stage="pretrain", cfg=cfg, data=data, meta=meta),
                   label=f"step {step} ")
        set_phase("training")
        saved_pos = (step, reader.shard, reader.offset)

    # Optional torch.compile: warm up once with the exact training shapes; any problem -> eager mode.
    net = model
    if getattr(args, "compile", False) and device == "cuda" and hasattr(torch, "compile"):
        tc = time.time()
        set_phase("torch.compile warm-up (first compile can take several minutes on Colab)")
        print("torch.compile: compiling the model for this GPU. The first time this can take SEVERAL MINUTES "
              "on Colab (only 2 CPU cores); '[alive]' lines will keep appearing. Turn COMPILE off in cell 2 to skip it.",
              flush=True)
        try:
            cand = torch.compile(model)
            wx = torch.zeros(args.micro, cfg["block"], dtype=torch.long, device=device)
            wy = torch.zeros_like(wx)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                _, wl = cand(wx, wy)
            wl.backward()
            opt.zero_grad(set_to_none=True)
            del wx, wy, wl
            net = cand
            print(f"torch.compile ready in {time.time() - tc:.0f}s", flush=True)
        except Exception as e:
            opt.zero_grad(set_to_none=True)
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"WARNING: torch.compile failed ({type(e).__name__}: {e}); continuing without it", flush=True)
            net = model

    def log_line(step_no, loss_val, rate, now):
        eta_min = (total_steps - step_no) * tps / max(rate, 1) / 60
        eta_s = f"{eta_min / 60:.1f}h" if eta_min >= 90 else f"{eta_min:.1f}m"
        msg = (f"step {step_no}/{total_steps}  loss {loss_val:.3f}  lr {lr_at(step_no):.2e}  "
               f"{rate:.0f} tok/s  elapsed {(now - t0) / 60:.1f}m  eta {eta_s}")
        if device == "cuda":
            tf = rate * fpt / 1e12
            msg += f"  {tf:.1f} TFLOPs"
            if peak:
                msg += f" ({100 * tf / peak:.0f}% of {gname} peak)"
            u = gpu_util()
            if u is not None:
                msg += f"  GPU {u}%"
            v = vram_str()
            if v:
                msg += f"\n    {v}"
        print(msg, flush=True)
        notes = []
        if sample_every:
            ns = next_sample_step(step_no, total_steps, sample_every)
            if ns is not None:
                notes.append(f"next sample at step {ns} (~{max(0.0, (ns - step_no) * tps / max(rate, 1) / 60):.1f} min)")
        nc = min(total_steps, (step_no // save_every + 1) * save_every)
        notes.append(f"next checkpoint at step {nc} (~{max(0.0, (nc - step_no) * tps / max(rate, 1) / 60):.1f} min)")
        print("    " + "  |  ".join(notes), flush=True)

    fpt = flops_per_token(cfg)
    peak, gname = gpu_peak_tflops() if device == "cuda" else (None, "")
    if device == "cuda":
        print(f"GPU: {gname}; model needs ~{fpt * tps / 1e12:.0f} TFLOP per step, so at the GPU's usable speed "
              f"expect roughly {fpt * tps / 1e12 / max(0.3 * (peak or 20), 1):.0f}+ s per step.", flush=True)
        print(f"checkpoint every {save_every} steps, written to {args.ckpt}", flush=True)
    set_phase("waiting for the first training step")
    old = {}
    stop_sigs = [signal.SIGINT, getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)]
    try:
        for sig in [s for s in stop_sigs if s is not None]:
            old[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *a: stop.__setitem__("flag", True))
    except ValueError:                          # not the main thread
        old = {}

    reason = "finished"
    final_saved = False
    try:
        while step < total_steps and not stop["flag"]:
            while True:                         # retry this step with a smaller micro-batch after CUDA OOM
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                loss_sum, got = torch.zeros((), device=device), 0
                try:
                    for _ in range(args.accum):
                        b = reader.next(args.micro)
                        if b is None:
                            break
                        x, y = b[0].to(device), b[1].to(device)
                        with torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                            _, loss = net(x, y)
                        loss = loss / args.accum
                        (scaler.scale(loss) if scaler else loss).backward()
                        loss_sum += loss.detach()
                        got += 1
                    break
                except RuntimeError as e:
                    is_oom = device == "cuda" and (
                        isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(e).lower())
                    if not is_oom or args.micro <= 1:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if net is not model:
                        net = model
                        print("torch.compile disabled after the out-of-memory error; continuing in eager mode", flush=True)
                    new_micro = max(1, args.micro // 2)
                    new_accum = max(1, int(round(tps / (new_micro * cfg["block"]))))
                    print(f"WARNING: GPU out of memory -> retrying step {step + 1} with micro {new_micro} x accum {new_accum} "
                          f"(same tokens/step)", flush=True)
                    args.micro, args.accum = new_micro, new_accum
            if got == 0:
                reason = "stopped" if stop["flag"] else "no_data"
                opt.zero_grad(set_to_none=True)
                break
            if got < args.accum:                # data ended mid-batch: rebalance the gradient
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(args.accum / got)
            opt_step(opt, scaler, model)
            step += 1
            step_tokens = got * args.micro * cfg["block"]
            tok_log += step_tokens
            tok_total += step_tokens
            now = time.time()
            if step == 1:
                set_phase("training")
            if now - t_log >= 25 or step == 1 or step % 10 == 0 or step == total_steps:
                rate = tok_log / max(now - t_log, 1e-9)
                log_line(step, (loss_sum * args.accum / got).item(), rate, now)
                t_log, tok_log = now, 0
            if args.bench and step >= args.bench:
                rate = tok_total / max(now - t0, 1e-9)
                print(f"BENCH: {rate:.0f} tokens/s on this device. {total_steps} steps = {total_tokens/1e9:.2f}B tokens "
                      f"would take {total_tokens / max(rate, 1) / 3600:.1f} hours.", flush=True)
                return "bench"
            if sample_every and is_sample_step(step, total_steps, sample_every):
                try:
                    training_sample(model, tok_s, sample_prompt, device, args, raw=True, step=step, total=total_steps)
                except Exception as e:          # a diagnostic sample must never kill a long training run
                    print(f"WARNING: training sample failed ({type(e).__name__}: {e}); training continues", flush=True)
                    if device == "cuda":
                        torch.cuda.empty_cache()
            if step % 500 == 0 or step == total_steps:
                print(f"step {step}  VAL loss {evaluate(model, val, cfg['block'], args.micro, device, dtype, amp):.3f}",
                      flush=True)
            if step % save_every == 0 or (step == total_steps and not final):
                save()
            if args.max_hours and (time.time() - t0) > args.max_hours * 3600:
                print(f"max_hours ({args.max_hours}) reached, saving and stopping (run again to resume)", flush=True)
                reason = "time"
                break
            if got < args.accum:
                reason = "finished" if step >= total_steps else "no_data"
                break
        else:
            if stop["flag"] and step < total_steps:
                reason = "stopped"
        if final:
            save(final)                             # finished / stopped / time limit: the end state -> .finished
            final_saved = True
        elif saved_pos != (step, reader.shard, reader.offset):
            save()
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)
        if not saver.wait():
            final_saved = False
            print("WARNING: the final checkpoint may not be fully copied. Check the message above before closing Colab.",
                  flush=True)
    if final and final_saved:                       # the mid-training autosave is obsolete now
        keep = {os.path.abspath(final), os.path.abspath(final) + ".json"}
        for f in (args.ckpt, args.ckpt + ".json"):
            if os.path.exists(f) and os.path.abspath(f) not in keep:
                try:
                    os.remove(f)
                except OSError:
                    pass
        try:
            os.rmdir(os.path.dirname(os.path.abspath(args.ckpt)))     # the autosave folder, if now empty
        except OSError:
            pass

    if reason == "finished":
        print(f"training finished at step {step}/{total_steps}. Checkpoint saved to {final or args.ckpt}", flush=True)
    elif reason == "stopped":
        print(f"stopped by signal at step {step}/{total_steps}. Checkpoint saved to {final or args.ckpt}; run again to continue.",
              flush=True)
    elif reason == "time":
        print(f"stopped after {args.max_hours}h at step {step}/{total_steps}. Checkpoint saved to {final or args.ckpt}; "
              f"run again to continue.", flush=True)
    elif reason == "no_data":
        print(f"WARNING: data ran out at step {step}/{total_steps}. Checkpoint saved; run again to continue "
              f"(prep will make more shards). If this repeats, the dataset has fewer tokens than the plan: use "
              f"--dataset_name sample-100BT for a NEW run.", flush=True)
    return reason


# ----------------------------------------------------------------------------
# sampling + chat
# ----------------------------------------------------------------------------
def pick_next(logits, ids, temp=0.7, top_k=40, top_p=0.95, rep=1.1, ban=(PAD,)):
    """Sample one token id from logits: repetition penalty, banned ids, temperature, top-k, top-p.
    temp <= 0 means greedy. top_k <= 0 disables top-k; top_p >= 1 (or <= 0) disables nucleus sampling."""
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
        keep = (torch.cumsum(sp, dim=-1) - sp) < top_p       # smallest token set with mass >= top_p
        l[si[~keep]] = -float("inf")
    return int(torch.multinomial(F.softmax(l, dim=-1), 1).item())


@torch.no_grad()
def generate(model, tok, text, device, max_new=160, temp=0.7, top_k=40, top_p=0.95, rep=1.1, raw=False,
             autocast_dtype=None):
    """Generate a reply using a preallocated KV cache (fast on CPU too).
    raw=True continues the prompt as plain text (story mode); otherwise uses <user> ... <bot> chat format.
    autocast_dtype (e.g. torch.float16 on a T4) runs the model under autocast with a matching KV cache,
    which makes training samples much faster on GPU."""
    model.eval()
    q = tok.encode(text).ids
    block = model.block
    if raw:
        ids = q[-block:]
        ban = (PAD,)
    else:
        if len(q) > block - 1:
            q = q[-(block - 1):]
        ids = [USER] + q + [BOT]
        ban = (PAD, USER, BOT)
    w = next(model.parameters())
    cache = model.make_cache(1, device=w.device, dtype=autocast_dtype or w.dtype)
    ac_dev = "cuda" if device == "cuda" else "cpu"
    ac_dtype = autocast_dtype or torch.bfloat16

    def forward(ids_in, pos):
        with torch.autocast(device_type=ac_dev, dtype=ac_dtype, enabled=autocast_dtype is not None):
            logits, _ = model(torch.tensor([ids_in], device=device), cache=cache, pos_offset=pos)
        return logits[0, -1].float()

    cur = forward(ids, 0)
    out = []
    for _ in range(max(0, int(max_new))):
        nxt = pick_next(cur, ids, temp=temp, top_k=top_k, top_p=top_p, rep=rep, ban=ban)
        if nxt == EOS:
            break
        out.append(nxt)
        ids.append(nxt)
        pos = len(ids) - 1                 # position slot of the token we just appended
        if pos >= block:                   # context window is full
            break
        cur = forward([nxt], pos)
    return tok.decode(out)


@torch.no_grad()
def training_sample(model, tok, prompt, device, args, raw=True, step=None, total=None, tag="train"):
    """Print one prompt -> completion sample while training. Diagnostic only: restores the model's
    train/eval mode and the RNG state afterwards, so it does not disturb the training run."""
    prompt = (prompt or "").strip() or ("Once upon a time" if raw else "hello")
    if raw and not tok.encode(prompt).ids:      # e.g. empty prompt after tokenization
        prompt = "Once upon a time"
    n_new = max(1, min(int(getattr(args, "max_new", 80) or 80), 80))
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device == "cuda" and torch.cuda.is_available() else None
    was_training = model.training
    model.eval()
    ts = time.time()
    dtype, _, amp = amp_setup(device)
    try:
        out = generate(model, tok, prompt, device, max_new=n_new, temp=args.temp, top_k=args.top_k,
                       top_p=args.top_p, rep=args.rep, raw=raw, autocast_dtype=dtype if amp else None)
    finally:
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    out = out.strip()
    where = f"step {step}/{total}" if step is not None else "now"
    settings = (f"temp {args.temp}, top_k {args.top_k}, top_p {args.top_p}, rep {args.rep}, "
                f"max_new {n_new}, {time.time() - ts:.1f}s")
    if raw:
        print(f"\n===== TRAINING SAMPLE  [{tag} {where}]  ({settings}) =====\n"
              f"prompt: {prompt}\nsample: {out}\n"
              f"===============================================================", flush=True)
    else:
        print(f"\n===== CHAT SAMPLE  [{tag} {where}]  ({settings}) =====\n"
              f"you> {prompt}\nVSLM-1> {out}\n"
              f"==========================================", flush=True)
    return out


# ----------------------------------------------------------------------------
# SFT
# ----------------------------------------------------------------------------
def stage_sft(args, device):
    dtype, scaler, amp = amp_setup(device)
    tok = load_tok(args.tok)
    tok_text = read_text(args.tok)
    ck = load_file(args.ckpt, device, CKPT_FMT)        # a pretrain OR an earlier sft checkpoint
    ck_meta = ck.get("meta", {})
    cfg = ck["cfg"]
    model = build_model(cfg, device, drop=0.05)
    model.load_state_dict(ck["state"])
    del ck
    print("story sample:", generate(model, tok, "Once upon a time", device, raw=True, max_new=80), flush=True)
    model.train()
    sample_every = max(0, int(getattr(args, "sampleevery", 0) or 0))
    sample_prompt = (getattr(args, "sampleprompt", "") or "").strip() or "Once upon a time"
    set_phase("chat fine-tuning (SFT)")
    if sample_every:
        print(f"chat samples: right after SFT step 1, then every {sample_every} SFT steps (and at the last step); "
              f"prompt {sample_prompt!r} -> VSLM-1 answer (max {max(1, min(int(args.max_new), 80))} new tokens)",
              flush=True)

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
        ex.append((list((p + t)[:cfg["block"] + 1]), list(([-100] * len(p) + t)[:cfg["block"] + 1])))
    if len(ex) < 2:
        raise SystemExit(f"not enough SFT examples ({len(ex)}); raise --persona/--sft_pairs")
    n_val = min(128, max(1, len(ex) // 5))
    val, ex = ex[:n_val], ex[n_val:]
    print(f"sft examples: {len(ex)} (validation: {len(val)})", flush=True)

    def batch(src, bs):
        rows = random.sample(src, min(bs, len(src)))
        n = max(len(r[0]) for r in rows)
        X = torch.tensor([r[0] + [PAD] * (n - len(r[0])) for r in rows])
        Y = torch.tensor([r[1] + [-100] * (n - len(r[1])) for r in rows])
        return X[:, :-1].to(device), Y[:, 1:].to(device)

    opt = make_opt(model, args.sft_lr, device, wd=0.01)
    warm = max(1, min(50, args.sft_steps // 10))
    model.train()
    t0 = time.time()
    for step in range(args.sft_steps):
        lr = args.sft_lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, args.sft_steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = torch.zeros((), device=device)
        for _ in range(args.accum):
            x, y = batch(ex, args.micro)
            with torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                _, loss = model(x, y)
            loss = loss / args.accum
            (scaler.scale(loss) if scaler else loss).backward()
            tot += loss.detach()
        opt_step(opt, scaler, model)
        if step % 50 == 0 or step == args.sft_steps - 1 or step == 0:
            model.eval()
            with torch.no_grad(), torch.autocast(device_type="cuda" if amp else "cpu", dtype=dtype or torch.bfloat16, enabled=amp):
                vx, vy = batch(val, min(16, len(val)))
                _, vl = model(vx, vy)
            model.train()
            print(f"[sft] step {step + 1}/{args.sft_steps}  train {tot.item() * args.accum:.3f}  val {vl.item():.3f}  "
                  f"{time.time()-t0:.0f}s  {vram_str()}", flush=True)
        if sample_every and (step == 0 or (step + 1) % sample_every == 0 or step == args.sft_steps - 1):
            try:
                training_sample(model, tok, sample_prompt, device, args, raw=False,
                                step=step + 1, total=args.sft_steps, tag="sft")
            except Exception as e:
                print(f"WARNING: chat sample failed ({type(e).__name__}: {e}); fine-tuning continues", flush=True)
                if device == "cuda":
                    torch.cuda.empty_cache()
    meta = dict(ck_meta, stage="sft", sft_steps=args.sft_steps, sft_pairs=len(ex))
    out = {"format": CKPT_FMT, "version": 1, "stage": "sft", "cfg": cfg,
           "state": model.state_dict(), "tokenizer": tok_text, "meta": meta}
    atomic_save(out, args.out_ckpt)
    export_model(out, args.out_model)
    print("\n--- samples ---")
    for q in ["hello", "who are you", "how do you think", "what is the capital of France?",
              "give me three tips for sleeping better", "what is photosynthesis", "i am sad"]:
        print(f"you> {q}\nVSLM-1> {generate(model, tok, q, device, max_new=args.max_new, temp=args.temp, top_k=args.top_k, top_p=args.top_p, rep=args.rep)}\n", flush=True)
    print(f"saved {args.out_ckpt} and {args.out_model} (ready to run).", flush=True)


# ----------------------------------------------------------------------------
# TEST / RUN / EXPORT / INFO
# ----------------------------------------------------------------------------
def stage_test(args, device):
    """Cell 3: load a .model and answer prompts (default set, --prompts 'a||b', or --interactive)."""
    src = args.model
    if not (src and os.path.exists(src)) and getattr(args, "test_ckpt", None):
        src = args.test_ckpt                    # no .model yet: test straight from a checkpoint
        model, tok, m = load_checkpoint_for_test(src, device, args.tok)
    elif not os.path.exists(args.model):
        raise SystemExit(f"{args.model} not found. Finish training first, or make a .model from a checkpoint.")
    else:
        model, tok, m = load_model_file(args.model, device)
    meta = m.get("meta", {})
    kind = "chat-tuned (SFT)" if meta.get("stage") == "sft" or meta.get("sft_steps") else "raw pretrained"
    print(f"loaded {src}: ~{count_unique(m['cfg'])/1e6:.0f}M unique params, layers looped x{m['cfg']['loops']}, "
          f"{meta.get('tokens_seen', 0)/1e6:.1f}M tokens seen, {kind}", flush=True)
    print(f"sampling: temperature={args.temp}  top_k={args.top_k}  top_p={args.top_p}  "
          f"repeat_penalty={args.rep}  max_new={args.max_new}  samples_per_prompt={args.samples}  seed={args.seed}\n",
          flush=True)
    prompts = [p.strip() for p in args.prompts.split("||") if p.strip()] if args.prompts else DEFAULT_PROMPTS
    samples = max(1, int(args.samples))
    kw = dict(max_new=args.max_new, temp=args.temp, top_k=args.top_k, top_p=args.top_p, rep=args.rep)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    for q in prompts:
        print(f"you> {q}")
        for k in range(samples):
            t0 = time.time()
            out = generate(model, tok, q, device, **kw)
            tag = f" (sample {k + 1}/{samples})" if samples > 1 else ""
            print(f"VSLM-1>{tag} {out}    [{time.time() - t0:.1f}s]", flush=True)
        print(flush=True)
    if args.interactive:
        print("Interactive mode: type a prompt and press Enter. Empty line or /exit to stop.")
        while True:
            try:
                s = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not s or s.lower() in ("quit", "exit", "/exit", "/quit"):
                break
            print("VSLM-1>", generate(model, tok, s, device, **kw), flush=True)


def stage_run(args, device):
    model, tok, m = load_model_file(args.model, device)
    print(f"VSLM-1 loaded from {args.model}: ~{count_unique(m['cfg'])/1e6:.0f}M unique params, "
          f"layers looped x{m['cfg']['loops']}, meta {m.get('meta')}")
    print("VSLM-1 online. Commands: /temp X  /top_k N  /top_p X  /rep X  /max N  /exit")
    temp, top_k, top_p, rep, max_new = args.temp, args.top_k, args.top_p, args.rep, args.max_new
    while True:
        try:
            s = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not s:
            continue
        if s.lower() in ("quit", "exit", "/exit", "/quit"):
            break
        parts = s.split()
        cmd = parts[0].lower()
        if cmd in ("/temp", "/top_k", "/top_p", "/rep", "/max") and len(parts) == 2:
            try:
                v = float(parts[1]) if cmd in ("/temp", "/top_p", "/rep") else int(parts[1])
            except ValueError:
                print("bad value")
                continue
            if cmd == "/temp": temp = v
            elif cmd == "/top_k": top_k = v
            elif cmd == "/top_p": top_p = v
            elif cmd == "/rep": rep = v
            else: max_new = v
            print(f"sampling: temperature={temp}  top_k={top_k}  top_p={top_p}  repeat_penalty={rep}  max_new={max_new}")
            continue
        print("VSLM-1>", generate(model, tok, s, device, max_new=max_new, temp=temp, top_k=top_k, top_p=top_p, rep=rep),
              flush=True)


def stage_export(args, device):
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found")
    print(f"loading {args.ckpt} ({os.path.getsize(args.ckpt)/1e6:.0f} MB) ...", flush=True)
    ck = load_file(args.ckpt, "cpu", CKPT_FMT)
    export_model(ck, args.out_model, args.tok)


def stage_info(args, device):
    if not os.path.exists(args.file):
        raise SystemExit(f"{args.file} not found")
    if os.path.exists(args.file + ".json"):          # checkpoint sidecar: no need to load gigabytes
        print(f"{args.file} ({os.path.getsize(args.file)/1e6:.0f} MB) sidecar:")
        print(json.dumps(json.loads(read_text(args.file + ".json")), indent=2))
        return
    f = torch.load(args.file, map_location="cpu", weights_only=True)
    print("format :", f.get("format"), " version:", f.get("version"), " stage:", f.get("stage"))
    cfg = f.get("cfg", {})
    print("config :", cfg, f"(~{count_unique(cfg)/1e6:.0f}M unique params)" if cfg else "")
    print("meta   :", f.get("meta"))
    print("tokenizer embedded:", "tokenizer" in f)
    if "data" in f:
        print("data   :", f["data"])
    print("size   :", f"{os.path.getsize(args.file)/1e6:.0f} MB")


# ----------------------------------------------------------------------------
# AUTO (Colab cell 2)
# ----------------------------------------------------------------------------
def _print_done(P):
    print(f"\nDONE. Files in {P}:\n"
          f"  vslm.model            chat-ready, fp16, tokenizer inside  <- download this one\n"
          f"  vslm.finished         pretraining state (resumable; raise STEPS to train further)\n"
          f"  vslm_sft.finished     fine-tuned state\n"
          f"  tok.json, val.npy     tokenizer + validation data (needed to resume pretraining)\n"
          f"Next: test it with cell 3, or download vslm.model and chat locally with `running engine`.", flush=True)


def pick_resume(paths):
    """Of the given checkpoint paths that exist, return (path, step) for the one furthest along (by its
    .json sidecar). Ties go to the earlier path in the list. None if none exist."""
    best = None
    for p in paths:
        if not os.path.exists(p):
            continue
        try:
            st = int(json.loads(read_text(p + ".json"))["data"]["step"])
        except (OSError, ValueError, KeyError):
            raise SystemExit(f"{p} exists but {p}.json is missing or unreadable, so the data position is unknown. "
                             f"Run cell 4 to reset and start over.")
        if best is None or st > best[1]:
            best = (p, st)
    return best


class PrepRelay(threading.Thread):
    """Shows the background data-prep's newest progress line in the cell output, every `interval` seconds
    (only when it changed). Without this, prep progress is invisible while training is running."""

    def __init__(self, path, interval=7.0):
        super().__init__(daemon=True)
        self.path, self.interval, self._evt, self._last = path, interval, threading.Event(), None
        self._t = 0.0

    def run(self):
        while not self._evt.wait(1.0):
            if time.time() - self._t < self.interval:
                continue
            try:
                lines = [l.split("\r")[-1].strip() for l in read_text(self.path).splitlines() if l.strip()]
            except OSError:
                continue
            msg = lines[-1] if lines else "starting (downloading dataset / training tokenizer) ..."
            if msg != self._last:
                print(f"[prep] {msg}", flush=True)
                self._last = msg
            self._t = time.time()

    def stop(self):
        self._evt.set()


def stage_auto(args, device):
    """Colab cell 2: one command. Starts/resumes data prep + training, keeps everything important on
    --persist (Google Drive), then fine-tunes and writes vslm.model there when training is finished."""
    import shutil
    import subprocess
    import sys
    P = os.path.abspath(args.persist)
    if P.startswith("/content/drive/") and not os.path.isdir("/content/drive/MyDrive"):
        raise SystemExit("Google Drive is not mounted. Run cell 1 first (it mounts Drive), then run cell 2 again.")
    D = os.path.abspath(args.datadir)
    os.makedirs(P, exist_ok=True)
    os.makedirs(D, exist_ok=True)
    script = os.path.abspath(__file__)
    cwd0 = os.getcwd()
    os.chdir(D)
    try:
        autosave = os.path.join(P, "autosave", "vslm.checkpoint")     # mid-training saves
        final_ck = os.path.join(P, "vslm.finished")                    # written when training ends or is stopped
        found = pick_resume([autosave, final_ck, os.path.join(P, "vslm.checkpoint")])   # last one: older runs
        ckpt = found[0] if found else final_ck
        side = ckpt + ".json"
        sft_ckpt = os.path.join(P, "vslm_sft.finished")
        marker = os.path.join(P, "sft_done.json")
        model_path = os.path.join(P, "vslm.model")
        for f in glob.glob("shard_*") + ["prep_done.txt", "shards.json", "prep.log", "prep_failed.txt",
                                         "tok.json", "val.npy"]:   # local scratch: always rebuilt from persist
            if os.path.exists(f):
                os.remove(f)

        resume = found is not None
        start_doc, start_shard, status, sc = 0, 0, None, None
        if resume:
            if not os.path.exists(side):
                raise SystemExit(f"{ckpt} exists but {side} is missing, so the data position is unknown. "
                                 f"Run cell 4 to reset and start over.")
            sc = json.loads(read_text(side))
            start_shard, start_doc = sc["data"]["shard"], sc["data"]["docs_at_shard_start"]
            if start_doc is None:
                raise SystemExit("checkpoint has no data position (docs_at_shard_start). Run cell 4 to reset.")
            for f in ("tok.json", "val.npy"):
                if not os.path.exists(os.path.join(P, f)):
                    raise SystemExit(f"{f} is missing in {P}; it must stay next to the checkpoint. Run cell 4 to reset.")
                shutil.copy(os.path.join(P, f), f)
            seen = int(sc["data"]["step"])
            m0 = sc["meta"]
            if not (getattr(args, "tokens_per_param", 0) or 0) and not args.steps and m0.get("tpp"):
                args.tokens_per_param = m0["tpp"]                # keep the run's own budget
            args.token_plan = apply_token_budget(args, sc["cfg"])
            if m0.get("dataset_name"):
                args.dataset_name = m0["dataset_name"]           # never switch dataset in the middle of a run
            elif args.dataset_name == "auto":
                args.dataset_name = "sample-10BT"                # what runs made before this option used
            target_steps = total_steps_of(args, sc["cfg"]["block"])
            print(f"RESUMING from {ckpt}: step {seen}, {sc['meta'].get('tokens_seen', 0)/1e6:.1f}M tokens seen, "
                  f"target {target_steps} steps", flush=True)
            if seen >= target_steps:
                print(f"Checkpoint is already at step {seen} (>= STEPS {target_steps}): nothing to train. "
                      f"Raise STEPS and run this cell again to train further.", flush=True)
                status = "finished"
        else:
            print("NEW RUN (no checkpoint in the persist folder). Cleaning old artifacts there ...", flush=True)
            args.token_plan = apply_token_budget(
                args, dict(SIZES[args.size], vocab=args.vocab, block=args.block, loops=args.loops))
            for f in ("vslm.checkpoint.json", "vslm_sft.checkpoint", "vslm.finished", "vslm.finished.json",
                      "vslm_sft.finished", "vslm.model", "vslm_raw.model", "sft_done.json", "tok.json", "val.npy",
                      os.path.join("autosave", "vslm.checkpoint"), os.path.join("autosave", "vslm.checkpoint.json")):
                p = os.path.join(P, f)
                if os.path.exists(p):
                    os.remove(p)

        if status is None:
            block = sc["cfg"]["block"] if resume else args.block
            total_steps = total_steps_of(args, block)
            tps = args.micro * args.accum * block
            first_eff = min(args.shard_tokens, int(getattr(args, "first_shard_tokens", args.shard_tokens) or args.shard_tokens))
            # Enough data for the whole target plus a margin. The first shard is smaller (so training can start
            # sooner), so account for its shortfall when translating tokens into shard indices.
            target_tokens = int(total_steps * tps * 1.02) + args.shard_tokens // 2 + (args.shard_tokens - first_eff)
            if args.dataset_name == "auto":              # a new run: pick the dataset size that fits the plan
                args.dataset_name = "sample-10BT" if target_tokens <= BIG_DATASET_LIMIT else "sample-100BT"
                print(f"dataset: {args.dataset} / {args.dataset_name} (needs {target_tokens / 1e9:.2f}B tokens)", flush=True)
            cmd = [sys.executable, "-u", script, "--stage", "prep", "--vocab", str(args.vocab),
                   "--dataset", args.dataset, "--dataset_name", args.dataset_name,
                   "--target_tokens", str(target_tokens), "--shard_tokens", str(args.shard_tokens),
                   "--first_shard_tokens", str(first_eff),
                   "--val_tokens", str(args.val_tokens), "--tok_docs", str(args.tok_docs),
                   "--start_doc", str(start_doc), "--start_shard", str(start_shard)]
            if args.data_files:
                cmd += ["--data_files", args.data_files]
            logf = open("prep.log", "a", encoding="utf-8")
            if shutil.which("nice"):      # Colab has only 2 CPU cores: keep prep from starving the training loop
                cmd = ["nice", "-n", "10"] + cmd
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            relay = PrepRelay("prep.log", interval=7.0)
            relay.start()
            try:
                first = f"shard_{start_shard:04d}.done"
                print("Starting data prep in the background; training begins as soon as the first shard is ready.",
                      flush=True)
                set_phase("preparing data: downloading text + training the tokenizer + first shard")
                while not os.path.exists(first):
                    if proc.poll() is not None:
                        logf.flush()
                        print(read_text("prep.log")[-3000:])
                        raise SystemExit("data prep failed, see the log above")
                    time.sleep(1.5)
                relay.interval = 120.0                       # during training: a prep progress line every ~2 min
                set_phase("starting training")
                for f in ("tok.json", "val.npy"):
                    shutil.copy(f, os.path.join(P, f))
                a = argparse.Namespace(**vars(args))
                a.ckpt, a.final_ckpt, a.resume, a.start_shard, a.tok = autosave, final_ck, resume, start_shard, "tok.json"
                a.resume_from = ckpt if resume else None
                status = stage_train(a, device)
                ckpt, side = final_ck, final_ck + ".json"      # the end state of this run
                for old_f in (os.path.join(P, "vslm.checkpoint"), os.path.join(P, "vslm.checkpoint.json")):
                    if os.path.exists(old_f) and os.path.exists(final_ck + ".json"):   # superseded older-run file
                        os.remove(old_f)
            finally:
                relay.stop()
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    proc.kill()
                logf.close()
            if device == "cuda":
                torch.cuda.empty_cache()

        tok_path = os.path.join(P, "tok.json")
        if status == "stopped":
            print("Stopped. Run cell 2 again to continue; nothing is lost.", flush=True)
            return
        if status == "no_data":
            print("Prepared data ran out before STEPS was reached. The checkpoint is saved and resumable: "
                  "run cell 2 again and prep will continue from there.", flush=True)
            return
        if status == "bench":
            return
        if args.sft_when == "defer":      # cell 2 asks 'continue training?' first and fine-tunes at the very end
            print(f"\nTraining is saved as {ckpt}. Fine-tuning is postponed.", flush=True)
            return
        want_sft = (status == "finished" and args.sft_when != "never") or (status == "time" and args.sft_when == "always")
        if want_sft:
            cur_step = int(json.loads(read_text(side))["data"]["step"])
            done = json.loads(read_text(marker)) if os.path.exists(marker) else None
            if done and done.get("pretrain_step") == cur_step and os.path.exists(model_path) and os.path.exists(sft_ckpt):
                print(f"Fine-tuning for step {cur_step} is already done and {model_path} exists: nothing to do.", flush=True)
                _print_done(P)
                return
            s = argparse.Namespace(**vars(args))
            s.ckpt, s.tok = ckpt, tok_path
            s.out_ckpt, s.out_model = sft_ckpt, model_path
            set_phase("chat fine-tuning (SFT): loading data")
            try:
                stage_sft(s, device)
            except KeyboardInterrupt:
                print("\nFine-tuning was interrupted before it finished. Training is already saved: run cell 2 again "
                      "and only the fine-tuning will rerun.", flush=True)
                return
            write_json(marker, {"pretrain_step": cur_step, "sft_steps": args.sft_steps})
            _print_done(P)
        else:
            export_model(load_file(ckpt, "cpu", CKPT_FMT), os.path.join(P, "vslm_raw.model"), tok_path)
            print(f"\n{'Training finished' if status == 'finished' else 'Session time ran out'}. Everything is saved in "
                  f"{P}. {'Raise STEPS and run this cell again to train further.' if status == 'finished' else 'Run this cell again to continue.'} "
                  f"vslm_raw.model is only the pretrained story model, not chat-tuned "
                  f"(use --sft_when always to fine-tune after every session).", flush=True)
    finally:
        os.chdir(cwd0)


# ----------------------------------------------------------------------------
# SELFTEST (offline, tiny model)
# ----------------------------------------------------------------------------
def stage_selftest(args, device):
    """Offline test of train -> resume -> sft -> export -> reload -> sampling on a tiny model, no network."""
    import shutil
    import tempfile
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    home, tmp = os.getcwd(), tempfile.mkdtemp(prefix="vslm_selftest_")
    os.chdir(tmp)
    try:
        random.seed(0)
        torch.manual_seed(0)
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
        write_json("shards.json", {str(i): i * 500 for i in range(len(shards) + 2)})
        with open("prep_done.txt", "w", encoding="utf-8") as f:
            f.write(str(len(shards)))
        print(f"selftest data: {len(allt)} tokens, {len(shards)} shards", flush=True)

        # ---- sampler unit checks
        lg = torch.tensor([0.0, 3.0, 2.0, 1.0, 0.5])
        assert pick_next(lg, [], temp=0.0, top_k=0, top_p=1.0, rep=1.0, ban=()) == 1
        assert pick_next(lg, [1], temp=0.0, top_k=0, top_p=1.0, rep=10.0, ban=()) == 2      # penalty demotes 1
        assert pick_next(lg, [], temp=1.0, top_k=1, top_p=1.0, rep=1.0, ban=()) == 1        # top_k=1
        assert pick_next(lg, [], temp=1.0, top_k=0, top_p=0.01, rep=1.0, ban=()) == 1       # tiny nucleus
        assert pick_next(torch.tensor([9.0, 1.0, 2.0]), [], temp=0.0, top_k=0, top_p=1.0, rep=1.0, ban=(0,)) == 2
        print("ok: sampler (greedy, repetition penalty, top_k, top_p, banned ids)", flush=True)
        assert next_sample_step(0, 1000, 100) == 1 and next_sample_step(1, 1000, 100) == 100
        assert next_sample_step(100, 1000, 100) == 200 and next_sample_step(950, 1000, 100) == 1000
        assert next_sample_step(1000, 1000, 100) is None
        assert is_sample_step(1, 1000, 100) and is_sample_step(100, 1000, 100) and is_sample_step(1000, 1000, 100)
        assert not is_sample_step(50, 1000, 100)
        print("ok: sample schedule (right after step 1, then every N, last step)", flush=True)

        # ---- live-output helpers + background checkpoint copy
        import io
        buf, tee_path = io.StringIO(), "tee.log"
        tee = _Tee(buf, tee_path)
        tee.write("hello\r\n")
        tee.write("[alive] test\n")
        tee._f.close()
        assert buf.getvalue() == "hello\r\n[alive] test\n" and "[alive] test" in read_text(tee_path), buf.getvalue()
        assert flops_per_token(dict(d=1024, layers=17, loops=2, vocab=32768, block=512)) > 1e9
        os.makedirs("slow_dest", exist_ok=True)
        sv = AsyncSaver(os.path.join(tmp, "local_stage"), force_async=True)
        sv.save({"a": torch.ones(3)}, "slow_dest/x.checkpoint", "slow_dest/x.checkpoint.json", {"ok": 1}, label="test ")
        assert sv.wait()
        assert torch.load("slow_dest/x.checkpoint", weights_only=True)["a"].sum().item() == 3
        assert json.loads(read_text("slow_dest/x.checkpoint.json")) == {"ok": 1}
        assert sorted(os.listdir("slow_dest")) == ["x.checkpoint", "x.checkpoint.json"], os.listdir("slow_dest")
        assert os.listdir("local_stage") == [], os.listdir("local_stage")
        print("ok: log tee + background checkpoint copy (atomic, sidecar written after the copy)", flush=True)

        # ---- step-driven training
        b = argparse.Namespace(**vars(args))
        b.size, b.vocab, b.block, b.loops = "tiny", tok.get_vocab_size(), 64, 2
        b.micro, b.accum, b.lr, b.save_every, b.bench, b.max_hours = 4, 2, 1e-3, 10, 0, 0
        b.steps, b.total_tokens = 30, 0.0          # 30 total steps
        b.ckpt, b.resume, b.start_shard, b.tok = "t.checkpoint", False, 0, "tok.json"
        b.sampleevery, b.sampleprompt = 10, "hello"   # exercise periodic training samples

        assert stage_train(b, device) == "finished"
        assert os.path.exists("t.checkpoint") and os.path.exists("t.checkpoint.json")
        ck = load_file("t.checkpoint", "cpu", CKPT_FMT)
        assert ck["meta"]["steps"] == 30 and ck["data"]["step"] == 30, ck["meta"]
        assert ck["meta"]["total_steps_plan"] == 30 and ck["data"]["docs_at_shard_start"] is not None
        assert ck["meta"]["warmup_steps"] == 3 and "tokenizer" in ck, ck["meta"]
        assert ck["meta"]["name"] and ck["meta"]["saved_at"].endswith("Z"), ck["meta"]      # name + date inside the file
        assert json.loads(read_text("t.checkpoint.json"))["meta"]["saved_at"] == ck["meta"]["saved_at"]
        del ck
        print("ok: step-driven training saved a self-contained checkpoint (tokenizer embedded)", flush=True)
        try:
            stage_train(b, device)
            raise AssertionError("training overwrote an existing checkpoint without --resume")
        except SystemExit:
            print("ok: refuses to overwrite an existing checkpoint", flush=True)
        b.resume, b.steps = True, 60
        assert stage_train(b, device) == "finished"
        ck = load_file("t.checkpoint", "cpu", CKPT_FMT)
        assert ck["meta"]["steps"] == 60 and ck["data"]["step"] == 60, ck["meta"]
        assert ck["meta"]["warmup_steps"] == 3, ck["meta"]      # warmup kept from the first run
        del ck
        print("ok: resume continued from step 30 to step 60 (same warmup)", flush=True)

        # ---- tokens-per-parameter budget
        bt = argparse.Namespace(micro=2, accum=2, tokens_per_param=20, steps=0)
        tcfg = dict(SIZES["tiny"], vocab=300, block=64, loops=2)
        plan = apply_token_budget(bt, tcfg)
        assert plan["tpp"] == 20 and bt.steps * 2 * 2 * 64 >= plan["params"] * 20 > (bt.steps - 1) * 2 * 2 * 64
        bt.tokens_per_param, bt.steps = 5, 0
        assert apply_token_budget(bt, tcfg)["tpp"] == TPP_MIN
        bt.tokens_per_param, bt.steps = 40, 0
        assert apply_token_budget(bt, tcfg)["tpp"] == TPP_MAX
        bt.tokens_per_param, bt.steps = 0, 7
        assert apply_token_budget(bt, tcfg) is None and bt.steps == 7
        print("ok: token budget (15-22 tokens per parameter) sets the steps / data size", flush=True)

        # ---- cell-2 style: autosaves in their own folder, end state in <name>.finished
        c = argparse.Namespace(**vars(b))
        c.ckpt, c.final_ckpt, c.resume_from, c.resume, c.steps = "auto_dir/t.checkpoint", "t.finished", "t.checkpoint", True, 70
        assert stage_train(c, device) == "finished"
        assert os.path.exists("t.finished") and os.path.exists("t.finished.json")
        assert not os.path.exists("auto_dir"), "autosave folder should be gone after the final save"
        assert load_file("t.finished", "cpu", CKPT_FMT)["data"]["step"] == 70
        assert pick_resume(["auto_dir/t.checkpoint", "t.finished", "t.checkpoint"]) == ("t.finished", 70)
        assert pick_resume(["nope1", "nope2"]) is None
        print("ok: autosaves go to their own folder, the end state is saved as .finished, resume picks the newest", flush=True)

        # ---- sft
        s = argparse.Namespace(**vars(b))
        s.ckpt, s.persona_only, s.sft_steps, s.sft_pairs, s.persona = "t.checkpoint", True, 10, 0, 400
        s.micro, s.accum, s.out_ckpt, s.out_model = 4, 1, "t_sft.checkpoint", "t.model"
        s.temp, s.top_k, s.top_p, s.rep, s.max_new = 0.7, 40, 0.95, 1.1, 40
        s.sampleevery, s.sampleprompt = 5, "hello"    # exercise periodic chat samples during SFT
        stage_sft(s, device)

        # ---- export must work without tok.json (embedded in the checkpoint)
        os.rename("tok.json", "tok_hidden.json")
        e = argparse.Namespace(**vars(args))
        e.ckpt, e.out_model, e.tok = "t_sft.checkpoint", "t_exported.model", "does_not_exist.json"
        stage_export(e, device)
        e.ckpt, e.out_model = "t.checkpoint", "t_raw.model"
        stage_export(e, device)
        assert os.path.exists("t_exported.model") and os.path.exists("t_raw.model")
        print("ok: export works from the checkpoint alone (embedded tokenizer)", flush=True)

        # ---- reload, compare with the checkpoint, verify the KV cache against plain forward
        model, tk, m = load_model_file("t.model", device)
        assert m["cfg"]["loops"] == 2 and model.loops == 2
        ref = build_model(m["cfg"], device)
        ref.load_state_dict(load_file("t_sft.checkpoint", device, CKPT_FMT)["state"])
        ref.eval()
        x = torch.tensor([[USER, 5, 6, 7, BOT]], device=device)
        with torch.no_grad():
            diff = (model(x)[0] - ref(x)[0]).abs().max().item()
        assert diff < 0.05, f".model and .checkpoint disagree (max diff {diff})"
        print(f"ok: .model matches its .checkpoint (fp16 max logit diff {diff:.4f})", flush=True)

        q = "hello"
        ids = [USER] + tk.encode(q).ids + [BOT]
        want = []
        with torch.no_grad():
            for _ in range(12):
                logits, _ = model(torch.tensor([ids], device=device))
                l = logits[0, -1].clone()
                l[[PAD, USER, BOT]] = -float("inf")
                nxt = int(torch.argmax(l).item())
                if nxt == EOS:
                    break
                want.append(nxt)
                ids.append(nxt)
        got = generate(model, tk, q, device, max_new=12, temp=0.0, rep=1.0)
        assert got == tk.decode(want), (got, tk.decode(want))
        print("ok: KV-cache generation matches plain forward (greedy)", flush=True)
        got_ac = generate(model, tk, q, device, max_new=12, temp=0.0, rep=1.0,
                          autocast_dtype=(torch.float16 if device == "cuda" else torch.bfloat16))
        assert isinstance(got_ac, str)
        print("ok: autocast KV-cache generation works (used by fast training samples)", flush=True)

        t = argparse.Namespace(**vars(args))
        t.model, t.prompts, t.interactive, t.samples = "t.model", "hello||who are you", False, 2
        t.temp, t.top_k, t.top_p, t.rep, t.max_new = 0.8, 30, 0.9, 1.1, 20
        stage_test(t, device)
        print("ok: test stage answered prompts with sampling", flush=True)
        t.model, t.test_ckpt = "missing.model", "t.finished"
        stage_test(t, device)
        print("ok: test stage also works straight from a checkpoint (no .model needed)", flush=True)
        a = argparse.Namespace(**vars(args))
        a.file = "t.model"
        stage_info(a, device)
        print("SELFTEST PASSED", flush=True)
    finally:
        os.chdir(home)
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main():
    for stream in (sys.stdout, sys.stderr):      # never crash on odd tokenizer bytes / Windows consoles
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="VSLM-1 engine (looped transformer, train on Colab, run anywhere)")
    ap.add_argument("--stage", choices=["auto", "prep", "train", "sft", "export", "test", "run", "info", "selftest"],
                    required=True)
    ap.add_argument("--persist", default="/content/vslm_state",
                    help="auto: folder for checkpoints, tokenizer, val.npy, .model (a Google Drive folder also works)")
    ap.add_argument("--datadir", default="/content/vslm_data", help="auto: local scratch for token shards")
    ap.add_argument("--sft_when", choices=["finished", "always", "never", "defer"], default="finished",
                    help="auto: fine-tune + write vslm.model when training finished / after every session / never "
                         "(defer = neither now; cell 2 fine-tunes after you decline to train further)")
    ap.add_argument("--persona_only", action="store_true", help="sft: skip the HuggingFace Q&A data (offline test)")
    ap.add_argument("--prompts", default="", help="test: prompts separated by ||")
    ap.add_argument("--interactive", action="store_true", help="test: then keep asking for prompts")
    # sampling / chat
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature (0 = greedy)")
    ap.add_argument("--top_k", type=int, default=40, help="top-k sampling (0 = off)")
    ap.add_argument("--top_p", type=float, default=0.95, help="nucleus sampling (1 = off)")
    ap.add_argument("--rep", type=float, default=1.1, help="repetition penalty (1 = off)")
    ap.add_argument("--max_new", type=int, default=160, help="max new tokens per reply")
    ap.add_argument("--samples", type=int, default=1, help="test: how many answers to show per prompt")
    ap.add_argument("--tok", default="tok.json", help="tokenizer file (embedded into .checkpoint/.model)")
    ap.add_argument("--out_ckpt", default="vslm_sft.checkpoint", help="sft: where the sft checkpoint goes")
    ap.add_argument("--out_model", default="vslm.model", help="sft/export: the .model file to write")
    ap.add_argument("--model", default="vslm.model", help="run/test: the .model file")
    ap.add_argument("--test_ckpt", default="", help="test: use this checkpoint when --model does not exist")
    ap.add_argument("--file", default="vslm.checkpoint", help="info: a .checkpoint or .model file")
    ap.add_argument("--size", choices=list(SIZES), default="250m")
    ap.add_argument("--loops", type=int, default=2, help="times the layers are reused (keep 2)")
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--block", type=int, default=512)
    # data
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--dataset_name", default="auto",
                    help="FineWeb-Edu config. auto = sample-10BT, or sample-100BT when the plan needs more than ~8.5B tokens")
    ap.add_argument("--tokens_per_param", type=float, default=0,
                    help="auto/train: train on this many tokens per parameter (clamped to 15-22); sets --steps and the "
                         "amount of data that is downloaded. 0 = use --steps / --total_tokens")
    ap.add_argument("--data_files", default="", help="prep: optional local dataset files (e.g. with --dataset json)")
    ap.add_argument("--target_tokens", type=float, default=5.5e9, help="prep stops after this many tokens")
    ap.add_argument("--shard_tokens", type=int, default=10_000_000)
    ap.add_argument("--first_shard_tokens", type=int, default=2_000_000,
                    help="prep: size of the very first shard; smaller = training starts sooner")
    ap.add_argument("--val_tokens", type=int, default=300_000)
    ap.add_argument("--tok_docs", type=int, default=20000,
                    help="prep: dataset docs used to train the tokenizer (fewer = faster start)")
    ap.add_argument("--max_ahead", type=int, default=6, help="prep waits when this many shards are unread")
    ap.add_argument("--start_doc", type=int, default=0, help="prep: resume the stream at this doc")
    ap.add_argument("--start_shard", type=int, default=0)
    # train
    ap.add_argument("--steps", type=int, default=0,
                    help="train: TOTAL optimizer steps (0 = derive from --total_tokens). Resume-safe; raise to continue.")
    ap.add_argument("--total_tokens", type=float, default=5.5e9,
                    help="train: token budget when --steps is 0 (or LR schedule length)")
    ap.add_argument("--micro", type=int, default=4, help="micro-batch (raise on A100/H100)")
    ap.add_argument("--accum", type=int, default=32, help="grad accumulation; tokens/step = micro*accum*block")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ckpt", default="vslm.checkpoint", help="train: save path (and resume source); sft/export: input")
    ap.add_argument("--resume", action="store_true", help="continue training from --ckpt")
    ap.add_argument("--save_every", type=int, default=300, help="train: autosave .checkpoint every N steps")
    ap.add_argument("--sampleevery", "--sample_every", dest="sampleevery", type=int, default=0,
                    help="train/sft: print a text sample right after step 1 and then every N steps (0 = off)")
    ap.add_argument("--sampleprompt", "--sample_prompt", dest="sampleprompt", default="Once upon a time",
                    help="train/sft: prompt for --sampleevery (pretrain continues it as text; SFT answers it as chat)")
    ap.add_argument("--compile", action="store_true",
                    help="train: use torch.compile on CUDA when available (one-time compile, then faster steps)")
    ap.add_argument("--max_hours", type=float, default=0, help="train: save & stop after this many hours (0 = off)")
    ap.add_argument("--bench", type=int, default=0, help="run N steps, print tokens/s, exit")
    # sft
    ap.add_argument("--sft_steps", type=int, default=2500)
    ap.add_argument("--sft_pairs", type=int, default=45000)
    ap.add_argument("--persona", type=int, default=12000)
    ap.add_argument("--sft_lr", type=float, default=4e-5)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--run_name", default="", help="name stored inside the checkpoint (shown in the run list)")
    ap.add_argument("--no_log_file", action="store_true", help="auto: do not write train.log next to the checkpoint")
    args = ap.parse_args()
    if sys.platform.startswith("linux"):      # less fragmentation => larger micro-batches fit, fewer OOM retries
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    if args.stage in ("auto", "train", "sft", "export", "selftest"):
        log_path = None
        if args.stage == "auto" and not args.no_log_file:
            try:
                os.makedirs(args.persist, exist_ok=True)
                log_path = os.path.join(args.persist, "train.log")
            except OSError:
                log_path = None
        install_visibility(log_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, f"({torch.cuda.get_device_name(0)})" if device == "cuda" else "", flush=True)
    stages = {"prep": lambda: stage_prep(args), "train": lambda: stage_train(args, device),
              "sft": lambda: stage_sft(args, device), "export": lambda: stage_export(args, device),
              "run": lambda: stage_run(args, device), "info": lambda: stage_info(args, device),
              "auto": lambda: stage_auto(args, device), "test": lambda: stage_test(args, device),
              "selftest": lambda: stage_selftest(args, device)}
    stages[args.stage]()


if __name__ == "__main__":
    main()
