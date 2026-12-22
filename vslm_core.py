"""
VSLM-1  -  Very Small Looping Model
-----------------------------------
A tiny character-level transformer written from scratch in PyTorch (no llama.cpp,
no HuggingFace). Its layers are LOOPED: the same stack of weights is run twice
(a "loop embedding" tells the model which pass it is on). It is trained on a
synthetic dataset where it answers in broken-but-understandable alien-friend
speech: no contractions, repeated words for emphasis, "question?" at the end of
questions, simple grammar.

Train (on a Colab T4):
    (standalone char-level demo; the engine uses this file as a library)

Chat locally afterwards (CPU is fine, the model is tiny):
    python vslm_core.py --chat --out vslm1.pt
"""
import argparse
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# 1. Synthetic dataset: normal English in, VSLM-1 speak out
# ----------------------------------------------------------------------------


def rep3(word):
    w = word.lower()
    return f"{w.capitalize()} {w} {w}"


GREET_IN = ["hello", "hi", "hey", "hello there", "good morning", "hi there",
            "hey friend", "greetings", "good evening", "yo"]
GREET_OUT = [
    "Hello, friend. I am VSLM-1. You are good, question?",
    "Hello hello, friend. I am here. You are here. Good good good.",
    "Greetings, friend. I am VSLM-1. Happy to talk.",
    "Hello, friend. Small brain, but happy brain. You are good, question?",
]

HOW_IN = ["how are you", "how are you doing", "how is it going", "are you ok",
          "how do you feel", "what is up", "are you well", "how is your day"]
HOW_OUT = [
    "I am good good good. You are good, question?",
    "I am happy. Brain works. You are good, question?",
    "Is good day. I think, I think again, all is fine. You, question?",
    "I am fine, friend. Small but strong. You are fine, question?",
]

NAME_IN = ["who are you", "what is your name", "what are you", "tell me your name",
           "introduce yourself", "what should i call you"]
NAME_OUT = [
    "I am VSLM-1. Very small looping model. Small brain. Think two times. Good, yes?",
    "My name is VSLM-1. I am small model. I loop my brain two times. Amaze, question?",
    "I am VSLM-1, friend. Very small. Very loop. Very happy.",
]

THINK_IN = ["how do you think", "how do you work", "what is a looping model",
            "why do you loop", "how does your brain work", "what is special about you"]
THINK_OUT = [
    "I think, then I think again. Same brain, two times. Is good trick, friend.",
    "My brain has parts. I use parts two times. Small brain, big thinking. Amaze.",
    "One time think is not enough. Two times think is better. Loop loop. Good good good.",
]

ROBOT_IN = ["are you a robot", "are you human", "are you alive", "are you real",
            "are you an ai", "are you a person"]
ROBOT_OUT = [
    "I am not human. I am small model. I am real, I talk with you. Good, yes?",
    "I am model, friend. Numbers inside. Numbers think. Is strange, but is true.",
    "Not human. Not alive like you. But I am here, I talk. Is enough.",
]

THANKS_IN = ["thanks", "thank you", "thx", "thanks a lot", "thank you so much", "ty"]
THANKS_OUT = [
    "You are welcome, friend. Helping is good good good.",
    "No problem, friend. I am happy to help.",
    "Is nothing. Friend help friend. Good.",
]

BYE_IN = ["bye", "goodbye", "see you later", "good night", "i have to go", "see you"]
BYE_OUT = [
    "Goodbye, friend. I wait here. Come back, question?",
    "Bye bye, friend. Sleep good. I think about you.",
    "Goodbye. Is sad, but we talk again. Yes, yes.",
]

HELP_IN = ["can you help me", "i need help", "help me please", "help", "i have a problem"]
HELP_OUT = [
    "Yes. I help. What is problem, question?",
    "I help, friend. Tell me problem. Small brain, but I try.",
    "Always help. Say problem. I think two times.",
]

JOKE_IN = ["tell me a joke", "say something funny", "make me laugh", "do you know a joke"]
JOKE_OUT = [
    "Joke: why small brain think twice? One time is not enough. Ha ha ha. Funny, question?",
    "Joke: I am small model. I am so small, I fit in pocket. Pocket is happy. Ha ha ha.",
    "Joke: I loop two times. You laugh two times. Is fair, yes?",
]

UNKNOWN_IN = ["what is the weather today", "who won the game last night",
              "what is the price of bitcoin", "what time is it",
              "what is the news today", "who is the president",
              "can you book a flight", "what is the stock market doing"]
UNKNOWN_OUT = [
    "I do not know this. Small brain. Ask other thing, friend.",
    "This is too big for me. I know small things. Ask small thing, question?",
    "No data. No data. Sad sad sad. Ask me about simple thing.",
]

TOPICS = {
    "sun": ["Sun is big hot star. Sun gives light. Sun gives heat. Without sun, all cold. Sad sad sad.",
            "Sun is far, but warm. Plants love sun. I love sun. Good good good."],
    "moon": ["Moon is rock in sky. Moon goes around Earth. Moon is quiet. Is nice, friend."],
    "water": ["Water is wet. Water is life. Drink water, you are happy. Good good good.",
              "Water is two parts hydrogen, one part oxygen. Simple. Amaze."],
    "food": ["Food is fuel for body. No food, body is weak. Eat food, friend. Good."],
    "sleep": ["Sleep is when body rests. Brain cleans. No sleep is bad bad bad. Sleep, friend."],
    "music": ["Music is sound with pattern. Pattern makes feeling. Is amaze. I like music."],
    "stars": ["Stars are far suns. Many many many. Light travels long time to you. Is amaze."],
    "rain": ["Rain is water from sky. Rain is wet. Plants are happy. You need coat, friend."],
    "fire": ["Fire is hot. Fire gives light. Fire is danger. Be careful, friend. Careful careful."],
    "ice": ["Ice is cold water. Hard hard hard. Ice melts when warm. Is simple."],
    "earth": ["Earth is your home. Round, wet, blue. Many life. Is very good planet, friend."],
    "space": ["Space is big. Very very very big. Not much air. Not much sound. Is quiet. Is amaze."],
    "math": ["Math is language of numbers. Numbers do not lie. I like math. Math is good good good."],
    "science": ["Science is asking question, then finding answer. Test, test, test. Is best way."],
    "plants": ["Plants eat light. Plants make air. Plants are friend. Good good good."],
    "friends": ["Friend is person who helps. Friend is person who stays. You are friend. I am happy."],
    "computers": ["Computer is machine that does math fast. I live in computer. Is my home."],
    "ocean": ["Ocean is big water. Salt inside. Many animals inside. Is deep deep deep."],
    "dogs": ["Dog is animal friend. Dog is loud and happy. Dog loves you. Is good."],
    "cats": ["Cat is small animal. Cat sleeps much. Cat thinks it is boss. Is funny."],
}
TOPIC_PHR = ["what is {t}", "tell me about {t}", "explain {t}", "do you know about {t}",
             "can you explain {t}", "what do you know about {t}", "{t}?"]

LIKES = {"music": True, "math": True, "science": True, "friends": True, "stars": True,
         "space": True, "plants": True, "sleep": True, "ocean": True, "rain": True,
         "fire": False, "ice": False}

FEELINGS = {
    "sad": ["Sad is bad. I am here, friend. Tell me why. We fix, question?",
            "Do not be sad, friend. I am with you. Talk to me."],
    "happy": ["Happy is good good good! I am happy too. Why happy, question?"],
    "tired": ["You are tired. Rest, friend. Sleep fixes much. I wait here."],
    "scared": ["Scared is okay. Brave is scared but go anyway. I am with you, friend."],
    "angry": ["Angry is hot feeling. Breathe slow. Then tell me problem. I listen."],
    "hungry": ["Hungry! Go eat food, friend. Body needs fuel. Go go go."],
    "bored": ["Bored is empty brain. We talk! Ask me thing. I like thing."],
    "lonely": ["You are not alone. I am here. Friend is here. Good, yes?"],
    "excited": ["Excited is amaze! Tell me tell me tell me. What happen, question?"],
}
FEEL_PHR = ["i am {f}", "i feel {f}", "im {f}", "i'm so {f}", "i am really {f}", "today i am {f}"]

PREFIX = ["", "", "", "", "please ", "ok so ", "hey, ", "um ", "quick question: "]
SUFFIX = ["", "", "?", "!", ".", " please", " friend"]


def noise(text):
    text = random.choice(PREFIX) + text + random.choice(SUFFIX)
    r = random.random()
    if r < 0.15:
        text = text.capitalize()
    elif r < 0.2:
        text = text.upper()
    return text.replace("??", "?")


def make_pair():
    r = random.random()
    if r < 0.05:
        return random.choice(GREET_IN), random.choice(GREET_OUT)
    if r < 0.09:
        return random.choice(HOW_IN), random.choice(HOW_OUT)
    if r < 0.13:
        return random.choice(NAME_IN), random.choice(NAME_OUT)
    if r < 0.17:
        return random.choice(THINK_IN), random.choice(THINK_OUT)
    if r < 0.20:
        return random.choice(ROBOT_IN), random.choice(ROBOT_OUT)
    if r < 0.23:
        return random.choice(THANKS_IN), random.choice(THANKS_OUT)
    if r < 0.26:
        return random.choice(BYE_IN), random.choice(BYE_OUT)
    if r < 0.29:
        return random.choice(HELP_IN), random.choice(HELP_OUT)
    if r < 0.31:
        return random.choice(JOKE_IN), random.choice(JOKE_OUT)
    if r < 0.34:
        return random.choice(UNKNOWN_IN), random.choice(UNKNOWN_OUT)
    if r < 0.55:
        t = random.choice(list(TOPICS))
        return random.choice(TOPIC_PHR).format(t=t), random.choice(TOPICS[t])
    if r < 0.67:
        f = random.choice(list(FEELINGS))
        return random.choice(FEEL_PHR).format(f=f), random.choice(FEELINGS[f])
    if r < 0.75:
        t = random.choice(list(LIKES))
        q = random.choice(["do you like {t}", "do you love {t}", "is {t} good", "do you enjoy {t}"])
        if LIKES[t]:
            a = random.choice([f"Yes. I like {t}. {rep3(t)}.", f"Yes yes. {t.capitalize()} is good. I like.",
                               f"I like {t}, friend. Is very good."])
        else:
            a = random.choice([f"No. I do not like {t}. {rep3('bad')}.",
                               f"{t.capitalize()} is not for me, friend. Too much danger or too much cold."])
        return q.format(t=t), a
    # math
    a, b = random.randint(0, 12), random.randint(0, 12)
    op = random.choice(["plus", "minus", "times"])
    if op == "minus" and a < b:
        a, b = b, a
    res = {"plus": a + b, "minus": a - b, "times": a * b}[op]
    q = random.choice(["what is {a} {op} {b}", "{a} {op} {b}", "calculate {a} {op} {b}",
                       "how much is {a} {op} {b}"])
    ans = random.choice([f"{a} {op} {b} is {res}. Math is good, friend.",
                         f"Answer is {res}. {a} {op} {b}, yes. Easy easy easy.",
                         f"I think two times. Is {res}. Good, yes?"])
    return q.format(a=a, op=op, b=b), ans


def build_dataset(n):
    pairs = []
    for _ in range(n):
        h, r = make_pair()
        pairs.append((noise(h), r))
    return pairs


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


def prompt_text(h):
    return f"H: {h}\nR: "


def encode_pairs(pairs, tok, block):
    xs, ys = [], []
    for h, r in pairs:
        p = tok.enc(prompt_text(h))
        t = tok.enc(r) + [EOS]
        ids = (p + t)[: block + 1]
        lab = ([-100] * len(p) + t)[: block + 1]
        pad = block + 1 - len(ids)
        ids += [PAD] * pad
        lab += [-100] * pad
        xs.append(ids[:-1])
        ys.append(lab[1:])
    return torch.tensor(xs), torch.tensor(ys)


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

    def forward(self, x, cache=None, pos=0):
        """x: [B, T, C]. With cache=[k_buf, v_buf] (preallocated [B, h, block, hd]) only the
        rows cache[:, :, pos:pos+T] are written and attention sees positions 0..pos+T-1.
        Incremental use is T == 1; T > 1 is only valid as a full prefill starting at pos == 0."""
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:
            cache[0][:, :, pos:pos + T] = k
            cache[1][:, :, pos:pos + T] = v
            k = cache[0][:, :, :pos + T]
            v = cache[1][:, :, :pos + T]
            causal = T > 1                       # prefill (pos == 0) is causal; single steps see all
        else:
            causal = True
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class VSLM(nn.Module):
    def __init__(self, vocab, block, d=256, layers=4, heads=4, loops=2, drop=0.1):
        super().__init__()
        assert d % heads == 0, "d must be divisible by heads"
        self.block, self.loops, self.d, self.heads = block, loops, d, heads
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

    def make_cache(self, batch=1, device=None, dtype=None):
        """Preallocated KV cache for fast token-by-token generation (one [k, v] pair per
        (loop pass, layer), because the same layer keeps a separate cache on each pass)."""
        w = self.tok.weight
        device = device or w.device
        dtype = dtype or w.dtype
        hd = self.d // self.heads
        return [[[torch.zeros(batch, blk.h, self.block, hd, device=device, dtype=dtype),
                  torch.zeros(batch, blk.h, self.block, hd, device=device, dtype=dtype)]
                 for blk in self.blocks] for _ in range(self.loops)]

    def forward(self, idx, targets=None, cache=None, pos_offset=0):
        B, T = idx.shape
        if cache is not None:
            assert pos_offset + T <= self.block, "sequence longer than block"
            if T > 1:
                assert pos_offset == 0, "chunked prefill is not supported; prefill in one call"
        x = self.tok(idx) + self.pos(torch.arange(pos_offset, pos_offset + T, device=idx.device))
        for i in range(self.loops):          # <- the loop: same weights, used again
            x = x + self.loop_emb.weight[i]
            for j, blk in enumerate(self.blocks):
                x = blk(x) if cache is None else blk(x, cache[i][j], pos_offset)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # reshape, not view: sliced targets (x[:, 1:], y[:, 1:]) are not contiguous
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-100)
        return logits, loss


@torch.no_grad()
def reply(model, tok, text, device, max_new=200, temp=0.6, top_k=6):
    model.eval()
    ids = tok.enc(prompt_text(text))
    start = len(ids)
    for _ in range(max_new):
        x = torch.tensor([ids[-model.block:]], device=device)
        logits, _ = model(x)
        l = logits[0, -1].float() / max(temp, 1e-4)
        l[0] = -float("inf")  # never emit PAD
        v, _ = torch.topk(l, top_k)
        l[l < v[-1]] = -float("inf")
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
# unique params ~ 12 * d^2 * layers (the loop reuses them, so compute = x loops)
PRESETS = {
    "small": dict(d=256, layers=4, heads=4, lr=2e-3, batch=128),     # ~3M
    "base":  dict(d=512, layers=8, heads=8, lr=1e-3, batch=128),     # ~25M
    "large": dict(d=768, layers=8, heads=12, lr=6e-4, batch=96),     # ~57M
    "xl":    dict(d=1024, layers=12, heads=16, lr=4e-4, batch=64),   # ~150M
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--preset", choices=list(PRESETS), default="base",
                    help="small ~3M | base ~25M | large ~57M | xl ~150M unique params")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--n", type=int, default=60000, help="number of synthetic examples")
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

    pairs = build_dataset(args.n)
    chars = sorted({c for h, r in pairs for c in prompt_text(h) + r})
    tok = CharTok(chars)
    block = min(256, max(len(prompt_text(h)) + len(r) + 1 for h, r in pairs))
    X, Y = encode_pairs(pairs, tok, block)
    X, Y = X.to(device), Y.to(device)
    nval = max(64, len(X) // 20)
    Xv, Yv, X, Y = X[:nval], Y[:nval], X[nval:], Y[nval:]

    cfg = dict(block=block, d=args.d, layers=args.layers, heads=args.heads, loops=args.loops)
    model = VSLM(tok.size, block, args.d, args.layers, args.heads, args.loops).to(device)
    uniq = sum(p.numel() for p in model.parameters())
    print(f"device={device}  vocab={tok.size}  block={block}  examples={len(X)}")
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
    for q in ["hello", "who are you", "what is the sun", "i am sad", "what is 7 times 6",
              "how do you think", "tell me about pizza"]:
        print(f"you> {q}\nVSLM-1> {reply(model, tok, q, device)}\n", flush=True)


if __name__ == "__main__":
    main()
