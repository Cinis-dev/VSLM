# running engine - chat with a `.model` file on your own computer

This folder is a small, self-contained chat app for VSLM-1 `.model` files (the file that training
produces on Google Drive, e.g. `MyDrive/vslm/vslm.model`, about 0.5 GB). It does **not** need the
training code, a GPU, or internet after the packages are installed.

## 1. Get the `.model` file

1. Open [Google Drive](https://drive.google.com/) and go to `MyDrive/vslm/`.
2. Right-click `vslm.model` -> **Download**.
3. Put it in any folder on your computer, for example `C:\Users\You\vslm_model\`.

## 2. Start the engine

**Windows:** open this `running engine` folder and double-click **`run_chat.bat`**.
(It checks for Python + `torch` + `tokenizers`; if something is missing it installs it.)

**Or from a terminal, on any system:**

```bash
cd "running engine"
python chat.py                     # or: ./run_chat.sh
```

## 3. Point it at your `.model` file

The engine asks:

```
Model folder or .model file:
```

Type (or drag and drop) the folder that contains the `.model` file, e.g. `C:\Users\You\vslm_model`,
or the full path to the file itself, e.g. `C:\Users\You\vslm_model\vslm.model`, then press Enter.
If the folder contains several `.model` files it lets you pick one. No need to quote paths.

You can also skip the question: `python chat.py --model C:\Users\You\vslm_model`.

## 4. Chat

```
you> hello
VSLM-1> Hello, friend. I am VSLM-1. You are good, question?

you> /exit
Bye.
```

Commands inside the chat:

| command | what it does |
|---|---|
| `/help` | list all commands |
| `/temp 0.7` | temperature: `0` = greedy/deterministic, `0.7` = balanced, `1.0+` = wilder |
| `/top_k 40` | sample only from the 40 most likely tokens (`0` = off) |
| `/top_p 0.95` | nucleus sampling: keep the most likely tokens up to 95% probability (`1` = off) |
| `/rep 1.1` | repetition penalty (`1` = off) |
| `/max 160` | maximum answer length in tokens |
| `/seed 42` | fixed random seed for repeatable answers (`/seed off` = random again) |
| `/stats` | show answer length, time and tokens/second |
| `/settings` | show the current sampling settings |
| `/exit` | quit (also `/quit`, Ctrl+C, or an empty line + Ctrl+D / Ctrl+Z+Enter) |

Command-line options: `--model PATH`, `--device cpu|cuda|auto`, `--temp`, `--top-k`, `--top-p`,
`--rep`, `--max-new`, `--seed`, `--stats`. See `python chat.py --help`.

## Notes

- It runs on the CPU by default and uses a KV cache, so chatting is much faster than re-reading the
  whole prompt for every token. A CUDA GPU is used automatically if PyTorch sees one (`--device cuda`).
- The model answers one message at a time (it does not remember earlier turns; that is how VSLM-1 was
  trained). Very long prompts are cut to the last tokens that fit its context window.
- The 250M model needs roughly 1.5-2 GB of free RAM.
- Requirements: Python 3.10+ (3.13 tested), `torch`, `tokenizers`. Install manually if you do not use
  the launchers: `python -m pip install torch tokenizers`.
