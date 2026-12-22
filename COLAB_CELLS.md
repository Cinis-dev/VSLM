# Colab cells for VSLM-1

Set the Colab runtime to **GPU (T4)** first (Runtime > Change runtime type). Put your repo URL in cell 1.

Everything that must survive lives on **Google Drive** in `/content/drive/MyDrive/vslm/`:
`vslm.checkpoint` (training state, about 3 GB), `tok.json`, `val.npy`, `vslm_sft.checkpoint`, `vslm.model`.
Cell 4 only deletes the code and scratch data on the Colab machine. **Never delete the Drive folder** unless you want to start over.
Drive needs about 10 GB free for the 250M model (a checkpoint is written next to a temporary copy while saving).

## First time only: dry run (about 10-15 minutes)
Run cell 1, then in a new cell run this tiny end-to-end test. It uses its own Drive folder (`vslm_test`) so it does not touch the real run.
```python
%cd /content/vslm
!python vslm_engine.py --stage selftest
!python vslm_engine.py --stage auto --size tiny --vocab 4096 --block 128 --micro 4 --accum 2 --total_tokens 2e6 --tok_docs 2000 --shard_tokens 500000 --val_tokens 50000 --sft_steps 100 --persist /content/drive/MyDrive/vslm_test
!python vslm_engine.py --stage test --model /content/drive/MyDrive/vslm_test/vslm.model --prompts "hello||who are you"
```
Replies from this tiny model will be garbage. You only check that nothing crashes. Then delete the `vslm_test` folder on Drive.

## Cell 1 - update (mount Drive, pull the newest code)
```python
REPO_URL = "https://github.com/YOUR_USER/YOUR_REPO.git"   # <- your repo
import os
from google.colab import drive
drive.mount('/content/drive')
if os.path.isdir('/content/vslm/.git'):
    !git -C /content/vslm pull
else:
    !git clone {REPO_URL} /content/vslm
!pip install -q tokenizers datasets
```
Private repo: store a GitHub token in Colab Secrets (key icon, name `GH_TOKEN`) and use
`from google.colab import userdata; REPO_URL = f"https://{userdata.get('GH_TOKEN')}@github.com/YOUR_USER/YOUR_REPO.git"`.

## Cell 2 - train (or continue; safe to run again, it resumes from Drive)
```python
%cd /content/vslm
!python vslm_engine.py --stage auto --size 250m --total_tokens 3e8 --max_hours 5 --save_every 150
```
- It streams FineWeb-Edu, trains, and when `--total_tokens` is reached it fine-tunes and writes `vslm.model` to Drive.
- If the session ends before that, it has saved a checkpoint (every 150 steps, at `--max_hours`, and on Stop/Interrupt). Just run cell 1 and cell 2 again later: it continues exactly where it stopped. Keep the same `--total_tokens`, or raise it to train longer.
- `--max_hours`: how long this session trains before saving and stopping (leave margin below the Colab limit).
- Add `--sft_when always` to get a chat-tuned `vslm.model` after every session (costs about 30 minutes each time).
- The log shows tokens per second and an ETA. Rough T4 numbers for the looped 250M: about 4k tokens/s, so about 15M tokens per hour. 100M tokens is about 7 hours, 300M about 21 hours, and the full 5.5B would take weeks (use a bigger GPU for that: `--micro 16 --accum 8` on A100). Choose `--total_tokens` for what you can afford; the learning rate decays only over the last 15%, so you can also raise it later.
- Keep the tab open: Colab stops idle or closed sessions. You lose at most the work since the last checkpoint.

## Cell 3 - test the model with prompts
```python
%cd /content/vslm
!python vslm_engine.py --stage test --model /content/drive/MyDrive/vslm/vslm.model
# your own prompts, separated by ||
# !python vslm_engine.py --stage test --model /content/drive/MyDrive/vslm/vslm.model --prompts "hello||what is the sun||i am sad"
# type prompts live: add --interactive
```

## Cell 4 - clean the Colab machine (so cell 1 pulls a fresh copy)
```python
%cd /content
!rm -rf /content/vslm /content/vslm_data
```
This does not touch Drive, so your checkpoint and model stay safe. Run cell 1 again afterwards.
