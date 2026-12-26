# =============================================================================
# CELL 2 (optional) - TRAIN with settings you edit here.  The menu in cell 1 does the same with questions.
# =============================================================================
TOKENS_PER_PARAM = 20 # <-- how long to train: 15-22 training tokens per parameter (the right amount of data is downloaded).
#                        For "250m" that is ~4-5B tokens = many days on a T4 (resumable!). "100m" is much quicker.
STEPS = 1000          # only used for SIZE = "tiny" (smoke test) and for old runs made before TOKENS_PER_PARAM existed
SAVE_EVERY = 50       # save the checkpoint to Google Drive every N steps (~10-15 min on a T4); it replaces the previous one
SAMPLE_EVERY = 20     # print a text sample after step 1, then every N steps (0 = off)
SAMPLE_PROMPT = "Once upon a time"
MAX_HOURS = 0         # 0 = no limit; e.g. 10 = save and stop cleanly after 10 hours
SIZE = "250m"         # "250m" (default) | "100m" (faster) | "tiny" (smoke test only)
COMPILE = False       # True = try torch.compile (first compile can take many minutes on Colab)
SFT_WHEN = "finished" # "finished" = chat fine-tune after you answer n to 'continue training?' | "never" = raw only

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.train(steps=STEPS, save_every=SAVE_EVERY, sample_every=SAMPLE_EVERY, sample_prompt=SAMPLE_PROMPT,
        max_hours=MAX_HOURS, size=SIZE, compile=COMPILE, sft_when=SFT_WHEN, tokens_per_param=TOKENS_PER_PARAM)
