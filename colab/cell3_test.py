# =============================================================================
# CELL 3 (optional) - TEST: multiple prompts + sampling. Works with the .model, or the checkpoint if no .model yet.
# =============================================================================
PROMPTS = [
    "hello",
    "who are you",
    "how do you think",
    "what is the capital of France?",
    "what is photosynthesis",
    "give me three tips for sleeping better",
    "i am sad",
    "tell me a joke",
    "what is 7 times 6",
]
TEMPERATURE = 0.7        # 0 = greedy (always the most likely token); 0.7 = balanced; 1.0+ = wilder
TOP_K = 40               # sample only from the K most likely tokens (0 = off)
TOP_P = 0.95             # nucleus: keep the most likely tokens whose total probability reaches TOP_P (1 = off)
REPEAT_PENALTY = 1.1     # > 1 discourages repeating recent tokens (1 = off)
MAX_NEW_TOKENS = 160     # maximum length of one answer
SAMPLES_PER_PROMPT = 2   # how many different answers to show for every prompt
SEED = 1337              # seed for repeatable sampling; change it for different answers
INTERACTIVE = False      # True = after the prompts, keep typing your own questions

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.test(prompts=PROMPTS, temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P, repeat_penalty=REPEAT_PENALTY,
       max_new_tokens=MAX_NEW_TOKENS, samples_per_prompt=SAMPLES_PER_PROMPT, seed=SEED, interactive=INTERACTIVE)
